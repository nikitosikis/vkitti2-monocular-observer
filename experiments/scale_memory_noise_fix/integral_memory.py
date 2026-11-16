"""A4-I: память масштаба по интегральной кинематике вместо det(u,g).

Что меняем относительно старого A4:
* Оба RISE-наблюдателя остаются прежними, но берём их состояния q_hat,
  то есть оценки координат, а не шумные скоростные состояния g_hat.
* В истории решаем ЛИНЕЙНУЮ задачу для четырёх постоянных величин:
  p=(p_x,p_y,p_z) -- опорное положение цели; s=1/ds -- масштаб.
* Не объявляем текущую глубину постоянной: она меняется по кинематике.

Вывод. Пусть Rdot=[omega]x R, R(0)=I. В невращающихся координатах:
  B(t)=R(t).T @ [x_s,y_s,1]/r_s = ds*R(t).T@m_static(t),
  V(t)=integral R(t).T@v_object(t) dt.
Из двух исходных кинематик следует ТОЧНОЕ равенство
  R(t).T@m_target(t) = p + s*(B(t)-B_ref) - V(t).
Здесь p и s постоянны, но m_target(t) -- нет.
Матрица P=[[1,0,-x_target],[0,1,-y_target]] убивает луч цели:
  [P@R, P@R@(B-B_ref)] @ [p_x,p_y,p_z,s] = P@R@V.

Входы: только Measurement и q_hat. Здесь нет Scenario, Z_true, ds_true, vc.
Номинальный sigma_px -- настройка шума координат, а не эталон глубины.
Индикаторы неопределённости приближённые: вероятностная калибровка не заявлена.
"""

from collections import deque
import math
import numpy as np

from experiments.a0.model import rotation_at
from experiments.scale_memory.recovery import empty_result


class IntegralScaleMemory:
    """История линейных уравнений, оценка p/s и текущая кинематическая глубина.

    Важно: состояние p добавляет память опорного 3D-положения. Поэтому ответ
    после исчезновения относительного движения опирается на прошлую оценку
    и модель. Это не новое независимое измерение глубины в вырожденном кадре.
    """

    def __init__(self, parameters, focal_xy, sigma_px):
        self.p = parameters
        self.focal = np.asarray(focal_xy, dtype=float)
        # На реальной камере sigma надо оценивать по трекингу/инновациям.
        self.sigma_xy = np.maximum(float(sigma_px)/self.focal, parameters["angular_noise_floor"])
        self.reset()

    def reset(self):
        """Вызывается при смене фоновой карты, точки цели или её кинематики."""
        self.history = deque(maxlen=self.p["max_records"])
        self.R = np.eye(3)
        self.V = np.zeros(3)
        self.reference = None
        self.previous = None
        self.parameters = None
        self.counter = 0
        self.last_fit = {}

    def _fit(self):
        """Взвешенный МНК через SVD, без нормальных уравнений и их обращения.

        Каждая запись даёт две строки для четырёх постоянных неизвестных.
        Сначала находим исходное решение. Затем перевзвешиваем строки по
        ожидаемому размеру ошибки координат и Huber-невязке в исходной модели.
        Ошибка фоновой координаты попадает и в матрицу: полного устранения
        смещения errors-in-variables эта процедура НЕ гарантирует.
        """
        h = list(self.history)
        A = np.concatenate([r["A"] for r in h])
        b = np.concatenate([r["b"] for r in h])
        estimate = np.linalg.lstsq(A, b, rcond=None)[0]
        robust = np.ones(len(b))
        for _ in range(self.p["weight_iterations"]):
            depths = np.array([(r["R"]@(estimate[:3]+estimate[3]*r["delta"]-r["V"]))[2] for r in h])
            # Ошибка X-xZ содержит Z*delta_x_target и s/r_s*delta_x_static.
            # Берём номинальный шум RAW координат и для RISE-состояний:
            # это консервативная рабочая шкала, не скрытое знание Z_true.
            r_scaled = np.array([r["r_scaled"] for r in h])
            position_noise = np.sqrt(depths**2 + (estimate[3]/r_scaled)**2)
            sigma = np.maximum((position_noise[:,None]*self.sigma_xy).reshape(-1),1e-12)
            residual = (A@estimate-b)/sigma
            robust = np.minimum(1.0,self.p["huber_cutoff"]/np.maximum(abs(residual),1e-12))
            weights = np.sqrt(robust)/sigma
            Aw,bw = A*weights[:,None],b*weights
            norms = np.linalg.norm(Aw,axis=0)
            if np.min(norms)<1e-12:
                return None,dict(fit_reason="zero_design_column")
            # Нормировка столбцов меняет единицы неизвестных, но не задачу.
            C = Aw/norms
            U,singular,vt = np.linalg.svd(C,full_matrices=False)
            condition = float(singular[0]/max(singular[-1],1e-300))
            if condition>self.p["max_normalized_condition"]:
                return None,dict(fit_reason="rank_deficient",design_condition=condition)
            estimate=(vt.T@((U.T@bw)/singular))/norms

        # Приближённая чувствительность решения к ошибкам строк.
        # Это НЕ доверительный интервал: во времени ошибки RISE коррелированы.
        residual=(A@estimate-b)/sigma
        mad=float(np.median(abs(residual-np.median(residual))))
        inflation=max(1.0,1.4826*mad)
        covariance=(vt.T@np.diag(1/singular**2)@vt)/(norms[:,None]*norms[None,:])*inflation**2
        scale=float(estimate[3])
        current=h[-1]
        point=current["R"]@(estimate[:3]+scale*current["delta"]-current["V"])
        derivative=np.r_[current["R"][2,:],(current["R"]@current["delta"])[2]]
        scale_std=math.sqrt(max(0,float(covariance[3,3])))
        depth_std=math.sqrt(max(0,float(derivative@covariance@derivative)))

        # Новая проверка информативности ВСЕЙ истории. Убираем из столбца
        # масштаба всё, что могут объяснить три компоненты p. Оставшаяся
        # энергия должна превышать ожидаемую энергию шума этого столбца.
        # Старый покадровый угол при 0.5 px принимал шум за полезное движение.
        nuisance=Aw[:,:3]
        scale_column=Aw[:,3]
        orthogonal=scale_column-nuisance@np.linalg.lstsq(nuisance,scale_column,rcond=None)[0]
        information=float(orthogonal@orthogonal)
        dz=np.array([(r["R"]@r["delta"])[2] for r in h])
        design_sigma=np.sqrt((self.sigma_xy[None,:]/r_scaled[:,None])**2+
                             (dz[:,None]*self.sigma_xy)**2).reshape(-1)
        noise_energy=float(np.sum((weights*design_sigma)**2))
        excitation=information/max(noise_energy,1e-30)
        diagnostics=dict(design_condition=condition,history_excitation_ratio=excitation,
            scale_relative_sensitivity=scale_std/max(abs(scale),1e-12),
            depth_relative_sensitivity=depth_std/max(abs(point[2]),1e-12),
            integral_fit_residual=float(np.sqrt(np.mean(residual**2))),fit_reason="accepted")
        depths=np.array([(r["R"]@(estimate[:3]+scale*r["delta"]-r["V"]))[2] for r in h])
        diagnostics.update(candidate_scale_s=scale,candidate_min_z_m=float(np.min(depths)))
        if scale<=0 or np.min(depths)<=0:
            diagnostics["fit_reason"]="nonphysical_candidate"
        elif excitation<self.p["min_history_excitation_ratio"]:
            diagnostics["fit_reason"]="history_indistinguishable_from_noise"
        elif diagnostics["scale_relative_sensitivity"]>self.p["max_relative_sensitivity"] or diagnostics["depth_relative_sensitivity"]>self.p["max_relative_sensitivity"]:
            diagnostics["fit_reason"]="ambiguous_candidate"
        if diagnostics["fit_reason"]!="accepted":
            return None,diagnostics
        return estimate,diagnostics

    def _integrate(self, measurement):
        """Advance rotation and signed object displacement between observations."""
        dt=measurement.time-self.previous.time
        if dt<=0:
            raise ValueError("Measurements must arrive in increasing time order.")
        new_R=rotation_at(self.previous.omega,dt)@self.R
        # Integrate velocity in a fixed frame because the camera rotates.
        self.V+=dt/2*(self.R.T@self.previous.target_velocity+new_R.T@measurement.target_velocity)
        self.R=new_R

    def update(self, measurement, coordinate_estimate):
        """Один причинный шаг: поворот/интеграл -> история -> fit -> глубина.

        coordinate_estimate=[x_s_hat,y_s_hat,r_s_hat,x_d_hat,y_d_hat].
        Для абляции можно подать raw Measurement.observed_state: тогда видно,
        какую часть эффекта даёт динамическая оценка координат самим RISE.
        """
        result=empty_result()
        result.update(estimate_kind="history_kinematic",parameters_updated=False,
            design_condition=math.nan,history_excitation_ratio=math.nan,
            scale_relative_sensitivity=math.nan,depth_relative_sensitivity=math.nan,
            integral_fit_residual=math.nan)
        if self.previous is not None:
            self._integrate(measurement)
        self.previous=measurement
        q=np.asarray(coordinate_estimate,dtype=float).copy()
        if measurement.time<self.p["start_update_s"]:
            result["update_reason"]="warming_up"
            return result
        if not np.all(np.isfinite(q)) or q[2]<=0:
            result["invalid_reason"]="invalid_coordinate_state"
            return result
        background=np.r_[q[:2],1.0]/q[2]
        B=self.R.T@background
        if self.reference is None:
            self.reference=B.copy()
            self.V=np.zeros(3)  # интеграл начинается в момент опорного кадра
        delta=B-self.reference
        ray=np.r_[q[3:5],1.0]
        P=np.array([[1.,0.,-ray[0]],[0.,1.,-ray[1]]])
        PR=P@self.R
        record=dict(A=np.column_stack((PR,PR@delta)),b=PR@self.V,
            R=self.R.copy(),V=self.V.copy(),delta=delta.copy(),r_scaled=q[2],time=measurement.time)
        self.history.append(record)
        self.counter+=1
        reason="waiting_for_time_baseline"
        ready=len(self.history)>=self.p["min_records"] and measurement.time-self.history[0]["time"]>=self.p["min_time_span_s"]
        if ready and self.counter%self.p["refit_stride"]==0:
            candidate,self.last_fit=self._fit()
            reason=self.last_fit["fit_reason"]
            if candidate is not None:
                self.parameters=candidate
                result.update(parameters_updated=True,scale_updated=True)
        elif self.parameters is not None:
            reason="propagate_between_refits"
        result.update(self.last_fit)
        result.update(memory_records=len(self.history),update_reason=reason)
        if self.parameters is None:
            result["invalid_reason"]="no_identified_history"
            return result
        scale=float(self.parameters[3])
        point=self.R@(self.parameters[:3]+scale*delta-self.V)
        # Подгоняем предсказанную точку к текущему оценённому лучу. Это МНК
        # по самому Z, а не инверсия шумного rho, которая порождала полюса.
        depth=float(ray@point/(ray@ray))
        result.update(scale_est_ds=1/scale,reciprocal_scale_est=scale,
            depth_raw_m=depth,inverse_depth_est_per_m=1/depth if depth!=0 else math.nan)
        if np.isfinite(depth) and depth>0:
            result.update(valid=True,invalid_reason="",depth_est_m=depth)
        else:
            result["invalid_reason"]="nonpositive_predicted_depth"
        return result
