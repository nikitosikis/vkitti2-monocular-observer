"""A4-FOV: фон исчезает, камера продолжает равномерное движение.

Соглашение статьи: dot(m)=W*m+vc-vo. При обычных физических мировых
скоростях камеры Cdot и объекта Pdot это означает vc=-R*Cdot, vo=-R*Pdot.
Постоянным сохраняем c=R.T@vc, а не компоненты vc во вращающейся камере.

До потери фона старый интегральный блок оценивает масштаб/положение.
По истории B=R.T@[xs,ys,1]/rs оценивается c=s*dB/dt. После потери:
  n(t+dt)=n(t)+c_hat*dt-integral R.T@vo dt,  n=R.T@m_target.
Фон в этом режиме отсутствует явно (None). Ни qhat_s, ни воображаемый
старый кадр не используются для нового измерительного обновления.
"""
from collections import deque
from dataclasses import dataclass
import math

import numpy as np

from experiments.a0.model import Measurement, RiseObserver, rk4_step, rotation_at, rotation_terms
from experiments.scale_memory_noise_fix.integral_memory import IntegralScaleMemory


@dataclass
class Frame:
    """Доступные сенсорные данные. None означает отсутствие фонового трека."""
    time: float
    static_state: np.ndarray | None
    target_xy: np.ndarray
    omega: np.ndarray
    target_velocity: np.ndarray

    def as_a0(self, local_time=None):
        if self.static_state is None:
            raise ValueError('A0 requires an observed background point')
        return Measurement(self.time if local_time is None else local_time,
            self.static_state.copy(), self.target_xy.copy(),
            self.omega.copy(), self.target_velocity.copy())


def unavailable(reason):
    return dict(valid=False, depth_est_m=math.nan, depth_raw_m=math.nan,
        scale_est_ds=math.nan, inverse_depth_est_per_m=math.nan,
        invalid_reason=reason, mode='no_answer', background_used=False,
        prediction_age_s=math.nan)


class VisibilityAwareRise(RiseObserver):
    """Те же 10 уравнений A0 с явной маской доступности фонового блока.

    При видимом фоне rhs совпадает с исходным RiseObserver (это проверяется
    отдельным тестом). При потере производные шести фоновых состояний
    нулевые; четыре состояния цели продолжают получать новые измерения.
    При возвращении фоновой точки её блок инициализируется заново.
    Исходный experiments/a0/model.py не изменяется.
    """
    def __init__(self, first, gains, initial_g, max_condition):
        self.k, self.alpha, self.gamma = (float(gains[k]) for k in ('k','alpha','gamma'))
        self.max_condition = float(max_condition)
        self.initial_g = float(initial_g)
        self.state = np.r_[np.zeros(3), first.target_xy, np.full(5,self.initial_g)]
        self.frame = None
        self.static_started = None
        self.bind(first)

    def bind(self, frame):
        previous = self.frame
        if previous is not None and frame.time <= previous.time:
            raise ValueError('Frame times must strictly increase')
        self.slope = np.zeros(5)
        self.y = self.state[:5].copy()
        self.y[3:] = frame.target_xy
        if previous is not None:
            dt = frame.time-previous.time
            self.slope[3:] = (frame.target_xy-previous.target_xy)/dt
        if frame.static_state is not None:
            self.y[:3] = frame.static_state
            if previous is None or previous.static_state is None:
                self.state[:3] = frame.static_state
                self.state[5:8] = self.initial_g
                self.static_started = frame.time
            else:
                self.slope[:3] = (frame.static_state-previous.static_state)/(frame.time-previous.time)
            self.measurement = frame.as_a0()
        else:
            self.measurement = None
        self.previous_frame = previous
        self.frame = frame

    def advance_elapsed(self, maximum_step):
        """Прошедший интервал интегрируется до выдачи глубины текущего кадра.

        В VKITTI omega[i] и target_velocity[i] относятся к (t[i-1], t[i]].
        После bind кадра i выражение y[i]+(t-t[i])*slope интерполирует
        координаты между двумя уже полученными кадрами. Уравнения RISE
        при этом совпадают с (12-13), (26-27) статьи.

        У вернувшегося фона ещё нет измерений на интервале потери.
        Его новые состояния должны оставаться замороженными на всём
        этом интервале, включая последнюю стадию RK4 в момент t[i].
        """
        previous = self.previous_frame
        if previous is None:
            return
        duration = self.frame.time - previous.time
        count = max(1, math.ceil(duration / maximum_step - 1e-10))
        step = duration / count
        background_active = (previous.static_state is not None
                             and self.frame.static_state is not None)

        def rhs(time, state):
            derivative = self.rhs(time, state)
            if not background_active:
                derivative[:3] = 0.
                derivative[5:8] = 0.
            return derivative

        for index in range(count):
            self.state = rk4_step(rhs, previous.time + index * step, self.state, step)
        if not np.all(np.isfinite(self.state)):
            raise FloatingPointError("RISE state became non-finite.")

    def rhs(self, time, state):
        y = self.y+(time-self.frame.time)*self.slope
        rotation = np.zeros(5)
        if self.frame.static_state is not None:
            rotation[:3] = rotation_terms(y[:3],self.frame.omega)
        rotation[3:] = rotation_terms(np.r_[y[3:],0.0],self.frame.omega)[:2]
        error = y-state[:5]
        g = state[5:]
        derivative = np.r_[g+rotation,
            -(self.k+self.alpha)*g+self.gamma*np.sign(error)+self.alpha*self.k*error]
        if self.frame.static_state is None:
            derivative[:3] = 0.0
            derivative[5:8] = 0.0
        return derivative

    def recover(self):
        if self.frame.static_state is None:
            return unavailable('background_missing')
        answer = super().recover()
        answer.update(mode='a0_measurement',background_used=True,prediction_age_s=0.0)
        return answer


class ConstantVelocityBridge:
    """Общий причинный прогноз для A0-CV и A4-FOV на одинаковых условиях.

    R и интеграл известной скорости обновляются и при отсутствующем фоне.
    Положение n хранится в невращающихся координатах. Проекция на текущий
    измеренный луч меняет только выдаваемую глубину, не подменяет модельное
    состояние воображаемым метрическим измерением.
    """
    def __init__(self):
        self.R = np.eye(3)
        self.previous = None
        self.point = None
        self.camera = None
        self.scale_ds = math.nan
        self.captured_at = None

    def advance(self, frame):
        if self.previous is not None:
            dt = frame.time-self.previous.time
            if dt <= 0:
                raise ValueError('Frame times must strictly increase')
            # Оба конца уже прошедшего интервала известны на текущем кадре.
            # Трапеция для omega точна при постоянной скорости вращения.
            new_R = rotation_at((self.previous.omega+frame.omega)/2,dt)@self.R
            dV = dt/2*(self.R.T@self.previous.target_velocity+new_R.T@frame.target_velocity)
            if self.point is not None:
                self.point += self.camera*dt-dV
            self.R = new_R
        self.previous = frame

    def capture(self, frame, point_camera, camera_world, scale_ds):
        if not np.all(np.isfinite(np.r_[point_camera,camera_world,scale_ds])) or scale_ds <= 0:
            return False
        self.point = self.R.T@np.asarray(point_camera,dtype=float)
        self.camera = np.asarray(camera_world,dtype=float).copy()
        self.scale_ds = float(scale_ds)
        self.captured_at = frame.time
        return True

    def predict(self, frame):
        if self.point is None:
            return unavailable('no_metric_initialization')
        ray = np.r_[frame.target_xy,1.0]
        point_camera = self.R@self.point
        depth = float(ray@point_camera/(ray@ray))
        answer = unavailable('nonpositive_prediction')
        answer.update(depth_raw_m=depth,scale_est_ds=self.scale_ds,
            prediction_age_s=frame.time-self.captured_at,mode='cv_prediction',
            background_used=False)
        # Положительная проекция сама по себе не исправляет прогноз точки
        # позади камеры: такой результат сохраняется как явный отказ.
        if point_camera[2]<=0:
            answer['invalid_reason'] = 'predicted_point_behind_camera'
        elif np.isfinite(depth) and depth>0:
            answer.update(valid=True,invalid_reason='',depth_est_m=depth,
                inverse_depth_est_per_m=1/depth)
        for j,axis in enumerate('xyz'):
            answer[f'camera_model_world_est_{axis}_m_s'] = float(self.camera[j])
        return answer


class LastA0Bridge:
    """Контроль: тот же прогноз, инициализированный последним допустимым A0."""
    def __init__(self):
        self.bridge = ConstantVelocityBridge()

    def update(self, frame, a0):
        self.bridge.advance(frame)
        if frame.static_state is not None:
            if a0['valid']:
                camera = np.array([a0[f'camera_est_{a}_m_s'] for a in 'xyz'])
                self.bridge.capture(frame,a0['depth_est_m']*np.r_[frame.target_xy,1.0],
                    self.bridge.R.T@camera,a0['scale_est_ds'])
            return dict(a0)
        return self.bridge.predict(frame)


class BackgroundLossObserver:
    """A4-FOV: история до потери -> замороженная оценка скорости -> прогноз.

    Знание о равномерном движении используется явно. Камера по истине
    алгоритму не передаётся. После возвращения фона старый прогноз действует
    до накопления новой пригодной истории; метрическое состояние затем
    снова обновляется измерениями.
    """
    def __init__(self, memory_parameters, velocity_parameters, focal, sigma_px):
        self.memory = IntegralScaleMemory(memory_parameters,focal,sigma_px)
        self.velocity_parameters = velocity_parameters
        self.velocity_history = deque(maxlen=256)
        self.bridge = ConstantVelocityBridge()
        self.segment_start = None
        self.background_was_visible = False

    def _velocity(self, scale):
        """Устойчивый линейный fit B(t)=b+q*t; c_world=s*q.

        Центрирование времени уменьшает обусловленность. Huber-веса
        ограничивают влияние выбросов. Оценивается постоянная скорость
        на недавнем видимом участке, а не истинная скорость из Scenario.
        """
        h = list(self.velocity_history)
        if len(h)<self.velocity_parameters['min_records']:
            return None
        times = np.array([r[0] for r in h])
        selected = times>=times[-1]-self.velocity_parameters['window_s']
        times = times[selected]
        if len(times)<self.velocity_parameters['min_records'] or times[-1]-times[0]<self.velocity_parameters['min_span_s']:
            return None
        positions = np.array([r[1] for r in h])[selected]
        design = np.column_stack((np.ones(len(times)),times-times.mean()))
        weights = np.ones(len(times))
        for _ in range(3):
            root = np.sqrt(weights)
            fit = np.linalg.lstsq(design*root[:,None],positions*root[:,None],rcond=None)[0]
            residual = np.linalg.norm(positions-design@fit,axis=1)
            sigma = max(1e-5,1.4826*float(np.median(abs(residual-np.median(residual)))))
            weights = np.minimum(1.0,2.5*sigma/np.maximum(residual,1e-12))
        return scale*fit[1]

    def update(self, frame, coordinates):
        self.bridge.advance(frame)
        if frame.static_state is None:
            self.background_was_visible = False
            return self.bridge.predict(frame)
        if not self.background_was_visible:
            self.memory.reset()
            self.velocity_history.clear()
            self.segment_start = frame.time
        self.background_was_visible = True
        local_time = frame.time-self.segment_start
        q = np.asarray(coordinates,dtype=float).copy()
        answer = self.memory.update(frame.as_a0(local_time),q)
        if local_time>=self.memory.p['start_update_s'] and np.all(np.isfinite(q)) and q[2]>0:
            B = self.bridge.R.T@np.r_[q[:2],1.0]/q[2]
            self.velocity_history.append((frame.time,B.copy()))
        if answer['valid']:
            camera_world = self._velocity(answer['reciprocal_scale_est'])
            if camera_world is not None:
                self.bridge.capture(frame,answer['depth_est_m']*np.r_[q[3:5],1.0],
                    camera_world,answer['scale_est_ds'])
                answer.update(mode='history_measurement',background_used=True,prediction_age_s=0.0)
                for j,axis in enumerate('xyz'):
                    answer[f'camera_model_world_est_{axis}_m_s'] = float(camera_world[j])
                return answer
        prediction = self.bridge.predict(frame)
        if prediction['valid']:
            prediction['mode'] = 'cv_reacquiring'
            return prediction
        answer.update(mode='initializing',background_used=True,prediction_age_s=math.nan)
        return answer
