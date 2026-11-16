"""Последний блок оценки: A2, A3 и A4. Динамика RISE здесь не меняется.

Входы всех вариантов одинаковы:
  u = P(x_d,y_d) @ theta_hat, theta_hat оценивает ds*vc;
  v = -P(x_d,y_d) @ vo, vo -- известная скорость цели;
  g = g_hat_target, выход второго RISE-этапа.
Модель: g = rho * (s*u + v), где s=1/ds постоянно, rho=1/Z меняется.

Здесь НЕТ истинной глубины, скорости камеры или истинного ds. История хранит
уравнения для одного постоянного s, а не старые значения изменяющейся Z.
"""

from collections import deque
from dataclasses import dataclass
import math

import numpy as np

from experiments.a0.model import column_sine, projected_translation


def det2(a, b):
    """Двумерный определитель a_x*b_y-a_y*b_x; мера непараллельности."""
    return float(a[0] * b[1] - a[1] * b[0])


@dataclass
class RecoveryInput:
    """Только оценённые/измеренные сигналы последнего блока, без эталона."""
    time: float
    u: np.ndarray
    v: np.ndarray
    g: np.ndarray

    @classmethod
    def from_observer(cls, observer, baseline_row):
        # A0 уже вычислил theta даже тогда, когда D нельзя было обратить.
        theta = np.array([baseline_row[f"scaled_camera_est_{axis}"] for axis in "xyz"])
        m = observer.measurement
        return cls(m.time, projected_translation(m.target_xy, theta),
                   -projected_translation(m.target_xy, m.target_velocity), observer.state[8:10].copy())


def empty_result():
    """Единый формат ответа: NaN означает отсутствие численной оценки."""
    return dict(valid=False, invalid_reason="no_scale", depth_est_m=math.nan,
                depth_raw_m=math.nan, inverse_depth_est_per_m=math.nan,
                scale_est_ds=math.nan, reciprocal_scale_est=math.nan,
                scale_updated=False, memory_records=0, memory_information=0.0,
                input_accepted=False, update_reason="", column_sine=math.nan,
                current_motion_norm=math.nan, relative_vector_residual=math.nan)


def finish_depth(result, s, rho):
    """Переводим s и rho в ds и Z, проверяя физический смысл ответа.

    Положительные выбросы не отсекаем. Отрицательное сырое значение сохраняем,
    но не называем физически допустимой глубиной и учитываем отказ отдельно.
    """
    result.update(reciprocal_scale_est=float(s),
                  scale_est_ds=float(1 / s) if s != 0 else math.nan,
                  inverse_depth_est_per_m=float(rho),
                  depth_raw_m=float(1 / rho) if rho != 0 else math.nan)
    if not np.all(np.isfinite([s, rho, result["depth_raw_m"]])):
        result["invalid_reason"] = "nonfinite_recovery"
    elif s <= 0:
        result["invalid_reason"] = "nonpositive_scale"
    elif rho <= 0:
        result["invalid_reason"] = "nonpositive_inverse_depth"
    else:
        result.update(valid=True, invalid_reason="", depth_est_m=result["depth_raw_m"])
    return result


def ridge_recovery(data, ridge_lambda):
    """A2: простая регуляризация ТИХ ЖЕ двух неизвестных текущего кадра.

    Нормируем столбцы D, чтобы штраф lambda не зависел от их разных норм.
    C=D*diag(1/||D_j||), q=diag(||D_j||)*[G1,rho].
    Затем q=solve(C.T*C + lambda*I, C.T*g). Памяти прошлых кадров нет.
    """
    result = empty_result()
    matrix = np.column_stack((data.u, data.v))
    norms = np.linalg.norm(matrix, axis=0)
    if not np.all(np.isfinite(matrix)) or np.min(norms) < 1e-12:
        result["invalid_reason"] = "zero_column"
        return result
    c = matrix / norms
    q = np.linalg.solve(c.T @ c + ridge_lambda * np.eye(2), c.T @ data.g)
    g1, rho = q / norms
    s = g1 / rho if rho != 0 else math.nan
    result.update(column_sine=column_sine(matrix), update_reason="current_frame_ridge")
    return finish_depth(result, s, rho)


class ScaleMemory:
    """A3: равные веса истории; A4: отбор геометрии и робастные веса.

    Неизвестные rho и s связаны: g=rho*(s*u+v).
    Взяв det(u,g) и -det(v,g), исключаем МЕНЯЮЩУЮСЯ глубину:
      a=det(u,g), b=-det(v,g), b=a*s.
    Поэтому допустимо объединять разные кадры для одного постоянного s.

    В буфере лежат (a,b), делённые на общий для этой строки q=||u||*||g||.
    Соотношение b=a*s от этого не меняется. Нормировка снижает зависимость
    веса кадра от расстояния. Равные веса A3 относятся к этим строкам.

    Буфер ограничен количеством ПРИНЯТЫХ записей. В A4 плохая геометрия не
    вытесняет хорошие прошлые данные. Пока ds постоянен, масштаб сохраняется.
    После перестройки фоновой карты reset() обязателен.
    """

    def __init__(self, parameters, quality_control=False):
        self.p = parameters
        self.quality_control = quality_control
        self.history = deque(maxlen=parameters["max_records"])
        self.s = None  # Не используем истинный масштаб и не задаём его априори.
        self.information = 0.0

    def reset(self):
        """Новая карта с новым неизвестным масштабом: прежняя память устарела."""
        self.history.clear()
        self.s = None
        self.information = 0.0

    def _fit(self):
        """Одна скалярная МНК-задача по истории, без обращения матрицы 2x2.

        A3: s=sum(a*b)/sum(a*a).
        A4: s=sum(w*a*b)/sum(w*a*a), w уменьшаются для больших невязок.
        Ошибки есть в обоих коэффициентах a,b; несмещённость не обещается.
        """
        a, b = np.asarray(self.history).T
        weights = np.ones(len(a))
        if self.quality_control:
            # Начальное приближение -- медиана индивидуальных b/a. Порог a
            # только защищает деление; геометрия проверена перед добавлением.
            usable = abs(a) > self.p["ratio_min_abs_a"]
            if not np.any(usable):
                return False
            candidate = float(np.median(b[usable] / a[usable]))
            # Три итерации Huber-IRLS. Невязка из данных, а не ошибка по Z_true.
            for _ in range(self.p["robust_iterations"]):
                residual = b - a * candidate
                mad = np.median(abs(residual - np.median(residual)))
                robust_sigma = max(self.p["residual_scale_floor"], 1.4826 * mad)
                delta = self.p["huber_multiplier"] * robust_sigma
                weights = np.minimum(1.0, delta / np.maximum(abs(residual), 1e-15))
                information = float(np.sum(weights * a * a))
                if information < self.p["min_information"]:
                    return False
                candidate = float(np.sum(weights * a * b) / information)
        else:
            information = float(a @ a)
            if information < self.p["min_information"]:
                return False
            candidate = float(a @ b / information)
        self.information = float(np.sum(weights * a * a))
        if not np.isfinite(candidate) or candidate <= 0:
            return False
        self.s = candidate
        return True

    def update(self, data):
        """Один кадр: проверка -> запись в память -> масштаб -> текущая глубина.

        Отказ ОБНОВЛЯТЬ масштаб не равен отказу измерять глубину: при ранее
        найденном s достаточно ненулевого h=s*u+v. Но если h почти нулевой,
        даже известный масштаб не помогает. Тогда возвращаем явный отказ.
        """
        result = empty_result()
        finite = np.all(np.isfinite(np.r_[data.u, data.v, data.g]))
        norms = np.array([np.linalg.norm(v) for v in [data.u, data.v, data.g]])
        angle = column_sine(np.column_stack((data.u, data.v))) if finite else 0.0
        reason = "accepted"
        if not finite or np.min(norms) < 1e-12:
            reason = "zero_or_invalid_input"
        elif data.time < self.p["start_update_s"]:
            # Фиксированное ожидание переходного процесса RISE, не критерий
            # по истинной глубине. Ответы этого периода остаются в отчёте.
            reason = "warming_up"
        elif self.quality_control and angle < self.p["min_column_sine"]:
            reason = "weak_geometry"
        accepted = reason == "accepted"
        if accepted:
            q = norms[0] * norms[2]
            self.history.append((det2(data.u, data.g) / q, -det2(data.v, data.g) / q))
            if len(self.history) < self.p["min_records"]:
                reason = "insufficient_history"
            elif not self._fit():
                reason = "unusable_fit_kept_previous_scale"
            else:
                result["scale_updated"] = True
        result.update(input_accepted=accepted, update_reason=reason, column_sine=angle,
                      memory_records=len(self.history), memory_information=self.information)
        if self.s is None:
            return result
        h = self.s * data.u + data.v
        motion_norm = float(np.linalg.norm(h))
        result.update(current_motion_norm=motion_norm, reciprocal_scale_est=self.s,
                      scale_est_ds=1/self.s)
        if motion_norm < self.p["min_current_motion_norm"]:
            result["invalid_reason"] = "no_current_depth_information"
            return result
        # МНК для ОДНОГО текущего rho. Старую глубину здесь не подставляем.
        rho = float(h @ data.g / (h @ h))
        result["relative_vector_residual"] = float(np.linalg.norm(data.g-rho*h) / max(norms[2], 1e-12))
        return finish_depth(result, self.s, rho)
