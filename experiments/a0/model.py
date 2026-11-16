"""Обычный A0: движение сцены, измерения и два RISE-наблюдателя.

Как читать файл:
1. Scenario моделирует ИСТИННОЕ движение двух 3D-точек (формула 3 статьи).
2. measure превращает 3D-координаты в доступные алгоритму измерения.
3. RiseObserver интегрирует две системы: фон (12-13) и цель (26-27).
4. recover решает алгебраическую задачу (17, 25, 31-32): масштаб и глубину.
5. run_case соединяет эти части; summarize считает ошибки готовых ответов.

Обозначения: rho=1/Z, ds -- неизвестный постоянный масштаб фоновой карты,
r=1/(ds*Z_static), theta=ds*vc -- скорость камеры в масштабе этой карты.
Z -- глубина вдоль оптической оси, а не длина наклонного луча до точки.

Истинные Z цели, ds и vc есть только у симулятора. RiseObserver получает
Measurement, а не Scenario. Новая память масштаба реализована отдельно,
в experiments/scale_memory; численные формулы A0 здесь не изменены.
"""

from dataclasses import dataclass
import math

import numpy as np


def skew(v):
    """Матрица [v]x: умножение skew(v) @ p равно векторному произведению v x p."""
    x, y, z = v
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def rotation_at(omega, time):
    """Поворот за time секунд при постоянной omega, формула Родрига.

    R(0)=I, Rdot=[omega]x R. Знак согласован с (3) статьи. Матрица нужна,
    чтобы перевести известную скорость объекта из мировой системы в камеру.
    """
    norm = np.linalg.norm(omega)
    if norm == 0:
        return np.eye(3)
    axis = skew(omega / norm)
    angle = norm * time
    return np.eye(3) + math.sin(angle) * axis + (1 - math.cos(angle)) * (axis @ axis)


def rk4_step(rhs, time, state, step):
    """Один шаг Рунге--Кутты 4-го порядка для dot(state)=rhs(t,state).

    Это численное интегрирование, а не фильтр: четыре наклона приближают
    изменение непрерывной системы за step секунд. Им интегрируются и
    истинное движение, и состояния наблюдателя, но раздельно.
    """
    k1 = rhs(time, state)
    k2 = rhs(time + step / 2, state + step * k1 / 2)
    k3 = rhs(time + step / 2, state + step * k2 / 2)
    k4 = rhs(time + step, state + step * k3)
    return state + step * (k1 + 2 * k2 + 2 * k3 + k4) / 6


def project_state(point):
    """Из [X,Y,Z] получаем [X/Z,Y/Z,1/Z] по формуле (1).

    Первые две величины -- нормированные координаты, ещё не пиксели.
    Последняя -- обратная глубина; в измерении ФОНА она делится ещё на ds.
    """
    if point[2] <= 0:
        raise ValueError("The simulated point is not in front of the camera.")
    return np.array([point[0] / point[2], point[1] / point[2], 1 / point[2]])


def rotation_terms(state, omega):
    """Известная часть движения проекции, вызванная вращением камеры.

    state=[x,y,r]. Здесь x,y -- координаты в кадре, а не X,Y в метрах.
    r -- масштабированная обратная глубина фона. Первые две компоненты
    не зависят от r и используются также для движущейся цели (23).
    """
    x, y, inverse_scaled_depth = state
    wx, wy, wz = omega
    return np.array([
        -x * y * wx + (1 + x * x) * wy - y * wz,
        -(1 + y * y) * wx + x * y * wy + x * wz,
        (-y * wx + x * wy) * inverse_scaled_depth,
    ])


def static_translation_matrix(state):
    """Матрица Omega_s1: g_static=Omega_s1 @ theta, theta=ds*vc.

    После вычитания вращения остаток движения неподвижного фона целиком
    связан с поступательным движением камеры. Это и оценивает первый этап.
    """
    x, y, r = state
    return np.array([[r, 0, -x * r], [0, r, -y * r], [0, 0, -r * r]])


def projected_translation(image_xy, velocity):
    """P(x,y) @ velocity, где P=[[1,0,-x],[0,1,-y]].

    Это двумерный вектор [vx-x*vz, vy-y*vz]. Его ещё нужно умножить на
    обратную глубину, чтобы получить скорость нормированной проекции.
    """
    return velocity[:2] - image_xy * velocity[2]


def column_sine(matrix):
    """|det[u,v]|/(||u||*||v||): синус угла между двумя столбцами.

    Значение около нуля означает почти параллельные столбцы и плохое
    разделение масштаба и глубины. В A0 это диагностика, не новый порог.
    """
    lengths = np.linalg.norm(matrix, axis=0)
    denominator = lengths[0] * lengths[1]
    if denominator == 0 or not np.isfinite(denominator):
        return 0.0
    return float(abs(np.linalg.det(matrix)) / denominator)


@dataclass
class Scenario:
    """Истинная сцена симулятора. Наблюдателю этот объект НЕ передаётся.

    static_initial/target_initial заданы в метрах в системе камеры при t=0.
    true_scale используется генератором фоновой геометрии и оценкой ошибок.
    """
    name: str
    static_initial: np.ndarray
    target_initial: np.ndarray
    omega: np.ndarray
    target_velocity_inertial: np.ndarray
    true_scale: float
    calibration: np.ndarray
    constant_camera_velocity: np.ndarray | None = None

    @classmethod
    def from_dict(cls, name, data):
        """Читаем JSON-конфигурацию; векторы превращаем в массивы NumPy."""
        return cls(
            name=name,
            static_initial=np.array(data["static_initial_m"], dtype=float),
            target_initial=np.array(data["target_initial_m"], dtype=float),
            omega=np.array(data["omega_rad_s"], dtype=float),
            target_velocity_inertial=np.array(data["target_velocity_inertial_m_s"], dtype=float),
            true_scale=float(data["true_scale_ds"]),
            calibration=np.array(data["camera_matrix"], dtype=float),
            constant_camera_velocity=(
                np.array(data["camera_velocity_m_s"], dtype=float)
                if "camera_velocity_m_s" in data else None
            ),
        )

    def camera_velocity(self, time):
        """Истинная vc(t): постоянная для контроля либо синусоиды из статьи."""
        if self.constant_camera_velocity is not None:
            return self.constant_camera_velocity.copy()
        return np.array([
            2 + 2 * math.sin(math.pi * time / 8),
            3 + math.sin(math.pi * time / 4),
            -3 + 0.5 * math.sin(math.pi * time / 4),
        ])

    def target_velocity(self, time):
        """Известная скорость цели, выраженная в текущей системе камеры."""
        return rotation_at(self.omega, time) @ self.target_velocity_inertial

    def rhs(self, time, state):
        """Правая часть истинной кинематики, state=[m_static(3),m_target(3)].

        Для фона: dot(m)=omega x m + vc.
        Для цели добавляется -vo. Соглашение о знаках перенесено из статьи;
        нельзя менять только знак скорости в симуляторе или наблюдателе.
        """
        spin = skew(self.omega)
        camera = self.camera_velocity(time)
        # Две точки интегрируются вместе, но это два отдельных 3D-состояния.
        return np.concatenate((
            spin @ state[:3] + camera,
            spin @ state[3:] + camera - self.target_velocity(time),
        ))


@dataclass
class Measurement:
    """Единственный пакет входных данных A0 в момент time.

    static_state=[x_s,y_s,r_s], target_xy=[x_d,y_d], omega в рад/с,
    target_velocity в м/с. Здесь нет истинной глубины цели или масштаба.
    В этой численной работе r_s задаёт симулятор; RGB-реконструкции пока нет.
    """
    time: float
    static_state: np.ndarray
    target_xy: np.ndarray
    omega: np.ndarray
    target_velocity: np.ndarray

    @property
    def observed_state(self):
        """Склеиваем измерения в вектор из 5 чисел для двух RISE-этапов."""
        return np.concatenate((self.static_state, self.target_xy))

    @property
    def known_rotation(self):
        """Вычисляем известные вращательные члены по текущим измерениям."""
        target_rotation = rotation_terms(np.r_[self.target_xy, 0.0], self.omega)[:2]
        return np.concatenate((rotation_terms(self.static_state, self.omega), target_rotation))


def measure(scenario, time, truth, sigma_px, rng):
    """Генератор измерений: истинная геометрия плюс шум координат.

    Шум задан в пикселях. Деление на fx/fy переводит его в нормированные
    координаты. Глубина фона здесь точная, но в неизвестном для A0 масштабе.
    Скорости в обычном A0 подаются без шума. RNG внешний для повторяемости.
    """
    static = project_state(truth[:3])
    target_xy = project_state(truth[3:])[:2]
    # rho_static = ds*r_static, поэтому измеримый r_static = rho_static/ds.
    static[2] /= scenario.true_scale
    noise = rng.normal(0.0, sigma_px, 4)
    focal = np.array([scenario.calibration[0, 0], scenario.calibration[1, 1]])
    static[:2] += noise[:2] / focal
    target_xy += noise[2:] / focal
    return Measurement(time, static, target_xy, scenario.omega.copy(), scenario.target_velocity(time))


class RiseObserver:
    """Два динамических этапа A0 и исходное алгебраическое восстановление.

    Карта 10 внутренних состояний self.state:
      [0:3] -- оценка измерений фона [x_s,y_s,r_s];
      [3:5] -- оценка проекции цели [x_d,y_d];
      [5:8] -- g_static, неизвестная поступательная часть движения фона;
      [8:10] -- g_target, неизвестная поступательная часть движения цели.

    g -- вспомогательная величина, НЕ глубина и НЕ ошибка. По ней затем
    восстанавливаются скорость, масштаб и глубина. Одна и та же скалярная
    настройка k/alpha/gamma повторяется на каждой компоненте обоих этапов.
    """

    def __init__(self, first_measurement, gains, initial_g, max_condition, input_mode="causal_linear"):
        """Начинаем с первой измеренной проекции и g_hat=initial_g.

        max_condition -- численный предел обращения в float64, а не
        регуляризация. input_mode задаёт подачу дискретных входов между кадрами.
        """
        self.k = float(gains["k"])
        self.alpha = float(gains["alpha"])
        self.gamma = float(gains["gamma"])
        self.max_condition = float(max_condition)
        if input_mode not in {"zoh", "causal_linear"}:
            raise ValueError("Unknown input reconstruction mode.")
        self.input_mode = input_mode
        self.slope = np.zeros(5)
        self.state = np.r_[first_measurement.observed_state, np.full(5, float(initial_g))]
        self.bind(first_measurement)

    def bind(self, measurement):
        """Пришёл очередной кадр: запоминаем его и наклон по двум прошлым.

        Между кадрами наблюдатель шагает чаще, чем приходят измерения.
        Наклон нужен только для причинной экстраполяции входов; это не
        новая оценка глубины и не память постоянного масштаба A3/A4.
        """
        previous = getattr(self, "measurement", None)
        if previous is not None:
            interval = measurement.time - previous.time
            if interval <= 0:
                raise ValueError("Measurement times must increase.")
            self.slope = (measurement.observed_state - previous.observed_state) / interval
        self.measurement = measurement
        self.y = measurement.observed_state
        self.rotation = measurement.known_rotation

    def rhs(self, time, state):
        """Формулы (12-13),(26-27): как изменяются все 10 состояний.

        e = измеренная проекция - её внутренняя оценка;
        dot(y_hat) = g_hat + известное вращение;
        dot(g_hat) = -(k+alpha)*g_hat + gamma*sign(e) + alpha*k*e.

        Не берём шумную производную пикселей напрямую. Вместо этого
        интегрируем динамическую систему, в которую входит ошибка проекции.
        """
        if self.input_mode == "causal_linear":
            # Используются только текущий и прошлый кадры; будущего кадра нет.
            # Угловую скорость и скорость цели удерживаем до нового измерения.
            y = self.y + (time - self.measurement.time) * self.slope
            rotation = np.r_[
                rotation_terms(y[:3], self.measurement.omega),
                rotation_terms(np.r_[y[3:], 0.0], self.measurement.omega)[:2],
            ]
        else:
            y, rotation = self.y, self.rotation
        error = y - state[:5]
        g = state[5:]
        return np.r_[
            g + rotation,
            -(self.k + self.alpha) * g
            + self.gamma * np.sign(error)
            + self.alpha * self.k * error,
        ]

    def advance(self, time, step):
        """Интегрируем оба RISE-этапа на step секунд при связанных входах."""
        self.state = rk4_step(self.rhs, time, self.state, step)
        if not np.all(np.isfinite(self.state)):
            raise FloatingPointError("RISE state became non-finite.")

    def recover(self):
        """Из текущих g_hat вычисляем масштаб ds, глубину Z и скорость vc.

        Последовательность: фон -> theta=ds*vc -> D=[u,v] -> [G1,rho].
        В исходной модели G1=rho/ds, поэтому ds=rho/G1, Z=1/rho.
        В отличие от A3/A4, A0 каждый раз заново решает обе неизвестные
        из текущего кадра и не сохраняет оценку масштаба на будущие кадры.
        """
        m = self.measurement
        row = {
            "time_s": m.time, "valid": False, "invalid_reason": "",
            "depth_est_m": math.nan, "depth_raw_m": math.nan,
            "inverse_depth_est_per_m": math.nan, "scale_est_ds": math.nan,
            "matrix_condition_est": math.nan, "column_sine_est": math.nan,
        }
        theta = np.full(3, math.nan)
        camera = np.full(3, math.nan)
        r = m.static_state[2]
        if not np.isfinite(r) or r == 0:
            row["invalid_reason"] = "invalid_background_geometry"
        else:
            # Omega_s1 треугольная: сначала theta_z из третьей строки,
            # затем theta_x/theta_y. Это точное решение, а не стабилизация.
            gs = self.state[5:8]
            theta[2] = -gs[2] / (r * r)
            theta[:2] = gs[:2] / r + m.static_state[:2] * theta[2]
            u = projected_translation(m.target_xy, theta)
            v = -projected_translation(m.target_xy, m.target_velocity)
            matrix = np.column_stack((u, v))
            # Почти параллельные u и v делают решение чувствительным к шуму.
            # До огромного численного предела A0 всё равно обращает D.
            condition = np.linalg.cond(matrix) if np.all(np.isfinite(matrix)) else math.inf
            row["matrix_condition_est"] = float(condition)
            row["column_sine_est"] = column_sine(matrix)
            if not np.isfinite(condition) or condition > self.max_condition:
                row["invalid_reason"] = "numerically_singular_matrix"
            else:
                try:
                    g1, rho = np.linalg.solve(matrix, self.state[8:10])
                except np.linalg.LinAlgError:
                    row["invalid_reason"] = "singular_matrix"
                else:
                    scale = rho / g1 if g1 != 0 else math.nan
                    raw_depth = 1 / rho if rho != 0 else math.nan
                    # Сохраняем и сырой ответ. Отрицательная глубина не
                    # обрезается до нуля: valid=False покажет отказ в метриках.
                    row.update(inverse_depth_est_per_m=float(rho), scale_est_ds=float(scale), depth_raw_m=float(raw_depth))
                    if np.isfinite(scale) and scale != 0:
                        camera = theta / scale
                    if not np.isfinite(rho) or not np.isfinite(scale) or not np.isfinite(raw_depth):
                        row["invalid_reason"] = "nonfinite_recovery"
                    elif rho <= 0:
                        row["invalid_reason"] = "nonpositive_inverse_depth"
                    elif scale <= 0:
                        row["invalid_reason"] = "nonpositive_scale"
                    else:
                        row.update(valid=True, depth_est_m=float(raw_depth))
        for j, axis in enumerate("xyz"):
            row[f"scaled_camera_est_{axis}"] = float(theta[j])
            row[f"camera_est_{axis}_m_s"] = float(camera[j])
        for j in range(5):
            row[f"observer_g_{j + 1}"] = float(self.state[5 + j])
        return row


def run_case(settings, case, integration_step=None):
    """Один полный опыт: сначала оценка, затем независимый подсчёт ошибки.

    Измерения обычно каждые 30 мс, интегрирование -- каждые 1 мс. На кадре
    вызываем bind/recover, между кадрами advance. Истинные Z/ds/vc добавляем
    только ПОСЛЕ recover: они не используются для улучшения ответа.
    """
    scenario = Scenario.from_dict(case["scenario"], settings["scenarios"][case["scenario"]])
    dt = float(integration_step or settings["integration_step_s"])
    period = float(settings["measurement_period_s"])
    duration = float(settings["duration_s"])
    sample_steps = round(period / dt)
    steps = round(duration / dt)
    if sample_steps < 1 or not math.isclose(sample_steps * dt, period, abs_tol=1e-12):
        raise ValueError("Measurement period must be an integer multiple of the integration step.")
    if not math.isclose(steps * dt, duration, abs_tol=1e-12):
        raise ValueError("Duration must be an integer multiple of the integration step.")
    rng = np.random.default_rng(int(case["seed"]))
    # Фиксированный seed даёт те же возмущения при повторном запуске.
    truth = np.r_[scenario.static_initial, scenario.target_initial]
    observer = None
    rows = []
    for index in range(steps + 1):
        time = index * dt
        if index % sample_steps == 0:
            measurement = measure(scenario, time, truth, float(case["pixel_noise_sigma_px"]), rng)
            if observer is None:
                observer = RiseObserver(measurement, settings["gains"], settings["initial_g"], settings["max_condition"], case.get("input_mode", settings["input_mode"]))
            else:
                observer.bind(measurement)
            row = observer.recover()
            # Дальше начинается оценка качества, а не работа наблюдателя.
            true_z = float(truth[5])
            velocity = scenario.camera_velocity(time)
            true_theta = scenario.true_scale * velocity
            target_xy_true = project_state(truth[3:])[:2]
            true_matrix = np.column_stack((
                projected_translation(target_xy_true, true_theta),
                -projected_translation(target_xy_true, scenario.target_velocity(time)),
            ))
            row.update(
                depth_true_m=true_z,
                inverse_depth_true_per_m=1 / true_z,
                scale_true_ds=scenario.true_scale,
                error_m=row["depth_est_m"] - true_z,
                matrix_condition_true=float(np.linalg.cond(true_matrix)),
                column_sine_true=column_sine(true_matrix),
                static_inverse_depth_scaled=measurement.static_state[2],
            )
            for j, axis in enumerate("xyz"):
                row[f"scaled_camera_true_{axis}"] = float(true_theta[j])
                row[f"camera_true_{axis}_m_s"] = float(velocity[j])
                row[f"target_input_{axis}_m_s"] = float(measurement.target_velocity[j])
            for j, label in enumerate(["static_x", "static_y", "target_x", "target_y"]):
                state_xy = measurement.static_state if j < 2 else measurement.target_xy
                row[f"measurement_{label}"] = float(state_xy[j % 2])
            rows.append(row)
        if index < steps:
            # Наблюдатель и истинная сцена продвигаются раздельными системами.
            observer.advance(time, dt)
            truth = rk4_step(scenario.rhs, time, truth, dt)
            if not np.all(np.isfinite(truth)) or truth[2] <= 0 or truth[5] <= 0:
                raise ValueError(f"Invalid simulated geometry at t={time + dt:.6f}.")
    return rows


def summarize(rows, from_time):
    """MAE/RMSE и другие ошибки по допустимым ответам с t>=from_time.

    Число пропусков считаем отдельно: низкая ошибка при множестве отказов
    не означает хороший метод. Положительные выбросы остаются в метриках.
    Интервал после запуска выбран заранее, а не по удачному куску графика.
    """
    selected = [r for r in rows if r["time_s"] >= from_time]
    valid = [r for r in selected if r["valid"]]
    errors = np.array([r["error_m"] for r in valid])
    result = {
        "from_time_s": float(from_time), "samples": len(selected), "valid_samples": len(valid),
        "invalid_samples": len(selected) - len(valid),
        "valid_fraction": len(valid) / len(selected) if selected else 0.0,
    }
    if len(errors):
        result.update(
            mae_m=float(np.mean(abs(errors))), rmse_m=float(np.sqrt(np.mean(errors**2))),
            bias_m=float(np.mean(errors)), p95_abs_error_m=float(np.percentile(abs(errors), 95)),
            max_abs_error_m=float(np.max(abs(errors))),
            abs_rel=float(np.mean([abs(r["error_m"]) / r["depth_true_m"] for r in valid])),
            large_error_fraction=float(np.mean([
                abs(r["error_m"]) > max(0.5, 0.2 * r["depth_true_m"]) for r in valid
            ])),
        )
    else:
        result.update({key: None for key in ["mae_m", "rmse_m", "bias_m", "p95_abs_error_m", "max_abs_error_m", "abs_rel", "large_error_fraction"]})
    return result
