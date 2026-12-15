"""Парные проверки прогноза, линейная экстраполяция UniDepth и возврат опоры.

Запуск на сохранённых входах: python run_controls.py
"""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

from run_final import ROOT, SCENES, prepared_cases, write_json, write_table
import numpy as np

from experiments.a0.model import static_translation_matrix
from experiments.background_loss.observer import Frame, VisibilityAwareRise
from final_background import orientations, rays, virtual_support
from final_history import run_history

WINDOWS = (1, 2, 3)
TOLERANCE_M = 1.0
STREAK = 5


def linear_depth(depth, ready, start, fps, window):
    """МНК по времени кадра в [t0-W, t0). Дедлайн доставки строго t0.

    Окно привязано к потере фона. Сдвиг к последнему готовому кадру
    изменил бы набор наблюдений и дал бы другой эксперимент.
    """
    i = np.arange(start)
    ok = ((i >= start - round(window * fps)) & (ready[:start] < start / fps)
          & np.isfinite(depth[:start]) & (depth[:start] > 0))
    ids = i[ok]
    if len(ids) < 2:
        raise ValueError("Для прямой нужны хотя бы два готовых отсчёта глубины.")
    # Начало координат в t0. Первая оценка в паузе равна intercept.
    x = (ids - start) / fps
    intercept, slope = np.linalg.lstsq(np.c_[np.ones(len(ids)), x], depth[ids], rcond=None)[0]
    return ids, intercept, slope


def rise_velocity(data, pixels, cfg, start, scale, R):
    """Только фоновая часть RISE, вплоть до кадра перед отключением.

    Первые три координаты и их g независимы от подсистемы цели.
    Нули заполняют два неиспользуемых входа этой подсистемы. Это позволяет
    обновлять скорость по реальному фону при задержке трекера цели.
    При заданном масштабе второй этап восстановления масштаба не нужен.
    """
    ray = rays(pixels[:start, 1], data["k"][:start])
    z = cfg["static_depth_scale"] * data["static_z"][:start]
    observer = None
    for i in range(start):
        # У Scene18 в разметке на 2,0 с пропадает опора. Стандартный
        # bind замораживает фон и переинициализирует его при возвращении.
        visible = np.isfinite(ray[i]).all() and np.isfinite(z[i]) and z[i] > 0
        static = np.r_[ray[i, :2], 1 / z[i]] if visible else None
        frame = Frame(i / cfg["fps"], static, np.zeros(2), data["omega"][i], np.zeros(3))
        if observer is None:
            observer = VisibilityAwareRise(frame, cfg["gains"], cfg["initial_g"], cfg["max_condition"])
        else:
            observer.bind(frame)
            observer.advance_elapsed(cfg["integration_step_s"])
    # Формула (17). theta = ds * vc, общий множитель scale ≈ 1/ds.
    if static is None:
        raise ValueError("Нет опоры на последнем кадре перед паузой.")
    theta = np.linalg.solve(static_translation_matrix(static), observer.state[5:8])
    return scale * (R[start - 1].T @ theta)


def network_seed(data, pixels, cfg, start, scale, R, metric, metric_ready):
    """Второй общий старт, независимый от подбора положения по истории.

    В последнем готовом RGB-кадре строим 3D-точку по UniDepth и лучу.
    До t0-Δt переносим её измеренными при видимом фоне смещениями.
    """
    ids = np.flatnonzero((metric_ready[:start] < start / cfg["fps"])
                         & np.isfinite(metric[:start]) & (metric[:start] > 0)
                         & np.isfinite(pixels[:start, 0]).all(axis=1))
    j = int(ids[-1])
    ray = rays(pixels[:start, 0], data["k"][:start])
    B = scale * virtual_support(pixels[:start, 1], data["static_z"][:start],
                                data["k"][:start], R[:start], cfg["static_depth_scale"])
    dP = -np.einsum("tji,tj->ti", R[j+1:start], data["target_velocity"][j+1:start]) / cfg["fps"]
    point = (R[j].T @ ray[j]) * metric[j] + B[-1] - B[j] + dP.sum(axis=0)
    return point, j


def propagate(point, velocity, R, target_velocity, fps):
    """Один и тот же прогноз для обеих скоростей. Текущий луч не требуется."""
    predictions = []
    for rotation, v_target in zip(R, target_velocity, strict=True):
        # В соглашении статьи скорости имеют обратный знак. Входы с
        # индексом i описывают уже прошедший интервал (t[i-1], t[i]].
        point = point - rotation.T @ v_target / fps + velocity * (1 / fps)
        predictions.append(rotation[2] @ point)
    return np.array(predictions)


def recovery_time(errors, ready, fps, threshold=TOLERANCE_M, count=STREAK):
    """Начало первой точной серии, её подтверждение и возможный новый срыв.

    ready дан относительно возврата опоры. NaN всегда разрывает серию.
    Неуспех до конца записи не приравниваем ни к нулю, ни к длине клипа.
    """
    correct = np.isfinite(errors) & (np.abs(errors) <= threshold)
    for i in range(len(errors) - count + 1):
        if correct[i:i+count].all():
            return dict(recovered_s=i/fps, confirmed_s=float(max(ready[i:i+count])),
                        relapse=bool(not correct[i+count:].all()))
    return dict(recovered_s=None, confirmed_s=None, relapse=None)


def append_trace(trace, scene, data, fps, indices, mode, gap, phase, seed, method, samples):
    """Эталон глубины запрашивается только после расчёта прогноза."""
    for i, (z, source, ready) in zip(indices, samples, strict=True):
        valid = np.isfinite(z) and z > 0
        trace.append(dict(scene=scene, input=mode, gap_s=gap, phase=phase, seed=seed, method=method,
                          frame=int(data["frames"][i]), time_s=i/fps, reference_m=data["target_z"][i],
                          raw_m=z, estimate_m=z if valid else np.nan, ready_s=ready,
                          source=source if valid else "no_valid_depth"))


def run_scene(scene, d, p, cfg, trace, initial, fits, refits):
    fps, at = cfg["fps"], cfg["gap_at_s"]
    start = round(at * fps)
    R = orientations(d["omega"], fps)
    if not np.array_equal(d["frames"], p["frames"]):
        raise ValueError(f"{scene}: не совпали номера кадров.")
    for window in WINDOWS:
        ids, intercept, slope = linear_depth(p["depth_m"], p["metric_ready_s"], start, fps, window)
        fits.append(dict(scene=scene, window_s=window, frames=" ".join(map(str, d["frames"][ids])),
                         count=len(ids), last_time_s=ids[-1]/fps, ready_s=p["metric_ready_s"][ids].max(),
                         intercept_m=intercept, slope_m_s=slope))
        # Прямой прогноз Z не зависит от того, как задаётся скорость цели.
        for gap in cfg["gap_durations_s"]:
            ids_gap = range(start, start + round(gap*fps))
            samples = ((intercept + slope * ((i-start)/fps), "linear", i/fps) for i in ids_gap)
            append_trace(trace, scene, d, fps, ids_gap, "unidepth", gap, "gap",
                         "line", f"linear_{window}s", samples)

    for data, pix, mode, gap, ready, mr, metric, scale, resets in prepared_cases(
            d, p, cfg, cfg["gap_durations_s"]):
        end = start + round(gap*fps)
        assert not np.isfinite(pix[start:end, 1]).any()
        assert not any(i < start for i in resets)
        snapshot = {}
        args = (data, pix, cfg, gap, scale, resets, metric, ready, mr)
        prior_log, free_log = [], []
        prior = list(run_history(*args, snapshot=snapshot, refit_log=prior_log))
        free = list(run_history(*args, use_return_prior=False, refit_log=free_log))
        # Переключатель меняет только повторные оценки после паузы.
        np.testing.assert_equal(prior[:end], free[:end])
        assert snapshot["ready_s"] < at
        for method, result, log in (("prior", prior, prior_log), ("no_prior", free, free_log)):
            refits.extend(dict(scene=scene, input=mode, gap_s=gap, method=method, **event)
                          for event in log)
            # Время окончательного решения учитывает и отвергнутые попытки
            # подбора. Предварительный прогноз мог быть доступен раньше.
            attempts = {r["frame"]: r["ready_s"] for r in log}
            decision = 0.
            samples = []
            for i in range(end, len(R)):
                z, source, stamp = result[i]
                decision = max(decision, stamp, attempts.get(d["frames"][i], 0.))
                samples.append((z, source, decision))
            append_trace(trace, scene, d, fps, range(end, len(R)), mode, gap,
                         "return", "geometry", method, samples)

        # Фиксируем одно положение для обеих веток. Вторая инициализация
        # проверяет, не определяется ли вывод выбором общей точки.
        seeds = {"geometry": (snapshot["point"], None)}
        if mode != "annotated":
            seeds["unidepth"] = network_seed(data, pix, cfg, start, scale, R, metric, mr)
        speeds = {"rise": rise_velocity(data, pix, cfg, start, scale, R),
                  "history": snapshot["velocity"]}
        for seed, (point, j) in seeds.items():
            for method, speed in speeds.items():
                values = propagate(point, speed, R[start:end], data["target_velocity"][start:end], fps)
                if seed == "geometry" and method == "history":
                    np.testing.assert_allclose(values, [s[0] for s in prior[start:end]], atol=1e-10, rtol=0)
                initial.append(dict(scene=scene, input=mode, gap_s=gap, seed=seed, method=method,
                                    seed_frame=int(d["frames"][start-1]), scale=scale,
                                    depth_m=R[start-1, 2] @ point,
                                    network_frame=int(d["frames"][j]) if j is not None else None,
                                    **dict(zip(("px", "py", "pz"), point)),
                                    **dict(zip(("cx_m_s", "cy_m_s", "cz_m_s"), speed))))
                samples = ((z, "prediction", i/fps) for i, z in enumerate(values, start))
                append_trace(trace, scene, d, fps, range(start, end), mode, gap,
                             "gap", seed, method, samples)


def describe(trace, fps, at):
    groups = defaultdict(list)
    for r in trace:
        for scene in (r["scene"], "pooled"):
            groups[scene, r["input"], r["gap_s"], r["phase"], r["seed"], r["method"]].append(r)
    metrics = []
    for (scene, mode, gap, phase, seed, method), rows in groups.items():
        z = np.array([r["estimate_m"] for r in rows])
        ref = np.array([r["reference_m"] for r in rows])
        error = z - ref
        good = error[np.isfinite(error)]
        raw = np.array([r["raw_m"] for r in rows]) - ref
        times = dict(recovered_s=None, confirmed_s=None, relapse=None)
        if phase == "return" and scene != "pooled":
            ready = np.array([r["ready_s"] for r in rows]) - (at + gap)
            times = recovery_time(error, ready, fps)
        metrics.append(dict(scene=scene, input=mode, gap_s=gap, phase=phase, seed=seed, method=method,
                            frames=len(z), estimates=np.isfinite(z).sum(), scored=len(good),
                            coverage=np.isfinite(z).mean(),
                            mae_m=np.abs(good).mean() if len(good) else None,
                            rmse_m=np.sqrt(np.mean(good**2)) if len(good) else None,
                            max_abs_m=np.abs(good).max() if len(good) else None,
                            raw_mae_m=np.nanmean(np.abs(raw)) if np.isfinite(raw).any() else None,
                            refits=sum(r["source"] == "history_fit" for r in rows), **times))
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "controls")
    args = parser.parse_args()
    out = args.output
    cfg = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    if cfg["observer_input_timing"] != "elapsed_linear":
        raise ValueError("Проверка рассчитана на исправленный вариант RISE.")
    trace, initial, fits, refits, hashes = [], [], [], [], {}
    for scene in SCENES:
        pair = []
        for path in (ROOT / "results" / scene / "measurements.npz",
                     ROOT / "results" / "final" / "inputs" / f"{scene}.npz"):
            hashes[path.relative_to(ROOT).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
            with np.load(path) as a:
                pair.append(dict(a))
        run_scene(scene, *pair, cfg, trace, initial, fits, refits)
    metrics = describe(trace, cfg["fps"], cfg["gap_at_s"])
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "protocol.json", dict(config=cfg, sha256=hashes, windows_s=WINDOWS,
                                          tolerance_m=TOLERANCE_M, consecutive_frames=STREAK))
    for name, rows in (("trace", trace), ("initial", initial), ("linear_fits", fits),
                       ("refits", refits), ("metrics", metrics)):
        write_table(out / f"{name}.csv", rows)
        print(name, len(rows))
    from plot_controls import plot
    plot(out, trace, TOLERANCE_M)


if __name__ == "__main__":
    main()
