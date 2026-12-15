"""Causal direct-coordinate history, prediction, and recovery after a gap."""
import numpy as np

from final_background import orientations, rays, virtual_support


def target_motion(data, cfg, pixels, depth, timing, start, end, scale):
    """Estimate a constant velocity from available metric target positions."""
    fps = cfg["fps"]
    k = data["k"]
    R = orientations(data["omega"], fps)
    B = scale * virtual_support(pixels[:, 1], data["static_z"], k, R, cfg["static_depth_scale"])
    ray_world = np.einsum("tji,tj->ti", R, rays(pixels[:, 0], k))
    clock = np.arange(len(k)) / fps
    valid = (np.isfinite(ray_world).all(axis=1) & np.isfinite(B).all(axis=1)
             & np.isfinite(depth) & (depth > 0) & (timing < start / fps))
    near = np.flatnonzero(valid & (clock >= (start - 1) / fps - 1 - 1e-9))
    if len(near) < 4 or np.ptp(clock[near]) < .5 - 1e-9:
        return None
    keep = np.flatnonzero(valid & (clock >= (start - 1) / fps - 3 - 1e-9))
    a, b = np.triu_indices(len(keep), k=1)
    i, j = keep[a], keep[b]
    dt = clock[j] - clock[i]
    far = dt >= .5 - 1e-9
    p = ray_world * depth[:, None] - B
    velocity = np.median((p[j[far]] - p[i[far]]) / dt[far, None], axis=0)
    result = data["target_velocity"].copy()
    # The observer's convention is minus the physical target velocity.
    result[start:end] = -(R[start:end] @ velocity)
    return result


def fit_point(ray, rotations, offsets, focal, prior, sigma, *, diagnostics=None):
    """Fit the point at the newest frame. Row weights approximate pixel noise."""
    def reject(reason):
        if diagnostics is not None:
            diagnostics["status"] = reason
        return None

    P = rotations[:, :2] - ray[:, :2, None] * rotations[:, 2:3]
    A = (P * focal[:, :, None]).reshape(-1, 3)
    b = -np.einsum("tij,tj->ti", P, offsets).ravel() * focal.ravel()
    candidate, _, rank, _ = np.linalg.lstsq(A, b, rcond=None)
    if rank < 3 and prior is None:
        return reject("insufficient_rank")
    if prior is not None:
        direction = rotations[-1].T @ ray[-1]
        direction /= np.linalg.norm(direction)
        longitudinal = np.outer(direction, direction)
        prior_weight = (np.eye(3) - longitudinal) / .20 + longitudinal / 2.0
        candidate = prior.copy()
    for _ in range(4):
        state = candidate + offsets
        z = np.einsum("ti,ti->t", rotations[:, 2], state)
        denom = np.maximum(1, z)
        residual = (A @ candidate - b).reshape(-1, 2) / denom[:, None]
        robust = np.sqrt(np.minimum(1, 3 * sigma /
                                   np.maximum(np.linalg.norm(residual, axis=1), 1e-9)))
        w = np.repeat(robust / (sigma * denom), 2)
        system, rhs = A * w[:, None], b * w
        if prior is not None:
            system = np.r_[system, prior_weight]
            rhs = np.r_[rhs, prior_weight @ prior]
        candidate = np.linalg.lstsq(system, rhs, rcond=None)[0]
    z = np.einsum("ti,ti->t", rotations[:, 2], candidate + offsets)
    if not np.all(np.isfinite(z) & (z > .3)):
        return reject("invalid_depth")
    if prior is None:
        # Refuse a first solution whose depth is very sensitive to a
        # plausible coordinate error.
        _, singular, vt = np.linalg.svd(system, full_matrices=False)
        if min(singular) < 1e-9:
            return reject("singular")
        error = np.linalg.norm((vt @ rotations[-1, 2]) / singular)
        if error > .25 * z[-1]:
            return reject("sensitivity")
    if diagnostics is not None:
        diagnostics["status"] = "accepted"
    return candidate


def run_history(data, pixels, cfg, gap, scale, resets, metric, available, metric_ready,
                *, use_return_prior=True, snapshot=None, refit_log=None):
    """Сохранённая серия использует prior. Для парной проверки можно снять
    эту привязку на всех повторных оценках после возврата фона.

    snapshot получает копию состояния перед паузой для сравнения прогнозов.
    Переданные через него массивы не участвуют в дальнейших обновлениях.
    """
    fps = cfg["fps"]
    t = np.arange(len(pixels)) / fps
    start = round(cfg["gap_at_s"] * fps)
    end = start + round(gap * fps)
    R = orientations(data["omega"], fps)
    ray = rays(pixels[:, 0], data["k"])
    B = scale * virtual_support(pixels[:, 1], data["static_z"], data["k"], R, cfg["static_depth_scale"])
    delta_target = -np.einsum("tji,tj->ti", R, data["target_velocity"]) / fps
    delta_target[0] = 0
    V = np.cumsum(delta_target, axis=0)
    sigma = 1.0 if data["mode"] == "annotated" else 3.0
    observed = np.isfinite(B).all(axis=1)
    point = None
    previously_observed = None
    local_origin = None
    indices = []
    camera_history = []
    camera_velocity = np.zeros(3)
    state_ready = 0.
    for i in range(len(t)):
        dt = 1 / fps
        has_background = observed[i]
        has_target = np.isfinite(ray[i]).all()
        predictions = point is not None
        if predictions and i > 0:
            point = point + delta_target[i] + camera_velocity * dt
        source = "prediction" if predictions else "no_initialization"

        if has_background:
            reset = i in resets or local_origin is None
            previous = previously_observed
            if reset:
                camera_history.clear()
                indices.clear()
                local_origin = i
            elif point is not None and previous is not None:
                # Replace predicted camera translation by the observed
                # displacement since the most recent visible background.
                point += B[i] - B[previous] - camera_velocity * (t[i] - t[previous])
                source = "background_update"
            previously_observed = i
            camera_history.append(i)
            window = np.array([j for j in camera_history if t[j] >= t[i] - 2 - 1e-9])
            if len(window) >= 8 and t[window[-1]] - t[window[0]] >= 1 - 1e-9:
                time = t[window] - t[window].mean()
                camera_velocity = time @ B[window] / (time @ time)
            if has_target:
                indices.append(i)
                chosen = np.array([j for j in indices if t[j] >= t[i] - 2.4 - 1e-9])
                if len(chosen) >= 8 and t[i] - t[chosen[0]] >= .7 - 1e-9:
                    # Без prior заново решаем задачу по лучам. Если геометрия
                    # недостаточна, fit_point откажется от решения и уже
                    # перенесённое состояние останется доступно для прогноза.
                    prior = point if use_return_prior and gap and i >= end else None
                    offsets = B[chosen] - B[i] + V[chosen] - V[i]
                    event = None
                    if refit_log is not None and gap and i >= end:
                        event = dict(frame=int(data["frames"][i]), time_s=t[i], count=len(chosen),
                                     first_s=t[chosen[0]], ready_s=max(t[i], float(available[chosen].max())),
                                     incoming_m=R[i, 2] @ point if point is not None else np.nan)
                        refit_log.append(event)
                    estimate = fit_point(ray[chosen], R[chosen], offsets, data["k"][chosen, :2],
                                         prior, sigma, diagnostics=event)
                    if estimate is not None:
                        point, source = estimate, "history_fit"
                        state_ready = max(t[i], float(available[chosen].max()))

        # When geometry has not initialized by the last visible frame,
        # use one metric seed only if the pre-gap RGB rays support it.
        if (gap and i == start - 1 and point is None and np.isfinite(metric[0])
                and observed[0] and observed[i] and np.isfinite(ray[0]).all()
                and local_origin == 0):
            eligible = np.flatnonzero(observed[:start] & np.isfinite(ray[:start]).all(axis=1))
            if len(eligible) >= 4 and np.ptp(t[eligible]) >= .5:
                candidate = R[0].T @ ray[0] * metric[0]
                projected = np.einsum("tij,tj->ti", R[eligible],
                                      candidate + B[eligible] - B[0] + V[eligible] - V[0])
                if np.all(projected[:, 2] > 0):
                    err = ((projected[:, :2] / projected[:, 2:] - ray[eligible, :2])
                           * data["k"][eligible, :2])
                    if float(np.median(np.linalg.norm(err, axis=1))) <= 6:
                        point = candidate + B[i] - B[0] + V[i] - V[0]
                        source = "metric_initialization"
                        state_ready = max(t[i], float(metric_ready[0]), float(available[eligible].max()))
        if snapshot is not None and gap and i == start - 1 and point is not None:
            snapshot.update(point=point.copy(), velocity=camera_velocity.copy(),
                            ready_s=max(t[i], state_ready))
        z = R[i, 2] @ point if point is not None else np.nan
        yield (float(z) if np.isfinite(z) and z > 0 else np.nan,
               source if np.isfinite(z) and z > 0 else "no_valid_depth", max(t[i], state_ready))
