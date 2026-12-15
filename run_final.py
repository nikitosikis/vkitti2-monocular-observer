"""Reproduce the final three-observer benchmark from saved or fresh RGB inputs."""
import argparse
from collections import Counter
import csv
import json
import os
from pathlib import Path
from time import perf_counter

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("WANDB_MODE", "disabled")
import cv2
import numpy as np

from dataset import Sequence
from final_background import image_support, orientations, virtual_support
from final_history import run_history, target_motion
from observer_run import Profile, run

ROOT = Path(__file__).resolve().parent
SCENES = ("Scene02", "Scene18", "Scene20")
METHODS = ("original", "forecast", "history")


def write_table(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def scale_from_odometry(seq, data, cfg, pixels, z):
    """Imitate calibrated prefix odometry. Target ground truth is not used."""
    e = np.array([seq.extrinsic[int(f)] for f in data["frames"][:11]])
    c = -np.einsum("tji,tj->ti", e[:, :3, :3], e[:, :3, 3])
    camera = -(c @ e[0, :3, :3].T)
    R = orientations(data["omega"], cfg["fps"])
    B = virtual_support(pixels[:11], z[:11], data["k"][:11], R[:11], cfg["static_depth_scale"])
    good = np.isfinite(B).all(axis=1)
    if good.sum() < 3:
        raise ValueError("Insufficient overlap to calibrate the prefix.")
    B, camera = B[good], camera[good]
    B -= B.mean(axis=0)
    camera -= camera.mean(axis=0)
    quotient = (B * camera).sum() / np.square(B).sum()
    if not np.isfinite(quotient) or quotient <= 0:
        raise ValueError("No positive metric scale in the prefix.")
    return float(quotient)


def features(seq, data, cfg, frontend, durations):
    now = perf_counter()
    packed = frontend.observations(seq, data, cfg["fps"])
    gpu_seconds = perf_counter() - now
    a = data["annotated"][:, 1]
    packed["scale_annotated"] = scale_from_odometry(seq, data, cfg, a, data["static_z"])
    events = {}
    background_seconds = {}
    for gap in durations:
        now = perf_counter()
        start = round(cfg["gap_at_s"] * cfg["fps"])
        end = start + round(gap * cfg["fps"])
        px, z, resets, matches = image_support(seq, data, cfg, start, end)
        if gap and np.isfinite(px[start:end]).any():
            raise RuntimeError("Background entered the blackout.")
        name = f"{gap:g}"
        packed[f"support_{name}"] = px
        packed[f"support_depth_{name}"] = z
        packed[f"resets_{name}"] = np.asarray(resets, dtype=int)
        events[name] = dict(map_resets=resets, matches=matches)
        background_seconds[name] = perf_counter() - now
    packed["scale_rgb"] = scale_from_odometry(seq, data, cfg, packed["support_0"], packed["support_depth_0"])
    return packed, dict(rgb_frontend_s=gpu_seconds, background_s=background_seconds, recovery=events)


def phase_masks(t, ready, start, end, stop, gap):
    """Drop results delivered after the phase their source frame belongs to."""
    if not gap:
        return ready < stop
    return (((t < start) & (ready < start))
            | ((t >= start) & (t < end) & (ready < end))
            | ((t >= end) & (ready < stop)))


def method_rows(data, cfg, raw, mode, gap, method, measurement_ready, network_ready, network_depth, scale, resets):
    fps = cfg["fps"]
    t = np.arange(len(raw)) / fps
    start = round(cfg["gap_at_s"] * fps)
    end = start + round(gap * fps)
    if method == "history":
        trace = list(run_history(data, raw, cfg, gap, scale, resets, network_depth, measurement_ready, network_ready))
    else:
        baseline = run(data, method, data["mode"], gap, cfg)
        trace = []
        for i, row in enumerate(baseline):
            estimate = row["estimate_m"] if row["valid"] else np.nan
            trace.append((estimate, row["mode"] if row["valid"] else row["invalid_reason"],
                          measurement_ready[i]))
    rows = []
    for i, (z, source, ready) in enumerate(trace):
        phase = "whole" if not gap else "before" if i < start else "gap" if i < end else "return"
        truth = float(data["target_z"][i])
        rows.append(dict(input=mode, gap_s=gap, method=method, phase=phase, frame=int(data["frames"][i]),
                         time_s=float(t[i]), reference_m=truth, estimate_m=z, source=source,
                         ready_s=ready, background_input=bool(np.isfinite(raw[i, 1]).all()),
                         target_input=bool(np.isfinite(raw[i, 0]).all())))
    return rows


def prepared_cases(data, packed, cfg, durations):
    """Общие входы, включая маски по времени готовности и скорость в паузе."""
    fps = cfg["fps"]
    t = np.arange(len(data["frames"])) / fps
    start = round(cfg["gap_at_s"] * fps)
    for gap in durations:
        end = start + round(gap * fps)
        for mode in ("annotated", "rgb", "rgb_velocity"):
            if not gap and mode == "rgb_velocity":
                continue
            if mode == "annotated":
                pixels = data["annotated"][:, :2].copy()
                depth = data["static_z"]
                metric = np.full(len(t), np.nan)
                ready = metric_ready = t
                scale = float(packed["scale_annotated"])
                resets = set()
            else:
                pixels = np.stack((packed["pixels"], packed[f"support_{gap:g}"]), axis=1)
                depth = packed[f"support_depth_{gap:g}"]
                metric = packed["depth_m"].copy()
                ready = packed["track_ready_s"]
                metric_ready = packed["metric_ready_s"]
                scale = float(packed["scale_rgb"])
                resets = set(packed[f"resets_{gap:g}"].tolist())
                allowed = phase_masks(t, ready, start/fps, end/fps, len(t)/fps, gap)
                pixels[~allowed, 0] = np.nan
                # First-frame depth can be used as a seed at t=3.4 only.
                if metric_ready[0] >= start / fps:
                    metric[0] = np.nan
            pixels[start:end, 1] = np.nan
            tag = "annotated" if mode == "annotated" else "rgb"
            inputs = dict(data, static_z=depth, mode=tag, **{tag: pixels})
            if mode == "rgb_velocity":
                v = target_motion(inputs, cfg, pixels, metric, metric_ready, start, end, scale)
                if v is None:
                    raise ValueError("No reliable RGB velocity in a required benchmark clip.")
                inputs["target_velocity"] = v
            yield inputs, pixels, mode, gap, ready, metric_ready, metric, scale, resets


def cases(data, packed, cfg, durations):
    for inputs, pixels, mode, gap, ready, metric_ready, metric, scale, resets in prepared_cases(
            data, packed, cfg, durations):
        for method in METHODS:
            before = perf_counter()
            rows = method_rows(inputs, cfg, pixels, mode, gap, method, ready, metric_ready, metric, scale, resets)
            seconds = perf_counter() - before
            yield rows, seconds


def summarize(rows, seconds, scene, fps, gap_start):
    stats = []
    for phase in dict.fromkeys(["whole", *(r["phase"] for r in rows)]):
        sub = rows if phase == "whole" else [r for r in rows if r["phase"] == phase]
        estimates = np.array([r["estimate_m"] for r in sub])
        ref = np.array([r["reference_m"] for r in sub])
        ok = np.isfinite(estimates)
        common = ok & np.isfinite(ref)
        error = estimates[common] - ref[common]
        first = min((r["ready_s"] for r in sub if r["source"] in ("a0_measurement", "history_fit", "background_update")
                     and np.isfinite(r["estimate_m"])), default=None) if phase == "return" else None
        stats.append(dict(scene=scene, input=rows[0]["input"], phase=phase, gap_s=rows[0]["gap_s"],
                          method=rows[0]["method"], frames=len(sub), estimates=int(ok.sum()),
                          scored=int(common.sum()), coverage=float(ok.mean()),
                          mae_m=float(np.abs(error).mean()) if len(error) else None,
                          rmse_m=float(np.sqrt((error**2).mean())) if len(error) else None,
                          abs_sum_m=float(np.abs(error).sum()), square_sum_m2=float((error**2).sum()),
                          first_return_s=max(0., first - gap_start - rows[0]["gap_s"]) if first is not None else None,
                          observer_s=seconds if phase == "whole" else None,
                          unresolved="; ".join(f"{key}={value}" for key, value in
                                              Counter(r["source"] for r in sub
                                                      if not np.isfinite(r["estimate_m"])).items())))
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--measurements", type=Path, default=ROOT / "results")
    parser.add_argument("--features", type=Path, default=ROOT / "results" / "final" / "inputs")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "revised")
    parser.add_argument("--scenes", nargs="+", choices=SCENES, default=SCENES)
    parser.add_argument("--compute", type=Path, nargs=4,
                        metavar=("COTRACKER_SOURCE", "COTRACKER_WEIGHTS", "UNIDEPTH_SOURCE", "UNIDEPTH_WEIGHTS"))
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    durations = [0, *cfg["gap_durations_s"]]
    args.output.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    cv2.setRNGSeed(1701)
    summary, trace, records = [], [], {}
    frontend = None
    if args.compute:
        from final_gpu import Frontend
        frontend = Frontend(*args.compute)
        args.features.mkdir(parents=True, exist_ok=True)
    for scene in args.scenes:
        with np.load(args.measurements / scene / "measurements.npz") as archive:
            data = dict(archive)
        if frontend:
            frontend.torch.cuda.reset_peak_memory_stats()
        with Profile() as profile:
            if frontend:
                seq = Sequence(args.data, scene, cfg["camera"])
                packed, details = features(seq, data, cfg, frontend, durations)
                np.savez_compressed(args.features / f"{scene}.npz", **packed)
            else:
                with np.load(args.features / f"{scene}.npz") as archive:
                    packed = dict(archive)
                details = {}
            if not np.array_equal(data["frames"], packed["frames"]):
                raise ValueError(f"{scene}: feature frame numbers differ from the selected clip.")
            if frontend:
                details.update(cuda_peak_mib=frontend.torch.cuda.max_memory_allocated() / 2**20,
                               gpu=frontend.torch.cuda.get_device_name())
            for rows, seconds in cases(data, packed, cfg, durations):
                trace.extend(dict(scene=scene, **r) for r in rows)
                summary.extend(summarize(rows, seconds, scene, cfg["fps"], cfg["gap_at_s"]))
        records[scene] = dict(profile.report(), **details)
        print(f"{scene}: {records[scene]['seconds']:.2f} s, peak RSS {records[scene]['peak_rss_mib']:.1f} MiB",
              flush=True)
    write_table(args.output / "metrics.csv", summary)
    write_table(args.output / "trace.csv", trace)
    write_json(args.output / "profile.json", records)
    write_json(args.output / "config.json", cfg)


if __name__ == "__main__":
    main()
