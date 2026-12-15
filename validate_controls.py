"""Независимая сверка контрольной серии с NPZ, CSV и опубликованной историей."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from validate_final import read

ROOT = Path(__file__).resolve().parent


def close(a, b):
    assert math.isclose(float(a), float(b), abs_tol=1e-9, rel_tol=1e-10), (a, b)


def validate(out):
    protocol = json.loads((out / "protocol.json").read_text(encoding="utf-8"))
    cfg = protocol["config"]
    assert cfg == json.loads((ROOT / "results/revised/config.json").read_text(encoding="utf-8"))
    fps, at = cfg["fps"], cfg["gap_at_s"]
    for path, digest in protocol["sha256"].items():
        assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == digest
    fits = read(out / "linear_fits.csv")
    lines = {}
    for r in fits:
        window = int(r["window_s"])
        with np.load(ROOT / "results/final/inputs" / (r["scene"] + ".npz")) as p:
            t = np.arange(len(p["frames"])) / fps
            depth = p["depth_m"]
            mask = ((t >= at-window) & (t < at) & (p["metric_ready_s"] < at)
                    & np.isfinite(depth) & (depth > 0))
            assert list(map(int, r["frames"].split())) == list(p["frames"][mask])
            assert int(r["count"]) == mask.sum()
            close(r["ready_s"], p["metric_ready_s"][mask].max())
            line = np.poly1d(np.polyfit(t[mask], depth[mask], 1))
            close(line(at), r["intercept_m"])
            close(line[1], r["slope_m_s"])
            lines[r["scene"], f"linear_{window}s"] = line
    assert len(lines) == 9

    # Парность начальных состояний и неизменность скорости при смене старта.
    pairs, speeds = defaultdict(dict), defaultdict(set)
    for r in read(out / "initial.csv"):
        key = (r["scene"], r["input"], r["gap_s"], r["seed"])
        pairs[key][r["method"]] = tuple(r[k] for k in (
            "seed_frame", "scale", "depth_m", "network_frame", "px", "py", "pz"))
        speeds[r["scene"], r["input"], r["method"]].add(tuple(r[f"c{a}_m_s"] for a in "xyz"))
    assert len(pairs) == 45 and all(v["rise"] == v["history"] for v in pairs.values())
    assert all(len(v) == 1 for v in speeds.values())

    # Стандартная ветка обязана воспроизвести глубины уже опубликованной
    # истории и в паузе, и при восстановлении с prior.
    old = {(r["scene"], r["input"], r["gap_s"], r["frame"]): r
           for r in read(ROOT / "results/revised/trace.csv") if r["method"] == "history"}
    fields = ("scene", "input", "gap_s", "phase", "seed", "method")
    trace = read(out / "trace.csv")
    groups, prefix = defaultdict(list), defaultdict(set)
    for r in trace:
        scene, mode, gap, phase, seed, method = key = tuple(r[k] for k in fields)
        t, ready, raw = (float(r[k]) for k in ("time_s", "ready_s", "raw_m"))
        assert ready >= t
        if mode == "unidepth":
            close(raw, lines[scene, method](t))
        if phase == "gap":
            assert at <= t < at+float(gap) and t == ready
            prefix[scene, mode, seed, method, t].add(raw)
        else:
            assert t >= at+float(gap)
        base = old[scene, "rgb_velocity" if mode == "unidepth" else mode, gap, r["frame"]]
        close(r["reference_m"], base["reference_m"])
        assert phase == base["phase"]
        if seed == "geometry" and method in ("history", "prior"):
            close(r["estimate_m"], base["estimate_m"])
            assert r["source"] == base["source"]
        if raw > 0:
            close(r["estimate_m"], raw)
        else:
            assert math.isnan(float(r["estimate_m"]))
        groups[key].append(r)
        groups[("pooled", *key[1:])].append(r)
    assert all(len(v) == 1 for v in prefix.values())
    assert len(trace) == 3219 and len(groups) == 228

    # Независимый подсчёт ошибок, времени восстановления и повторного срыва.
    metrics = read(out / "metrics.csv")
    assert len(metrics) == len(groups)
    for r in metrics:
        key = tuple(r[k] for k in fields)
        rows = groups.pop(key)
        err = [float(x["estimate_m"])-float(x["reference_m"]) for x in rows]
        valid = [e for e in err if math.isfinite(e)]
        n = len(valid)
        assert len(rows) == int(r["frames"]) and n == int(r["scored"]) == int(r["estimates"])
        close(r["coverage"], n/len(rows))
        close(r["mae_m"], sum(map(abs, valid))/n)
        close(r["rmse_m"], math.sqrt(sum(e*e for e in valid)/n))
        close(r["max_abs_m"], max(map(abs, valid)))
        close(r["raw_mae_m"], sum(abs(float(x["raw_m"])-float(x["reference_m"])) for x in rows)/len(rows))
        assert int(r["refits"]) == sum(x["source"] == "history_fit" for x in rows)
        if r["phase"] != "return" or r["scene"] == "pooled":
            continue
        end = at + float(r["gap_s"])
        count = protocol["consecutive_frames"]
        flags = "".join("1" if abs(e) <= protocol["tolerance_m"] else "0" for e in err)
        i = flags.find("1"*count)
        if i < 0:
            assert r["recovered_s"] == r["confirmed_s"] == r["relapse"] == ""
        else:
            close(r["recovered_s"], float(rows[i]["time_s"])-end)
            close(r["confirmed_s"], max(float(x["ready_s"]) for x in rows[i:i+count])-end)
            assert r["relapse"] == str("0" in flags[i+count:])
    assert not groups
    print(f"Verified {len(trace)} rows, {len(metrics)} metrics, {len(pairs)} matched starts, "
          f"{len(lines)} independent linear fits and recovery times.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", type=Path, default=ROOT / "results/controls")
    validate(parser.parse_args().path)
