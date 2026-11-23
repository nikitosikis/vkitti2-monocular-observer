"""Recompute published metrics and verify that the three methods share the input."""
import argparse
from collections import defaultdict
import csv
import math
from pathlib import Path


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def validate(path, reference=None):
    trace = read(path / "trace.csv")
    metrics = read(path / "metrics.csv")
    raw = defaultdict(list)
    masks = defaultdict(dict)
    prefixes = defaultdict(dict)
    for r in trace:
        key = tuple(r[name] for name in ("scene", "input", "gap_s", "method"))
        raw[key].append(r)
        mask_key = (*key[:3], r["frame"])
        masks[mask_key][r["method"]] = (r["phase"], r["background_input"], r["target_input"])
        if r["phase"] == "gap":
            assert r["background_input"] == "False", r
            if r["method"] == "original":
                assert not math.isfinite(float(r["estimate_m"])), r
            elif math.isfinite(float(r["estimate_m"])):
                assert float(r["ready_s"]) < 3.5 + float(r["gap_s"]) + 1e-9, r
        if r["phase"] == "before":
            mode = "rgb" if r["input"] == "rgb_velocity" else r["input"]
            prefix_key = (r["scene"], mode, r["method"], r["frame"])
            prefixes[prefix_key][(r["input"], r["gap_s"])] = (r["estimate_m"], r["source"])
    assert all(len(group) == 3 and len(set(group.values())) == 1 for group in masks.values())
    assert all(len(set(group.values())) == 1 for group in prefixes.values())
    for m in metrics:
        key = tuple(m[name] for name in ("scene", "input", "gap_s", "method"))
        subset = [r for r in raw[key] if m["phase"] == "whole" or r["phase"] == m["phase"]]
        assert len(subset) == int(m["frames"])
        returned = [(float(r["estimate_m"]), float(r["reference_m"])) for r in subset
                    if math.isfinite(float(r["estimate_m"]))]
        error = [x - y for x, y in returned if math.isfinite(y)]
        assert int(m["estimates"]) == len(returned)
        assert int(m["scored"]) == len(error)
        assert math.isclose(float(m["coverage"]), len(returned) / len(subset))
        if error:
            assert math.isclose(float(m["mae_m"]), sum(map(abs, error)) / len(error), abs_tol=1e-10)
            assert math.isclose(float(m["rmse_m"]), math.sqrt(sum(x*x for x in error) / len(error)), abs_tol=1e-10)
        else:
            assert not m["mae_m"] and not m["rmse_m"]
    if reference is not None:
        published = read(reference / "trace.csv")
        for a, b in zip(trace, published, strict=True):
            for key, value in a.items():
                if key == "estimate_m":
                    x, y = float(value), float(b[key])
                    assert math.isnan(x) and math.isnan(y) or math.isclose(x, y, rel_tol=1e-9, abs_tol=1e-8), (a, b)
                else:
                    assert value == b[key], (key, a, b)
    print(f"{len(raw)} runs, {len(trace)} frame rows, {len(metrics)} independently verified metric rows.")
    if reference is not None:
        print("Replay matches the published estimates and status flags.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    validate(args.path, args.reference)
