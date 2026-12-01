"""Audit paper equations, elapsed-interval integration, and baseline ablations.

Run with python audit_original.py. Reference geometry is used exclusively
in the algebra checks and scoring, never as an input to compared observers.
"""
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.a0.model import (
    Measurement, RiseObserver, projected_translation, static_translation_matrix,
)
from experiments.background_loss.observer import Frame, VisibilityAwareRise
from observer_run import run
from run_final import SCENES, write_json, write_table

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "results" / "a0_audit"
VARIANTS = (
    ("old", 5., "forward_extrapolation"),
    ("paper_gains_only", 50., "forward_extrapolation"),
    ("elapsed_only", 5., "elapsed_linear"),
    ("corrected", 50., "elapsed_linear"),
)


def algebra_check():
    """Verify (17), (25), (31-32) with exact g in 100 nondegenerate cases."""
    rng = np.random.default_rng(12831)
    maximum_error = 0.
    accepted = 0
    while accepted < 100:
        static = np.r_[rng.uniform(-.5, .5, 2), rng.uniform(.02, .4)]
        xy = rng.uniform(-.5, .5, 2)
        ds, rho = rng.uniform(.2, 2), rng.uniform(.02, .4)
        camera, target = rng.normal(size=(2, 3))
        theta = ds * camera
        D = np.column_stack((projected_translation(xy, theta),
                             -projected_translation(xy, target)))
        if np.linalg.cond(D) > 30:
            continue
        m = Measurement(0., static, xy, np.zeros(3), target)
        observer = RiseObserver(m, dict(k=50, alpha=50, gamma=1e-5), 1., 1e12)
        observer.state[5:8] = static_translation_matrix(static) @ theta
        observer.state[8:] = projected_translation(xy, camera - target) * rho
        answer = observer.recover()
        assert answer["valid"]
        err = max(abs(answer["depth_est_m"] - 1/rho),
                  abs(answer["scale_est_ds"] - ds),
                  *(abs(answer[f"camera_est_{axis}_m_s"] - camera[j])
                    for j, axis in enumerate("xyz")))
        maximum_error = max(maximum_error, err)
        assert err < 1e-10
        accepted += 1
    return dict(cases=accepted, maximum_absolute_error=maximum_error)


def interval_check():
    """Check time ordering against the analytic constant-velocity response."""
    gains = dict(k=50., alpha=50., gamma=0.)
    y = np.array([.2, .1, .3, -.1, .05])
    slope = np.array([.01, -.02, .003, .04, -.01])
    first = Frame(0., y[:3], y[3:], np.zeros(3), np.zeros(3))
    last = y + .1 * slope
    observer = VisibilityAwareRise(first, gains, 1., 1e12)
    observer.bind(Frame(.1, last[:3], last[3:], np.zeros(3), np.zeros(3)))
    observer.advance_elapsed(.001)
    # e'' + 2*k*e' + k^2*e = 2*k*slope,
    # e(0)=0, e'(0)=slope-g(0), with g(0)=1.
    expected_g = slope + (1-slope-50*.1*(1+slope)) * math.exp(-50*.1)
    error = float(np.max(abs(observer.state[5:] - expected_g)))
    assert error < 1e-7

    # A returned support has no past measurement during the blackout.
    # RK4 must not invent an update to its newly initialized states.
    observer = VisibilityAwareRise(Frame(0., None, y[3:], np.zeros(3), np.zeros(3)),
                                   gains, 1., 1e12)
    observer.bind(Frame(.1, last[:3], last[3:], np.zeros(3), np.zeros(3)))
    initial_background = observer.state[[0, 1, 2, 5, 6, 7]].copy()
    observer.advance_elapsed(.002)
    assert np.array_equal(initial_background, observer.state[[0, 1, 2, 5, 6, 7]])
    return dict(analytic_g_error=error, returned_background_unchanged=True)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    old_cfg = json.loads((ROOT / "results" / "final" / "config.json").read_text())
    stats, traces, step_checks = [], {}, {}
    for scene in SCENES:
        with np.load(ROOT / "results" / scene / "measurements.npz") as archive:
            data = dict(archive)
        for variant, gain, timing in VARIANTS:
            cfg = dict(old_cfg, observer_input_timing=timing,
                       gains=dict(k=gain, alpha=gain, gamma=1e-5))
            rows = run(data, "original", "annotated", 0., cfg)
            traces[scene, variant] = rows
            for phase, subset in (("whole", rows), ("after_2s", rows[20:])):
                error = np.array([r["error_m"] for r in subset
                                  if r["valid"] and np.isfinite(r["error_m"])])
                stats.append(dict(scene=scene, variant=variant, phase=phase,
                                  k=gain, alpha=gain, gamma=1e-5, input_timing=timing,
                                  frames=len(subset), estimates=sum(r["valid"] for r in subset),
                                  scored=len(error), abs_sum_m=float(abs(error).sum()),
                                  square_sum_m2=float((error**2).sum()),
                                  mae_m=float(abs(error).mean()) if len(error) else None,
                                  rmse_m=float(np.sqrt((error**2).mean())) if len(error) else None))
        refined = run(data, "original", "annotated", 0.,
                      dict(cfg, integration_step_s=.001))
        previous = traces[scene, "corrected"]
        assert [r["valid"] for r in refined] == [r["valid"] for r in previous]
        changes = [abs(a["estimate_m"] - b["estimate_m"])
                   for a, b in zip(previous, refined) if a["valid"] and b["valid"]]
        step_checks[scene] = dict(valid_mask_equal=True, maximum_depth_change_m=max(changes))

    write_table(OUTPUT / "ablation.csv", stats)
    write_json(OUTPUT / "checks.json",
               dict(algebra=algebra_check(), elapsed_interval=interval_check(),
                    integration_step_2ms_vs_1ms=step_checks))
    fig, axes = plt.subplots(3, 2, figsize=(10, 7.5), sharex=True, layout="constrained")
    for (depth, error), scene in zip(axes, SCENES):
        baseline = traces[scene, "old"]
        t = [r["time_s"] for r in baseline]
        reference = np.array([r["z_m"] for r in baseline])
        depth.plot(t, reference, color="black", label="Эталон")
        for variant, label, color in (("old", "Прежний исходный", "#ae5a26"),
                                      ("corrected", "Исправленный исходный", "#166d83")):
            z = np.array([r["estimate_m"] for r in traces[scene, variant]])
            depth.plot(t, z, color=color, label=label, linewidth=1.2)
            error.plot(t, z-reference, color=color, linewidth=1.2)
        depth.set_yscale("log")
        error.set_yscale("symlog", linthresh=1)
        depth.set_ylabel(f"{scene}\nГлубина, м")
        error.set_ylabel("Ошибка, м")
        error.axhline(0, color=".5", linewidth=.7)
        for ax in (depth, error):
            ax.grid(alpha=.2)
    axes[0, 0].legend(fontsize=8, frameon=False)
    axes[-1, 0].set_xlabel("Время, с")
    axes[-1, 1].set_xlabel("Время, с")
    fig.suptitle("Разметка · контроль без отключения фона")
    fig.savefig(OUTPUT / "original_before_after.png", dpi=150)
    plt.close(fig)
    print("Algebra, elapsed timing, return-from-gap and integration-step checks passed.")
    print(OUTPUT)


if __name__ == "__main__":
    main()
