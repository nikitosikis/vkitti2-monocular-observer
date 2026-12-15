"""Графики контрольной серии по тем же строкам, что входят в метрики."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np


def plot(out, trace, threshold):
    scenes = sorted({r["scene"] for r in trace})
    gaps = sorted({r["gap_s"] for r in trace})
    palette = {"rise": "#ae5318", "history": "#00796f", "linear_1s": "#5b54bd",
               "prior": "#b34e17", "no_prior": "#126baf"}
    labels = {"rise": "RISE", "history": "История", "linear_1s": "UniDepth, окно 1 с",
              "prior": "С привязкой к прогнозу", "no_prior": "Без привязки"}
    groups = {}
    for r in trace:
        if r["input"] in ("rgb_velocity", "unidepth") and r["seed"] != "unidepth":
            groups.setdefault((r["scene"], r["gap_s"], r["method"]), []).append(r)

    def format_axis(ax):
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(color="#e0e5e9", linewidth=.7)
        ax.set_axisbelow(True)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))

    with plt.rc_context({"font.size": 10, "axes.titleweight": "bold", "axes.labelcolor": "#334048",
                         "axes.edgecolor": "#89949b", "legend.frameon": False}):
        fig, axes = plt.subplots(1, len(scenes), figsize=(12.6, 4))
        for ax, scene in zip(axes, scenes):
            format_axis(ax)
            rows = groups[scene, max(gaps), "history"]
            x = [r["time_s"] for r in rows]
            ax.plot(x, [r["reference_m"] for r in rows], color="#212a32", lw=2.5, label="Эталон")
            for method, ls in zip(("rise", "history", "linear_1s"), ("--", "-", "-.")):
                rows = groups[scene, max(gaps), method]
                ax.plot(x, [r["estimate_m"] for r in rows], ls, lw=2, color=palette[method],
                        label=labels[method])
            ax.set_title(scene)
            ax.set_xlabel("Время клипа, с")
        axes[0].set_ylabel("Глубина Z, м")
        fig.suptitle("Прогноз в паузе 2 с  •  RGB, скорость цели оценена до паузы", fontweight="bold")
        fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=4, bbox_to_anchor=(.5, .92))
        fig.tight_layout(rect=(0, 0, 1, .84), w_pad=1.6)
        fig.savefig(out / "gap.png", dpi=165)
        plt.close(fig)

        fig, axes = plt.subplots(len(gaps), len(scenes), figsize=(12.6, 8.6), sharex="row")
        for i, gap in enumerate(gaps):
            for j, scene in enumerate(scenes):
                ax = axes[i, j]
                format_axis(ax)
                ax.axhspan(-threshold, threshold, color="#e1f3ea", label=f"Допуск ±{threshold:g} м")
                ax.axhline(0, color="#7d8988", lw=.9)
                for method, ls in (("prior", "-"), ("no_prior", "--")):
                    rows = groups[scene, gap, method]
                    t = np.array([r["time_s"] for r in rows])
                    err = [r["estimate_m"] - r["reference_m"] for r in rows]
                    ax.plot(t-t[0], err, ls, color=palette[method], lw=2, label=labels[method])
                ax.set_xlim(0, t[-1]-t[0])
                # Длительность доступной части записи различна для каждой паузы.
                ax.tick_params(labelbottom=True)
                ax.set_title(f"{scene}   /   пауза {gap:g} с".replace(".", ","), fontsize=11)
                if j == 0:
                    ax.set_ylabel("Ошибка Z, м")
        fig.suptitle("После возврата фона  •  RGB, скорость цели оценена до паузы", fontweight="bold")
        fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=3, bbox_to_anchor=(.5, .958))
        fig.supxlabel("Время от возврата фона, с", fontsize=11)
        fig.tight_layout(rect=(0, .02, 1, .93), h_pad=1.6, w_pad=1.4)
        fig.savefig(out / "recovery.png", dpi=150)
        plt.close(fig)
