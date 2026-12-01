"""Generate plots and a readable summary of the final replay."""
import argparse
from collections import defaultdict
import csv
from itertools import combinations
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

LABELS = {
    "original": ("Исходный метод", "#c45a18", ":"),
    "forecast": ("Исходный с прогнозом", "#73478e", "--"),
    "history": ("Метод с историей", "#08634e", "-"),
}
MODES = {
    "annotated": "Разметка",
    "rgb": "RGB, скорость из разметки",
    "rgb_velocity": "RGB, оценка скорости перед паузой",
}


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def plot(rows, name, mode, start, directory):
    fig, axes = plt.subplots(2, 1, figsize=(10, 5.7), sharex=True, layout="constrained")
    current = [r for r in rows if r["scene"] == name and r["input"] == mode and float(r["gap_s"]) == 2.]
    ref = [r for r in current if r["method"] == "history"]
    t = np.array([float(r["time_s"]) for r in ref])
    target = np.array([float(r["reference_m"]) for r in ref])
    axes[0].plot(t, target, color="#242424", label="Эталон", lw=1.6)
    for method, (title, color, style) in LABELS.items():
        estimates = np.array([float(r["estimate_m"]) for r in current if r["method"] == method])
        axes[0].plot(t, estimates, label=title, color=color, ls=style, lw=1.4)
        axes[1].plot(t, estimates - target, color=color, ls=style, lw=1.4)
    axes[0].set_ylabel("Глубина, м")
    axes[0].set_yscale("log")
    axes[1].set_yscale("symlog", linthresh=1)
    axes[1].set_ylabel("Ошибка, м")
    axes[1].set_xlabel("Время от начала клипа, с")
    for ax in axes:
        ax.axvspan(start, start + 2, alpha=.12, color="#4d6c95")
        ax.grid(alpha=.22)
    axes[1].axhline(0, color="0.35", lw=.65)
    axes[0].legend(frameon=False, loc="best", ncols=2)
    fig.suptitle(f"{name} · {MODES[mode]}")
    fig.savefig(directory / f"{name}_{mode}.png", dpi=150)
    plt.close(fig)


def number(x):
    return f"{x:.2f}".replace(".", ",")


def pooled(rows):
    n = sum(int(r["scored"]) for r in rows)
    estimates = sum(int(r["estimates"]) for r in rows)
    all_frames = sum(int(r["frames"]) for r in rows)
    err = f"{number(sum(float(r['abs_sum_m']) for r in rows) / n)} / " \
          f"{number(math.sqrt(sum(float(r['square_sum_m2']) for r in rows) / n))}" if n else "—"
    return f"{err} · {estimates}/{all_frames}"


def paired_results(path, trace):
    pairs = defaultdict(dict)
    for r in trace:
        key = (r["scene"], r["input"], r["gap_s"], r["phase"], r["frame"])
        est, truth = float(r["estimate_m"]), float(r["reference_m"])
        if math.isfinite(est) and math.isfinite(truth):
            pairs[key][r["method"]] = abs(est - truth)
    groups = defaultdict(list)
    for (scene, mode, gap, phase, _), available in pairs.items():
        for a, b in combinations(LABELS, 2):
            if a in available and b in available:
                groups[(scene, mode, gap, phase, a, b)].append((available[a], available[b]))
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        output = csv.writer(stream)
        output.writerow(("scene", "input", "gap_s", "phase", "method_a", "method_b", "common_frames",
                         "mae_a_m", "mae_b_m", "rmse_a_m", "rmse_b_m"))
        for key, errors in sorted(groups.items()):
            measures = np.array(errors)
            output.writerow((*key, len(measures), *measures.mean(axis=0),
                             *np.sqrt((measures**2).mean(axis=0))))


def generate(path):
    metrics = read(path / "metrics.csv")
    trace = read(path / "trace.csv")
    config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    profile = json.loads((path / "profile.json").read_text(encoding="utf-8"))
    paired_results(path / "common_frames.csv", trace)
    report = [
        "# Сравнение наблюдателей на Virtual KITTI 2", "",
        "Одна камера в варианте clone, три клипа и три длительности паузы. "
        "Пауза начинается на 3,5 с. Внутри неё фоновые измерения отключены, после неё фон снова доступен. "
        "В режимах «Разметка» и «RGB, скорость из разметки» скорость цели берётся из разметки на всём клипе. "
        "В режиме «RGB, оценка скорости» только в паузе все три метода получают постоянную "
        "скорость, оценённую по трёхсекундному окну до отключения.", "",
        "В каждом режиме совпадают кадры, маски, координаты, глубина фоновой опоры "
        "в неизвестном масштабе и входные скорости. Метод с историей дополнительно использует "
        "начальную калибровку масштаба по первым 11 положениям камеры из разметки и "
        "один метрический вход при неудачной инициализации в RGB. Входы и формулы описаны в "
        "[инструкции](../../FINAL_BENCHMARK.md).", "",
        "## Ошибки и доля ответов", "",
        "Ячейка содержит **MAE / RMSE в метрах · ответы / все кадры**. "
        "Ошибки считаются по кадрам с оценкой и эталонной глубиной. "
        "Метрики объединены по кадрам трёх клипов. "
        "Пары методов на одних и тех же кадрах приведены в [отдельной таблице](common_frames.csv).", "",
        "| Вход | Пауза, с | Участок | Исходный | Исходный с прогнозом | Метод с историей |",
        "|---|---:|---|---:|---:|---:|",
    ]
    if config.get("observer_input_timing") == "elapsed_linear":
        report[2:2] = [
            "Исходный метод проверен по статье. Наблюдатель интегрируется по уже "
            "прошедшему интервалу до выдачи глубины текущего кадра. "
            "Коэффициенты k = alpha = 50 взяты из раздела VI. "
            "Координаты, времена готовности, скорость цели и метод с историей "
            "совпадают с предыдущим сравнением. [Разбор исправления](../../A0_AUDIT.md).", "",
        ]
    for mode in MODES:
        for duration in config["gap_durations_s"]:
            for phase, label in (("gap", "В паузе"), ("return", "После возврата")):
                pool = [r for r in metrics if r["input"] == mode
                        and float(r["gap_s"]) == duration and r["phase"] == phase]
                cells = [pooled([r for r in pool if r["method"] == method]) for method in LABELS]
                report.append("| " + " | ".join([MODES[mode], f"{duration:g}".replace(".", ","), label, *cells]) + " |")
    report.extend(["", "## Графики для паузы 2 с", ""])
    for name in dict.fromkeys(r["scene"] for r in trace):
        links = []
        for mode, title in MODES.items():
            plot(trace, name, mode, config["gap_at_s"], path)
            links.append(f"[{title}]({name}_{mode}.png)")
        report.append(f"- {name} · " + " · ".join(links))
    if all("cuda_peak_mib" in item for item in profile.values()):
        report.extend(["", "## Время и память", "",
                       "На одной машине последовательно исполнялись подготовка RGB, обработка "
                       "видимого фона для четырёх вариантов паузы и все сравнения на данном клипе. "
                       "Пик CUDA измерен allocator'ом PyTorch. RSS включает процесс и модели.",
                       "", "| Клип | Весь прогон, с | RGB-вход, с | Пик RSS, МиБ | Пик CUDA, МиБ |",
                       "|---|---:|---:|---:|---:|"])
        for name, row in profile.items():
            cells = [name, *(number(row[key]) for key in ("seconds", "rgb_frontend_s", "peak_rss_mib", "cuda_peak_mib"))]
            report.append("| " + " | ".join(cells) + " |")
    report.extend(["", "[Покадровые оценки](trace.csv) · [Все метрики](metrics.csv) · [Профиль](profile.json)", ""])
    (path / "SUMMARY.md").write_text("\n".join(report), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    generate(parser.parse_args().results)
