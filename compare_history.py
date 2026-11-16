"""Compare the two history inputs using the cached Virtual KITTI measurements."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np

from observer_run import HISTORY_METHODS, write_csv
from run import MODE_NAMES, summarize

HERE = Path(__file__).resolve().parent
SCENES = ('Scene02', 'Scene18', 'Scene20')


def common_frames(rows, scene, mode, gap):
    """Errors on the exact same answered and scorable frames."""
    results = []
    for phase in ('all','before','gap','return') if gap else ('all',):
        errors = {method: {} for method in HISTORY_METHODS}
        for method, samples in rows.items():
            errors[method] = {int(row['frame']): float(row['error_m']) for row in samples
                              if row['valid']=='True' and row['annotated_target_visible']=='True'
                              and (phase=='all' or row['phase']==phase)}
        shared = sorted(set.intersection(*(set(values) for values in errors.values())))
        for method, values in errors.items():
            e = np.array([values[f] for f in shared])
            results.append(dict(scene=scene, coordinates=mode, gap_s=gap, phase=phase, method=HISTORY_METHODS[method],
                                common_frames=len(shared), mae_m=float(np.abs(e).mean()) if len(e) else None,
                                rmse_m=float(np.sqrt((e**2).mean())) if len(e) else None))
    return results


def plot(truth, cases, output, scene, mode, cfg):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors = {'history': '#9d4d00', 'history_direct': '#147860'}
    times = np.arange(len(truth))/cfg['fps']
    fig, axes = plt.subplots(2, 2, figsize=(11,6.8), sharex=True, layout='constrained')
    for ax, (gap, methods) in zip(axes.flat,cases.items(),strict=True):
        ax.plot(times,truth,color='#232324',lw=1.65,label='Эталон')
        if gap:
            ax.axvspan(cfg['gap_at_s'],cfg['gap_at_s']+gap,color='#637589',alpha=.15)
        visible_values = list(truth[np.isfinite(truth)])
        for method, rows in methods.items():
            depth = np.array([float(r['estimate_m']) if r['valid']=='True' else np.nan for r in rows])
            label = HISTORY_METHODS[method]
            ax.plot(times,depth,'.-',lw=1,ms=4,color=colors[method],label=label)
            visible_values.extend(depth[np.isfinite(depth)])
        lo, hi = min(visible_values), max(visible_values)
        pad = max(.05*(hi-lo),.1)
        ax.set_ylim(lo-pad,hi+pad)
        ax.set_title(f'Пауза {gap:g} с' if gap else 'Фон доступен по мере видимости')
        if not any(r['valid']=='True' for rows in methods.values() for r in rows):
            ax.text(.03,.06,'Оба метода пропустили все кадры',transform=ax.transAxes,fontsize=9)
        ax.grid(alpha=.22)
    for ax in axes[-1]:
        ax.set_xlabel('Время, с')
    for ax in axes[:,0]:
        ax.set_ylabel('Z, м')
    handles, labels = axes[0,0].get_legend_handles_labels()
    fig.suptitle(f'{scene} · {MODE_NAMES[mode]}')
    fig.legend(handles, labels, loc='outside lower center', ncol=3)
    fig.savefig(output,dpi=155)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=HERE/'results')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--scenes', nargs='+', default=SCENES)
    args = parser.parse_args()
    root = args.results
    output = args.output or root/'history_comparison'
    cfg_path = root/'config_used.json'
    cfg = json.loads(cfg_path.read_text(encoding='utf-8'))
    metrics, paired_metrics = [], []
    for scene in args.scenes:
        print(scene, flush=True)
        folder = output/scene
        folder.mkdir(parents=True, exist_ok=True)
        measurement_file = root/scene/'measurements.npz'
        with np.load(measurement_file) as data:
            truth = data['target_z']
        for mode in MODE_NAMES:
            cases = {}
            for gap in (0,*cfg['gap_durations_s']):
                cases[gap] = {}
                for method, label in HISTORY_METHODS.items():
                    path = folder/f'{mode}_{gap:g}s_{method}.csv'
                    subprocess.run([sys.executable,'-B',str(HERE/'observer_run.py'),str(measurement_file),
                                    str(cfg_path),str(path),method,mode,str(gap),'--fit-trace'],check=True)
                    rows, summary = summarize(path,scene,mode,method,gap,cfg['fps'],method_label=label)
                    cases[gap][method] = rows
                    metrics.extend(summary)
                paired_metrics.extend(common_frames(cases[gap],scene,mode,gap))
            plot(truth,cases,folder/f'{mode}.png',scene,mode,cfg)
    write_csv(output/'metrics.csv',metrics)
    write_csv(output/'common_frames.csv',paired_metrics)


if __name__ == '__main__':
    main()
