"""Isolate Scene18's frame-interval integration error with cached measurements."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

import numpy as np

from observer_run import Frame, write_csv
from experiments.a0.model import rotation_at
from experiments.scale_memory_noise_fix.integral_memory import IntegralScaleMemory


class AlignedMemory(IntegralScaleMemory):
    """Diagnostic only: use a right-endpoint sample for its own interval."""

    def __init__(self, parameters, focal, sigma, align_rotation, align_displacement):
        super().__init__(parameters, focal, sigma)
        self.align_rotation = align_rotation
        self.align_displacement = align_displacement

    def _integrate(self, measurement):
        dt = measurement.time-self.previous.time
        omega = measurement.omega if self.align_rotation else self.previous.omega
        next_R = rotation_at(omega, dt) @ self.R
        current_world = next_R.T @ measurement.target_velocity
        if self.align_displacement:
            # Velocity at frame i is the displacement i-1 -> i divided by dt,
            # expressed in camera i. Its integral over that interval is dt*v.
            self.V += dt*current_world
        else:
            self.V += dt/2*(self.R.T @ self.previous.target_velocity+current_world)
        self.R = next_R


def audit(data, config, mode, align_rotation, align_displacement):
    """Score only fresh integral fits, excluding the forecast and its capture gate."""
    fps = config['fps']
    sigma = config['tracker_sigma_px'] if mode=='rgb' else 0
    memory = AlignedMemory(config['integral_memory'], data['k'][0,:2], sigma,
                           align_rotation, align_displacement)
    world = data['target_world_for_diagnostics']
    # The accumulated logged increments provide an independent orientation
    # reference for each fit segment. They come from extrinsic matrices.
    absolute_rotations = [np.eye(3)]
    for omega in data['omega'][1:]:
        absolute_rotations.append(rotation_at(omega,1/fps)@absolute_rotations[-1])
    rows = []
    segment_start = None
    integral_start = None
    for i, pixels in enumerate(data[mode]):
        bg_available, target_available = np.isfinite(pixels[[1,0]]).all(axis=1)
        row = dict(frame=int(data['frames'][i]), time_s=i/fps, background=bool(bg_available),
                   target=bool(target_available), state='', fit_reason='', candidate_scale_s=None,
                   candidate_min_z_m=None, sensitivity_scale=None, sensitivity_depth=None, condition=None,
                   angle_error_deg=None, displacement_error_m=None, estimated_z_m=None, error_m=None)
        rows.append(row)
        if not (bg_available and target_available):
            segment_start = integral_start = None
            row['state'] = 'missing_input'
            continue
        if segment_start is None:
            memory.reset()
            segment_start = i
        k = data['k'][i]
        xy = (pixels-k[2:])/k[:2]
        static = np.r_[xy[1], 1/(config['static_depth_scale']*data['static_z'][i])]
        frame = Frame(i/fps, static, xy[0], data['omega'][i], data['target_velocity'][i])
        before = memory.last_fit
        was_empty = memory.reference is None
        answer = memory.update(frame.as_a0(frame.time-segment_start/fps), np.r_[static, xy[0]])
        if was_empty and memory.reference is not None:
            integral_start = i
        row['state'] = answer['update_reason']
        if memory.last_fit and before is not memory.last_fit:
            fit = memory.last_fit
            row.update(fit_reason=fit['fit_reason'],candidate_scale_s=fit.get('candidate_scale_s'),
                       candidate_min_z_m=fit.get('candidate_min_z_m'), condition=fit.get('design_condition'),
                       sensitivity_scale=fit.get('scale_relative_sensitivity'),
                       sensitivity_depth=fit.get('depth_relative_sensitivity'))
        relative = absolute_rotations[i] @ absolute_rotations[segment_start].T
        cosine = (np.trace(memory.R @ relative.T)-1)/2
        row['angle_error_deg'] = math.degrees(math.acos(np.clip(cosine,-1,1)))
        if integral_start is not None:
            # Norms let us compare the magnitude of the net displacement
            # across two coordinate systems related by a rotation.
            row['displacement_error_m'] = float(abs(np.linalg.norm(memory.V)-np.linalg.norm(world[i]-world[integral_start])))
        if answer['parameters_updated'] and answer['valid']:
            row['estimated_z_m'] = answer['depth_est_m']
            row['error_m'] = float(answer['depth_est_m']-data['target_z'][i])
    return rows


def stats(rows, gap_start):
    attempts = [row for row in rows if row['fit_reason']]
    errors = [row['error_m'] for row in rows if row['error_m'] is not None]
    failed = [row for row in attempts if row['fit_reason']=='nonphysical_candidate']
    return dict(fit_attempts=len(attempts), reasons=dict(Counter(row['fit_reason'] for row in attempts)),
                attempts_before_gap=sum(row['time_s']<gap_start for row in attempts),
                accepted_before_gap=sum(row['time_s']<gap_start and row['fit_reason']=='accepted' for row in attempts),
                missing_frames=[row['frame'] for row in rows if row['state']=='missing_input'],
                negative_candidate_scale=sum(row['candidate_scale_s']<=0 for row in failed),
                nonpositive_candidate_depth=sum(row['candidate_min_z_m']<=0 for row in failed),
                max_angular_error_deg=max(row['angle_error_deg'] for row in rows if row['angle_error_deg'] is not None),
                max_distance_norm_error_m=max(row['displacement_error_m'] for row in rows if row['displacement_error_m'] is not None),
                accepted_frames=[row['frame'] for row in rows if row['estimated_z_m'] is not None],
                mae_m=float(np.mean(np.abs(errors))) if errors else None,
                rmse_m=float(np.sqrt(np.mean(np.square(errors)))) if errors else None)


def coordinate_controls(data, config):
    """Change target and background pixels independently on one common mask."""
    shared = np.isfinite(data['annotated'][:,:2]).all(axis=2) & np.isfinite(data['rgb'][:,:2]).all(axis=2)
    results = {}
    for target in ('annotated','rgb'):
        for support in ('annotated','rgb'):
            pixels = data['annotated'].copy()
            pixels[:,0] = data[target][:,0]
            pixels[:,1] = data[support][:,1]
            pixels[:,:2][~shared] = np.nan
            # Use RGB's 0.5 px nominal uncertainty in all four cases. The
            # only change between controls is the source of the pixel rays.
            rows = audit(dict(data,rgb=pixels),config,'rgb',True,True)
            results[f'target_{target}_support_{support}'] = stats(rows,config['gap_at_s'])
    return results


def plot(trace, output, gap_start):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    labels = {'current':'Текущая схема', 'rotation_aligned':'Интервал поворота',
              'displacement_aligned':'Интервал перемещения', 'both_aligned':'Оба интервала'}
    statuses = {'accepted':('Принято','#177d59','o'),
                'nonphysical_candidate':('Нефизичная глубина или масштаб','#bd4b34','x'),
                'ambiguous_candidate':('Высокая чувствительность','#dc971f','^'),
                'history_indistinguishable_from_noise':('Сигнал неотличим от шума','#736598','s')}
    fig, axes = plt.subplots(2,1,figsize=(10.5,4.8),sharex=True,layout='constrained')
    for ax, mode in zip(axes,('annotated','rgb'),strict=True):
        for idx, control in enumerate(labels):
            selected = [row for row in trace if row['coordinates']==mode and row['control']==control]
            for status, (label,color,marker) in statuses.items():
                times = [r['time_s'] for r in selected if r['fit_reason']==status]
                ax.scatter(times,[idx]*len(times),s=24,c=color,marker=marker,label=label if idx==0 else None)
        ax.axvline(gap_start,color='#41536b',ls='--',lw=1)
        for row in selected:
            if row['state']=='missing_input':
                ax.axvspan(row['time_s']-.045,row['time_s']+.045,color='#707a89',alpha=.18)
        ax.set_yticks(range(len(labels)),labels=list(labels.values()))
        ax.set_ylim(3.55,-.55)
        ax.set_xlim(-.1,max(row['time_s'] for row in selected)+.2)
        ax.set_title('Разметка' if mode=='annotated' else 'RGB',loc='left')
        ax.grid(axis='x',alpha=.23)
    axes[-1].set_xlabel('Время от начала клипа, с')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside lower center',ncol=2)
    fig.suptitle('Scene18 · Причины отказа при подгонке глубины')
    fig.savefig(output,dpi=155)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,default=Path('results'))
    args = parser.parse_args()
    out = args.results/'history_comparison'/'Scene18'
    out.mkdir(exist_ok=True,parents=True)
    cfg = json.loads((args.results/'config_used.json').read_text(encoding='utf-8'))
    summary = {}
    controls = {'current': (False,False), 'rotation_aligned': (True,False),
                'displacement_aligned': (False,True), 'both_aligned': (True,True)}
    with np.load(args.results/'Scene18'/'measurements.npz') as data:
        coordinates = coordinate_controls(data,cfg)
        trace = []
        for mode in ('annotated','rgb'):
            summary[mode] = {}
            for control, (angle, distance) in controls.items():
                rows = audit(data,cfg,mode,angle,distance)
                summary[mode][control] = stats(rows,cfg['gap_at_s'])
                trace.extend(dict(coordinates=mode,control=control,**row) for row in rows)
    write_csv(out/'alignment_trace.csv',trace)
    (out/'alignment_summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    (out/'coordinate_controls.json').write_text(json.dumps(coordinates,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    plot(trace,out/'alignment.png',cfg['gap_at_s'])


if __name__ == '__main__':
    main()
