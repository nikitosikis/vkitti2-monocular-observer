"""Run one observer variant on a common table of measurements."""
import argparse
import csv
import json
import math
from pathlib import Path
import sys
import threading
from time import perf_counter

import numpy as np
import psutil

# The workspace uses the existing implementation. The standalone GitHub
# snapshot contains the three original modules this experiment imports.
HERE = Path(__file__).resolve().parent
if not (HERE/'experiments').is_dir():
    sys.path.insert(0, str(HERE.parent))
from experiments.background_loss.observer import (BackgroundLossObserver, Frame,
    LastA0Bridge, VisibilityAwareRise, unavailable)


METHODS = {
    'original': 'Исходный метод',
    'forecast': 'Исходный метод с прогнозом',
    'history': 'Метод с историей',
}
HISTORY_METHODS = {
    'history': 'История с RISE',
    'history_direct': 'История с прямыми координатами',
}


class Profile:
    """Count wall time and sample process RSS, including native arrays."""
    def __enter__(self):
        self.process = psutil.Process()
        self.initial = self.peak = self.process.memory_info().rss
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.sample, daemon=True)
        self.thread.start()
        self.start = perf_counter()
        return self

    def sample(self):
        while not self.stop.wait(.005):
            self.peak = max(self.peak, self.process.memory_info().rss)

    def __exit__(self, *_exc):
        self.seconds = perf_counter()-self.start
        self.peak = max(self.peak, self.process.memory_info().rss)
        self.stop.set()
        self.thread.join()

    def report(self):
        return dict(seconds=self.seconds, initial_rss_mib=self.initial/2**20,
                    peak_rss_mib=self.peak/2**20, rss_interval_s=.005)


def run(data, method, mode, gap_s, cfg, *, fit_trace=False):
    fps = cfg['fps']
    stride = round(1/(fps*cfg['integration_step_s']))
    dt = 1/(fps*stride)
    measured = data[mode]
    sigma = cfg['tracker_sigma_px'] if mode == 'rgb' else 0
    focus = data['k'][0, :2]
    use_history = method in HISTORY_METHODS
    use_rise = method != 'history_direct'
    # Старые конфигурации воспроизводят опубликованный прежний цикл.
    # Исправленная конфигурация выдаёт глубину после интегрирования по
    # уже прошедшему интервалу между предыдущим и текущим кадрами.
    input_timing = cfg.get('observer_input_timing', 'forward_extrapolation')
    if input_timing not in ('forward_extrapolation', 'elapsed_linear'):
        raise ValueError(f'Unknown observer_input_timing: {input_timing}')
    elapsed_input = input_timing == 'elapsed_linear' and not use_history
    aid = (BackgroundLossObserver(cfg['integral_memory'], cfg['velocity_fit'], focus, sigma)
           if use_history else LastA0Bridge() if method == 'forecast' else None)
    gap_start = round(cfg['gap_at_s']*fps)
    gap_end = gap_start + round(gap_s*fps)
    rise = None
    output = []
    for i, pixels in enumerate(measured):
        start = perf_counter()
        t = i/fps
        masked = bool(gap_s and gap_start <= i < gap_end)
        bg_available = not masked and np.isfinite(pixels[1]).all()
        target_available = np.isfinite(pixels[0]).all()
        k = data['k'][i]
        norm_xy = (pixels-k[2:])/k[:2]
        static = None
        if bg_available:
            # The same scaled annotation supplies the primary support Z in
            # both modes. RGB mode only replaces the 2D coordinates.
            static = np.r_[norm_xy[1], 1/(cfg['static_depth_scale']*data['static_z'][i])]
        frame = Frame(t, static, norm_xy[0], data['omega'][i], data['target_velocity'][i])
        memory_input = None
        previous_fit = aid.memory.last_fit if fit_trace and use_history else None
        if not target_available:
            # The predictor can carry its orientation and position forward
            # without a ray. This frame has no reportable depth estimate.
            rise = None
            if aid is not None:
                aid.bridge.advance(frame)
            if use_history:
                aid.background_was_visible = False
            answer = unavailable('target_point_missing')
        else:
            if use_rise:
                if rise is None:
                    rise = VisibilityAwareRise(frame, cfg['gains'], cfg['initial_g'], cfg['max_condition'])
                else:
                    rise.bind(frame)
                    if elapsed_input:
                        rise.advance_elapsed(dt)
            if use_history:
                # When the background is missing, update only needs the
                # target ray and motion inputs to advance the same predictor.
                if static is not None:
                    memory_input = (rise.state[:5].copy() if use_rise else
                                    np.concatenate((static, frame.target_xy)))
                answer = aid.update(frame, memory_input)
            else:
                answer = rise.recover()
                if method == 'forecast':
                    answer = aid.update(frame, answer)
            if use_rise and not elapsed_input and i+1 < len(measured):
                for substep in range(stride):
                    rise.advance(t+substep*dt, dt)
        z = float(data['target_z'][i])
        valid = bool(answer['valid'])
        error = answer['depth_est_m']-z if valid and np.isfinite(z) else math.nan
        row = dict(frame=int(data['frames'][i]), time_s=t, phase=('control' if not gap_s else
            'before' if i < gap_start else 'gap' if masked else 'return'),
            z_m=z, estimate_m=answer['depth_est_m'], error_m=error, valid=valid,
            annotated_target_visible=bool(np.isfinite(z)), target_input=bool(target_available),
            background_input=bool(bg_available), forced_gap=masked, mode=answer.get('mode',''),
            invalid_reason=answer.get('invalid_reason',''), fit_reason=answer.get('fit_reason',''),
            update_reason=answer.get('update_reason',''), parameters_updated=bool(answer.get('parameters_updated', False)),
            scale=answer.get('scale_est_ds', math.nan), condition=answer.get('matrix_condition_est', answer.get('design_condition',math.nan)),
            column_sine=answer.get('column_sine_est',math.nan), prediction_age_s=answer.get('prediction_age_s',math.nan),
            frame_compute_ms=(perf_counter()-start)*1000)
        if fit_trace and use_history:
            fit = aid.memory.last_fit
            attempted = bool(fit and fit is not previous_fit)
            row.update(fit_attempted=attempted, attempted_fit_reason=fit['fit_reason'] if attempted else '',
                       candidate_scale_s=fit.get('candidate_scale_s',math.nan) if attempted else math.nan,
                       candidate_min_z_m=fit.get('candidate_min_z_m',math.nan) if attempted else math.nan,
                       fit_condition=fit.get('design_condition',math.nan) if attempted else math.nan,
                       fit_scale_sensitivity=fit.get('scale_relative_sensitivity',math.nan) if attempted else math.nan,
                       fit_depth_sensitivity=fit.get('depth_relative_sensitivity',math.nan) if attempted else math.nan,
                       fit_residual=fit.get('integral_fit_residual',math.nan) if attempted else math.nan,
                       filter_target_delta_px=(float(np.linalg.norm((memory_input[3:]-norm_xy[0])*k[:2]))
                                               if memory_input is not None else math.nan),
                       last_capture_s=aid.bridge.captured_at)
        output.append(row)
    return output


def write_csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs',type=Path)
    parser.add_argument('config',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('method',choices=tuple(METHODS)+('history_direct',))
    parser.add_argument('mode',choices=['annotated','rgb'])
    parser.add_argument('gap',type=float)
    parser.add_argument('--fit-trace',action='store_true')
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text(encoding='utf-8'))
    with np.load(args.inputs) as archive:
        data = dict(archive)
    with Profile() as profile:
        rows = run(data,args.method,args.mode,args.gap,cfg,fit_trace=args.fit_trace)
    write_csv(args.output,rows)
    args.output.with_suffix('.json').write_text(json.dumps(profile.report(),indent=2)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
