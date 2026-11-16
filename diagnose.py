"""Check what happens when integral history uses raw annotated rays.

This is a side calculation. It leaves the three benchmarked methods alone.
The target's reference depth is used only to score the resulting estimates.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np

from observer_run import BackgroundLossObserver, Frame


def diagnostic(data, config):
    history = BackgroundLossObserver(config['integral_memory'],config['velocity_fit'],data['k'][0,:2],0)
    reasons = Counter()
    errors = []
    gaps = 0
    for i, pixels in enumerate(data['annotated']):
        k = data['k'][i]
        normalized = (pixels-k[2:])/k[:2]
        static = None
        if np.isfinite(normalized[1]).all():
            d = config['static_depth_scale']*data['static_z'][i]
            static = np.r_[normalized[1],1/d]
        frame = Frame(i/config['fps'],static,normalized[0],data['omega'][i],data['target_velocity'][i])
        if not np.isfinite(normalized[0]).all():
            gaps += 1
            history.bridge.advance(frame)
            history.background_was_visible = False
            continue
        coordinates = np.r_[static if static is not None else np.full(3,np.nan),normalized[0]]
        answer = history.update(frame,coordinates)
        reasons[answer.get('fit_reason') or answer.get('update_reason') or answer.get('invalid_reason') or answer.get('mode','')] += 1
        if answer['valid'] and np.isfinite(data['target_z'][i]):
            errors.append(answer['depth_est_m']-data['target_z'][i])
    reference_frames = len(data['frames'])-gaps
    return dict(reference_frames=reference_frames,estimates=len(errors),answer_fraction=len(errors)/reference_frames,
                mae_m=float(np.mean(np.abs(errors))) if errors else None,
                rmse_m=float(np.sqrt(np.mean(np.square(errors)))) if errors else None,reasons=dict(reasons))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,default=Path('results'))
    parser.add_argument('--scenes',nargs='+',default=['Scene02','Scene18','Scene20'])
    args = parser.parse_args()
    config = json.loads((args.results/'config_used.json').read_text(encoding='utf-8'))
    output = {}
    for scene in args.scenes:
        folder = args.results/scene
        with np.load(folder/'reference.npz') as data:
            output[scene] = diagnostic(data,config)
    (args.results/'raw_rays_diagnostic.json').write_text(json.dumps(output,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(output,ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
