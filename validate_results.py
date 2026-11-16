"""Verify the saved comparison independently of the estimator code."""
import argparse
import csv
import json
import math
from pathlib import Path
import numpy as np


def read(path):
    with path.open(encoding='utf-8',newline='') as stream:
        return list(csv.DictReader(stream))


METHODS = {'original':'Исходный метод', 'forecast':'Исходный метод с прогнозом', 'history':'Метод с историей'}


def validate(root, scenes):
    cfg = json.loads((root/'config_used.json').read_text(encoding='utf-8'))
    count = 0
    for scene in scenes:
        folder = root/scene
        stats = {(r['coordinates'], float(r['gap_s']),r['method'],r['phase']):r for r in read(folder/'metrics.csv')}
        with np.load(folder/'measurements.npz') as measurements:
            target = measurements['target_z']
            frames = measurements['frames']
            np.testing.assert_allclose(np.round(target[np.isfinite(target)]*100),target[np.isfinite(target)]*100,atol=1e-9)
            np.testing.assert_allclose(measurements['annotated'][0],measurements['rgb'][0],atol=.001)
        gap_start = round(cfg['gap_at_s']*cfg['fps'])
        for mode in ('annotated','rgb'):
            controls = {}
            for gap in (0,*cfg['gap_durations_s']):
                solution = {m:read(folder/f'{mode}_{gap:g}s_{m}.csv') for m in METHODS}
                ref = solution['original']
                assert len(ref)==len(frames)==cfg['clip_frames']
                assert len([r for r in ref if r['forced_gap']=='True'])==round(gap*cfg['fps'])
                assert all(r['background_input']=='False' for r in ref if r['forced_gap']=='True')
                assert all(r['valid']=='False' for r in ref if r['forced_gap']=='True')
                for a,b in zip(ref,solution['forecast'],strict=True):
                    if a['background_input']=='True' and a['target_input']=='True':
                        assert (a['valid'],a['estimate_m'])==(b['valid'],b['estimate_m'])
                for method,rows in solution.items():
                    np.testing.assert_array_equal([int(r['frame']) for r in rows],frames)
                    np.testing.assert_allclose([float(r['z_m']) for r in rows],target,equal_nan=True)
                    assert all(a['target_input']==b['target_input'] and a['background_input']==b['background_input']
                               for a,b in zip(rows,ref,strict=True))
                    prefix=[(r['valid'],r['estimate_m']) for r in rows[:gap_start]]
                    if gap:assert prefix==controls[method]
                    else:controls[method]=prefix
                    for phase in ('all','before','gap','return') if gap else ('all',):
                        rows_phase=[r for r in rows if phase=='all' or r['phase']==phase]
                        eligible=sum(r['annotated_target_visible']=='True' for r in rows_phase)
                        errors=[float(r['estimate_m'])-float(r['z_m']) for r in rows_phase
                                if r['valid']=='True' and r['annotated_target_visible']=='True']
                        row=stats[mode,gap,METHODS[method],phase]
                        assert int(row['frames'])==len(rows_phase) and int(row['estimates'])==len(errors)
                        assert int(row['reference_frames'])==eligible
                        if eligible:
                            assert math.isclose(float(row['answer_fraction']),len(errors)/eligible,abs_tol=1e-12)
                        else:
                            assert row['answer_fraction']==''
                        if errors:
                            assert math.isclose(float(row['mae_m']),np.mean(abs(np.array(errors))),abs_tol=1e-10)
                            assert math.isclose(float(row['rmse_m']),np.sqrt(np.mean(np.square(errors))),abs_tol=1e-10)
                        else:
                            assert row['mae_m']==row['rmse_m']==''
                        count+=1
    return dict(scenes=scenes, independently_checked_metric_rows=count,
                same_inputs_across_methods=True, same_outputs_before_gap=True,
                correct_gap_frame_counts=True, reference_z_is_raster_centimeters=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,default=Path('results'))
    parser.add_argument('--scenes',nargs='+',default=['Scene02','Scene18','Scene20'])
    args=parser.parse_args()
    validation=validate(args.results,args.scenes)
    encoded=json.dumps(validation,indent=2)+'\n'
    (args.results/'validation.json').write_text(encoded,encoding='utf-8')
    print(encoded,end='')


if __name__=='__main__':
    main()
