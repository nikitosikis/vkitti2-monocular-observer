"""Recalculate history metrics and confirm parity with the previous benchmark."""
import argparse
import csv
import json
import math
from pathlib import Path
from unittest.mock import patch

import numpy as np

from observer_run import HISTORY_METHODS, run
from compare_history import SCENES


def read(path):
    with path.open(encoding='utf-8',newline='') as stream:
        return list(csv.DictReader(stream))


def verify(root):
    output = root/'history_comparison'
    cfg = json.loads((root/'config_used.json').read_text(encoding='utf-8'))
    tables = {}
    for name in ('metrics','common_frames'):
        tables[name] = {(r['scene'],r['coordinates'],r['method'],float(r['gap_s']),r['phase']):r
                        for r in read(output/f'{name}.csv')}
    matched = 0
    fit_agreement = {}
    checked_rows = 0
    for scene in SCENES:
        folder = output/scene
        for mode in ('annotated','rgb'):
            baseline = {}
            for gap in (0,*cfg['gap_durations_s']):
                cases = {}
                for method, label in HISTORY_METHODS.items():
                    rows = read(folder/f'{mode}_{gap:g}s_{method}.csv')
                    if method=='history':
                        prior = read(root/scene/f'{mode}_{gap:g}s_history.csv')
                        for old,new in zip(prior,rows,strict=True):
                            for key in old.keys()-{'frame_compute_ms'}:
                                assert old[key]==new[key], (scene,mode,gap,key)
                        matched += 1
                    inputs = ('frame','z_m','target_input','background_input','forced_gap')
                    cases[method] = rows
                    assert sum(r['forced_gap']=='True' for r in rows)==round(gap*cfg['fps'])
                    assert all(r['background_input']=='False' for r in rows if r['forced_gap']=='True')
                    prefix = [(r['valid'],r['estimate_m']) for r in rows if float(r['time_s'])<cfg['gap_at_s']]
                    if not gap:baseline[method] = prefix
                    else:assert baseline[method]==prefix
                left,right = cases.values()
                assert all(a[key]==b[key] for a,b in zip(left,right,strict=True) for key in inputs)
                for phase in ('all','before','gap','return') if gap else ('all',):
                    selections = [[r for r in rows if phase=='all' or r['phase']==phase] for rows in cases.values()]
                    eligible = sum(r['annotated_target_visible']=='True' for r in selections[0])
                    errors = [{r['frame']:float(r['estimate_m'])-float(r['z_m']) for r in rows
                               if r['valid']=='True' and r['annotated_target_visible']=='True'} for rows in selections]
                    shared = set(errors[0]).intersection(errors[1])
                    for name, e in zip(HISTORY_METHODS.values(),errors,strict=True):
                        key = scene,mode,name,float(gap),phase
                        standard, paired = (tables[n][key] for n in ('metrics','common_frames'))
                        assert int(standard['estimates'])==len(e)
                        assert int(paired['common_frames'])==len(shared)
                        if eligible:
                            assert math.isclose(float(standard['answer_fraction']),len(e)/eligible)
                        for row, values in ((standard,list(e.values())),(paired,[e[f] for f in shared])):
                            if values:
                                assert math.isclose(float(row['mae_m']),np.mean(np.abs(values)))
                                assert math.isclose(float(row['rmse_m']),np.sqrt(np.mean(np.square(values))))
                            else:
                                assert row['mae_m']==row['rmse_m']==''
                            checked_rows += 1
            if scene=='Scene18':
                observed = read(folder/f'{mode}_0s_history_direct.csv')
                diagnostic = [r for r in read(folder/'alignment_trace.csv')
                              if r['coordinates']==mode and r['control']=='current']
                for current, replay in zip(observed,diagnostic,strict=True):
                    assert current['attempted_fit_reason']==replay['fit_reason']
                fit_agreement[mode] = sum(r['fit_reason']!='' for r in diagnostic)
    # Trap every attempt to instantiate RISE from the direct path and
    # verify that it can still return valid depths from measurements alone.
    with np.load(root/'Scene20'/'measurements.npz') as data, patch('observer_run.VisibilityAwareRise',side_effect=AssertionError):
        assert sum(row['valid'] for row in run(data,'history_direct','annotated',0,cfg))==60
    return dict(previous_history_runs_identical=matched, independently_checked_metric_rows=checked_rows,
                same_inputs_and_masks=True, identical_prefixes=True, scene18_replay_fit_attempts=fit_agreement,
                direct_runs_without_rise=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,default=Path('results'))
    args = parser.parse_args()
    summary = json.dumps(verify(args.results),indent=2)+'\n'
    (args.results/'history_comparison'/'validation.json').write_text(summary,encoding='utf-8')
    print(summary,end='')
