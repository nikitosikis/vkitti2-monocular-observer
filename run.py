"""Prepare common inputs, benchmark three observers, and render the results."""
import argparse
from collections import Counter
import csv
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
import cv2
import numpy as np

from dataset import Sequence, pick_anchors
from observer_run import METHODS, Profile, write_csv
from tracker import track

HERE = Path(__file__).resolve().parent
MODE_NAMES = {'annotated': 'Координаты из разметки', 'rgb': 'Координаты из RGB'}


def save_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def video(seq, a, rgb, output, cfg):
    import shutil
    h, w = seq.rgb(a.frames[0]).shape[:2]
    # OpenCV's mp4v is a fallback. Standard H.264 is used where FFmpeg exists.
    ffmpeg = shutil.which('ffmpeg')
    # Some OpenCV Windows builds cannot open paths containing Cyrillic.
    with TemporaryDirectory(prefix='vkitti2-') as tmp:
        staged = Path(tmp)/'tracking.mp4'
        write_video(seq,a,rgb,staged,cfg,w,h)
        if ffmpeg:
            subprocess.run([ffmpeg,'-v','error','-y','-i',str(staged),'-c:v','libx264','-pix_fmt','yuv420p',
                            '-movflags','+faststart',str(output)],check=True)
        else:
            shutil.copyfile(staged,output)


def write_video(seq, a, rgb, output, cfg, w, h):
    fps = cfg['fps']
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, 2*h))
    if not writer.isOpened():
        raise OSError('OpenCV could not open the MP4 writer')
    try:
        for i, frame_id in enumerate(a.frames):
            original = seq.rgb(frame_id)
            panels = []
            mask = (seq.mask(frame_id) == a.vehicle+1).astype(np.uint8)
            contour, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            hidden = cfg['gap_at_s'] <= i/fps < cfg['gap_at_s']+max(cfg['gap_durations_s'])
            for name, points in [('ANNOTATED', a.pixels[i]), ('RGB TRACKER', rgb[i])]:
                panel = original.copy()
                cv2.drawContours(panel,contour,-1,(60,210,240),1)
                cv2.rectangle(panel,(0,0),(w,37),(22,22,22),-1)
                label = f'BACKGROUND OFF / {max(cfg["gap_durations_s"]):g} s' if hidden else 'BACKGROUND ON'
                t = i/fps
                cv2.putText(panel, f'{name}   {seq.id}   frame {frame_id:04d}   {t:.1f} s   {label}',
                            (13,25),cv2.FONT_HERSHEY_SIMPLEX,.64,(245,245,245),1,cv2.LINE_AA)
                for j, point in enumerate(points):
                    verified = a.target_visible[i] if j == 0 else a.static_visible[i,j-1]
                    if not np.isfinite(point).all() or (name == 'ANNOTATED' and not verified):
                        continue
                    xy = tuple(np.rint(point).astype(int))
                    color = (70,220,255) if j == 0 else (190,190,190) if hidden else (60,245,90) if j == 1 else (255,190,55)
                    cv2.circle(panel,xy,7 if j <= 1 else 5,(20,20,20),3,cv2.LINE_AA)
                    cv2.circle(panel,xy,6 if j <= 1 else 4,color,2,cv2.LINE_AA)
                    tag = 'TARGET' if j == 0 else 'SUPPORT' if j == 1 else str(j)
                    origin = (max(2,min(xy[0]+10,w-75)),max(49,xy[1]-7))
                    cv2.putText(panel,tag,origin,cv2.FONT_HERSHEY_SIMPLEX,.43,(0,0,0),3,cv2.LINE_AA)
                    cv2.putText(panel,tag,origin,cv2.FONT_HERSHEY_SIMPLEX,.43,color,1,cv2.LINE_AA)
                panels.append(panel)
            writer.write(np.vstack(panels))
    finally:
        writer.release()


def summarize(path, scene, mode, method, gap, fps, *, method_label=None):
    with path.open(encoding='utf-8',newline='') as stream:
        rows = list(csv.DictReader(stream))
    profile = json.loads(path.with_suffix('.json').read_text(encoding='utf-8'))
    def stats(group, name):
        eligible = [r for r in group if r['annotated_target_visible']=='True']
        good = [r for r in eligible if r['valid']=='True']
        errors = [float(r['error_m']) for r in good]
        return dict(scene=scene, coordinates=mode, method=method_label or METHODS[method], gap_s=gap, phase=name,
                    frames=len(group), reference_frames=len(eligible), estimates=len(good),
                    answer_fraction=len(good)/len(eligible) if eligible else None,
                    all_frame_answer_fraction=sum(r['valid']=='True' for r in group)/len(group),
                    mae_m=float(np.mean(np.abs(errors))) if errors else None,
                    rmse_m=float(np.sqrt(np.mean(np.square(errors)))) if errors else None,
                    max_abs_error_m=float(np.max(np.abs(errors))) if errors else None,
                    observer_seconds=profile['seconds'] if name=='all' else None,
                    observer_fps=len(group)/profile['seconds'] if name=='all' else None,
                    base_rss_mib=profile['initial_rss_mib'] if name=='all' else None,
                    peak_rss_mib=profile['peak_rss_mib'] if name=='all' else None,
                    return_first_answer_s=None, return_first_measurement_s=None,
                    failures='; '.join(f'{reason}:{n}' for reason,n in Counter(r['invalid_reason'] for r in eligible if r['valid']=='False').most_common()))
    summary = [stats(rows,'all')]
    if gap:
        for block in ('before','gap','return'):
            group = [r for r in rows if r['phase']==block]
            item = stats(group, block)
            if block == 'return':
                for key, predicate in [('return_first_answer_s',lambda r:r['valid']=='True'),
                        ('return_first_measurement_s',lambda r:r['valid']=='True' and r['mode'] in ('a0_measurement','history_measurement'))]:
                    item[key] = next((i/fps for i,r in enumerate(group) if predicate(r)),None)
            summary.append(item)
    return rows, summary


def plot(data, cases, output, mode, cfg):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors = ['#d46a1c','#7a51a0','#178a63']
    fig, axes = plt.subplots(2, len(cases), figsize=(14,6.2), sharex=True, constrained_layout=True, squeeze=False)
    for j, (gap, methods) in enumerate(cases.items()):
        t = np.arange(len(data['frames']))/cfg['fps']
        for i, ax in enumerate(axes[:,j]):
            ax.plot(t,data['target_z'],color='black',lw=1.7,label='Эталон',zorder=5)
            for color, (method, rows) in zip(colors,methods.items()):
                # On visible frames the forecast variant repeats the original
                # exactly. Show its color only when extrapolation is active.
                z = [float(r['estimate_m']) if r['valid']=='True' and
                     (method != 'forecast' or r['mode']=='cv_prediction') else np.nan for r in rows]
                ax.plot(t,z,'.-',lw=.75,ms=2,color=color,label=METHODS[method])
            if gap:
                ax.axvspan(cfg['gap_at_s'],cfg['gap_at_s']+gap,color='#53657a',alpha=.15)
            ax.grid(alpha=.24)
            if i == 0:
                ax.set_yscale('log')
                ax.set_title(f'Пауза {gap:g} с' if gap else 'Без отключения')
            else:
                lo,hi = np.nanmin(data['target_z']),np.nanmax(data['target_z'])
                margin = max(.2*(hi-lo), 1)
                ax.set_ylim(lo-margin,hi+margin)
                ax.set_xlabel('Время, с')
            if j == 0:
                ax.set_ylabel('Z, м' + (' (лог.)' if i == 0 else ' (увеличение)'))
    handles, labels = axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside lower center',ncol=4)
    fig.suptitle(MODE_NAMES[mode])
    fig.savefig(output,dpi=150)
    plt.close(fig)


def single(scene, root, output, cfg_path, cfg):
    print(f'{scene}: selecting one target and static support', flush=True)
    seq = Sequence(root,scene,cfg['camera'])
    output.mkdir(parents=True,exist_ok=True)
    with Profile() as prep_profile:
        anchors = pick_anchors(seq,cfg)
    annotated = anchors.pixels.copy()
    annotated[~anchors.target_visible,0] = np.nan
    annotated[:,1:][~anchors.static_visible] = np.nan
    write_inputs = dict(frames=anchors.frames,k=anchors.k,omega=anchors.omega,
                        target_velocity=anchors.target_velocity,static_z=anchors.axial[:,1],
                        target_z=np.where(anchors.target_visible,anchors.target_raster_z,np.nan),
                        target_geometric_z=anchors.axial[:,0],
                        target_world_for_diagnostics=anchors.target_world,
                        camera_velocity_for_diagnostics=anchors.camera_velocity)
    np.savez_compressed(output/'reference.npz',annotated=annotated,**write_inputs)
    print(f'{scene}: target {anchors.vehicle}, frames {anchors.frames[0]}–{anchors.frames[-1]}, annotated pass',flush=True)
    metrics = []
    for mode in ['annotated','rgb']:
        if mode == 'rgb':
            with Profile() as tracker_profile:
                tracked, fb, timings, reacquired = track(seq,anchors,cfg['lk_roundtrip_max_px'])
            np.savez_compressed(output/'measurements.npz',annotated=annotated,rgb=tracked,roundtrip_px=fb,reacquired=reacquired,**write_inputs)
            track_info = []
            for j, (ref, estimates) in enumerate(zip(annotated.transpose(1,0,2),tracked.transpose(1,0,2))):
                valid = np.isfinite(ref[:,0]) & np.isfinite(estimates[:,0])
                errors = np.linalg.norm(ref[valid]-estimates[valid],axis=1)
                track_info.append(dict(point=j,frames=int(np.isfinite(estimates[:,0]).sum()),
                    jointly_visible_frames=int(valid.sum()), reacquisitions=int(reacquired[:,j].sum()), mae_px=float(errors.mean()) if len(errors) else None,
                    max_px=float(errors.max()) if len(errors) else None))
            # Mask and reference 2D coordinates enter this evaluation only.
            # A surviving LK point can still drift onto another surface.
            hits = []
            for frame, point in zip(anchors.frames,tracked[:,0]):
                if np.isfinite(point).all():
                    mask = seq.mask(frame)
                    x,y = np.rint(point).astype(int)
                    hits.append(bool(0 <= y < mask.shape[0] and 0 <= x < mask.shape[1]
                                     and mask[y,x] == anchors.vehicle+1))
            save_json(output/'inputs_summary.json',dict(scene=scene,camera=cfg['camera'],track_id=anchors.vehicle,
                start_frame=int(anchors.frames[0]),end_frame=int(anchors.frames[-1]),
                annotated_target_frames=int(anchors.target_visible.sum()),target_range_m=[float(np.nanmin(write_inputs['target_z'])),float(np.nanmax(write_inputs['target_z']))],
                validation=anchors.checks,input_prepare=prep_profile.report(),rgb_pipeline=tracker_profile.report(),
                lk_seconds=sum(timings)/1000,lk_mean_per_frame_ms=float(np.mean(timings)),tracks=track_info,
                tracked_target_on_instance_frames=sum(hits),
                runtime=dict(os=platform.platform(),cpu=platform.processor(),python=platform.python_version(),numpy=np.__version__,opencv=cv2.__version__)))
            points = []
            for i, frame in enumerate(anchors.frames):
                for j in range(tracked.shape[1]):
                    points.append(dict(frame=int(frame),point=j,annotated_u=annotated[i,j,0],annotated_v=annotated[i,j,1],
                        rgb_u=tracked[i,j,0],rgb_v=tracked[i,j,1],lk_roundtrip_px=fb[i,j],rgb_reacquired=reacquired[i,j],geometric_z_m=anchors.axial[i,j]))
            write_csv(output/'points.csv',points)
            video(seq,anchors,tracked,output/'tracking.mp4',cfg)
            print(f'{scene}: RGB pass, target {track_info[0]["frames"]}/{len(anchors.frames)} frames, support {track_info[1]["frames"]}/{len(anchors.frames)}',flush=True)
        cases = {}
        for gap in [0,*cfg['gap_durations_s']]:
            cases[gap] = {}
            for method in METHODS:
                path = output/f'{mode}_{gap:g}s_{method}.csv'
                inputs = output/('reference.npz' if mode == 'annotated' else 'measurements.npz')
                subprocess.run([sys.executable,'-B',str(HERE/'observer_run.py'),str(inputs),str(cfg_path),str(path),method,mode,str(gap)],check=True)
                rows, group = summarize(path,scene,mode,method,gap,cfg['fps'])
                cases[gap][method] = rows
                metrics.extend(group)
        plot(write_inputs,cases,output/f'depth_{mode}.png',mode,cfg)
    write_csv(output/'metrics.csv',metrics)
    return metrics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=HERE/'data')
    p.add_argument('--output',type=Path,default=HERE/'results')
    p.add_argument('--config',type=Path,default=HERE/'config.json')
    p.add_argument('--scenes',nargs='+',default=['Scene02'])
    args = p.parse_args()
    cv2.setNumThreads(1)
    cfg = json.loads(args.config.read_text(encoding='utf-8'))
    args.output.mkdir(parents=True,exist_ok=True)
    save_json(args.output/'config_used.json',cfg)
    metrics = []
    for scene in args.scenes:
        metrics.extend(single(scene,args.data,args.output/scene,args.config,cfg))
    write_csv(args.output/'metrics.csv',metrics)


if __name__ == '__main__':
    main()
