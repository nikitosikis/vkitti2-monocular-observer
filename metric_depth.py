"""Optional GPU runner for metric (meter-valued) Depth Anything V2."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image

MODEL = 'depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf'
REVISION = 'fd2c22027eaf20374204f14099b8341e1925ad39'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=Path('data'))
    parser.add_argument('--results',type=Path,default=Path('results'))
    parser.add_argument('--scene',default='Scene02')
    parser.add_argument('--device',default='cuda',choices=['cuda','cpu'])
    parser.add_argument('--limit',type=int,help='only this many of the selected frames')
    parser.add_argument('--model-dir',type=Path,help='local copy of the pinned checkpoint for offline inference')
    args = parser.parse_args()
    import torch
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation, __version__ as transformers_version
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA unavailable. Install a CUDA-enabled PyTorch build and enable the GPU runtime.')
    scene_results = args.results/args.scene
    output_name = f'metric_depth_{args.device}' + (f'_{args.limit}frames' if args.limit else '')
    output = scene_results/output_name
    output.mkdir(parents=True,exist_ok=True)
    selection = json.loads((scene_results/'inputs_summary.json').read_text(encoding='utf-8'))
    camera = f'Camera_{selection["camera"]}'
    config = {} if args.model_dir else {'revision':REVISION}
    path = str(args.model_dir) if args.model_dir else MODEL
    processor = AutoImageProcessor.from_pretrained(path, use_fast=False, **config)
    model = AutoModelForDepthEstimation.from_pretrained(path, **config).to(args.device).eval()
    if model.config.depth_estimation_type != 'metric':
        raise ValueError('This comparison requires a checkpoint with metric output')
    if args.device == 'cuda':
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    with np.load(scene_results/'reference.npz') as reference:
        frames = reference['frames'][:args.limit]
        points = reference['annotated'][:args.limit,0]
        truth = reference['target_z'][:args.limit]
    timings = []
    results = []
    for frame, point, z in zip(frames,points,truth):
        file = args.data/args.scene/'clone'/'frames'/'rgb'/camera/f'rgb_{frame:05d}.jpg'
        with Image.open(file) as source:
            image = source.convert('RGB')
        start = perf_counter()
        inputs = processor(images=image,return_tensors='pt').to(args.device)
        with torch.inference_mode():
            outputs = model(**inputs)
            meters = processor.post_process_depth_estimation(outputs,target_sizes=[(image.height,image.width)])[0]['predicted_depth']
        values = meters.float().cpu().numpy()
        if args.device == 'cuda':
            torch.cuda.synchronize()
        timings.append(perf_counter()-start)
        np.save(output/f'depth_{frame:05d}_meters.npy',values)
        if np.isfinite(point).all() and np.isfinite(z):
            x,y = np.rint(point).astype(int)
            estimate = float(values[y,x])
            results.append(dict(frame=int(frame),actual_z_m=float(z),predicted_z_m=estimate,
                                error_m=estimate-float(z)))
    errors = [r['error_m'] for r in results]
    report = dict(model=MODEL,revision=REVISION,local_weights=bool(args.model_dir),
                  device=args.device,torch=torch.__version__,transformers=transformers_version,
                  cuda_gpu=torch.cuda.get_device_name() if args.device=='cuda' else None,
                  peak_cuda_mib=torch.cuda.max_memory_allocated()/2**20 if args.device=='cuda' else None,
                  frames=len(frames),scored_frames=len(errors),mean_latency_ms=float(np.mean(timings))*1000,
                  mae_m=float(np.mean(np.abs(errors))) if errors else None,
                  rmse_m=float(np.sqrt(np.mean(np.square(errors)))) if errors else None, depth=results)
    (output/'metrics.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(f'{len(frames)} frames saved to {output}')


if __name__ == '__main__':
    main()
