"""GPU front end for the final benchmark, using pinned external weights."""
import json
import sys
from time import perf_counter

import cv2
import numpy as np


class Frontend:
    def __init__(self, track_source, track_weights, depth_source, depth_weights):
        sys.path[:0] = [str(track_source.resolve()), str(depth_source.resolve())]
        import torch
        from cotracker.predictor import CoTrackerOnlinePredictor
        from safetensors.torch import load_file
        from unidepth.models import UniDepthV2

        if not torch.cuda.is_available():
            raise RuntimeError("The CoTracker3 / UniDepthV2 run requires an NVIDIA GPU.")
        torch.set_float32_matmul_precision("high")
        self.torch = torch
        self.track = CoTrackerOnlinePredictor(checkpoint=str(track_weights.resolve())).cuda().eval()
        depth_config = json.loads((depth_weights / "config.json").read_text(encoding="utf-8"))
        self.depth = UniDepthV2(depth_config)
        self.depth.load_state_dict(load_file(depth_weights / "model.safetensors"), strict=True)
        self.depth = self.depth.cuda().eval()
        self.depth.resolution_level = 4
        torch.cuda.synchronize()

    def observations(self, sequence, data, fps):
        """Return frame-stamped tracks, metric depth, and buffer/compute arrival times."""
        torch = self.torch
        clock = np.arange(len(data["frames"])) / fps
        images = np.stack([cv2.cvtColor(sequence.rgb(int(f)), cv2.COLOR_BGR2RGB) for f in data["frames"]])
        target = data["annotated"][0, 0].copy()
        width = min(768, images.shape[2])
        left = int(np.clip(target[0] - width / 2, 0, images.shape[2] - width))
        video = torch.from_numpy(images[:, :, left:left+width]).permute(0, 3, 1, 2)[None]
        video = video.to("cuda", dtype=torch.float32)
        query = torch.tensor([[[0, target[0] - left, target[1]]]], dtype=torch.float32, device="cuda")
        xy = np.full((len(images), 2), np.nan)
        xy[0] = target
        track_ready = np.zeros(len(images))
        chunk_at = 0.
        first = 1
        with torch.inference_mode():
            self.track(video_chunk=video[:, :1], queries=query, is_first_step=True, add_support_grid=True)
            for begin in range(0, len(images)-self.track.step, self.track.step):
                end = min(len(images), begin + 2 * self.track.step)
                now = perf_counter()
                position, visible = self.track(video_chunk=video[:, begin:end], add_support_grid=True)
                located = position[0, first:end, 0].float().cpu().numpy()
                good = visible[0, first:end, 0].cpu().numpy()
                torch.cuda.synchronize()
                xy[first:end] = np.where(good[:, None], located + [left, 0], np.nan)
                chunk_at = max(clock[end-1], chunk_at) + perf_counter() - now
                track_ready[first:end] = chunk_at
                first = end
        if first != len(images):
            raise RuntimeError("CoTracker did not cover the complete clip.")
        values = np.full(len(images), np.nan)
        depth_ready = clock.copy()
        finished_at = 0.
        height, width = images.shape[1:3]
        with torch.inference_mode():
            for i, pixel in enumerate(xy):
                if not np.isfinite(pixel).all():
                    continue
                x, y = np.rint(pixel).astype(int)
                if not (2 <= x < width - 2 and 2 <= y < height - 2):
                    continue
                now = perf_counter()
                fx, fy, cx, cy = data["k"][i]
                K = torch.tensor([[[fx, 0, cx], [0, fy, cy], [0, 0, 1]]], dtype=torch.float32)
                image = torch.from_numpy(images[i]).permute(2, 0, 1)
                depth = self.depth.infer(image, camera=K)["depth"][0, 0]
                patch = depth[y-2:y+3, x-2:x+3].float().cpu().numpy()
                valid = patch[np.isfinite(patch) & (patch > 0)]
                if len(valid):
                    values[i] = float(np.median(valid))
                finished_at = max(finished_at, clock[i]) + perf_counter() - now
                depth_ready[i] = finished_at
        torch.cuda.synchronize()
        return dict(frames=data["frames"], pixels=xy, depth_m=values, track_ready_s=track_ready,
                    metric_ready_s=np.maximum(track_ready, depth_ready))
