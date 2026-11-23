"""Render the final Scene02 tracks against the source RGB frames."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess

import cv2
import numpy as np

from dataset import Sequence
from final_background import image_support


def point(image, xy, color, label):
    if not np.isfinite(xy).all():
        return
    x, y = np.rint(xy).astype(int)
    if 0 <= x < image.shape[1] and 0 <= y < image.shape[0]:
        cv2.circle(image, (x, y), 7, color, 2, cv2.LINE_AA)
        if label:
            width = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, .48, 1)[0][0]
            left = min(x + 10, image.shape[1] - width - 5)
            cv2.putText(image, label, (left, max(y - 9, 14)), cv2.FONT_HERSHEY_SIMPLEX,
                        .48, color, 1, cv2.LINE_AA)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--measurements", type=Path, default=Path("results/Scene02/measurements.npz"))
    parser.add_argument("--features", type=Path, default=Path("results/final/inputs/Scene02.npz"))
    parser.add_argument("--output", type=Path, default=Path("results/final/tracking.mp4"))
    args = parser.parse_args()
    cfg = json.loads(Path("config.json").read_text(encoding="utf-8"))
    fps = cfg["fps"]
    start = round(cfg["gap_at_s"] * fps)
    end = start + round(2 * fps)
    seq = Sequence(args.data, "Scene02", cfg["camera"])
    with np.load(args.features) as archive:
        frames, target = archive["frames"], archive["pixels"]
        background = archive["support_2"]
    with np.load(args.measurements) as archive:
        data = dict(archive)
    if not np.array_equal(frames, data["frames"]):
        raise ValueError("RGB tracks and background measurements refer to different frames")
    cv2.setNumThreads(1)
    cv2.setRNGSeed(1701)
    inlier_tracks = {}
    replay_background, _, _, _ = image_support(seq, data, cfg, start, end, inlier_tracks)
    np.testing.assert_allclose(replay_background, background, equal_nan=True, atol=1e-5)
    h, w = seq.rgb(int(frames[0])).shape[:2]
    padded_h, padded_w = h + h % 2, w + w % 2
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # FFmpeg writes widely playable H.264. OpenCV provides a fallback.
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        writer = subprocess.Popen([ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo",
                                   "-pix_fmt", "bgr24", "-s", f"{padded_w}x{padded_h}", "-r", str(fps),
                                   "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                                   "-movflags", "+faststart", str(args.output.resolve())],
                                  stdin=subprocess.PIPE)
    else:
        writer = cv2.VideoWriter(str(args.output.resolve()), cv2.VideoWriter_fourcc(*"mp4v"),
                                 fps, (padded_w, padded_h))
        if not writer.isOpened():
            raise RuntimeError("Could not open video encoder")
    try:
        for i, frame in enumerate(frames):
            image = seq.rgb(int(frame))
            if i in inlier_tracks:
                # Show a subset of accepted static points to keep the target visible.
                tracks = inlier_tracks[i]
                sample = np.linspace(0, len(tracks) - 1, min(30, len(tracks)), dtype=int)
                for x, y in np.rint(tracks[sample]).astype(int):
                    cv2.circle(image, (x, y), 3, (239, 213, 91), -1, cv2.LINE_AA)
            point(image, target[i], (66, 218, 253), "TARGET")
            point(image, background[i], (86, 255, 118), "STATIC SUPPORT")
            phase = "BACKGROUND OFF" if start <= i < end else "BACKGROUND AVAILABLE"
            title = f"Scene02 | frame {frame} | {phase}"
            width = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, .68, 1)[0][0]
            cv2.rectangle(image, (10, 10), (34+width, 52), (20, 20, 20), -1)
            cv2.putText(image, title, (22, 38),
                        cv2.FONT_HERSHEY_SIMPLEX, .68, (245, 245, 245), 1, cv2.LINE_AA)
            image = cv2.copyMakeBorder(image, 0, padded_h-h, 0, padded_w-w, cv2.BORDER_REPLICATE)
            if ffmpeg:
                writer.stdin.write(image.tobytes())
            else:
                writer.write(image)
    finally:
        if ffmpeg:
            writer.stdin.close()
            status = writer.wait()
            if status:
                raise RuntimeError(f"FFmpeg exited with {status}")
        else:
            writer.release()


if __name__ == "__main__":
    main()
