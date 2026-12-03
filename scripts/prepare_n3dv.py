"""Extracts the frames of an N3DV (DyNeRF) scene for training.

    python scripts/prepare_n3dv.py data/n3dv/flame_steak [data/n3dv/cook_spinach ...]

For every <scene>/camXX.mp4 the first 300 frames are decoded, downsampled 2x with a
Lanczos filter (2704x2028 -> 1352x1014, the resolution DynMF trains and evaluates at)
and written to <scene>/camXX/images/0000.png ... 0299.png.
"""

import os
import re
import subprocess

import numpy as np
from PIL import Image

NUM_FRAMES = 300


def ffmpeg_exe():
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        return "ffmpeg"


def probe_size(video):
    out = subprocess.run([ffmpeg_exe(), "-i", video], capture_output=True, text=True).stderr
    w, h = map(int, re.search(r", (\d{3,5})x(\d{3,5})", out).groups())
    return w, h


def extract(video, out_dir, num_frames=NUM_FRAMES, downsample=2):
    os.makedirs(out_dir, exist_ok=True)
    if len([f for f in os.listdir(out_dir) if f.endswith(".png")]) >= num_frames:
        print(f"  {out_dir}: already extracted")
        return
    w, h = probe_size(video)
    cmd = [ffmpeg_exe(), "-loglevel", "error", "-i", video, "-frames:v", str(num_frames),
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    frame_bytes = w * h * 3
    for idx in range(num_frames):
        buf = proc.stdout.read(frame_bytes)
        if len(buf) < frame_bytes:
            raise RuntimeError(f"{video} has only {idx} frames")
        frame = Image.fromarray(np.frombuffer(buf, np.uint8).reshape(h, w, 3))
        frame = frame.resize((w // downsample, h // downsample), Image.LANCZOS)
        frame.save(os.path.join(out_dir, f"{idx:04d}.png"))
    proc.stdout.close()
    proc.wait()
    print(f"  {out_dir}: {num_frames} frames at {w // downsample}x{h // downsample}")


def _extract(job):
    extract(*job)


if __name__ == "__main__":
    import argparse
    from multiprocessing import Pool

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scenes", nargs="+")
    parser.add_argument("--workers", type=int, default=4, help="videos decoded in parallel")
    args = parser.parse_args()

    jobs = []
    for scene in args.scenes:
        videos = sorted(f for f in os.listdir(scene) if re.fullmatch(r"cam\d+\.mp4", f))
        print(f"{scene}: {len(videos)} videos")
        jobs += [(os.path.join(scene, v), os.path.join(scene, v[:-4], "images")) for v in videos]
    with Pool(args.workers) as pool:
        pool.map(_extract, jobs)
