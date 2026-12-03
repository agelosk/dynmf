#
# Renders a trained DynMF model and evaluates it.
#
#   python render.py -m output/dnerf/mutant                   # test views, metrics, FPS and a video
#   python render.py -m output/dnerf/mutant --keep_bases 3    # motion editing: only trajectory 3 moves
#
# Writes <model>/test/ours_<iter>[_<edit>]/{renders,gt}/*.png, a video of a novel-view orbit
# (D-NeRF) or of the test camera (HyperNeRF, N3DV), and <model>/results.json with
#   psnr          PSNR of the whole image, averaged over views
#   psnr_channel  PSNR averaged over the RGB channels and the views
#   ssim          SSIM (11x11 Gaussian window)
#   lpips_vgg / lpips_alex
# computed on the float renders.
#

import json
import os
import time
from argparse import ArgumentParser

import imageio
import numpy as np
import torch
import torchvision
from tqdm import tqdm

from config import ModelParams, get_combined_args
from data import Scene
from gaussians import GaussianModel, render
from utils import psnr, safe_state, ssim


def to_uint8(image):
    return (image.clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy()


@torch.no_grad()
def measure_fps(cameras, gaussians, background, basis_mask, repeats=3):
    for cam in cameras[:10]:
        render(cam, gaussians, background, basis_mask=basis_mask)
    torch.cuda.synchronize()
    start = time.time()
    for _ in range(repeats):
        for cam in cameras:
            render(cam, gaussians, background, basis_mask=basis_mask)
    torch.cuda.synchronize()
    return repeats * len(cameras) / (time.time() - start)


@torch.no_grad()
def render_set(out_dir, cameras, gaussians, background, basis_mask, lpips_models):
    os.makedirs(os.path.join(out_dir, "renders"), exist_ok=True)
    frames, per_view = [], {}
    for idx, cam in enumerate(tqdm(cameras, desc=f"Rendering {out_dir}")):
        image = render(cam, gaussians, background, basis_mask=basis_mask)["render"].clamp(0, 1)
        frames.append(to_uint8(image))
        torchvision.utils.save_image(image, os.path.join(out_dir, "renders", f"{idx:05d}.png"))
        gt = cam.get_image()
        if gt is None:
            continue
        gt = gt.clamp(0, 1)
        os.makedirs(os.path.join(out_dir, "gt"), exist_ok=True)
        torchvision.utils.save_image(gt, os.path.join(out_dir, "gt", f"{idx:05d}.png"))
        scores = {"psnr": psnr(image[None], gt[None]).item(),
                  "psnr_channel": psnr(image, gt).mean().item(),
                  "ssim": ssim(image, gt).item()}
        for name, model in lpips_models.items():
            scores[f"lpips_{name}"] = model(image[None] * 2 - 1, gt[None] * 2 - 1).item()
        per_view[cam.image_name] = scores
    return frames, per_view


def main(dataset, args):
    gaussians = GaussianModel(dataset)
    scene = Scene(dataset, gaussians, load_iteration=args.iteration, shuffle=False)
    background = torch.tensor([1, 1, 1] if dataset.white_background else [0, 0, 0], dtype=torch.float32, device="cuda")

    basis_mask, tag = None, ""
    keep_bases = getattr(args, "keep_bases", None)
    if keep_bases is not None:
        keep = [int(b) for b in keep_bases.split(",")]
        basis_mask = torch.zeros(dataset.num_bases, device="cuda")
        basis_mask[keep] = 1.0
        tag = "_bases" + "-".join(map(str, keep))

    lpips_models = {}
    if not args.skip_metrics:
        import lpips
        lpips_models = {"vgg": lpips.LPIPS(net="vgg", verbose=False).cuda(),
                        "alex": lpips.LPIPS(net="alex", verbose=False).cuda()}

    results = {"iteration": scene.loaded_iter, "num_gaussians": gaussians.xyz.shape[0], "edit": tag or None}
    if not args.skip_test:
        out_dir = os.path.join(dataset.model_path, "test", f"ours_{scene.loaded_iter}{tag}")
        frames, per_view = render_set(out_dir, scene.test_cameras, gaussians, background, basis_mask, lpips_models)
        if per_view:
            keys = next(iter(per_view.values())).keys()
            results["test"] = {k: float(np.mean([v[k] for v in per_view.values()])) for k in keys}
            with open(os.path.join(out_dir, "per_view.json"), "w") as f:
                json.dump(per_view, f, indent=1)
        results["fps"] = measure_fps(scene.test_cameras, gaussians, background, basis_mask)
        results["gpu"] = torch.cuda.get_device_name()
        if not scene.video_cameras:
            imageio.mimwrite(os.path.join(out_dir, "video.mp4"), frames, fps=30, quality=8)

    if not args.skip_video and scene.video_cameras:
        out_dir = os.path.join(dataset.model_path, "video", f"ours_{scene.loaded_iter}{tag}")
        frames, _ = render_set(out_dir, scene.video_cameras, gaussians, background, basis_mask, {})
        imageio.mimwrite(os.path.join(out_dir, "video.mp4"), frames, fps=30, quality=8)

    print(json.dumps(results, indent=2))
    with open(os.path.join(dataset.model_path, f"results{tag}.json"), "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    parser = ArgumentParser(description="DynMF rendering and evaluation")
    model = ModelParams(parser, sentinel=True)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--skip_test", action="store_true")
    parser.add_argument("--skip_video", action="store_true")
    parser.add_argument("--skip_metrics", action="store_true")
    parser.add_argument("--keep_bases", type=str, default=None,
                        help="comma-separated trajectory indices to keep moving; all others are frozen")
    parser.add_argument("--quiet", action="store_true")
    args = get_combined_args(parser)
    print("Rendering " + args.model_path)

    safe_state(args.quiet)
    main(model.extract(args), args)
