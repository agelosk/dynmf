#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#
# DynMF training: 3D Gaussian Splatting whose Gaussians move as linear combinations
# of a few shared neural trajectories.
#
#   python train.py -s data/dnerf/mutant -m output/dnerf/mutant -r 2 --white_background
#

import json
import os
import sys
import time
from argparse import ArgumentParser, Namespace
from random import randint

import torch
from tqdm import tqdm

from config import ModelParams, OptimizationParams
from data import Scene
from gaussians import GaussianModel, render
from motion import coeff_l1_loss, rigidity_loss, sparsity_loss
from utils import l1_loss, psnr, safe_state, ssim


def training(dataset, opt, test_iterations, save_iterations):
    os.makedirs(dataset.model_path, exist_ok=True)
    with open(os.path.join(dataset.model_path, "cfg_args"), "w") as f:
        f.write(str(Namespace(**vars(dataset))))

    gaussians = GaussianModel(dataset)
    scene = Scene(dataset, gaussians)
    gaussians.training_setup(opt)
    background = torch.tensor([1, 1, 1] if dataset.white_background else [0, 0, 0], dtype=torch.float32, device="cuda")

    wall_start, eval_seconds = time.time(), 0.0
    viewpoint_stack = None
    ema_loss = 0.0
    progress_bar = tqdm(range(opt.iterations), desc="Training progress")
    for iteration in range(1, opt.iterations + 1):
        gaussians.update_learning_rate(iteration)
        if iteration % 1000 == 0:
            gaussians.oneup_sh_degree()

        if not viewpoint_stack:
            viewpoint_stack = scene.train_cameras.copy()
        cam = viewpoint_stack.pop(randint(0, len(viewpoint_stack) - 1))

        # Static 3D-GS warm-up first, then the Gaussians follow the motion basis.
        deform = iteration >= opt.motion_from_iter
        out = render(cam, gaussians, background, deform=deform)
        image, gt = out["render"], cam.get_image()
        loss = (1.0 - opt.lambda_dssim) * l1_loss(image, gt) + opt.lambda_dssim * (1.0 - ssim(image, gt))
        if iteration >= opt.regularize_from_iter:
            coeffs = gaussians.motion_coeffs
            if opt.lambda_coeff_l1 > 0:
                loss = loss + opt.lambda_coeff_l1 * coeff_l1_loss(coeffs)
            if opt.lambda_sparsity > 0:
                loss = loss + opt.lambda_sparsity * sparsity_loss(coeffs)
            if opt.lambda_rigidity > 0:
                xyz_t, _ = gaussians.deform(cam.time)
                loss = loss + opt.lambda_rigidity * rigidity_loss(xyz_t, coeffs, opt.rigidity_k, opt.rigidity_lambda_w)
        loss.backward()

        with torch.no_grad():
            ema_loss = 0.4 * loss.item() + 0.6 * ema_loss
            if iteration % 10 == 0:
                progress_bar.set_postfix({"Loss": f"{ema_loss:.7f}", "N": gaussians.xyz.shape[0]})
                progress_bar.update(10)

            # Densification
            if iteration < opt.densify_until_iter:
                visible, radii = out["visibility_filter"], out["radii"]
                gaussians.max_radii2D[visible] = torch.max(gaussians.max_radii2D[visible], radii[visible])
                gaussians.add_densification_stats(out["viewspace_points"], visible)
                if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:
                    size_threshold = 20 if iteration > opt.opacity_reset_interval else None
                    gaussians.densify_and_prune(opt.densify_grad_threshold, 0.005, scene.cameras_extent, size_threshold)
                if iteration % opt.opacity_reset_interval == 0 or (dataset.white_background and iteration == opt.densify_from_iter):
                    gaussians.reset_opacity()

            if iteration < opt.iterations:
                gaussians.optimizer.step()
                gaussians.optimizer.zero_grad(set_to_none=True)

            # Evaluation and saving, not counted in the training time.
            if iteration in test_iterations or iteration in save_iterations:
                eval_start = time.time()
                if iteration in test_iterations:
                    evaluate(iteration, scene, background, deform)
                if iteration in save_iterations:
                    print(f"\n[ITER {iteration}] Saving Gaussians")
                    scene.save(iteration)
                torch.cuda.synchronize()
                eval_seconds += time.time() - eval_start
    progress_bar.close()

    torch.cuda.synchronize()
    with open(os.path.join(scene.model_path, "train_stats.json"), "w") as f:
        json.dump({"iterations": opt.iterations, "num_gaussians": gaussians.xyz.shape[0],
                   "train_minutes": (time.time() - wall_start - eval_seconds) / 60.0,
                   "gpu": torch.cuda.get_device_name()}, f, indent=2)


def evaluate(iteration, scene, background, deform):
    torch.cuda.empty_cache()
    l1, psnr_sum = 0.0, 0.0
    for cam in scene.test_cameras:
        image = torch.clamp(render(cam, scene.gaussians, background, deform=deform)["render"], 0.0, 1.0)
        gt = torch.clamp(cam.get_image(), 0.0, 1.0)
        l1 += l1_loss(image, gt).double()
        psnr_sum += psnr(image, gt).mean().double()
    n = len(scene.test_cameras)
    print(f"\n[ITER {iteration}] Evaluating test: L1 {l1 / n} PSNR {psnr_sum / n} N {scene.gaussians.xyz.shape[0]}")
    torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = ArgumentParser(description="DynMF training")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    parser.add_argument("--test_iterations", nargs="+", type=int, default=[7_000, 30_000])
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[30_000])
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(sys.argv[1:])
    if not args.model_path:
        args.model_path = os.path.join("output", os.path.basename(os.path.normpath(args.source_path)))
    args.save_iterations.append(args.iterations)

    print("Optimizing " + args.model_path)
    safe_state(args.quiet)
    training(lp.extract(args), op.extract(args), args.test_iterations, args.save_iterations)
    print("\nTraining complete.")
