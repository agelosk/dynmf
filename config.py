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
# Command-line options. Every attribute of a ParamGroup becomes a flag; a leading
# underscore adds a one-letter shorthand (_source_path -> --source_path / -s).
#

import os
import sys
from argparse import ArgumentParser, Namespace


class ParamGroup:
    def __init__(self, parser: ArgumentParser, name: str, fill_none=False):
        group = parser.add_argument_group(name)
        for key, value in vars(self).items():
            flags = ["--" + key.lstrip("_")] + (["-" + key[1]] if key.startswith("_") else [])
            default = None if fill_none else value
            if isinstance(value, bool):
                group.add_argument(*flags, default=default, action="store_true")
            else:
                group.add_argument(*flags, default=default, type=type(value))

    def extract(self, args):
        return Namespace(**{k: v for k, v in vars(args).items() if k in vars(self) or "_" + k in vars(self)})


class ModelParams(ParamGroup):
    def __init__(self, parser, sentinel=False):
        self.sh_degree = 3
        self._source_path = ""
        self._model_path = ""
        self._resolution = -1
        self._white_background = False
        self.data_device = "cuda"
        self.eval_split = "test"        # D-NeRF: evaluate on transforms_<eval_split>.json
        self.num_init_points = 0        # 0: D-NeRF 100k, N3DV 2k random points; HyperNeRF uses points.npy
        # Motion basis: B trajectories, time frequencies, MLP width and depth.
        self.num_bases = 10
        self.num_freqs = 32
        self.basis_width = 256
        self.basis_depth = 8
        super().__init__(parser, "Model", sentinel)

    def extract(self, args):
        g = super().extract(args)
        g.source_path = os.path.abspath(g.source_path)
        return g


class OptimizationParams(ParamGroup):
    def __init__(self, parser):
        self.iterations = 30_000
        self.position_lr_init = 0.00016
        self.position_lr_final = 0.0000016
        self.position_lr_max_steps = 30_000
        self.feature_lr = 0.0025
        self.opacity_lr = 0.05
        self.scaling_lr = 0.005
        self.rotation_lr = 0.001
        self.percent_dense = 0.01
        self.lambda_dssim = 0.2
        self.densification_interval = 100
        self.opacity_reset_interval = 3000
        self.densify_from_iter = 500
        self.densify_until_iter = 30_000
        self.densify_grad_threshold = 0.0002
        # The first `motion_from_iter` iterations fit a static 3D-GS to all frames;
        # from then on the Gaussians move with the motion basis.
        self.motion_from_iter = 3_000
        self.basis_lr_init = 0.0008
        self.basis_lr_final = 0.000008
        self.motion_coeff_lr = 0.008
        # Optional regularizers on the motion coefficients (off with weight 0).
        self.lambda_coeff_l1 = 0.0
        self.lambda_sparsity = 0.0          # pushes every Gaussian towards a single trajectory
        self.lambda_rigidity = 0.0          # nearby Gaussians share coefficients (needs pytorch3d)
        self.rigidity_k = 10
        self.rigidity_lambda_w = 0.0        # 0: unweighted neighbours
        self.regularize_from_iter = 3_000
        super().__init__(parser, "Optimization", False)


def get_combined_args(parser):
    """Command-line options on top of those saved in <model_path>/cfg_args at training time."""
    cmdline = parser.parse_args(sys.argv[1:])
    with open(os.path.join(cmdline.model_path, "cfg_args")) as f:
        merged = vars(eval(f.read()))
    merged.update({k: v for k, v in vars(cmdline).items() if v is not None})
    return Namespace(**merged)
