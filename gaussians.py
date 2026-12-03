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
# 3D Gaussians whose means and rotations follow the motion basis, and their renderer.
# Densification and pruning are those of 3D-GS; every new Gaussian inherits the motion
# coefficients of the Gaussian it was cloned or split from.
#

import math
import os

import numpy as np
import torch
from torch import nn
from plyfile import PlyData, PlyElement
from simple_knn._C import distCUDA2
from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer

from motion import MotionBasis
from utils import RGB2SH, build_rotation, get_expon_lr_func, inverse_sigmoid

# Per-Gaussian parameters, named as their optimizer groups (stored as self._<name>).
PER_GAUSSIAN = ("xyz", "f_dc", "f_rest", "opacity", "scaling", "rotation", "motion_coeffs")


class GaussianModel:
    def __init__(self, args):
        self.max_sh_degree = args.sh_degree
        self.active_sh_degree = 0
        self.num_bases = args.num_bases
        self.motion_basis = MotionBasis(args.num_bases, args.num_freqs, (args.basis_width,) * args.basis_depth).cuda()
        self.optimizer = None

    @property
    def xyz(self):
        return self._xyz

    @property
    def features(self):
        return torch.cat((self._f_dc, self._f_rest), dim=1)

    @property
    def opacity(self):
        return torch.sigmoid(self._opacity)

    @property
    def scaling(self):
        return torch.exp(self._scaling)

    @property
    def rotation(self):
        return nn.functional.normalize(self._rotation)

    @property
    def motion_coeffs(self):
        return self._motion_coeffs

    def deform(self, time, basis_mask=None):
        """Means and unit quaternions of all Gaussians at normalized time `time`.

        `basis_mask` (B,) optionally scales each trajectory, e.g. zeros to switch
        trajectories off for motion editing.
        """
        translations, rotations = self.motion_basis(time)
        coeffs = self._motion_coeffs
        if basis_mask is not None:
            coeffs = coeffs * basis_mask.to(coeffs)
        return self._xyz + coeffs @ translations, nn.functional.normalize(self._rotation + coeffs @ rotations)

    def oneup_sh_degree(self):
        self.active_sh_degree = min(self.active_sh_degree + 1, self.max_sh_degree)

    # ------------------------------------------------------------------ initialization and I/O

    def create_from_pcd(self, pcd, spatial_lr_scale):
        self.spatial_lr_scale = spatial_lr_scale
        points = torch.tensor(np.asarray(pcd.points)).float().cuda()
        n = points.shape[0]
        print("Number of points at initialisation:", n)
        features = torch.zeros((n, 3, (self.max_sh_degree + 1) ** 2)).float().cuda()
        features[:, :3, 0] = RGB2SH(torch.tensor(np.asarray(pcd.colors)).float().cuda())
        dist2 = torch.clamp_min(distCUDA2(torch.from_numpy(np.asarray(pcd.points)).float().cuda()), 0.0000001)
        rots = torch.zeros((n, 4), device="cuda")
        rots[:, 0] = 1

        self._xyz = nn.Parameter(points.requires_grad_(True))
        self._f_dc = nn.Parameter(features[:, :, 0:1].transpose(1, 2).contiguous().requires_grad_(True))
        self._f_rest = nn.Parameter(features[:, :, 1:].transpose(1, 2).contiguous().requires_grad_(True))
        self._scaling = nn.Parameter(torch.log(torch.sqrt(dist2))[..., None].repeat(1, 3).requires_grad_(True))
        self._rotation = nn.Parameter(rots.requires_grad_(True))
        self._opacity = nn.Parameter(inverse_sigmoid(0.1 * torch.ones((n, 1), device="cuda")).requires_grad_(True))
        self._motion_coeffs = nn.Parameter(1e-3 * torch.rand((n, self.num_bases), device="cuda").requires_grad_(True))
        self.max_radii2D = torch.zeros(n, device="cuda")

    def save_ply(self, path):
        """Writes the Gaussians in the 3D-GS format, plus their coefficients as motion_<j>,
        and the motion basis to motion_basis.pth next to them."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        xyz = self._xyz.detach().cpu().numpy()
        f_dc = self._f_dc.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
        f_rest = self._f_rest.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
        names = (["x", "y", "z", "nx", "ny", "nz"] + [f"f_dc_{i}" for i in range(f_dc.shape[1])]
                 + [f"f_rest_{i}" for i in range(f_rest.shape[1])] + ["opacity"]
                 + [f"scale_{i}" for i in range(3)] + [f"rot_{i}" for i in range(4)]
                 + [f"motion_{i}" for i in range(self.num_bases)])
        attributes = np.concatenate((xyz, np.zeros_like(xyz), f_dc, f_rest, self._opacity.detach().cpu().numpy(),
                                     self._scaling.detach().cpu().numpy(), self._rotation.detach().cpu().numpy(),
                                     self._motion_coeffs.detach().cpu().numpy()), axis=1)
        elements = np.empty(xyz.shape[0], dtype=[(name, "f4") for name in names])
        elements[:] = list(map(tuple, attributes))
        PlyData([PlyElement.describe(elements, "vertex")]).write(path)
        torch.save(self.motion_basis.state_dict(), os.path.join(os.path.dirname(path), "motion_basis.pth"))

    def load_ply(self, path):
        vertex = PlyData.read(path).elements[0]

        def columns(prefix):
            names = sorted((p.name for p in vertex.properties if p.name.startswith(prefix)),
                           key=lambda name: int(name.split("_")[-1]))
            return np.stack([np.asarray(vertex[name]) for name in names], axis=1)

        def param(array, transpose=False):
            t = torch.tensor(array, dtype=torch.float, device="cuda")
            return nn.Parameter((t.transpose(1, 2).contiguous() if transpose else t).requires_grad_(True))

        motion = columns("motion_")
        assert motion.shape[1] == self.num_bases, \
            f"checkpoint has {motion.shape[1]} motion bases, model was built with {self.num_bases}"
        self._xyz = param(np.stack([np.asarray(vertex[c]) for c in "xyz"], axis=1))
        self._f_dc = param(columns("f_dc_").reshape(-1, 3, 1), transpose=True)
        self._f_rest = param(columns("f_rest_").reshape(-1, 3, (self.max_sh_degree + 1) ** 2 - 1), transpose=True)
        self._opacity = param(np.asarray(vertex["opacity"])[:, None])
        self._scaling = param(columns("scale_"))
        self._rotation = param(columns("rot_"))
        self._motion_coeffs = param(motion)
        self.motion_basis.load_state_dict(
            torch.load(os.path.join(os.path.dirname(path), "motion_basis.pth"), map_location="cuda"))
        self.active_sh_degree = self.max_sh_degree

    # ------------------------------------------------------------------ optimization

    def training_setup(self, opt):
        self.percent_dense = opt.percent_dense
        self.xyz_gradient_accum = torch.zeros((self._xyz.shape[0], 1), device="cuda")
        self.denom = torch.zeros((self._xyz.shape[0], 1), device="cuda")
        groups = [
            {"params": [self._xyz], "lr": opt.position_lr_init * self.spatial_lr_scale, "name": "xyz"},
            {"params": [self._f_dc], "lr": opt.feature_lr, "name": "f_dc"},
            {"params": [self._f_rest], "lr": opt.feature_lr / 20.0, "name": "f_rest"},
            {"params": [self._opacity], "lr": opt.opacity_lr, "name": "opacity"},
            {"params": [self._scaling], "lr": opt.scaling_lr, "name": "scaling"},
            {"params": [self._rotation], "lr": opt.rotation_lr, "name": "rotation"},
            {"params": [self._motion_coeffs], "lr": opt.motion_coeff_lr, "name": "motion_coeffs"},
            {"params": list(self.motion_basis.parameters()), "lr": opt.basis_lr_init, "name": "motion_basis"},
        ]
        self.optimizer = torch.optim.Adam(groups, lr=0.0, eps=1e-15)
        self.xyz_lr = get_expon_lr_func(opt.position_lr_init * self.spatial_lr_scale,
                                        opt.position_lr_final * self.spatial_lr_scale, opt.position_lr_max_steps)
        # The basis is only used from `motion_from_iter` on; its schedule starts there.
        self.motion_from_iter = opt.motion_from_iter
        self.basis_lr = get_expon_lr_func(opt.basis_lr_init, opt.basis_lr_final,
                                          opt.position_lr_max_steps - opt.motion_from_iter)

    def update_learning_rate(self, iteration):
        for group in self.optimizer.param_groups:
            if group["name"] == "xyz":
                group["lr"] = self.xyz_lr(iteration)
            elif group["name"] == "motion_basis" and iteration > self.motion_from_iter:
                group["lr"] = self.basis_lr(iteration - self.motion_from_iter)

    def _edit_params(self, param_fn, state_fn, names=PER_GAUSSIAN):
        """Replaces the per-Gaussian parameters `names` by param_fn(name, param) and their Adam
        moments by state_fn(name, moment)."""
        for group in self.optimizer.param_groups:
            name = group["name"]
            if name not in names:
                continue
            old = group["params"][0]
            state = self.optimizer.state.pop(old, None)
            new = nn.Parameter(param_fn(name, old).requires_grad_(True))
            if state is not None:
                state["exp_avg"] = state_fn(name, state["exp_avg"])
                state["exp_avg_sq"] = state_fn(name, state["exp_avg_sq"])
                self.optimizer.state[new] = state
            group["params"][0] = new
            setattr(self, "_" + name, new)

    def reset_opacity(self):
        new = inverse_sigmoid(torch.min(self.opacity, torch.ones_like(self.opacity) * 0.01))
        self._edit_params(lambda name, t: new, lambda name, s: torch.zeros_like(new), names=("opacity",))

    def prune_points(self, mask):
        keep = ~mask
        self._edit_params(lambda name, t: t[keep], lambda name, s: s[keep])
        self.xyz_gradient_accum = self.xyz_gradient_accum[keep]
        self.denom = self.denom[keep]
        self.max_radii2D = self.max_radii2D[keep]

    def _append(self, new):
        self._edit_params(lambda name, t: torch.cat((t, new[name]), dim=0),
                          lambda name, s: torch.cat((s, torch.zeros_like(new[name])), dim=0))
        n = self._xyz.shape[0]
        self.xyz_gradient_accum = torch.zeros((n, 1), device="cuda")
        self.denom = torch.zeros((n, 1), device="cuda")
        self.max_radii2D = torch.zeros(n, device="cuda")

    def densify_and_clone(self, grads, grad_threshold, scene_extent):
        selected = torch.where(torch.norm(grads, dim=-1) >= grad_threshold, True, False)
        selected = torch.logical_and(selected, torch.max(self.scaling, dim=1).values <= self.percent_dense * scene_extent)
        self._append({name: getattr(self, "_" + name)[selected] for name in PER_GAUSSIAN})

    def densify_and_split(self, grads, grad_threshold, scene_extent, N=2):
        padded_grad = torch.zeros(self._xyz.shape[0], device="cuda")
        padded_grad[:grads.shape[0]] = grads.squeeze()
        selected = torch.where(padded_grad >= grad_threshold, True, False)
        selected = torch.logical_and(selected, torch.max(self.scaling, dim=1).values > self.percent_dense * scene_extent)

        stds = self.scaling[selected].repeat(N, 1)
        samples = torch.normal(mean=torch.zeros((stds.size(0), 3), device="cuda"), std=stds)
        rots = build_rotation(self._rotation[selected]).repeat(N, 1, 1)
        new = {name: getattr(self, "_" + name)[selected].repeat(N, 1) for name in ("opacity", "rotation", "motion_coeffs")}
        new["f_dc"] = self._f_dc[selected].repeat(N, 1, 1)
        new["f_rest"] = self._f_rest[selected].repeat(N, 1, 1)
        new["xyz"] = torch.bmm(rots, samples.unsqueeze(-1)).squeeze(-1) + self._xyz[selected].repeat(N, 1)
        new["scaling"] = torch.log(self.scaling[selected].repeat(N, 1) / (0.8 * N))
        self._append(new)
        self.prune_points(torch.cat((selected, torch.zeros(N * selected.sum(), device="cuda", dtype=bool))))

    def densify_and_prune(self, max_grad, min_opacity, extent, max_screen_size):
        grads = self.xyz_gradient_accum / self.denom
        grads[grads.isnan()] = 0.0
        self.densify_and_clone(grads, max_grad, extent)
        self.densify_and_split(grads, max_grad, extent)

        prune_mask = (self.opacity < min_opacity).squeeze()
        if max_screen_size:
            big_on_screen = self.max_radii2D > max_screen_size
            big_in_world = self.scaling.max(dim=1).values > 0.1 * extent
            prune_mask = torch.logical_or(torch.logical_or(prune_mask, big_on_screen), big_in_world)
        self.prune_points(prune_mask)
        torch.cuda.empty_cache()

    def add_densification_stats(self, viewspace_points, visible):
        self.xyz_gradient_accum[visible] += torch.norm(viewspace_points.grad[visible, :2], dim=-1, keepdim=True)
        self.denom[visible] += 1


def render(cam, gaussians, background, deform=True, basis_mask=None):
    """Renders `gaussians` from `cam` at the camera's time.

    With `deform=False` the Gaussians are rendered in their static state, as during the
    first `motion_from_iter` training iterations. `basis_mask` (B,) scales each trajectory.
    """
    if deform:
        means3D, rotations = gaussians.deform(cam.time, basis_mask)
    else:
        means3D, rotations = gaussians.xyz, gaussians.rotation

    # The gradients of the screen-space means drive densification.
    means2D = torch.zeros_like(gaussians.xyz, requires_grad=True) + 0
    if means2D.requires_grad:
        means2D.retain_grad()

    rasterizer = GaussianRasterizer(raster_settings=GaussianRasterizationSettings(
        image_height=int(cam.image_height), image_width=int(cam.image_width),
        tanfovx=math.tan(cam.FoVx * 0.5), tanfovy=math.tan(cam.FoVy * 0.5),
        bg=background, scale_modifier=1.0,
        viewmatrix=cam.world_view_transform, projmatrix=cam.full_proj_transform,
        sh_degree=gaussians.active_sh_degree, campos=cam.camera_center,
        prefiltered=False, debug=False))
    image, radii = rasterizer(means3D=means3D, means2D=means2D, shs=gaussians.features, colors_precomp=None,
                              opacities=gaussians.opacity, scales=gaussians.scaling, rotations=rotations,
                              cov3D_precomp=None)
    return {"render": image, "viewspace_points": means2D, "visibility_filter": radii > 0, "radii": radii}
