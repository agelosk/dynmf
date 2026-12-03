#
# DynMF: Neural Motion Factorization for Real-time Dynamic View Synthesis
# with 3D Gaussian Splatting (ECCV 2024).
#
# The neural motion basis: a small MLP that is queried with time only and returns
# B trajectories. Every Gaussian moves as a linear combination of these
# trajectories, with its own coefficients c_ij:
#
#     mu_i(t) = mu_i + sum_j c_ij * b^mu_j(t)
#     q_i(t)  = q_i  + sum_j c_ij * b^q_j(t)
#
# The translation and rotation heads share the coefficients. This file also holds
# the optional regularizers on the coefficients.
#

import torch
import torch.nn as nn


class MotionBasis(nn.Module):
    """Maps a normalized time t in [0, 1] to B translation and B quaternion offsets.

    Time is encoded as [t, cos(k t), sin(k t)] for k = 1..num_freqs, passed through
    an MLP with ELU activations, and read out by two bias-free linear heads.
    The heads are scaled by 1e-3 at initialization so that every trajectory starts
    close to zero and the scene starts static.
    """

    def __init__(self, num_bases=10, num_freqs=32, hidden_dims=(256,) * 8):
        super().__init__()
        self.num_bases = num_bases

        layers = []
        cin = 2 * num_freqs + 1
        for cout in hidden_dims:
            layers += [nn.Linear(cin, cout), nn.ELU()]
            cin = cout
        self.backbone = nn.Sequential(*layers)
        self.translation_head = nn.Linear(cin, 3 * num_bases, bias=False)
        self.rotation_head = nn.Linear(cin, 4 * num_bases, bias=False)
        with torch.no_grad():
            self.translation_head.weight.mul_(1e-3)
            self.rotation_head.weight.mul_(1e-3)

        self.register_buffer("freqs", torch.arange(1, num_freqs + 1, dtype=torch.float32), persistent=False)

    def forward(self, t):
        """Returns translations (B, 3) and quaternion offsets (B, 4) at time t."""
        t = torch.as_tensor(t, dtype=torch.float32, device=self.freqs.device)
        wt = self.freqs * t
        f = self.backbone(torch.cat([t.reshape(1), torch.cos(wt), torch.sin(wt)], dim=-1))
        return (self.translation_head(f).reshape(self.num_bases, 3),
                self.rotation_head(f).reshape(self.num_bases, 4))


# Optional regularizers on the per-Gaussian coefficients c (N, B); all off by default.

def coeff_l1_loss(coeffs):
    """Mean over Gaussians of the L1 norm of their coefficients."""
    return coeffs.abs().sum(dim=1).mean()


def sparsity_loss(coeffs, eps=1e-7):
    """Mean over Gaussians of (||c_i||_1 / ||c_i||_inf - 1) / (B - 1).

    Zero when every Gaussian follows a single trajectory, one when all its
    coefficients are equal; with a strong weight it makes the decomposition one-hot.
    """
    ratios = coeffs.abs() / (coeffs.abs().max(dim=1, keepdim=True).values + eps)
    return ((ratios.sum(dim=1) - ratios.max(dim=1).values) / (coeffs.shape[1] - 1)).mean()


def rigidity_loss(xyz, coeffs, k=10, lambda_w=0.0):
    """Each Gaussian's coefficients should match those of its k nearest neighbours at
    the current time, weighted by exp(-lambda_w * ||mu_i - mu_j||^2). Requires pytorch3d.
    """
    try:
        from pytorch3d.ops import knn_points
    except ImportError as e:
        raise ImportError("lambda_rigidity > 0 needs pytorch3d (pip install pytorch3d)") from e
    pts = xyz.detach()[None]
    dists, idx, _ = knn_points(pts, pts, K=k + 1)
    idx, dists = idx[0, :, 1:], dists[0, :, 1:]          # drop the point itself
    weights = torch.exp(-lambda_w * dists)[..., None]     # (N, k, 1)
    return (weights * (coeffs[idx] - coeffs[:, None]).abs()).mean()
