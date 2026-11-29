"""The pairwise matrix Fisher energy on SO(3)^19 with one-body Wigner terms, frozen, as a measure of how rare a pose is.

The energy was fitted by maximum likelihood (persistent contrastive divergence) on branch experimental/fisher-energy
(explore/ace_energy/boltzmann.py, report docs/experiments/ace/2026-11-27_fisher_boltzmann.md there):

    E(x) = sum_j u_j(x_j) + sum_{j<k} p_jk(x_j, x_k),
    u_j = -<a_j, x_j> - <C_j, D^{2,3}(x_j)>,  p_jk = -x_j^T M_jk x_k,

with x_j the 9 entries of the rotation matrix of joint j and D^l the real Wigner D-matrices
(hp.models.so3_harmonics.wigner_d). Its energy correlates with the distance of a pose to the nearest validation pose
(Spearman +0.90 on network samples): high E is a rare pose. The energy of a group of joints is the sum of the one-body
terms of its joints and half of every pair term with one of them (so the three groups of GROUPS add up to E).
The parameters are buffers (saved with a model that holds this module), loaded from a fit by load_fit.
"""
from pathlib import Path

import torch
from torch import nn

from hp.models.so3_harmonics import wigner_d

# the joints of AmassJoints4Learning in three groups: legs (hips, knees, ankles), spine and head, arms (collars,
# shoulders, elbows, wrists)
GROUPS = {"legs": (0, 1, 3, 4, 6, 7), "spine": (2, 5, 8, 9, 12), "arms": (10, 11, 13, 14, 15, 16, 17, 18)}


class FisherEnergy(nn.Module):
    """The frozen energy of 19 joints with one-body Wigner degrees `degrees` (zero until load_fit)."""

    def __init__(self, num_joints: int = 19, degrees=(2, 3)):
        super().__init__()
        self.num_joints, self.degrees = num_joints, tuple(int(d) for d in degrees)
        size = sum((2 * l + 1) ** 2 for l in self.degrees)
        self.register_buffer("a", torch.zeros(num_joints, 9))
        self.register_buffer("m", torch.zeros(num_joints, 9, num_joints, 9))  # the blocks j < k only
        self.register_buffer("c", torch.zeros(num_joints, size))
        group = torch.zeros(len(GROUPS), num_joints)
        for g, joints in enumerate(GROUPS.values()):
            group[g, list(joints)] = 1.0
        self.register_buffer("group", group, persistent=False)

    def load_fit(self, path) -> None:
        """The parameters of a fit of boltzmann.py (a file with "state" {a, m, upper, c} and "degrees")."""
        fit = torch.load(Path(path).expanduser(), weights_only=True)
        if tuple(fit["degrees"]) != self.degrees:
            raise ValueError(f"The fit has one-body degrees {fit['degrees']}, the module {list(self.degrees)}.")
        state, j = fit["state"], self.num_joints
        self.a.copy_(state["a"].reshape(j, 9))
        self.m.copy_((state["m"] * state["upper"]).reshape(j, 9, j, 9))
        self.c.copy_(state["c"].reshape(j, -1))

    @property
    def loaded(self) -> bool:
        return bool(self.a.abs().sum() > 0)

    def terms(self, x: torch.Tensor):
        """One-body terms u [B, J] and pair terms p [B, J, J] (j < k, zero elsewhere) of rotations x [B, J, 3, 3], in
        the dtype of x."""
        v = x.reshape(x.shape[0], self.num_joints, 9)
        u = -(v * self.a.to(x.dtype)).sum(-1)
        if self.degrees:
            d = torch.cat([wigner_d(x, l).flatten(-2) for l in self.degrees], -1)
            u = u - (d * self.c.to(x.dtype)).sum(-1)
        p = -torch.einsum("nja,jakb,nkb->njk", v, self.m.to(x.dtype), v)
        return u, p

    def energy(self, x: torch.Tensor) -> torch.Tensor:
        u, p = self.terms(x)
        return u.sum(-1) + p.sum((-1, -2))

    def groups(self, x: torch.Tensor) -> torch.Tensor:
        """The energies [B, 3] of the groups of GROUPS (legs, spine, arms) of rotations x [B, J, 3, 3]."""
        u, p = self.terms(x)
        per_joint = u + 0.5 * (p + p.transpose(1, 2)).sum(-1)
        return per_joint @ self.group.to(x.dtype).T
