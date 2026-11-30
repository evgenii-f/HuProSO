"""The pairwise matrix-Fisher energy of a pose on SO(3)^J, as a fixed part of a model (RSGM's base="fisher").

    E(x) = -<a, v> - 1/2 v^T W v - sum_j <c_j, D(x_j)>,   v = vec(x_1, ..., x_J) [9J],

with W symmetric and zero in the 3 x 3 blocks of a joint with itself (the pairs), and D(x_j) the entries of the Wigner
D-matrices of x_j for the one-body degrees (hp.models.so3_harmonics.wigner_d). It is the model of
explore/ace_energy/boltzmann.py (fitted by maximum likelihood there); a fit is read with `from_fit` and kept as buffers,
so it is saved with the weights of the model that holds it and never trained.

`score` gives -grad E in the frame of x (the coordinates delta of x exp(hat(delta)), as RSGM.score) by torch.func.grad,
so that it composes with the vmap and jacfwd of RSGM's likelihood.
"""
from pathlib import Path
from typing import Sequence

import torch
from torch import nn
from torch.func import grad

from hp.models.so3_harmonics import wigner_d


def _exp_frame(x: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    from hp.models.rsgm import exp_frame  # here: rsgm imports this module

    return exp_frame(x, v)


class FisherEnergy(nn.Module):
    def __init__(self, num_joints: int, degrees: Sequence[int] = (2, 3)):
        super().__init__()
        self.num_joints, self.degrees = num_joints, tuple(int(d) for d in degrees)
        d = 9 * num_joints
        self.register_buffer("a", torch.zeros(d))
        self.register_buffer("coupling", torch.zeros(d, d))
        self.register_buffer("c", torch.zeros(num_joints, sum((2 * l + 1) ** 2 for l in self.degrees)))

    @torch.no_grad()
    def from_fit(self, path) -> "FisherEnergy":
        """Fill the buffers from a fit of boltzmann.py or pseudo_lik.py ({"state": {a, m, upper[, c]}, "degrees"})."""
        saved = torch.load(Path(path).expanduser(), weights_only=True)
        degrees = tuple(int(d) for d in saved.get("degrees", ()))
        if degrees != self.degrees:
            raise ValueError(f"the fit {path} has one-body degrees {degrees}, the model {self.degrees}.")
        state = saved["state"]
        w = state["m"] * state["upper"]
        self.a.copy_(state["a"])
        self.coupling.copy_(w + w.T)
        if self.degrees:
            self.c.copy_(state["c"])
        return self

    def energy(self, x: torch.Tensor) -> torch.Tensor:
        """E [B] of poses x [B, J, 3, 3] (up to a constant), in the dtype of x."""
        b = x.shape[0]
        v = x.reshape(b, -1)
        a, w = self.a.to(x.dtype), self.coupling.to(x.dtype)
        e = -(v @ a) - 0.5 * ((v @ w) * v).sum(-1)
        if self.degrees:
            feats = torch.cat([wigner_d(x, l).flatten(-2) for l in self.degrees], -1)  # [B, J, P]
            e = e - (feats * self.c.to(x.dtype)).sum((-1, -2))
        return e

    def score(self, x: torch.Tensor) -> torch.Tensor:
        """-grad E [B, J, 3] at poses x [B, J, 3, 3], in the frame of x."""
        zero = torch.zeros(x.shape[0], x.shape[1], 3, device=x.device, dtype=x.dtype)
        return -grad(lambda delta: self.energy(_exp_frame(x, delta)).sum())(zero)
