"""An RSGM whose score below a time t_s comes from a second RSGM, an expert of small noise (docs/noise_expert_plan.md):

    score(x, t) = expert.score(x, t)   for t <  t_s
                  RSGM.score(x, t)     for t >= t_s   (the base network, this model's own)

The two networks never mix: each time has one of them. Both must have the same noising process (beta_0, beta_f, eps,
isotropic, unconditional), so that the samplers, the likelihood and the protocols of RSGM run on the composite
unchanged, and a call costs as much as one network. The batch is split by t outside the networks. In the exact
divergence (torch.func cannot branch on a value) it is split before the transform, so each pose is evaluated by its
own network only.

Built as `rsgm_band` from the build_args of the base, plus `expert` (the build_args of the expert) and t_s; its state
dict holds both networks (the expert's under "expert."). scripts/make_band_model.py writes one from two runs.
"""
from contextlib import contextmanager
from typing import Callable, Optional

import torch

from hp.models.registry import build_model, register_model
from hp.models.rsgm import RSGM


def _merge(low: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """One tensor [B, ...] from a (the rows where low) and b (the others)."""
    out = a.new_empty((low.shape[0],) + a.shape[1:])
    out[low] = a
    out[~low] = b
    return out


@register_model("rsgm_band")
class BandRSGM(RSGM):
    supports_cond = False

    def __init__(self, num_joints: int, expert: dict, t_s: float = 0.1, **kwargs):
        """kwargs: the arguments of the base RSGM; expert: those of the expert (name and num_joints are ignored);
        t_s: the time below which the expert gives the score."""
        super().__init__(num_joints=num_joints, **kwargs)
        if not 0 < t_s < 1:
            raise ValueError(f"t_s must be in (0, 1), got {t_s}.")
        args = {k: v for k, v in expert.items() if k not in ("name", "num_joints")}
        self.expert = build_model("rsgm", num_joints, **args)
        for name in ("beta_0", "beta_f", "eps"):
            if getattr(self, name) != getattr(self.expert, name):
                raise ValueError(f"the expert's {name} {getattr(self.expert, name)} is not the base's {getattr(self, name)}.")
        if self.joint_scale is not None or self.expert.joint_scale is not None:
            raise ValueError("BandRSGM is made for the isotropic noise (no joint_scale or joint_cov).")
        if self.condition is not None or self.expert.condition is not None or self.cond_dim or self.expert.cond_dim:
            raise ValueError("BandRSGM is made for unconditional models.")
        if t_s > self.expert.loss_t_max:
            raise ValueError(f"t_s {t_s} is above the expert's training range (loss_t_max {self.expert.loss_t_max}).")
        self.t_s = float(t_s)
        self._base_only = False

    @contextmanager
    def _base(self):
        """Inside: score() is the base's alone (no branch on t, for torch.func)."""
        self._base_only = True
        try:
            yield
        finally:
            self._base_only = False

    def _split(self, t: torch.Tensor, low_fn: Callable, high_fn: Callable, *tensors: torch.Tensor):
        """low_fn on the rows with t < t_s, high_fn on the others, merged in order (tuples elementwise)."""
        low = t < self.t_s
        if bool(low.all()):
            return low_fn(*tensors)
        if not bool(low.any()):
            return high_fn(*tensors)
        a = low_fn(*(v[low] for v in tensors))
        b = high_fn(*(v[~low] for v in tensors))
        if isinstance(a, tuple):
            return tuple(_merge(low, x, y) for x, y in zip(a, b))
        return _merge(low, a, b)

    def score(self, x: torch.Tensor, t: torch.Tensor, f: Optional[torch.Tensor] = None) -> torch.Tensor:
        if self._base_only:
            return super().score(x, t, f)
        if f is not None and f.shape[-1]:
            raise ValueError("BandRSGM is unconditional.")
        return self._split(t, self.expert.score, super().score, x, t)

    def velocity_and_divergence(self, x: torch.Tensor, t: torch.Tensor, f: Optional[torch.Tensor] = None):
        def high(x, t):
            with self._base():
                return super(BandRSGM, self).velocity_and_divergence(x, t)

        return self._split(t, self.expert.velocity_and_divergence, high, x, t)
