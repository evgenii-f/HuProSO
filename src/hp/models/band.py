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
import math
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


def _ramp(t: torch.Tensor, edge: float, blend: float) -> torch.Tensor:
    """The weight of the member above an edge: 0 below edge/blend, 1 above edge*blend, linear in log t between (a
    step at the edge when blend is 1)."""
    if blend == 1.0:
        return (t >= edge).to(t.dtype)
    return ((torch.log(t) - math.log(edge / blend)) / (2 * math.log(blend))).clamp(0.0, 1.0)


@register_model("rsgm_multiband")
class MultiBandRSGM(RSGM):
    """k experts on consecutive bands of t, the base above the last (docs/noise_expert_plan.md, k experts):

        score(x, t) = sum_j w_j(t) score_j(x, t),   sum_j w_j(t) = 1

    Expert i (the lowest first) has the band [edges[i-1], edges[i]) (from 0 for the first), the base the times from
    edges[-1]. With blend 1 each t has one member (a hard switch). With blend b > 1 the weight crosses each edge e
    linearly in log t over [e/b, e*b], so two members share those times. A blend of two scores at the same t is an
    estimate of the same score, so the samplers, the likelihood and the exact divergence (linear in the score) stay
    valid. Each member sees only the rows where its weight is not zero.

    members K > 1: K experts per band whose scores are averaged (an ensemble, 2026-12-27); `experts` then lists the
    bands' members band after band (band 0's K members first), K * len(edges) in all. An average of estimates of
    the same score keeps the samplers, the likelihood and the divergence valid, as the blend does.

    Built as `rsgm_multiband` from the build_args of the base, plus `experts` (their build_args), `edges` and `blend`.
    The state dict holds all networks (the experts' under "experts.<i>."); scripts/make_band_model.py writes one,
    scripts/make_ensemble_model.py one with K members from K cascades.
    """
    supports_cond = False

    def __init__(self, num_joints: int, experts: list, edges: list, blend: float = 1.0, members: int = 1, **kwargs):
        super().__init__(num_joints=num_joints, **kwargs)
        edges = [float(e) for e in edges]
        if members < 1:
            raise ValueError(f"members must be at least 1, got {members}.")
        if not experts or len(experts) != len(edges) * members:
            raise ValueError(f"one edge per expert: {len(experts)} experts, {len(edges)} edges, {members} member(s) "
                             "per band.")
        if any(not 0 < e < 1 for e in edges) or any(a >= b for a, b in zip(edges[:-1], edges[1:])):
            raise ValueError(f"edges must increase within (0, 1), got {edges}.")
        if blend < 1:
            raise ValueError(f"blend must be at least 1, got {blend}.")
        if any(a * blend > b / blend * (1 + 1e-9) for a, b in zip(edges[:-1], edges[1:])):
            raise ValueError(f"the blends of neighbouring edges overlap: edges {edges}, blend {blend}.")
        self.experts = torch.nn.ModuleList(
            build_model("rsgm", num_joints, **{k: v for k, v in e.items() if k not in ("name", "num_joints")})
            for e in experts)
        for i, expert in enumerate(self.experts):
            for name in ("beta_0", "beta_f", "eps"):
                if getattr(self, name) != getattr(expert, name):
                    raise ValueError(f"expert {i}: its {name} {getattr(expert, name)} is not the base's "
                                     f"{getattr(self, name)}.")
            if expert.joint_scale is not None or expert.condition is not None or expert.cond_dim:
                raise ValueError(f"expert {i}: made for isotropic, unconditional experts.")
            band = i // members
            hi = edges[band] * blend
            lo = edges[band - 1] / blend if band else None
            if hi > expert.loss_t_max * (1 + 1e-9) or (lo is not None and lo < expert.loss_t_min * (1 - 1e-9)):
                raise ValueError(f"expert {i} is used on [{lo or 0}, {hi}], beyond its training range "
                                 f"[{expert.loss_t_min}, {expert.loss_t_max}].")
        if self.joint_scale is not None or self.condition is not None or self.cond_dim:
            raise ValueError("MultiBandRSGM is made for an isotropic, unconditional base.")
        self.edges, self.blend, self.members = edges, float(blend), int(members)
        self._base_only = False

    @contextmanager
    def _base(self):
        """Inside: score() is the base's alone (no branch on t, for torch.func)."""
        self._base_only = True
        try:
            yield
        finally:
            self._base_only = False

    def weights(self, t: torch.Tensor) -> torch.Tensor:
        """[B, k + 1]: the weight of each expert (lowest first), then of the base."""
        up = [_ramp(t, e, self.blend) for e in self.edges]  # the weight above each edge
        ones = torch.ones_like(t)
        return torch.stack([(up[j - 1] if j else ones) * (1 - up[j] if j < len(up) else ones)
                            for j in range(len(up) + 1)], dim=1)

    def _members(self):
        def base_vd(x, t):
            with self._base():
                return RSGM.velocity_and_divergence(self, x, t)

        if self.members == 1:
            bands = [(e.score, e.velocity_and_divergence) for e in self.experts]
        else:
            bands = [self._average(self.experts[j * self.members:(j + 1) * self.members]) for j in range(len(self.edges))]
        return bands + [(lambda x, t: RSGM.score(self, x, t), base_vd)]

    @staticmethod
    def _average(group):
        """(score, velocity_and_divergence) of the mean of a band's members."""
        k = len(group)

        def score(x, t):
            return sum(e.score(x, t) for e in group) / k

        def vd(x, t):
            outs = [e.velocity_and_divergence(x, t) for e in group]
            return tuple(sum(o[i] for o in outs) / k for i in range(len(outs[0])))

        return score, vd

    def _mix(self, t: torch.Tensor, which: int, *tensors: torch.Tensor):
        """sum_j w_j(t) member_j(rows with w_j > 0); one member alone where it has all the weight."""
        w = self.weights(t)
        members = self._members()
        full = (w == 1).all(dim=0)
        if bool(full.any()):
            return members[int(full.nonzero()[0])][which](*tensors)
        out = None
        for j, member in enumerate(members):
            rows = (w[:, j] > 0).nonzero().squeeze(1)
            if not len(rows):
                continue
            res = member[which](*(v[rows] for v in tensors))
            res = res if isinstance(res, tuple) else (res,)
            if out is None:
                out = [r.new_zeros((len(t),) + r.shape[1:]) for r in res]
            wj = w[rows, j]
            out = [o.index_add(0, rows, r * wj.reshape((-1,) + (1,) * (r.dim() - 1)).to(r.dtype))
                   for o, r in zip(out, res)]
        return out[0] if which == 0 else tuple(out)

    def score(self, x: torch.Tensor, t: torch.Tensor, f: Optional[torch.Tensor] = None) -> torch.Tensor:
        if self._base_only:
            return super().score(x, t, f)
        if f is not None and f.shape[-1]:
            raise ValueError("MultiBandRSGM is unconditional.")
        return self._mix(t, 0, x, t)

    def velocity_and_divergence(self, x: torch.Tensor, t: torch.Tensor, f: Optional[torch.Tensor] = None):
        return self._mix(t, 1, x, t)


def log_bands(k: int, low: float = 0.002, high: float = 0.06, overlap: float = 1.5):
    """k bands equally spaced in log t on [low, high]: (edges, training ranges). edges[i] is the upper edge of band i
    (two significant digits, the last is `high`); band i is trained on [edge[i-1] / overlap, edge[i] * overlap],
    clipped below at `low` (the expert grid of docs/noise_expert_plan.md; kx_e1-e3 are k = 3 with rounder edges)."""
    if k < 1 or not 0 < low < high < 1 or overlap < 1:
        raise ValueError(f"log_bands needs k >= 1, 0 < low < high < 1 and overlap >= 1, got {k}, {low}, {high}, "
                         f"{overlap}")
    edges = [float(f"{low * (high / low) ** (i / k):.2g}") for i in range(1, k + 1)]
    edges[-1] = high
    lower = [low] + edges[:-1]
    ranges = [(round(max(low, a / overlap), 6), round(b * overlap, 6)) for a, b in zip(lower, edges)]
    return edges, ranges
