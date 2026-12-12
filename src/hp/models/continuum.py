"""A continuum of noise-level experts (docs/noise_expert_plan.md, "A continuum of experts"): instead of k networks on k
bands of t, the parameters of one score network are a smooth function of the noise level,

    theta(t) = theta_0 + e(t) sum_j w_j(t) A_j,    w_j(t) = softmax_j( -(log t - c_j)^2 / (2 l^2) )

theta_0 is the base network (s10; frozen), A_j the offsets of M centres c_j spaced evenly in log t on
[log t_low, log t_off], and e(t) an envelope that is 1 up to t_full and falls linearly in log t to 0 at t_off, so that
from t_off on the model is the base exactly (as kx123 is s10 above 0.06). Below t_low the weights of t_low are used.

The length l (in units of log t) says how far an offset reaches:
  - l -> 0: M hard bands, k = M experts with their edges halfway between the centres in log t (a cascade);
  - l -> infinity: one offset for all t, one expert (centres=1, length=None);
  - fixed l, M -> infinity: a continuum. theta(log t) is then any function that is smooth on the scale l; with a
    Gaussian prior on the A_j it is a Gaussian process in log t, the limit of an RBF network with ever more centres.
So l, not the number of experts, is the parameter of the model, and M only has to be large enough for the spacing of
the centres to be below l.

Every nn.Linear of the base network gets offsets (weight [M, out, in], bias [M, out]); its other parameters (a
LayerNorm, if any) stay the base's. A batch whose times are all equal (the samplers, outside a vmap) runs the network
once with the mixed parameters (torch.func.functional_call), as cheap as the base. A batch of different times
(training, and the exact divergence under vmap) adds sum_j coef_j(t) (x A_j^T + a_j) to the output of every linear
layer: about M times the cost of the base.

bands: the times of the training loss can be drawn from a mixture of uniform bands (a band with equal probability, then
t uniform in it). With the three training ranges of kx123's experts the continuum sees the times the cascade saw.

Built as `rsgm_continuum` from the build_args of the base plus centres, length, t_low, t_full, t_off and bands. The
state dict is the base's ("net.") plus the offsets ("offsets."): the weights of a plain RSGM run (train.init_weights)
load into it with the offsets at zero, so the model starts as the base.
"""
import math
from contextlib import contextmanager
from typing import Optional, Sequence, Union

import torch
from torch import nn
from torch.func import functional_call

from hp.models.registry import register_model
from hp.models.rsgm import RSGM


@register_model("rsgm_continuum")
class ContinuumRSGM(RSGM):
    supports_cond = False

    def __init__(self, num_joints: int, centres: Union[int, Sequence[float]] = 16, length: Optional[float] = 0.5,
                 t_low: float = 0.002, t_full: float = 0.06, t_off: float = 0.09, bands: Optional[list] = None,
                 **kwargs):
        """kwargs: the arguments of the base RSGM. centres: their number M (spaced evenly in log t on
        [t_low, t_off]) or their times; length: l in units of log t (None: one offset for all t, needs one centre);
        t_full, t_off: the envelope; bands: [[lo, hi], ...] of the training times (None: RSGM's own)."""
        super().__init__(num_joints=num_joints, **kwargs)
        if self.net_kind not in ("timeres", "mlp"):
            raise ValueError(f"ContinuumRSGM is made for net='timeres' or 'mlp', got {self.net_kind}.")
        if self.joint_scale is not None or self.condition is not None or self.cond_dim:
            raise ValueError("ContinuumRSGM is made for an isotropic, unconditional base.")
        if not 0 < t_low < t_full <= t_off < 1:
            raise ValueError(f"Need 0 < t_low < t_full <= t_off < 1, got {t_low}, {t_full}, {t_off}.")
        if isinstance(centres, int):
            if centres < 1:
                raise ValueError(f"centres must be at least 1, got {centres}.")
            logs = torch.linspace(math.log(t_low), math.log(t_off), centres, dtype=torch.float64) if centres > 1 \
                else torch.tensor([0.5 * (math.log(t_low) + math.log(t_off))], dtype=torch.float64)
        else:
            if not len(centres) or any(not 0 < c < 1 for c in centres):
                raise ValueError(f"centres must be times in (0, 1), got {centres}.")
            logs = torch.log(torch.tensor([float(c) for c in centres], dtype=torch.float64))
        if length is None and len(logs) > 1:
            raise ValueError("length=None (one offset for all t) needs a single centre.")
        if length is not None and not length > 0:
            raise ValueError(f"length must be positive (or None), got {length}.")
        if bands is not None:
            bands = [[float(lo), float(hi)] for lo, hi in bands]
            if not bands or any(not 0 <= lo < hi <= 1 for lo, hi in bands):
                raise ValueError(f"bands must be [lo, hi] with 0 <= lo < hi <= 1, got {bands}.")
            if self.weighting != "std":
                raise ValueError("bands are made for weighting='std' (t uniform in each band).")
        self.length, self.bands = (None if length is None else float(length)), bands
        self.u_low, self.u_full, self.u_off = math.log(t_low), math.log(t_full), math.log(t_off)
        self.register_buffer("centres", logs.float(), persistent=False)
        m = len(logs)
        self.offsets = nn.ParameterDict()
        self._linears = {}  # key in offsets -> name of the module in self.net
        for name, module in self.net.named_modules():
            if isinstance(module, nn.Linear):
                key = name.replace(".", "_")
                self.offsets[key + "_w"] = nn.Parameter(torch.zeros(m, *module.weight.shape))
                if module.bias is not None:
                    self.offsets[key + "_b"] = nn.Parameter(torch.zeros(m, *module.bias.shape))
                module.continuum_key = key
                module.register_forward_hook(self._linear_hook)  # a bound method: deepcopy (EMA) rebinds it
                self._linears[key] = name
        for p in self.net.parameters():
            p.requires_grad_(False)
        self._coef = None
        self._dense = False
        self._cache = None  # (key, mixed parameters) of the last time, in eval mode

    # ---- the weights of the centres ----

    def coefficients(self, t: torch.Tensor) -> torch.Tensor:
        """[B, M]: e(t) w_j(t), the weight of each offset at the times t [B]."""
        u = torch.log(t.clamp(math.exp(self.u_low), math.exp(self.u_off)))
        envelope = ((self.u_off - u) / max(self.u_off - self.u_full, 1e-12)).clamp(0.0, 1.0)
        if self.length is None:
            return envelope[:, None]
        c = self.centres.to(u.dtype)
        w = torch.softmax(-((u[:, None] - c[None, :]) ** 2) / (2 * self.length ** 2), dim=1)
        return envelope[:, None] * w

    # ---- the network with mixed parameters ----

    def _linear_hook(self, module, inputs, output):
        """Per-sample offsets of a linear layer: output + sum_j coef_j (x A_j^T + a_j)."""
        coef = self._coef
        if coef is None:
            return None
        x = inputs[0]
        key = module.continuum_key
        a = self.offsets[key + "_w"]  # [M, out, in]
        m, out, width = a.shape
        coef = coef.to(x.dtype)
        extra = (coef[:, :, None] * x[:, None, :]).reshape(x.shape[0], m * width) @ \
            a.transpose(1, 2).reshape(m * width, out)
        if key + "_b" in self.offsets:
            extra = extra + coef @ self.offsets[key + "_b"]
        return output + extra

    @contextmanager
    def _per_sample(self):
        """Inside: every batch takes the per-sample path (for torch.func, which cannot branch on the times)."""
        self._dense = True
        try:
            yield
        finally:
            self._dense = False

    def _mixed(self, t0: torch.Tensor, dtype: torch.dtype) -> dict:
        """The parameters of the linear layers at the time t0 []. In eval mode they are computed without gradients
        and kept for the next call at the same time (the resampling of the inpainting repeats each time)."""
        key = (float(t0), dtype, t0.device, tuple((id(p), p._version) for p in self.offsets.values()))
        if self._cache is not None and self._cache[0] == key:
            return self._cache[1]
        with torch.set_grad_enabled(torch.is_grad_enabled() and self.training):
            c = self.coefficients(t0.reshape(1))[0].to(dtype)
            params = {}
            for k, name in self._linears.items():
                module = self.net.get_submodule(name)
                a = self.offsets[k + "_w"]
                params[f"{name}.weight"] = module.weight + (c @ a.reshape(len(c), -1)).reshape(a.shape[1:])
                if module.bias is not None:
                    params[f"{name}.bias"] = module.bias + c @ self.offsets[k + "_b"]
        self._cache = None if self.training else (key, params)
        return params

    def train(self, mode: bool = True):
        self._cache = None
        return super().train(mode)

    def _net(self, t: torch.Tensor, *inputs: torch.Tensor) -> torch.Tensor:
        if not self._dense and t.numel() and bool((t == t[0]).all()):
            return functional_call(self.net, self._mixed(t[0], inputs[0].dtype), inputs)
        coef = self.coefficients(t)
        self._coef = coef
        try:
            return self.net(*inputs)
        finally:
            self._coef = None

    def velocity_and_divergence(self, x: torch.Tensor, t: torch.Tensor, f: Optional[torch.Tensor] = None):
        with self._per_sample():
            return super().velocity_and_divergence(x, t, f)

    # ---- training ----

    def loss_times(self, u: torch.Tensor) -> torch.Tensor:
        """With bands: a band with equal probability (from the integer part of k u), then t uniform in it."""
        if self.bands is None:
            return super().loss_times(u)
        k = len(self.bands)
        lo = torch.tensor([b[0] for b in self.bands], dtype=u.dtype, device=u.device)
        hi = torch.tensor([b[1] for b in self.bands], dtype=u.dtype, device=u.device)
        i = (u * k).floor().clamp(max=k - 1)
        frac = u * k - i
        i = i.long()
        return lo[i] + (hi[i] - lo[i]) * frac

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        """A state dict without offsets (the weights of the base, e.g. train.init_weights) loads with the offsets at
        zero; every other key must match."""
        self._cache = None
        if strict and not any(k.startswith("offsets.") for k in state_dict):
            result = super().load_state_dict(state_dict, strict=False, assign=assign)
            missing = [k for k in result.missing_keys if not k.startswith("offsets.")]
            if missing or result.unexpected_keys:
                raise RuntimeError(f"the base's weights do not fit: missing {missing}, unexpected "
                                   f"{result.unexpected_keys}")
            return result
        return super().load_state_dict(state_dict, strict=strict, assign=assign)


def cascade_centres(edges: Sequence[float]) -> list:
    """Times of k centres whose midpoints in log t are the k - 1 inner edges of a cascade (edges[:-1]): the middle
    centres at the geometric means of neighbouring inner edges, the outer two mirrored. For k = 3 (two inner edges)
    the midpoints are the edges exactly; for more experts only when the inner edges are evenly spaced in log t."""
    inner = [float(e) for e in edges[:-1]]
    if len(inner) < 2:
        raise ValueError(f"needs at least 3 experts (2 inner edges) to place the centres, got edges {list(edges)}.")
    middle = [math.sqrt(a * b) for a, b in zip(inner[:-1], inner[1:])]
    return [inner[0] ** 2 / middle[0]] + middle + [inner[-1] ** 2 / middle[-1]]


def from_cascade(cascade: RSGM, length: float, centres: Optional[Sequence[float]] = None,
                 t_low: float = 0.002) -> "ContinuumRSGM":
    """A continuum built from the trained experts of a cascade (an `rsgm_multiband`), with no training: its base, and
    the offsets A_j = theta_expert_j - theta_base, one centre per expert (cascade_centres by default). The envelope is
    a step at the cascade's last edge (t_full = t_off = edges[-1]), as the cascade hands over to its base there, so
    the two differ only in how the experts share t: a short length gives the cascade back, a longer one mixes the
    weights of neighbouring experts smoothly in log t."""
    if cascade.build_args.get("name") != "rsgm_multiband":
        raise ValueError(f"made for an rsgm_multiband, got {cascade.build_args.get('name')}.")
    edges = list(cascade.edges)
    centres = cascade_centres(edges) if centres is None else [float(c) for c in centres]
    if len(centres) != len(cascade.experts):
        raise ValueError(f"one centre per expert: {len(centres)} centres, {len(cascade.experts)} experts.")
    from hp.models.registry import build_model
    args = {k: v for k, v in cascade.build_args.items() if k not in ("name", "num_joints", "experts", "edges", "blend")}
    model = build_model("rsgm_continuum", cascade.num_joints, centres=centres, length=length, t_low=t_low,
                        t_full=edges[-1], t_off=edges[-1], **args)
    base = {k: v for k, v in cascade.state_dict().items() if not k.startswith("experts.")}
    model.load_state_dict(base)
    model = model.to(next(cascade.parameters()).dtype)
    with torch.no_grad():
        for key, name in model._linears.items():
            b = model.net.get_submodule(name)
            for j, expert in enumerate(cascade.experts):
                e = expert.net.get_submodule(name)
                model.offsets[key + "_w"][j] = e.weight - b.weight
                if b.bias is not None:
                    model.offsets[key + "_b"][j] = e.bias - b.bias
    return model.eval()
