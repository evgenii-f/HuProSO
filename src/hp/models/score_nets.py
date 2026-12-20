"""Score networks with the time in every layer (docs/experiments/2026-11-14_score_network_architectures.md, section 3).

TimeResNet is the network of RSGM's net="timeres": a residual MLP in which every layer gets its own projection of a
shared embedding of the noise level, with a normalization in every layer, as DPoser's TimeFC (and as PoseRFM's tMLP
conditions every layer on t), on the features RSGM gives it (the rotation matrices, optionally their forward
kinematics and a condition):

    temb = SiLU(Linear(sinusoidal(c)))                      shared, c = log(s(t)) / 4 the noise level
    h    = SiLU(Norm(Linear(features) + Linear_t(temb)))
    B blocks:  h <- h + [Dropout(SiLU(Norm(Linear(h) + Linear_t(temb))))] twice
    out  = Linear(h)                                        initialized to zero: the score starts at 0

The noise level is log s (the Brownian time of the IGSO(3) noise) rather than t: small times, where the score changes
fast and pose completion works, are spread out (t = 0.002 and t = 0.02 differ by 2.3 in log s, as t = 0.1 and t = 1
by 2.6). The sinusoidal embedding is DPoser's (positional, of 1000 c, frequencies 1 ... 1/10000).

Every component can be switched off, for the ablation of what makes the network work (the defaults are all on):
  - time_in: "layers" (a projection of the time in every layer) or "input" (the time concatenated to the input once);
  - time_embed: "sinusoidal" (the embedding and its shared MLP), "fitted" (the same with frequencies fitted to the
    range of c, FITTED_PERIODS) or "scalar" (the level itself, one number);
  - residual: the skip connection of the blocks (off: the layers in a row);
  - norm: LayerNorm in every layer (off: none);
  - dropout: in every layer (0: none);
  - zero_init: the last layer starts at zero (off: PyTorch's default initialization);
  - input_in: "first" (the input enters the first layer only) or "layers" (in addition, a shared embedding
    xemb = SiLU(Linear(features)) of size input_embed goes to every layer through its own projection, as the time
    with time_in="layers": z = Linear(h) + Linear_x(xemb) [+ Linear_t(temb)]). Default "first".
With everything off (time_in="input", time_embed="scalar", residual, norm and zero_init off, dropout 0) it is a plain
MLP of 1 + 2 B layers with the level at the input, as RSGM's net="mlp".
(Which level, log s or t, is RSGM's choice: its net_level.)

mp=True: the magnitude-preserving network of EDM2 (Karras et al. 2024, "Analyzing and Improving the Training Dynamics
of Diffusion Models"; ported from NVlabs/edm2, training/networks_edm2.py), for the configuration of fact_RDW (the
level at the input, no norm, the input in the first layer only):
  - MPLinear: no bias; the weight of every output unit is kept on the unit sphere (forced weight normalization: in
    training each forward pass first writes normalize(w) back into the parameter, so Adam's step is followed by a
    projection back onto the product of spheres) and used as w / |w| * gain / sqrt(fan_in) times sqrt(fan_in), i.e.
    a unit-norm row: the output keeps the scale of a unit-variance input;
  - mp_silu(x) = silu(x) / 0.596 (unit variance for a unit-normal input);
  - the residual h <- mp_sum(h, h1, 0.3) = (0.7 h + 0.3 h1) / sqrt(0.7^2 + 0.3^2) instead of h + h1;
  - the input is cat(sqrt(3) features, level, 1) (rotation entries have rms 1/sqrt(3); the constant 1 stands in for
    the biases), and the output is MPLinear(h) times a learned gain that starts at 0 (EDM2's out_gain).
Weight decay must be 0 with it (the norm of the weights is fixed), see hp.training.trainer.
"""
import math

import torch
from torch import nn


def timestep_embedding(levels: torch.Tensor, dim: int, max_positions: int = 10_000) -> torch.Tensor:
    """The sinusoidal embedding [B, dim] of real levels [B], as DPoser's (and DDPM's) get_timestep_embedding."""
    half = dim // 2
    freqs = torch.exp(torch.arange(half, dtype=torch.float32, device=levels.device) * -(math.log(max_positions) / (half - 1)))
    angles = levels.float()[:, None] * freqs[None, :]
    emb = torch.cat([torch.sin(angles), torch.cos(angles)], dim=1)
    return nn.functional.pad(emb, (0, 1)) if dim % 2 else emb


def normalize(w: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    """Every row of w [out, in] scaled to rms 1 (norm sqrt(in)), as EDM2's normalize."""
    norm = torch.linalg.vector_norm(w, dim=1, keepdim=True, dtype=torch.float32)
    norm = torch.add(eps, norm, alpha=math.sqrt(1 / w.shape[1]))
    return w / norm.to(w.dtype)


def mp_silu(x: torch.Tensor) -> torch.Tensor:
    return nn.functional.silu(x) / 0.596


def mp_sum(a: torch.Tensor, b: torch.Tensor, t: float = 0.3) -> torch.Tensor:
    return a.lerp(b, t) / math.sqrt((1 - t) ** 2 + t ** 2)


class MPLinear(nn.Module):
    """EDM2's MPConv for vectors: no bias, forced weight normalization in training, unit-norm rows in use."""

    def __init__(self, width_in: int, width_out: int):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(width_out, width_in))

    def forward(self, x: torch.Tensor, gain=1.0) -> torch.Tensor:
        w = self.weight.to(torch.float32)
        if self.training:
            with torch.no_grad():
                self.weight.copy_(normalize(w))  # forced weight normalization
        w = normalize(w) * (gain / math.sqrt(w.shape[1]))  # differentiable through the norm too, as EDM2
        return x @ w.to(x.dtype).t()


# The band of time_embed="fitted", in periods per unit of RSGM's level c = log(s) / 4 (net_level="log_s"). c runs from
# -2.75 (t = 0.002) to +0.33 (t = 1); the slowest channel turns about half a period over that range, the fastest one
# half a period over 0.1 in c (s changing by a factor of 1.5), finer than the levels that inpainting and SDS use
# (t = 0.002 and 0.005 are 0.44 apart). The DPoser embedding of 1000 c spans 0.016 to 160 periods per unit c.
# Fitted to the training range only: the samplers go down to eps = 2e-4 (c = -3.74), where the fast channels give
# embeddings never seen in training, and inpainting and Heun break (section 25 of the score report); RSGM therefore
# holds the level at loss_t_min below it (RSGM.level_t_min, section 25.1).
FITTED_PERIODS = (0.15, 5.0)


def fitted_embedding(levels: torch.Tensor, dim: int, periods: tuple = FITTED_PERIODS) -> torch.Tensor:
    """The sinusoidal embedding [B, dim] of levels [B] with frequencies spaced geometrically from periods[0] to
    periods[1] periods per unit level, scaled to unit norm (every sin/cos pair has norm 1)."""
    half = dim // 2
    lo, hi = math.log(periods[0]), math.log(periods[1])
    freqs = 2 * math.pi * torch.exp(torch.linspace(lo, hi, half, dtype=torch.float32, device=levels.device))
    angles = levels.float()[:, None] * freqs[None, :]
    emb = torch.cat([torch.sin(angles), torch.cos(angles)], dim=1) / math.sqrt(half)
    return nn.functional.pad(emb, (0, 1)) if dim % 2 else emb


class _Layer(nn.Module):
    """Linear(h) [+ Linear_t(temb)] [+ Linear_x(xemb)], then Norm (or nothing), SiLU and Dropout."""

    def __init__(self, width_in: int, width: int, time_width: int, norm: bool, dropout: float, input_width: int = 0):
        super().__init__()
        self.dense = nn.Linear(width_in, width)
        self.dense_t = nn.Linear(time_width, width) if time_width else None
        self.dense_x = nn.Linear(input_width, width) if input_width else None
        self.norm = nn.LayerNorm(width) if norm else nn.Identity()
        self.act, self.dropout = nn.SiLU(), nn.Dropout(dropout)

    def forward(self, h: torch.Tensor, temb: torch.Tensor, xemb: torch.Tensor = None) -> torch.Tensor:
        z = self.dense(h)
        if self.dense_t is not None:
            z = z + self.dense_t(temb)
        if self.dense_x is not None:
            z = z + self.dense_x(xemb)
        return self.dropout(self.act(self.norm(z)))


class TimeResNet(nn.Module):
    def __init__(self, dim_in: int, dim_out: int, width: int = 1024, blocks: int = 2, embed: int = 256,
                 dropout: float = 0.0, time_in: str = "layers", time_embed: str = "sinusoidal", residual: bool = True,
                 norm: bool = True, zero_init: bool = True, input_in: str = "first", input_embed: int = 128,
                 mp: bool = False):
        super().__init__()
        self.mp = mp
        if mp:  # the magnitude-preserving network (module doc)
            if time_in != "input" or time_embed != "scalar" or norm or input_in != "first" or not residual:
                raise ValueError("mp=True is made for time_in='input', time_embed='scalar', norm=False, "
                                 "input_in='first' and residual=True (the configuration of fact_RDW).")
            self.first = MPLinear(dim_in + 2, width)
            self.blocks = nn.ModuleList(nn.ModuleList([MPLinear(width, width) for _ in range(2)])
                                        for _ in range(blocks))
            self.last = MPLinear(width, dim_out)
            self.out_gain = nn.Parameter(torch.zeros([]))
            self.dropout = nn.Dropout(dropout)
            return
        if time_in not in ("layers", "input") or time_embed not in ("sinusoidal", "fitted", "scalar"):
            raise ValueError(f"time_in must be 'layers' or 'input', time_embed 'sinusoidal', 'fitted' or 'scalar'; "
                             f"got {time_in}, {time_embed}.")
        if input_in not in ("first", "layers"):
            raise ValueError(f"input_in must be 'first' or 'layers', got {input_in}.")
        self.input = nn.Sequential(nn.Linear(dim_in, input_embed), nn.SiLU()) if input_in == "layers" else None
        x_width = input_embed if input_in == "layers" else 0
        self.embed, self.time_in, self.time_embed, self.residual = embed, time_in, time_embed, residual
        time_width = 1 if time_embed == "scalar" else embed
        self.time = None if time_embed == "scalar" else nn.Sequential(nn.Linear(embed, embed), nn.SiLU())
        per_layer = time_width if time_in == "layers" else 0
        self.first = _Layer(dim_in + (time_width if time_in == "input" else 0), width, per_layer, norm, dropout,
                            x_width)
        self.blocks = nn.ModuleList(nn.ModuleList([_Layer(width, width, per_layer, norm, dropout, x_width)
                                                   for _ in range(2)]) for _ in range(blocks))
        self.last = nn.Linear(width, dim_out)
        if zero_init:
            nn.init.zeros_(self.last.weight)
            nn.init.zeros_(self.last.bias)

    def forward(self, features: torch.Tensor, level: torch.Tensor) -> torch.Tensor:
        """features [B, dim_in], level [B] (the noise level) -> [B, dim_out]."""
        if self.mp:
            ones = torch.ones_like(features[:, :1])
            h = mp_silu(self.first(torch.cat([math.sqrt(3) * features, level[:, None].to(features.dtype), ones], 1)))
            for block in self.blocks:
                h1 = h
                for layer in block:
                    h1 = self.dropout(mp_silu(layer(h1)))
                h = mp_sum(h, h1, 0.3)
            return self.last(h, gain=self.out_gain)
        if self.time_embed == "fitted":  # of c = log(s) / 4 itself, at the frequencies FITTED_PERIODS
            temb = self.time(fitted_embedding(level, self.embed).to(features.dtype))
        elif self.time is not None:
            temb = self.time(timestep_embedding(1000 * level, self.embed).to(features.dtype))
        else:
            temb = level[:, None].to(features.dtype)
        xemb = self.input(features) if self.input is not None else None
        if self.time_in == "input":
            features = torch.cat([features, temb], dim=1)
        h = self.first(features, temb, xemb)
        for block in self.blocks:
            h1 = h
            for layer in block:
                h1 = layer(h1, temb, xemb)
            h = h + h1 if self.residual else h1
        return self.last(h)
