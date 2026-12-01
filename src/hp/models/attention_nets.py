"""Self-attention over the joints as the score network of RSGM (net="attn"; docs/attention_score_plan.md).

The joints are tokens. Every token is processed by the same weights; only a learned embedding of the joint tells them
apart. Their interactions come from attention, global from the first layer, with a learned bias by the distance of
two joints on the kinematic tree (as Graphormer's spatial encoding, Ying et al. 2021). The time modulates every block
by AdaLN-zero (DiT, Peebles & Xie 2023):

    h_j  = Linear(token_j) + e_j                  token_j = vec(x_j), or [vec(x_j), vec(G_j)] (global_rot)
    c    = MLP(sinusoidal(1000 level))
    L blocks, each with (shift, scale, gate) x 2 = Linear(SiLU(c)), zero-initialized:
      y  = LN(h) (1 + scale_1) + shift_1
      h  = h + gate_1 Dropout(Attention(y) with logits q.k / sqrt(d) + b_head[dist(i, k)])
      y  = LN(h) (1 + scale_2) + shift_2
      h  = h + gate_2 Dropout(MLP(y))
    out_j = Linear(LN(h_j) (1 + scale) + shift)   3 numbers per joint, the scaled score; zero-initialized

At initialization the output is 0, as RSGM's other networks with zero_init. The attention is written out with einsum
and softmax (no nn.MultiheadAttention or fused kernels), so that torch.func can vmap and differentiate the network
(the exact divergence of RSGM's log_prob). Nothing is equivariant: a pose prior has no rotation symmetry to keep.
"""
import math
from collections import deque
from typing import Optional, Sequence

import torch
from torch import nn

from hp.models.score_nets import timestep_embedding


def tree_distances(parents: Sequence[int]) -> torch.Tensor:
    """The number of edges [J, J] between two joints on the kinematic tree, with the root (parent -1, not a joint
    itself) as an extra node, so that the joints that hang from the root are two edges apart through it."""
    j = len(parents)
    neighbours = [[] for _ in range(j + 1)]  # node j is the root
    for child, parent in enumerate(parents):
        p = j if parent < 0 else parent
        neighbours[child].append(p)
        neighbours[p].append(child)
    out = torch.zeros(j, j, dtype=torch.long)
    for start in range(j):
        dist = {start: 0}
        queue = deque([start])
        while queue:
            node = queue.popleft()
            for n in neighbours[node]:
                if n not in dist:
                    dist[n] = dist[node] + 1
                    queue.append(n)
        out[start] = torch.tensor([dist[k] for k in range(j)])
    return out


def _modulate(h: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return nn.functional.layer_norm(h, h.shape[-1:]) * (1 + scale[:, None]) + shift[:, None]


class Block(nn.Module):
    def __init__(self, width: int, heads: int, dropout: float, mlp_ratio: int = 4):
        super().__init__()
        self.heads = heads
        self.ada = nn.Linear(width, 6 * width)
        self.qkv = nn.Linear(width, 3 * width)
        self.proj = nn.Linear(width, width)
        self.mlp = nn.Sequential(nn.Linear(width, mlp_ratio * width), nn.SiLU(), nn.Linear(mlp_ratio * width, width))
        self.dropout = nn.Dropout(dropout)
        nn.init.zeros_(self.ada.weight)
        nn.init.zeros_(self.ada.bias)

    def forward(self, h: torch.Tensor, c: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        """h [B, J, W], c [B, W] (after SiLU), bias [H, J, J] -> [B, J, W]."""
        b, j, w = h.shape
        shift1, scale1, gate1, shift2, scale2, gate2 = self.ada(c).chunk(6, dim=-1)
        y = _modulate(h, shift1, scale1)
        q, k, v = self.qkv(y).reshape(b, j, 3, self.heads, w // self.heads).unbind(2)  # [B, J, H, D] each
        logits = torch.einsum("bihd,bkhd->bhik", q, k) / math.sqrt(w // self.heads) + bias
        attended = torch.einsum("bhik,bkhd->bihd", logits.softmax(-1), v).reshape(b, j, w)
        h = h + gate1[:, None] * self.dropout(self.proj(attended))
        y = _modulate(h, shift2, scale2)
        return h + gate2[:, None] * self.dropout(self.mlp(y))


class AttentionScoreNet(nn.Module):
    def __init__(self, num_joints: int, parents: Sequence[int], width: int = 256, layers: int = 4, heads: int = 4,
                 dropout: float = 0.0, global_rot: bool = False, time_embed: int = 256):
        """parents: the parent of every joint among them (-1: the root), for the distances of the bias."""
        super().__init__()
        if width % heads:
            raise ValueError(f"the width {width} must be a multiple of the heads {heads}.")
        if len(parents) != num_joints:
            raise ValueError(f"parents has {len(parents)} entries, the model {num_joints} joints.")
        self.num_joints, self.global_rot, self.time_embed = num_joints, global_rot, time_embed
        dist = tree_distances(parents)
        self.register_buffer("dist", dist, persistent=False)
        self.distance_bias = nn.Parameter(torch.zeros(heads, int(dist.max()) + 1))
        self.token_in = nn.Linear(18 if global_rot else 9, width)
        self.joint = nn.Parameter(torch.randn(num_joints, width) * 0.02)
        self.time = nn.Sequential(nn.Linear(time_embed, width), nn.SiLU(), nn.Linear(width, width))
        self.blocks = nn.ModuleList(Block(width, heads, dropout) for _ in range(layers))
        self.ada_out = nn.Linear(width, 2 * width)
        self.out = nn.Linear(width, 3)
        for layer in (self.ada_out, self.out):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x: torch.Tensor, g: Optional[torch.Tensor], level: torch.Tensor) -> torch.Tensor:
        """x [B, J, 3, 3] the rotations relative to the parents, g [B, J, 3, 3] relative to the root (global_rot, else
        None), level [B] the noise level -> [B, 3J]."""
        b, j = x.shape[0], self.num_joints
        tokens = x.reshape(b, j, 9)
        if self.global_rot:
            tokens = torch.cat([tokens, g.reshape(b, j, 9)], dim=-1)
        h = self.token_in(tokens) + self.joint.to(x.dtype)
        c = nn.functional.silu(self.time(timestep_embedding(1000 * level, self.time_embed).to(x.dtype)))
        bias = self.distance_bias.to(x.dtype)[:, self.dist]  # [H, J, J]
        for block in self.blocks:
            h = block(h, c, bias)
        shift, scale = self.ada_out(c).chunk(2, dim=-1)
        return self.out(_modulate(h, shift, scale)).reshape(b, 3 * j)
