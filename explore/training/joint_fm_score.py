"""Paired PoseDFlow c10 pilot. Run from the root in amass.

    PYTHONPATH=src python -m explore.training.joint_fm_score --device mps
    PYTHONPATH=src python -m explore.evaluation.joint_fm_score --device mps --task generation
    HUPROSO_BODY_MODELS=~/data/body_models PYTHONPATH=src python -m explore.evaluation.joint_fm_score --device cpu --task motion

Flow time runs from Haar to data. Given endpoints, let G be their geodesic
with body velocity u, E ~ IGSO(3, sigma(t)^2) and X = G E. The distribution
of E solves the heat equation in s = sigma^2, with generator Laplacian / 2.
Its probability flow in t is -sigma' * sigma * score. Left translation by G
adds Ad_{E^-1} u in the body frame of X. Conditional expectations of these
targets give a marginal velocity and a marginal score on the same path.
"""

import argparse
import copy
import json
import time
from pathlib import Path

import roma
import torch
from torch import nn

from hp.evaluation.data import load_reference
from hp.evaluation.pareto import ROTATIONS
from hp.models.poserfm import PoseRFM, random_rotations
from hp.models.rsgm import RSGM, exp_frame

ROOT = Path("~/data/experiments/joint_fm_score").expanduser()
SEEDS = (2512, 2513, 2514)
STEPS, BATCH = 2000, 512
HIDDEN = (512,) * 3


def sigma(t):
    return 1.2 * t * (1 - t)


def conditional_targets(u, e, scaled_score, t):
    transported = (e.mT @ u[..., None]).squeeze(-1)
    return transported - 1.2 * (1 - 2 * t[:, None, None]) * scaled_score


class Joint(nn.Module):
    """Shared trunk with velocity and sigma-scaled score readouts."""

    def __init__(self, flow):
        super().__init__()
        self.num_joints = flow.num_joints
        self.trunk = flow.net[:-1]
        self.v = flow.net[-1]
        self.q = nn.Linear(self.v.in_features, self.v.out_features)

    @property
    def device(self):
        return self.v.weight.device

    @property
    def dtype(self):
        return self.v.weight.dtype

    def forward(self, x, t):
        h = self.trunk(torch.cat((x.flatten(1), t[:, None]), 1))
        return tuple(head(h).reshape(len(x), self.num_joints, 3) for head in (self.v, self.q))

    def velocity(self, x, t):
        return self(x, t)[0]

    def score(self, x, t):
        """Marginal Haar score for interior times. At the endpoints sigma vanishes."""
        if not ((t > 0) & (t < 1)).all():
            raise ValueError("Unscaling the score requires 0 < t < 1")
        return self(x, t)[1] / sigma(t)[:, None, None]


def models(seed, device):
    torch.manual_seed(seed)
    flow = PoseRFM(19, hidden=HIDDEN)
    diffusion = RSGM(19, hidden=HIDDEN, activation="silu", beta_f=7.5, loss_t_min=0.002)
    diffusion.net.load_state_dict(flow.net.state_dict())
    nets = dict(rfm=flow, rsgm=diffusion, sfm=copy.deepcopy(flow), joint=Joint(copy.deepcopy(flow)))
    return {name: model.to(device) for name, model in nets.items()}


def flow_examples(data, diffusion, generator):
    """Use the same draws for both stochastic models, and CPU double for IGSO(3)."""
    x1 = data.double()
    x0 = random_rotations(x1.shape[:2], generator, dtype=x1.dtype)
    a = torch.rand(len(x1), generator=generator, dtype=x1.dtype)
    t = 0.002 + 0.996 * a
    center, u = PoseRFM.conditional_path(x0, x1, t)
    scale = sigma(t)
    s = scale[:, None].square().expand(-1, x1.shape[1])
    eps = diffusion.tangent_noise(s, generator)
    e = roma.rotvec_to_rotmat(eps)
    q = scale[:, None, None] * diffusion.noise_score(eps, s)
    v = conditional_targets(u, e, q, t)
    return a, t, center, u, center @ e, v, q


def examples(data, diffusion, generator, device):
    x1 = data.double()
    a, t, center, u, x, v, q = flow_examples(x1, diffusion, generator)
    # RSGM uses the opposite clock and its standard time range.
    r = 1 - 0.998 * a
    s = diffusion.joint_s(r)
    noise = diffusion.tangent_noise(s, generator)
    noisy = exp_frame(x1, noise)
    dsm = diffusion.std(r)[:, None, None] * diffusion.noise_score(noise, s)
    return tuple(z.float().to(device) for z in (t, center, u, x, v, q, r, noisy, dsm))


def losses(nets, t, center, u, x, v, q, r, noisy, dsm):
    joint_v, joint_q = nets["joint"](x, t)
    pred = nets["rsgm"].net(torch.cat((noisy.flatten(1), r[:, None]), 1)).reshape_as(dsm)
    return torch.stack(
        [
            (nets["rfm"].velocity(center, t) - u).square().mean(),
            (pred - dsm).square().mean(),
            (nets["sfm"].velocity(x, t) - v).square().mean(),
            (joint_v - v).square().mean(),
            (joint_q - q).square().mean(),
        ]
    )


def train(train_poses, valid, seed, device, root):
    start = time.monotonic()
    nets = models(seed, device)
    print(seed, {k: sum(p.numel() for p in m.parameters()) for k, m in nets.items()})
    rng = torch.Generator().manual_seed(seed + 1000)
    val = examples(valid, nets["rsgm"], torch.Generator().manual_seed(2526), device)
    optimizer = torch.optim.AdamW([p for m in nets.values() for p in m.parameters()], lr=0.002, weight_decay=1e-5)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, STEPS, eta_min=0.0001)
    history = {}
    for i in range(0, STEPS, 16):
        idx = torch.randint(len(train_poses), (BATCH * min(16, STEPS - i),), generator=rng)
        block = examples(train_poses[idx], nets["rsgm"], rng, device)
        for batch in zip(*(x.split(BATCH) for x in block)):
            optimizer.zero_grad(set_to_none=True)
            losses(nets, *batch).sum().backward()
            optimizer.step()
            schedule.step()
        step = min(i + 16, STEPS)
        if step in (80, 400, 800, 1600, STEPS):
            with torch.no_grad():
                values = losses(nets, *val).cpu()
                if not values.isfinite().all():
                    raise ValueError(f"Nonfinite loss at {step}")
                history[step] = dict(zip(("rfm", "rsgm", "sfm", "joint_v", "joint_q"), values.tolist()))
                print(seed, step, round(time.monotonic() - start, 1), history[step], flush=True)
    with (root / f"{seed}.pt").open("xb") as f:
        torch.save({k: m.cpu().state_dict() for k, m in nets.items()}, f)
    (root / f"{seed}.json").write_text(json.dumps(history, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    torch.set_num_threads(5)
    args.root.mkdir(parents=True, exist_ok=False)
    train_poses = load_reference("train", ROTATIONS, "posedflow")
    valid = load_reference("valid", ROTATIONS, "posedflow")
    print(train_poses.shape, valid.shape, flush=True)
    for seed in SEEDS:
        train(train_poses, valid, seed, args.device, args.root)


if __name__ == "__main__":
    main()
