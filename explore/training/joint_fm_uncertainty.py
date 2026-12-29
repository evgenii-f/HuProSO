"""Fit per-joint endpoint uncertainty on frozen Joint FM features, PoseDFlow c10.

PYTHONPATH=src python -m explore.training.joint_fm_uncertainty --device mps --rank 4
"""

import argparse
import json
import time
from pathlib import Path

import torch

from explore.training.joint_fm_full import BATCH, SEED, STEPS, pair
from explore.training.joint_fm_score import ROOT, sigma
from hp.evaluation.data import load_reference
from hp.evaluation.pareto import ROTATIONS
from hp.models.poserfm import PoseRFM, log_frame, random_rotations
from hp.models.rsgm import RSGM, exp_frame

DEFAULT_ROOT = ROOT / "ws2_s10_lr001/full_s10"


def frozen_joint(root, device):
    nets = pair("cpu").eval().requires_grad_(False)
    nets.load_state_dict(torch.load(root / f"ema_{STEPS}.pt", weights_only=True, map_location="cpu"))
    return nets["joint"].to(device)


class FactorHead(torch.nn.Module):
    """Per-joint diagonal plus pose-dependent factors in standardized coordinates."""

    def __init__(self, width, joints, rank, device):
        super().__init__()
        self.diagonal = torch.nn.Linear(width, joints, device=device)
        self.factors = torch.nn.Linear(width, 3 * joints * rank, device=device)
        self.rank = rank

    def forward(self, h):
        # Small, nonzero initialization scale so gradients reach both branches.
        return self.diagonal(h).clamp(-12, 6), 0.1 * self.factors(h).reshape(len(h), -1, self.rank)


def make_head(model, rank, device):
    if rank:
        return FactorHead(model.v.in_features, model.num_joints, rank, device)
    return torch.nn.Linear(model.v.in_features, model.num_joints, device=device)


def load_head(folder, model):
    weights = torch.load(folder / "head.pt", map_location="cpu", weights_only=True)
    rank = weights["factors.weight"].size(0) // (3 * model.num_joints) if "factors.weight" in weights else 0
    head = make_head(model, rank, "cpu")
    head.load_state_dict(weights)
    return head.eval().requires_grad_(False).to(model.device)


def draw(poses, noise, rng, t=None):
    clean = poses.double()
    source = random_rotations(clean.shape[:2], rng, dtype=clean.dtype)
    if t is None:
        t = 0.002 + 0.996 * torch.rand(len(clean), generator=rng, dtype=clean.dtype)
    center, _ = PoseRFM.conditional_path(source, clean, t)
    heat = sigma(t)[:, None].square().expand(-1, clean.shape[1])
    x = exp_frame(center, noise.tangent_noise(heat, rng))
    return x, t, log_frame(x, clean)


def predict(model, head, x, t):
    """Velocity, per-joint log variance and optional standardized factors."""
    h = model.trunk(torch.cat([x.flatten(1), t[:, None]], 1))
    logvar, factor = head(h) if isinstance(head, FactorHead) else (head(h).clamp(-12, 6), None)
    return model.v(h).reshape(len(x), model.num_joints, 3), logvar, factor


def variance(logvar, t):
    return (1 - t[:, None]).square() * logvar.exp()


def covariance(logvar, factor, t):
    """Physical displacement covariance D^(1/2) (I + F Fᵀ) D^(1/2)."""
    diag = variance(logvar, t).repeat_interleave(3, 1)
    cov = torch.diag_embed(diag)
    if factor is not None:
        scaled = diag.sqrt().unsqueeze(-1) * factor
        cov = cov + scaled @ scaled.mT
    return cov


def loss_fn(v, logvar, t, displacement, factor=None):
    """Gaussian NLL per velocity coordinate, omitting the additive constant."""
    residual = displacement / (1 - t[:, None, None]) - v
    if factor is None:
        return (logvar + residual.square().mean(-1) * (-logvar).exp()).mean() / 2
    # Woodbury and the determinant lemma reduce both terms to a rank-sized solve.
    z = (residual * (-0.5 * logvar).exp().unsqueeze(-1)).flatten(1)
    gram = factor.mT @ factor + torch.eye(factor.size(-1), device=v.device, dtype=v.dtype)
    chol = torch.linalg.cholesky(gram)
    proj = torch.linalg.solve_triangular(chol, factor.mT @ z.unsqueeze(-1), upper=False)
    quad = z.square().sum(1) - proj.square().sum((1, 2))
    logdet = 3 * logvar.sum(1) + 2 * chol.diagonal(dim1=-2, dim2=-1).log().sum(1)
    return (logdet + quad).mean() / (2 * z.size(1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--batch", type=int, default=BATCH)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--rank", type=int, default=0, help="Number of shared covariance factors, 0 for diagonal")
    args = parser.parse_args()
    if not 0 <= args.rank < 57:
        parser.error("Expected 0 <= rank < 57")
    if min(args.steps, args.batch) <= 0 or not 0 < args.lr < float("inf"):
        parser.error("Expected positive steps, batch size and finite positive learning rate")
    torch.set_num_threads(5)
    suffix = f"_rank{args.rank}" if args.rank else ""
    out = args.out or args.root / f"uncertainty{suffix}_{args.steps}"
    out.mkdir(parents=True, exist_ok=False)
    model = frozen_joint(args.root, args.device)
    torch.manual_seed(args.seed)
    rng = torch.Generator().manual_seed(args.seed)
    head = make_head(model, args.rank, args.device)
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr)
    noise = RSGM(19, hidden=(8,), beta_f=7.5, loss_t_min=0.002)
    train = load_reference("train", ROTATIONS, "posedflow")
    settings = dict(vars(args), out=out, train_size=len(train), checkpoint=args.root / f"ema_{STEPS}.pt")
    (out / "settings.json").write_text(json.dumps(settings, default=str, indent=2))
    print(settings, flush=True)
    start = time.monotonic()
    with (out / "train.jsonl").open("w") as log:
        for step in range(1, args.steps + 1):
            poses = train[torch.randint(len(train), (args.batch,), generator=rng)]
            x, t, displacement = (z.float().to(args.device) for z in draw(poses, noise, rng))
            v, logvar, factor = predict(model, head, x, t)
            loss = loss_fn(v, logvar, t, displacement, factor)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            row = dict(step=step, loss=loss.item(), seconds=time.monotonic() - start)
            print(json.dumps(row, allow_nan=False), file=log)
            if step == 1 or step % 500 == 0 or step == args.steps:
                log.flush()
                print(row, flush=True)
    if not all(p.isfinite().all() for p in head.parameters()):
        raise FloatingPointError("Nonfinite head weights")
    torch.save(head.cpu().state_dict(), out / "head.pt")


if __name__ == "__main__":
    main()
