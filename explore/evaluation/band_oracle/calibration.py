"""Calibration of the score by noise level: is s_theta too strong (over-confident) at some t, on training and on held-out
poses?

For poses x0 and times t, x_t = x0 exp(eps) with eps of IGSO(3) at s(t) (the same draw for every model), and

    slope a(t) = sum <target, s_theta(x_t, t)> / sum |s_theta(x_t, t)|^2,   target = grad log p(x_t | x0)

(the regression of the DSM target on the network's score; both in the frame of x_t). If s_theta is E[target | x_t],
a = 1; a < 1: the score is larger than the data supports (a post-hoc multiplier a(t) is the best scale of it in the
DSM loss). The same on the training poses and on held-out poses separates a bias of the network from memorization.

Second check (--tweedie, t <= 0.26): with v = log(x_t^T x0) the noise from x_t, the Gaussian posterior of the anneal
has mean s score and covariance s (I + s H) (H the symmetric Jacobian of the score); the mean of
(v - mean)^T cov^-1 (v - mean) is 3J = 57 when both are right, larger when the posterior is too narrow or its mean is
wrong.

    PYTHONPATH=src python explore/evaluation/band_oracle/calibration.py --models kx123 s10 1536x6
"""
import argparse
import json
import sys
from pathlib import Path

import roma
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OUT, model_path  # noqa: E402

from hp.evaluation import pareto as P  # noqa: E402
from hp.hmr.anneal import AnnealSettings, score_jacobian, tweedie_precision  # noqa: E402
from hp.models import igso3  # noqa: E402
from hp.models.rsgm import exp_frame  # noqa: E402
from hp.models.posedflow import KEEP  # noqa: E402

TIMES = (0.003, 0.006, 0.01, 0.02, 0.035, 0.06, 0.09, 0.12, 0.18, 0.26, 0.4, 0.6, 1.0)
FLOOR = AnnealSettings().floor
ROTATIONS = Path("~/data/AMASS_rotations_posedflow_c10").expanduser()


def poses(split: str, n: int, seed: int = 0) -> torch.Tensor:
    """n random poses [n, 19, 3, 3] (float64) of a split of the c10 data."""
    q = torch.as_tensor(torch.load(ROTATIONS / f"PoseDFlow_{split}.pt", weights_only=True))
    pick = torch.randperm(len(q), generator=torch.Generator().manual_seed(seed))[:n]
    return roma.unitquat_to_rotmat(q[pick, 1:22].double())[:, KEEP]


def noise(model, x0: torch.Tensor, t: float, seed: int) -> tuple:
    """(x_t, eps, s): x_t = x0 exp(eps), eps of IGSO(3) at s(t) (isotropic models), float64 on the CPU."""
    g = torch.Generator().manual_seed(seed)
    s = model.s(torch.full((len(x0),), t, dtype=torch.float64))[:, None].expand(-1, x0.shape[1]).contiguous()
    omega = model.angles.sample(s, g)
    eps = omega[..., None] * igso3.random_axes(s.shape, g, device=s.device)
    return exp_frame(x0, eps), eps, s


def boot_ratio(num: torch.Tensor, den: torch.Tensor, reps: int = 1000) -> tuple:
    """sum num / sum den and its 95 % bootstrap interval over the poses."""
    idx = torch.randint(len(num), (reps, len(num)), generator=torch.Generator().manual_seed(1))
    r = num[idx].sum(1) / den[idx].sum(1)
    lo, hi = torch.quantile(r, torch.tensor([0.025, 0.975], dtype=r.dtype))
    return float(num.sum() / den.sum()), float(lo), float(hi)


@torch.no_grad()
def slope(model, x0: torch.Tensor, t: float, seed: int, batch: int) -> dict:
    xt, eps, s = noise(model, x0, t, seed)
    omega = eps.norm(dim=-1)
    target = igso3.d_log_density(omega, s)[..., None] * eps / omega.clamp_min(1e-12)[..., None]
    pred = torch.cat([model.score(xt[i:i + batch].float(), torch.full((len(xt[i:i + batch]),), t)).double()
                      for i in range(0, len(xt), batch)])
    num, den = (target * pred).sum((1, 2)), (pred ** 2).sum((1, 2))
    a, lo, hi = boot_ratio(num, den)
    # the fraction of the target's energy the score explains, and the score's norm against the best scale's
    loss = ((pred - target) ** 2).sum((1, 2)).mean()
    best = ((a * pred - target) ** 2).sum((1, 2)).mean()
    return {"slope": a, "lo": lo, "hi": hi, "loss_gain": float(1 - best / loss),
            "pred_norm": float(den.mean().sqrt()), "target_norm": float((target ** 2).sum((1, 2)).mean().sqrt())}


def tweedie(model, x0: torch.Tensor, t: float, seed: int, batch: int, floors=()) -> dict:
    xt, eps, s = noise(model, x0, t, seed)
    s0 = float(s[0, 0])
    v = -eps.reshape(len(eps), -1)  # x0 = x_t exp(-eps): the noise seen from x_t
    out = []
    for i in range(0, len(xt), batch):
        x = xt[i:i + batch].float()
        score, jac = score_jacobian(model, x, torch.full((len(x),), t))
        precision, values = tweedie_precision(jac, s0, FLOOR)  # the anneal's posterior (eigenvalues clipped)
        r = v[i:i + batch] - s0 * score.double().reshape(len(x), -1)
        maha = (r[:, :, None] * (precision @ r[:, :, None])).sum((1, 2))
        mean_only = (r ** 2).sum(1) / s0  # with the covariance s I: the error of the mean alone
        prior = (v[i:i + batch] ** 2).sum(1) / s0  # no score at all: the noise itself, ~57
        other = [(r[:, :, None] * (tweedie_precision(jac, s0, f)[0] @ r[:, :, None])).sum((1, 2)) for f in floors]
        out.append((maha, mean_only, prior, (values < FLOOR).double().sum(1), (values > 1).double().sum(1), *other))
    maha, mean_only, prior, low, high, *other = (torch.cat(z) for z in zip(*out))
    return {"maha": float(maha.mean()), "maha_median": float(maha.median()), "mean_only": float(mean_only.mean()),
            "no_score": float(prior.mean()), "eig_clipped_low": float(low.mean()), "eig_above_1": float(high.mean()),
            **{f"maha_floor{f:g}": float(m.mean()) for f, m in zip(floors, other)}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=["kx123", "s10"])
    parser.add_argument("--weights", default="weights_ema")
    parser.add_argument("--poses", type=int, default=2000)
    parser.add_argument("--tweedie", type=int, default=300, help="poses for the Tweedie check (0: skip)")
    parser.add_argument("--times", type=float, nargs="+", default=list(TIMES))
    parser.add_argument("--floors", type=float, nargs="*", default=[], help="also the Tweedie check with these floors")
    parser.add_argument("--suffix", default="", help="appended to the output file's name")
    parser.add_argument("--batch", type=int, default=500)
    parser.add_argument("--out", type=Path, default=OUT / "calibration")
    args = parser.parse_args()
    torch.set_grad_enabled(False)
    args.out.mkdir(parents=True, exist_ok=True)
    data = {split: poses(split, args.poses) for split in ("train", "valid")}
    for name in args.models:
        model = P.load_model(model_path(name), device="cpu", weights=args.weights)
        model.eval()
        rows = []
        for t in args.times:
            for split, x0 in data.items():
                seed = int(t * 1e6)  # the same noise for every model and both splits
                row = {"model": name, "t": t, "sqrt_s": float(model.s(torch.tensor(t, dtype=torch.float64))) ** 0.5,
                       "split": split, **slope(model, x0, t, seed, args.batch)}
                if args.tweedie and t <= 0.26:
                    with torch.enable_grad():
                        row.update(tweedie(model, x0[:args.tweedie], t, seed, 50, args.floors))
                rows.append(row)
                print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}), flush=True)
        path = args.out / f"{name}_{args.weights}{args.suffix}.json"
        path.with_suffix(".part").write_text(json.dumps(rows, indent=1))
        path.with_suffix(".part").rename(path)


if __name__ == "__main__":
    main()
