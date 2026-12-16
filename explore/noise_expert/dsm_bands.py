"""DSM loss per band of t, paired against s10 (docs/noise_expert_plan.md, "A continuum of experts"): how much closer a
row fits training poses, and how it does on held-out poses near training (AMASS test, V4) and far from it (3DPW
validation, explore/noise_expert/fresh_3dpw.py --split validation).

For every set and every time the noisy poses and their targets are drawn once (seeded, float64 on the CPU) and every
model is scored on the same draws, so the differences are paired per pose. A band's loss of a pose is the mean over 4
log-spaced times inside the band. Intervals: 2000 bootstrap draws over the poses.

    PYTHONPATH=src python explore/noise_expert/dsm_bands.py
"""
import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from hp.evaluation import pareto as P  # noqa: E402
from hp.evaluation.completion import KEEP, test_poses, valid_poses  # noqa: E402
from hp.evaluation.data import load_reference  # noqa: E402
from hp.models import igso3  # noqa: E402
from hp.models.io import load_model  # noqa: E402
from hp.models.rsgm import exp_frame  # noqa: E402

DEV = "mps" if torch.backends.mps.is_available() else "cpu"
EXP = Path("~/data/experiments").expanduser()
MODELS = {"s10": EXP / "factorial/rsgm_posedflow_fact_RDW_s10/run_0001",
          "kx123": EXP / "noise_expert/band/kx123",
          **{c: EXP / f"noise_expert/continuum/rsgm_posedflow_{c}_s10/run_0001"
             for c in ("ct16_l0.25", "ct16_l0.5", "ct16_l1.0", "ct1")}}
BANDS = [(0.002, 0.006), (0.006, 0.02), (0.02, 0.06)]
PER_BAND = 4


def band_times(lo, hi, k=PER_BAND):
    edges = np.exp(np.linspace(math.log(lo), math.log(hi), k + 1))
    return np.sqrt(edges[:-1] * edges[1:])  # the geometric middles of k equal parts in log t


def pose_sets():
    rng = np.random.default_rng(0)
    train = load_reference("train", P.ROTATIONS, "posedflow")
    sets = {"train (3000)": train[rng.choice(len(train), 3000, replace=False)]}
    del train
    sets["AMASS test (2000)"] = torch.as_tensor(test_poses(n=2000)).float()[:, KEEP]
    sets["V4 (1000)"] = torch.as_tensor(valid_poses("~/data/AMASS_rotations_v4", 1000)).float()[:, KEEP]
    sets["3DPW valid (1000)"] = torch.as_tensor(test_poses("~/data/AMASS_rotations_3dpw_valid", None)).float()[:, KEEP]
    return {k: v.contiguous().double() for k, v in sets.items()}


def draws(model, x0, t, seed):
    """Noisy poses x_t, targets std * grad log p_t(x_t | x_0) and std, as RSGM.loss draws them (isotropic)."""
    g = torch.Generator().manual_seed(seed)
    n, j = x0.shape[:2]
    tt = torch.full((n,), float(t), dtype=torch.float64)
    s, std = model.joint_s(tt), model.joint_std(tt)
    omega = model.angles.sample(s, g)
    axis = igso3.random_axes((n, j), g, device="cpu")
    xt = exp_frame(x0, omega[..., None] * axis)
    target = std[..., None] * igso3.d_log_density(omega, s)[..., None] * axis
    return xt, target, std


@torch.no_grad()
def per_pose_loss(model, xt, target, std, t, batch=1000):
    out = []
    for i in range(0, len(xt), batch):
        x = xt[i:i + batch].float().to(DEV)
        tt = torch.full((len(x),), float(t), device=DEV)
        scaled = model.score(x, tt).cpu().double() * std[i:i + batch, ..., None]
        out.append(((scaled - target[i:i + batch]) ** 2).sum(dim=(1, 2)))
    return torch.cat(out).numpy()


def main():
    models = {k: load_model(p, DEV, "weights_ema") for k, p in MODELS.items() if (p / "weights_ema.pt").exists()}
    sets = pose_sets()
    print(f"models: {list(models)}; sets: {', '.join(f'{k} {tuple(v.shape)}' for k, v in sets.items())}")
    boot = np.random.default_rng(1)
    for name, x0 in sets.items():
        loss = {m: np.zeros((len(BANDS), len(x0))) for m in models}
        for b, (lo, hi) in enumerate(BANDS):
            for k, t in enumerate(band_times(lo, hi)):
                xt, target, std = draws(models["s10"], x0, t, seed=1000 * b + k)
                for m, model in models.items():
                    loss[m][b] += per_pose_loss(model, xt, target, std, t) / PER_BAND
        idx = boot.integers(0, len(x0), (2000, len(x0)))
        print(f"\n{name}: DSM loss − s10 per band (mean [95%], and % of s10's loss)\n")
        print("| row | " + " | ".join(f"[{lo}, {hi})" for lo, hi in BANDS) + " |")
        print("|---|" + "---|" * len(BANDS))
        print("| s10 (loss) | " + " | ".join(f"{loss['s10'][b].mean():.2f}" for b in range(len(BANDS))) + " |")
        for m in models:
            if m == "s10":
                continue
            cells = []
            for b in range(len(BANDS)):
                d = loss[m][b] - loss["s10"][b]
                lo, hi = np.quantile(d[idx].mean(1), [0.025, 0.975])
                cells.append(f"{d.mean():+.2f} [{lo:+.2f}, {hi:+.2f}] ({100 * d.mean() / loss['s10'][b].mean():+.1f}%)")
            print(f"| {m} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
