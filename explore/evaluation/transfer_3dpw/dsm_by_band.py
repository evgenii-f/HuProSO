"""Where along the noise scale do the noise-level experts score held-out and 3DPW poses worse than their base?

Paired denoising (DSM) loss of the expert cascade kx123 against its base s10 (fact_RDW s10). Both models use their EMA
weights: completion samples with them, and the base inside kx123 is s10's weights_ema. Both see the same pose, noise
level t, noise draw and target, so the noise of the target cancels in the difference. t is log-uniform on
[0.002, 0.3]; the result is reported per band of t, with the edges of kx123's experts (0.006, 0.02, 0.06) as band
edges, as the mean difference +- its 95% interval, with the loss of s10 in brackets. Above 0.06 kx123 is s10, so the
difference there must be exactly 0 (a check of the weights).

Poses: training (c10), AMASS test (5000), V4 validation (1000), 3DPW test (3500) and 3DPW validation (1000, every
10th pose of its 12 sequences, ~/data/AMASS_rotations_3dpw_valid). Descriptive only, nothing is chosen on them.

kx123 is an rsgm_multiband model (hp.models.band), which exists only on the branch experimental/noise-expert until that
branch is merged. Until then, run this script with the hp of that branch, from its checkout (here ~/Documents/HuProSO
is the checkout that holds this script):

    cd ~/Documents/HuProSO-expert
    PYTHONPATH=src python ~/Documents/HuProSO/explore/evaluation/transfer_3dpw/dsm_by_band.py

After the merge, from the root: python explore/evaluation/transfer_3dpw/dsm_by_band.py --draws 16000. About 10
seconds on the Mac CPU for the default 16000 draws per set.
"""
import argparse
from pathlib import Path
from typing import Optional

import numpy as np
import roma
import torch

from hp.evaluation.completion import KEEP
from hp.evaluation.data import load_reference
from hp.models import igso3
from hp.models.io import load_model
from hp.models.rsgm import exp_frame

EXP = Path("~/data/experiments").expanduser()
MODELS = {"s10": EXP / "factorial/rsgm_posedflow_fact_RDW_s10/run_0001", "kx123": EXP / "noise_expert/band/kx123"}
T_LO, T_HI = 0.002, 0.3
EDGES = [0.002, 0.006, 0.02, 0.06, 0.3]


def losses(models: dict, x0: torch.Tensor, t: torch.Tensor, g: torch.Generator) -> dict:
    """Per draw the loss of every model at the same x_t and target (the noise of the base, models["s10"])."""
    base = models["s10"]
    s = base.joint_s(t)
    omega = base.angles.sample(s, g)
    axis = igso3.random_axes((len(t), base.num_joints), g)
    xt = exp_frame(x0, omega[..., None] * axis)
    std = base.std(t)
    target = std[:, None, None] * igso3.d_log_density(omega, s)[..., None] * axis
    out = {}
    with torch.no_grad():
        for name, m in models.items():
            score = m.score(xt.to(m.dtype), t.to(m.dtype)).double()
            out[name] = ((score * std[:, None, None] - target) ** 2).sum(dim=(1, 2))
    return out


def draw(models: dict, poses: torch.Tensor, n: int, g: torch.Generator, batch: int = 4000):
    """n draws of a random pose and t log-uniform on [T_LO, T_HI]; returns t [n] and the losses [n] per model."""
    ts, ls = [], {k: [] for k in models}
    for start in range(0, n, batch):
        k = min(batch, n - start)
        idx = torch.randint(len(poses), (k,), generator=g)
        t = torch.exp(np.log(T_LO) + (np.log(T_HI) - np.log(T_LO)) * torch.rand(k, dtype=torch.float64, generator=g))
        out = losses(models, poses[idx].double(), t, g)
        ts.append(t)
        for name in models:
            ls[name].append(out[name])
    return torch.cat(ts), {k: torch.cat(v) for k, v in ls.items()}


def model_poses(file: str, step: int = 10, n: Optional[int] = None) -> torch.Tensor:
    """Every step-th pose of a PoseD-Flow-format file (the first n), as the 19 model joints [n, 19, 3, 3], float64."""
    q = torch.as_tensor(torch.load(Path(file).expanduser(), weights_only=True))
    return roma.unitquat_to_rotmat(q[::step, 1:22].double())[:n, KEEP]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--draws", type=int, default=16000, help="draws per set")
    args = parser.parse_args()

    models = {k: load_model(v, weights="weights_ema").double().eval() for k, v in MODELS.items()}
    sets = {"train": load_reference("train", "~/data/AMASS_rotations_posedflow_c10", "posedflow"),
            "AMASS test": model_poses("~/data/AMASS_rotations_posedflow_c10/PoseDFlow_test.pt", n=5000),
            "V4": model_poses("~/data/AMASS_rotations_v4/PoseDFlow_valid.pt", step=1),
            "3DPW": model_poses("~/data/AMASS_rotations_3dpw/PoseDFlow_test.pt", n=3500),
            "3DPW valid": model_poses("~/data/AMASS_rotations_3dpw_valid/PoseDFlow_test.pt", n=1000)}
    print("paired loss kx123 - s10 (95% CI over draws); s10 loss in brackets")
    print(f"{'set':11s} " + " ".join(f"{f'[{a:g},{b:g})':>26s}" for a, b in zip(EDGES[:-1], EDGES[1:])))
    for name, poses in sets.items():
        g = torch.Generator().manual_seed(0)
        t, ls = draw(models, poses.double(), args.draws, g)
        cells = []
        for a, b in zip(EDGES[:-1], EDGES[1:]):
            sel = (t >= a) & (t < b)
            d = ls["kx123"][sel] - ls["s10"][sel]
            cells.append(f"{d.mean():+7.2f}±{1.96 * d.std() / sel.sum() ** 0.5:5.2f} [{ls['s10'][sel].mean():6.1f}]")
        print(f"{name:11s} " + " ".join(f"{c:>26s}" for c in cells), flush=True)


if __name__ == "__main__":
    main()
