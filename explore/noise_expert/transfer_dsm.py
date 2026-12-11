"""Paired denoising (DSM) loss per diffusion time t of s10 and kx123 (both EMA weights) on four pose sets: AMASS
training (c10), AMASS test, 3DPW test and 3DPW validation; 3000 poses per set (a seed-0 draw), the same noise for
both models (the loss draws its noise from a fixed seed in eval mode), in batches of 50. A batch whose loss is above
10 times the median batch loss of its set and t, for either model, is dropped for both and counted: s10 explodes on a
few implausible poses of 3DPW's validation split (two parkour frames with joints bent by 150-175 deg), which would
dominate the mean. Below t 0.06 kx123 uses its experts, above it is s10, so the difference there is 0 by
construction. Report: docs/experiments/2026-12-02_small_noise_expert.md, section "2026-12-11: check on 3DPW".

    PYTHONPATH=src python explore/noise_expert/transfer_dsm.py
"""
import copy
from pathlib import Path

import numpy as np
import roma
import torch

from hp.evaluation.completion import KEEP
from hp.models.io import load_model

DATA = Path("~/data").expanduser()
S10 = DATA / "experiments/factorial/rsgm_posedflow_fact_RDW_s10/run_0001"
KX123 = DATA / "experiments/noise_expert/band/kx123"
SETS = {"AMASS train": ("AMASS_rotations_posedflow_c10/PoseDFlow_train.pt", 1),
        "AMASS test": ("AMASS_rotations_posedflow_c10/PoseDFlow_test.pt", 10),
        "3DPW test": ("AMASS_rotations_3dpw/PoseDFlow_test.pt", 10),
        "3DPW valid": ("AMASS_rotations_3dpw_valid/PoseDFlow_test.pt", 1)}
TS = [0.003, 0.006, 0.012, 0.025, 0.05, 0.09, 0.2]
N = 3000


def poses(file, every, dev):
    q = torch.as_tensor(torch.load(DATA / file, weights_only=True))[::every, 1:22]
    q = q[np.random.default_rng(0).choice(len(q), N, replace=False)]
    return roma.unitquat_to_rotmat(q.double()).float()[:, KEEP].to(dev)


@torch.no_grad()
def batch_losses(model, x, t):
    m = copy.copy(model)
    m.loss_t_min, m.loss_t_max = t, t * (1 + 1e-9)
    return np.array([m.loss(x[i:i + 50]).item() for i in range(0, len(x), 50)])


def main():
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    s10 = load_model(S10, dev, "weights_ema").eval()
    kx = load_model(KX123, dev, "weights_ema").eval()
    sets = {name: poses(f, e, dev) for name, (f, e) in SETS.items()}
    print(f"DSM loss per t, {N} poses per set; s10 / kx123 / kx123 - s10 (batches of 50 dropped)\n")
    print("| t | " + " | ".join(sets) + " |")
    print("|---" * (len(sets) + 1) + "|")
    for t in TS:
        cells = []
        for x in sets.values():
            a, b = batch_losses(s10, x, t), batch_losses(kx, x, t)
            keep = (a < 10 * np.median(a)) & (b < 10 * np.median(b))
            a, b = a[keep].mean(), b[keep].mean()
            cells.append(f"{a:.2f} / {b:.2f} / {b - a:+.2f}" + (f" ({(~keep).sum()})" if (~keep).any() else ""))
        print(f"| {t} | " + " | ".join(cells) + " |", flush=True)


if __name__ == "__main__":
    main()
