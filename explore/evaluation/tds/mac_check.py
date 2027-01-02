"""Checks on the Mac of twisted SMC (hp.models.inpainting, particles > 1) against RePaint's repeats on the cascade kx123:
the first V4 poses, occlusion legs, K = 10, the error in deg of the hidden joints. A rough check, not a choice
(choices are made on V4 with MPVPE); it shows whether the V4 rows of explore/evaluation/tds/v4.py agree with the Mac.

    PYTHONPATH=src python explore/evaluation/tds/mac_check.py k10 --device mps      # 50 poses: t91r5, TDS P5, DPS r1
    PYTHONPATH=src python explore/evaluation/tds/mac_check.py repeats --device mps  # 100 poses: repeats as the move
    PYTHONPATH=src python explore/evaluation/tds/mac_check.py corrector --device mps  # 100 poses: Langevin corrector
"""
import argparse
import time
from pathlib import Path

import numpy as np
import roma
import torch

from hp.evaluation.completion import OCCLUSIONS, run, valid_poses
from hp.models.io import load_model

KX123 = Path("~/data/experiments/noise_expert/band/kx123").expanduser()
V4 = "~/data/AMASS_rotations_v4"
BASE = dict(schedule="edm", steps=400, replace=False)
G91, G14 = 0.03330060246460422, 0.059887721615271915  # the guidance of t91r5 and t14
CHECKS = {
    # name: (poses, batch, seed before every variant, variants with their network calls per hypothesis)
    "k10": (50, 10, False, {
        "t91r5 (2000)": dict(BASE, resample=5, guidance=G91),
        "TDS P5 tw0.01 (2000)": dict(BASE, guidance=G91, particles=5, twist=0.01),
        "DPS r1 (400)": dict(BASE, resample=1, guidance=G91)}),
    "repeats": (100, 20, True, {
        "t91r5 (2000)": dict(BASE, resample=5, guidance=G91),
        "t14 r15 (6000)": dict(BASE, resample=15, guidance=G14),
        "TDS P3 r5 tw0.01 (6000)": dict(BASE, resample=5, guidance=G91, particles=3, twist=0.01),
        "TDS P3 r5 tw1 (6000)": dict(BASE, resample=5, guidance=G91, particles=3, twist=1.0)}),
    # the repeats as Langevin moves at t of c times the step (corrector = c; c = 1 is t91r5)
    "corrector": (100, 20, True, {
        "t91r5 (2000)": dict(BASE, resample=5, guidance=G91),
        "t14 r15 (6000)": dict(BASE, resample=15, guidance=G14),
        "r5 c2 (2000)": dict(BASE, resample=5, guidance=G91, corrector=2.0),
        "r5 c4 (2000)": dict(BASE, resample=5, guidance=G91, corrector=4.0),
        "r3 c5 (1200)": dict(BASE, resample=3, guidance=G91, corrector=5.0)}),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("check", choices=list(CHECKS))
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()
    poses, batch, reseed, variants = CHECKS[args.check]
    model = load_model(KX123, args.device, weights="weights_ema")
    gt = valid_poses(V4, 1000)[:poses]
    hidden = list(OCCLUSIONS["legs"])
    print(f"kx123, {poses} V4 poses, legs, K = 10 (hidden joints, deg)\n")
    print("| variant (calls) | s | mean | best of 10 | spread |\n|---|---|---|---|---|")
    torch.manual_seed(0)
    for name, prior in variants.items():
        if reseed:
            torch.manual_seed(0)
        start = time.time()
        pred = run(model, gt, "legs", k=10, method="inpaint", progress=False, batch=batch, together=True, prior=prior)
        err = roma.rotmat_geodesic_distance(pred[:, :, hidden], gt[:, None, hidden]).mean(-1)
        spread = roma.rotmat_geodesic_distance(pred[:, :5, hidden], pred[:, 5:, hidden]).mean()
        print(f"| {name} | {time.time() - start:.0f} | {np.degrees(err.mean().item()):.2f} | "
              f"{np.degrees(err.min(1).values.mean().item()):.2f} | {np.degrees(spread.item()):.2f} |", flush=True)


if __name__ == "__main__":
    main()
