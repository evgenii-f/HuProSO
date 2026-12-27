"""The weaker acceleration term on VALIDATION chunks (failures.py --scales, workstation1, 2026-12-22): per chunk, the
Karcher mean of the 8 particles at the weights W x scale, MPJPE / MPVPE (mm) and the fit residual (sigma^2 per
coordinate, joints 4-21), against scale 1 (the full validation run smc_accel, seed 0). 100 mm, seed 1. Chunks 1 2 10
12 18 failed at scale 1 (15-18 mm worse than "ours"), chunks 0 8 14 19 25 did not. Nothing is chosen from it.

Run from the root (Mac):
    PYTHONPATH=src python explore/evaluation/denoising_smc/scale_check.py
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from anneal_denoise import PRIOR, karcher, to_body  # noqa: E402

from hp.evaluation.denoising import Body, gt_joints, metrics, noisy_joints, sequences  # noqa: E402
from hp.hmr.priors import joints_of  # noqa: E402
from hp.models.io import load_model  # noqa: E402

DATA = Path("~/data/experiments/denoising").expanduser()
FAILED, OTHERS = [1, 2, 10, 12, 18], [0, 8, 14, 19, 25]
SCALES = [1.0, 0.25, 0.1]


def main() -> None:
    own = joints_of(load_model(PRIOR))
    gt, _ = sequences("valid", n_valid=200)
    body = Body(device="cpu")
    noisy = noisy_joints(gt_joints(gt, body), 0.1)
    full = torch.load(DATA / "smc_accel/valid_100mm.pt", weights_only=True)["particles"]
    rows = {}
    for c in FAILED + OTHERS:
        for scale in SCALES:
            if scale == 1.0:
                particles = full[:, c * 60:(c + 1) * 60]
            else:
                particles = torch.load(DATA / f"smc_scale/particles_{scale:g}_{c}_1.pt", weights_only=True)
            pred = to_body(karcher(particles.double()), own)[None].float()
            m = metrics(pred, gt[c:c + 1], noisy[c:c + 1], body)
            j = body.skeleton(pred[0].double()) if hasattr(body, "skeleton") else None
            residual = float(((j.float() - noisy[c]) ** 2)[:, 4:].mean() / 0.1 ** 2)
            rows[c, scale] = (float(m["mpjpe"].mean()), float(m["mpvpe"].mean()), residual)
    print("| chunk | " + " | ".join(f"scale {s:g}" for s in SCALES) + " |")
    print("|---|" + "---|" * len(SCALES))
    for c in FAILED + OTHERS:
        cells = [f"{rows[c, s][0]:.1f} / {rows[c, s][1]:.1f} ({rows[c, s][2]:.2f})" for s in SCALES]
        print(f"| {c}{' (failed)' if c in FAILED else ''} | " + " | ".join(cells) + " |")
    for name, group in (("failed", FAILED), ("others", OTHERS), ("all 10", FAILED + OTHERS)):
        means = [[sum(rows[c, s][k] for c in group) / len(group) for k in range(2)] for s in SCALES]
        print(f"| mean, {name} | " + " | ".join(f"{a:.2f} / {b:.2f}" for a, b in means) + " |")


if __name__ == "__main__":
    main()
