"""PoseD-Flow's completion test with their optimizer: the tables of docs/experiments/2026-12-20_posedflow_reproduction.md.

TEST. Their checkpoint, their protocol (lr 0.1, 200 steps, 300 for the arms, running weight 1e-3), 5000 test poses of
their AMASS split, four occlusions, K = 10. Two rows of the completion cache: the one run on 2026-11-19 with our
port's Adam ("PoseD-Flow: their checkpoint") and the one run once on 2026-12-20 with RiemannianAdam, the optimizer of
their pose_completion.py ("PoseD-Flow: their checkpoint, RiemannianAdam"; scripts/evaluate.py completion
--set optimizer=riemannian --split test --together --batch 250). Both use the same test poses; the comparison is paired
over the poses. Their published numbers (PoseD-Flow, Tab. 2) are typed in below.

    python explore/evaluation/riemannian_adam/posedflow_test.py
"""
from pathlib import Path

import numpy as np
import torch

CACHE = Path("~/data/experiments/completion/cache").expanduser()
OCCLUSIONS = ("left_leg", "legs", "arms", "trunk")
ROWS = {"RiemannianAdam (2026-12-20)": "PoseD-Flow:_their_checkpoint,_RiemannianAdam",
        "Adam, our port (2026-11-19)": "PoseD-Flow:_their_checkpoint"}
# PoseD-Flow's Tab. 2: MPVPE mean (mm) and APD (cm) per occlusion; no best of K is published
PUBLISHED = {"left_leg": (83.81, 6.02), "legs": (95.00, 7.23), "arms": (107.36, 5.72), "trunk": (39.75, 1.21)}


def interval(d, rng, n=2000):
    boot = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)]
    return "{:+.2f} [{:+.2f}, {:+.2f}]".format(d.mean(), *np.quantile(boot, [0.025, 0.975]))


def load(folder):
    """Per occlusion: per pose MPVPE mean over K (mm), best of K (mm), APD (cm)."""
    out = {}
    for occ in OCCLUSIONS:
        m = torch.load(CACHE / folder / f"{occ}_metrics.pt", weights_only=True)["plain"]
        e, a = m["mpvpe"].double(), m["apd"].double()
        e = e * 1000 if e.mean() < 10 else e  # stored in m or mm
        a = a * 100 if a.mean() < 1 else a  # stored in m or cm
        out[occ] = (e.mean(1).numpy(), e.min(1).values.numpy(), a.numpy())
    return out


def main():
    rng = np.random.default_rng(0)
    rows = {label: load(folder) for label, folder in ROWS.items()}
    n = len(next(iter(rows.values()))["arms"][0])
    print(f"Completion, TEST, {n} poses, K = 10 (MPVPE mean / best of 10 in mm, APD in cm)\n")
    print("| row | " + " | ".join(OCCLUSIONS) + " | mean | best of 10 | APD |")
    print("|---" * 8 + "|")
    for label, r in rows.items():
        cells = [f"{r[o][0].mean():.2f} / {r[o][1].mean():.2f} / {r[o][2].mean():.2f}" for o in OCCLUSIONS]
        means = [np.mean([r[o][i].mean() for o in OCCLUSIONS]) for i in range(3)]
        print(f"| {label} | " + " | ".join(cells) + " | " + " | ".join(f"{x:.2f}" for x in means) + " |")
    cells = [f"{PUBLISHED[o][0]:.2f} / - / {PUBLISHED[o][1]:.2f}" for o in OCCLUSIONS]
    pub = [np.mean([PUBLISHED[o][i] for o in OCCLUSIONS]) for i in range(2)]
    print("| PoseD-Flow, Tab. 2 | " + " | ".join(cells) + f" | {pub[0]:.2f} | - | {pub[1]:.2f} |")

    riem, adam = rows.values()
    print("\nRiemannianAdam - Adam, paired over the poses [95%]\n")
    print("| occlusion | mean | best of 10 | APD |")
    print("|---|---|---|---|")
    for o in OCCLUSIONS:
        print(f"| {o} | {interval(riem[o][0] - adam[o][0], rng)} | {interval(riem[o][1] - adam[o][1], rng)} | "
              f"{(riem[o][2] - adam[o][2]).mean():+.2f} |")
    d = [np.mean([riem[o][i] - adam[o][i] for o in OCCLUSIONS], axis=0) for i in range(3)]
    print(f"| all (per pose, mean of the four) | {interval(d[0], rng)} | {interval(d[1], rng)} | {d[2].mean():+.2f} |")
    print("\nRiemannianAdam - Tab. 2 (mean MPVPE mm / APD cm): "
          + ", ".join(f"{o} {riem[o][0].mean() - PUBLISHED[o][0]:+.2f} / {riem[o][2].mean() - PUBLISHED[o][1]:+.2f}"
                      for o in OCCLUSIONS))


if __name__ == "__main__":
    main()
