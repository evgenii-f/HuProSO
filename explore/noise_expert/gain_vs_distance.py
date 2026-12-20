"""Step 0a of docs/noise_expert_plan.md: does the gain of the small-noise expert (ft t0.03 - s10, the mean MPVPE over
the 10 hypotheses of a pose) grow with the distance of the hidden part to its nearest c10 training pose? Per pose, on
validation (stage 1 rows, 1000 poses) and test (T rows, 5000 poses), at t91r5 and t14. Distances from
explore/evaluation/data_coverage/coverage.py (RMS geodesic angle of the hidden joints, deg). Quartiles are taken per
occlusion; the gain per quartile is the mean over the four occlusions. From the root:

    PYTHONPATH=src python explore/noise_expert/gain_vs_distance.py
"""
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

from hp.evaluation.completion import OCCLUSIONS
from hp.visualization.completion_figure import load_errors

CACHE = Path("~/data/experiments/completion/cache").expanduser()
COVERAGE = Path("~/data/experiments/data_coverage/coverage.pt").expanduser()
ROWS = {"valid": (CACHE / "valid", "S1"), "test": (CACHE, "T")}


def main() -> None:
    angle = torch.load(COVERAGE, weights_only=False)["angle"]
    print("gain = ft t0.03 - s10 (mm, mean over 10 hypotheses); quartiles of the hidden part's distance to c10, "
          "per occlusion; Spearman of distance and gain over all poses of the four occlusions\n")
    print("| split | point | all | Q1 (near) | Q2 | Q3 | Q4 (far) | Q4 / all | Spearman |")
    print("|---|---|---|---|---|---|---|---|---|")
    for split, (cache, tag) in ROWS.items():
        for point in ("t91r5", "t14"):
            per_q, alls, ds, gs = [], [], [], []
            for occ in OCCLUSIONS:
                s10 = load_errors(cache, f"s10 {tag} {point}", occ).mean(1)
                ft = load_errors(cache, f"ft t0.03 {tag} {point}", occ).mean(1)
                gain = ft - s10
                dist = angle[(split, occ, "c10")].numpy()[: len(gain)]
                edges = np.quantile(dist, [0.25, 0.5, 0.75])
                q = np.searchsorted(edges, dist)
                per_q.append([gain[q == k].mean() for k in range(4)])
                alls.append(gain.mean())
                ds.append(dist)
                gs.append(gain)
            per_q, total = np.mean(per_q, 0), float(np.mean(alls))
            rho = spearmanr(np.concatenate(ds), np.concatenate(gs))[0]
            cells = " | ".join(f"{v:+.2f}" for v in per_q)
            print(f"| {split} | {point} | {total:+.2f} | {cells} | {per_q[3] / total:.2f} | {rho:+.3f} |")


if __name__ == "__main__":
    main()
