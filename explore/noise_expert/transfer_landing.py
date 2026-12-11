"""Where completions land: the angle (deg, the 19 model joints) from each cached completion of s10 and kx123 at t14
to its nearest training pose (c10, every 5th), on the AMASS test and 3DPW test caches; 300 poses (a seed-0 draw of
the first 3500) x 10 hypotheses x 4 occlusions. Checks whether the experts pull completions towards training poses.
Report: docs/experiments/2026-12-02_small_noise_expert.md, section "2026-12-11: check on 3DPW".

    PYTHONPATH=src python explore/noise_expert/transfer_landing.py
"""
from pathlib import Path

import numpy as np
import roma
import torch

from hp.evaluation.completion import KEEP, test_poses

DATA = Path("~/data").expanduser()
SETS = {"AMASS test": ("cache", "~/data/AMASS_rotations_posedflow_c10"),
        "3DPW test": ("cache_3dpw", "~/data/AMASS_rotations_3dpw")}
OCC = ["left_leg", "legs", "arms", "trunk"]


def main():
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    tr = torch.as_tensor(torch.load(DATA / "AMASS_rotations_posedflow_c10/PoseDFlow_train.pt",
                                    weights_only=True))[::5, 1:22]
    tr = roma.unitquat_to_rotmat(tr.float())[:, KEEP].reshape(len(tr), -1).to(dev)

    def nn_deg(R):
        Q, out = R[:, KEEP].reshape(len(R), -1).float().to(dev), []
        for j in range(0, len(Q), 2000):
            q = Q[j:j + 2000]
            best = torch.full((len(q),), -1e9, device=dev)
            for i in range(0, len(tr), 200_000):
                best = torch.maximum(best, (q @ tr[i:i + 200_000].T).max(1).values)
            out.append(np.degrees(np.arccos(np.clip(((best / len(KEEP) - 1) / 2).cpu().numpy(), -1, 1))))
        return np.concatenate(out)

    pick = np.random.default_rng(0).choice(3500, 300, replace=False)
    for name, (cache, rot) in SETS.items():
        res = {}
        for row in ("s10_T_t14", "kx123_T_t14"):
            res[row] = np.concatenate([
                nn_deg(torch.load(DATA / "experiments/completion" / cache / row / f"{o}.pt",
                                  weights_only=True)["pred"][pick].reshape(-1, 21, 3, 3)) for o in OCC])
        gt = nn_deg(test_poses(rot)[pick])
        s, k = res["s10_T_t14"], res["kx123_T_t14"]
        print(f"{name}: median angle to the nearest training pose, ground truth {np.median(gt):.2f} deg; completions "
              f"s10 {np.median(s):.2f}, kx123 {np.median(k):.2f}; kx123 closer in {(k < s).mean():.0%} of "
              f"completions; mean kx123 - s10 {np.mean(k - s):+.2f} deg")


if __name__ == "__main__":
    main()
