"""A retrieval baseline for completion: for every pose, the K = 10 training poses (c10, 1.86M) nearest in the visible
model joints (chordal distance of the rotation matrices) give the 10 hypotheses of the hidden joints. The visible
joints stay observed, hidden toes are set at rest (as for the 19-joint models), metrics from
hp.evaluation.completion.metrics; the poses are the protocol's (AMASS test 5000, 3DPW test 3500). ES is the energy
score MPJPE - 5 APD (see energy_score.py). Written by the cross-branch review session (2026-12-12).
Report: docs/experiments/2026-12-02_small_noise_expert.md, section "2026-12-11: check on 3DPW".

    PYTHONPATH=src python explore/noise_expert/knn_completion.py
"""
import time
from pathlib import Path

import numpy as np
import roma
import torch

from hp.evaluation.completion import OCCLUSIONS, TOES, Body, metrics, test_poses

K = 10
DATA = Path("~/data").expanduser()


def main():
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    q = torch.as_tensor(torch.load(DATA / "AMASS_rotations_posedflow_c10/PoseDFlow_train.pt", weights_only=True))
    train = roma.unitquat_to_rotmat(q[:, 1:22].float())  # [N, 21, 3, 3]
    print("training poses (c10):", len(train), flush=True)
    sets = {"AMASS test": test_poses(), "3DPW test": test_poses("~/data/AMASS_rotations_3dpw")}
    body = Body()
    model_joints = [j for j in range(21) if j not in TOES]
    for name, gt in sets.items():
        res = []
        for occ, hidden in OCCLUSIONS.items():
            t0 = time.time()
            vis = [j for j in model_joints if j not in hidden]
            ref = train[:, vis].reshape(len(train), -1).to(dev)
            idx = []
            for c in gt[:, vis].reshape(len(gt), -1).to(dev).split(250):
                best = None
                for s in range(0, len(ref), 2_000_000):
                    v, i = (c @ ref[s:s + 2_000_000].T).topk(K, dim=1)
                    i = i + s
                    if best is not None:  # merge with the best of the earlier chunks
                        v, i = torch.cat([best[0], v], 1), torch.cat([best[1], i], 1)
                        o = v.topk(K, dim=1).indices
                        v, i = v.gather(1, o), i.gather(1, o)
                    best = (v, i)
                idx.append(best[1].cpu())
            idx = torch.cat(idx)  # [n, K]
            pred = gt[:, None].repeat(1, K, 1, 1, 1).clone()
            h = [j for j in hidden if j not in TOES]
            pred[:, :, h] = train[idx][:, :, h]
            for j in hidden:
                if j in TOES:
                    pred[:, :, j] = torch.eye(3)
            m = metrics(pred, gt, occ, body)
            r = (m["mpvpe"].mean(1).mean(), m["mpvpe"].min(1).mean(), m["mpjpe"].mean(1).mean(), m["apd"].mean())
            res.append(r + (r[2] - 5 * r[3],))
            print(f"  {name:10s} {occ:9s} mean {r[0]:7.2f} best10 {r[1]:7.2f} MPJPE {r[2]:7.2f} APD {r[3]:5.2f} "
                  f"ES {r[2] - 5 * r[3]:7.2f} ({time.time() - t0:.0f} s)", flush=True)
        a = np.mean(res, 0)
        print(f"{name}: kNN K=10, average over occlusions: mean {a[0]:.2f} best10 {a[1]:.2f} MPJPE {a[2]:.2f} "
              f"APD {a[3]:.2f} ES {a[4]:.2f}", flush=True)


if __name__ == "__main__":
    main()
