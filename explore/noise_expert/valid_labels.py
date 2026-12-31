"""The dataset of every pose of PoseD-Flow's validation file (~/data/AMASS_rotations_posedflow_c10/PoseDFlow_valid.pt,
8601 poses), found by the nearest neighbour among the frames of our raw AMASS (SMPL-X fits, ~/data/amass) of its four
datasets: HumanEva, HDM05, SFU, MoSh. The two releases differ by a few degrees per pose, far less than the distance
between datasets, so the nearest frame names the dataset; the margin to the second-best dataset is printed as a check.

Writes ~/data/AMASS_rotations_posedflow_c10/valid_labels.json, or the file --out (dataset per pose in file order, with
the NN angle and the margin) and prints the composition of the file and of the 1000 poses valid_poses(n=1000, seed=0)
draws.

    PYTHONPATH=src python explore/noise_expert/valid_labels.py [--out <file>]
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import roma
import torch

RAW = Path("~/data/amass").expanduser()
FILE = Path("~/data/AMASS_rotations_posedflow_c10").expanduser() / "PoseDFlow_valid.pt"
OUT = FILE.with_name("valid_labels.json")
DATASETS = ["HumanEva", "HDM05", "SFU", "MoSh"]
DEV = "mps" if torch.backends.mps.is_available() else "cpu"


def mats(q):
    return roma.unitquat_to_rotmat(torch.as_tensor(q).float()).reshape(len(q), -1)


def raw_frames(ds):
    """Rotation matrices [n, 189] of all frames of a dataset at 30 Hz (no trimming)."""
    out = []
    for f in sorted(RAW.glob(f"{ds}/**/*_stageii.npz")):
        d = np.load(f)
        if "poses" not in d.files:
            continue
        p = d["poses"][:: max(1, round(float(d["mocap_frame_rate"]) / 30)), 3:66]
        out.append(roma.rotvec_to_unitquat(torch.as_tensor(p).reshape(-1, 21, 3).double()).float())
    return mats(torch.cat(out))


def best_cos(Q, X, chunk=100_000):
    best = torch.full((len(Q),), -1e9, device=DEV)
    for i in range(0, len(X), chunk):
        best = torch.maximum(best, (Q @ X[i:i + chunk].to(DEV).T).max(1).values)
    return best


def main():
    Q = mats(torch.load(FILE, weights_only=True)[:, 1:22]).to(DEV)
    scores = []
    for ds in DATASETS:
        X = raw_frames(ds)
        b = torch.cat([best_cos(Q[i:i + 1000], X) for i in range(0, len(Q), 1000)])
        scores.append(b.cpu())
        print(f"{ds}: {len(X):,} raw frames", flush=True)
    S = torch.stack(scores, 1)  # [n, 4], sum of traces
    deg = np.degrees(np.arccos(np.clip(((S / 21 - 1) / 2).numpy(), -1, 1)))  # mean angle proxy per dataset
    order = np.sort(deg, 1)
    labels = [DATASETS[i] for i in deg.argmin(1)]
    OUT.write_text(json.dumps({"labels": labels, "nn_deg": order[:, 0].round(2).tolist(),
                               "margin_deg": (order[:, 1] - order[:, 0]).round(2).tolist()}))
    print(f"\nwhole file ({len(labels)} poses):", dict(Counter(labels)))
    print(f"NN angle median {np.median(order[:, 0]):.2f} deg; margin to the 2nd dataset median "
          f"{np.median(order[:, 1] - order[:, 0]):.2f} deg, share with margin < 1 deg "
          f"{(order[:, 1] - order[:, 0] < 1).mean():.3f}")
    pick = torch.randperm(len(labels), generator=torch.Generator().manual_seed(0))[:1000]
    print("valid_poses(n=1000, seed=0):", dict(Counter(labels[i] for i in pick)))
    runs = [labels[0]] + [b for a, b in zip(labels, labels[1:]) if a != b]
    print("label changes along the file:", len(runs) - 1, "->", runs[:12])


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--out", default=str(OUT), help="the labels file (written)")
    OUT = Path(a.parse_args().out).expanduser()
    main()
