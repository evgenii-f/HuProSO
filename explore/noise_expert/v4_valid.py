"""Validation set V4: AMASS's recommended validation datasets with equal weight, in the SMPL+H fits of training and
test. 250 poses from each of HumanEva, HDM05, SFU (drawn from PoseD-Flow's own validation file by the dataset labels
of explore/noise_expert/valid_labels.py) and MoSh (absent from that file: drawn from AMASS's SMPL+H G release in
~/data/amass_smplh/MPI_mosh, 30 Hz, the middle 80% of each sequence as DPoser and NRDF describe), 1000 poses, seed 0.
Chosen with the user on 2026-12-08 (docs/noise_expert_plan.md, "Validation for the grid").

Written as PoseDFlow_valid.pt [1000, 22, 4] ([x, y, z, w], root the identity) into ~/data/AMASS_rotations_v4, for
evaluate.py --rotations ~/data/AMASS_rotations_v4 --split valid; labels.json has the dataset of every pose in file
order (v4_labels() gives them in the order valid_poses draws them). --check prints the median angle of the nearest
training pose (c10) per dataset, for MoSh in both releases, as a check that the SMPL+H MoSh poses sit as far from
training as the other three.

    PYTHONPATH=src python explore/noise_expert/v4_valid.py [--check] [--out <folder>]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import roma
import torch

PDF = Path("~/data/AMASS_rotations_posedflow_c10").expanduser()
MOSH = Path("~/data/amass_smplh/MPI_mosh").expanduser()
OUT = Path("~/data/AMASS_rotations_v4").expanduser()
FROM_FILE = ["HumanEva", "HDM05", "SFU"]
PER_DATASET, SEED = 250, 0


def mosh_quats():
    """[n, 21, 4] body poses of MoSh (SMPL+H G), 30 Hz, the middle 80% of each sequence."""
    out = []
    for f in sorted(MOSH.glob("**/*_poses.npz")):
        d = np.load(f)
        n = len(d["poses"])
        idx = np.arange(0, n, max(1, round(float(d["mocap_framerate"]) / 30)))
        idx = idx[(idx >= int(0.1 * n)) & (idx < int(0.9 * n))]
        p = torch.as_tensor(d["poses"][idx, 3:66]).reshape(-1, 21, 3).double()
        out.append(roma.rotvec_to_unitquat(p).float())
    return torch.cat(out)


def v4_labels(n=1000, seed=0):
    """The dataset of each pose in the order valid_poses(rotations=OUT, n, seed) returns them."""
    labels = json.loads((OUT / "labels.json").read_text())
    pick = torch.randperm(len(labels), generator=torch.Generator().manual_seed(seed))[:n]
    return [labels[i] for i in pick]


def build():
    rng = np.random.default_rng(SEED)
    q = torch.load(PDF / "PoseDFlow_valid.pt", weights_only=True)
    labels = np.array(json.loads((PDF / "valid_labels.json").read_text())["labels"])
    parts, out_labels = [], []
    for ds in FROM_FILE:
        idx = np.flatnonzero(labels == ds)
        pick = np.sort(rng.choice(idx, PER_DATASET, replace=False))
        parts.append(q[pick])
        out_labels += [ds] * PER_DATASET
        print(f"{ds}: {len(idx)} poses in PoseD-Flow's validation file, {PER_DATASET} drawn")
    m = mosh_quats()
    pick = np.sort(rng.choice(len(m), PER_DATASET, replace=False))
    full = torch.zeros(PER_DATASET, 22, 4)
    full[:, 0, 3] = 1.0
    full[:, 1:] = m[pick]
    parts.append(full)
    out_labels += ["MoSh"] * PER_DATASET
    print(f"MoSh: {len(m)} poses (SMPL+H G, 30 Hz, middle 80%), {PER_DATASET} drawn")
    OUT.mkdir(parents=True, exist_ok=True)
    torch.save(torch.cat(parts), OUT / "PoseDFlow_valid.pt")
    (OUT / "labels.json").write_text(json.dumps(out_labels))
    print(f"{OUT / 'PoseDFlow_valid.pt'}: {len(out_labels)} poses")


def check():
    dev = "mps" if torch.backends.mps.is_available() else "cpu"

    def mats(x):
        return roma.unitquat_to_rotmat(torch.as_tensor(x).float()).reshape(len(x), -1).to(dev)

    train = mats(torch.load(PDF / "PoseDFlow_train.pt", weights_only=True)[:, 1:22])

    def nn_deg(Q):
        best = torch.full((len(Q),), -1e9, device=dev)
        for i in range(0, len(train), 200_000):
            best = torch.maximum(best, (Q @ train[i:i + 200_000].T).max(1).values)
        return np.degrees(np.arccos(np.clip(((best / 21 - 1) / 2).cpu().numpy(), -1, 1)))

    v = torch.load(OUT / "PoseDFlow_valid.pt", weights_only=True)[:, 1:22]
    labels = np.array(json.loads((OUT / "labels.json").read_text()))
    for ds in FROM_FILE + ["MoSh"]:
        print(f"{ds} (V4): median NN angle to train c10 {np.median(nn_deg(mats(v[labels == ds]))):.2f} deg")
    from heldout_valid import RAW  # SMPL-X release, for comparison
    sx = []
    for f in sorted(RAW.glob("MoSh/**/*_stageii.npz"))[:60]:
        d = np.load(f)
        if "poses" in d.files:
            p = d["poses"][int(0.1 * len(d["poses"])):int(0.9 * len(d["poses"])):40, 3:66]
            sx.append(roma.rotvec_to_unitquat(torch.as_tensor(p).reshape(-1, 21, 3).double()).float())
    print(f"MoSh (SMPL-X N, for comparison): {np.median(nn_deg(mats(torch.cat(sx)))):.2f} deg")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--check", action="store_true")
    a.add_argument("--out", default=str(OUT), help="the folder of the rotation file and labels.json (written)")
    args = a.parse_args()
    OUT = Path(args.out).expanduser()
    if args.check:
        import sys
        sys.path.insert(0, str(Path(__file__).parent))
        check()
    else:
        build()
