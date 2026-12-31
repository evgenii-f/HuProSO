"""A second validation set from held-out AMASS datasets: 200 poses from each of HumanEva, HDM05, SFU, MoSh (PoseD-Flow's
validation datasets) and WEIZMANN (in none of PoseD-Flow's splits: its poses are as far from train, validation and
test as held-out datasets are, explore/noise_expert/heldout_valid.py --check), 1000 poses, seed 0.

The poses come from our raw AMASS, which is the SMPL-X release (stageii files); PoseD-Flow's files come from the
SMPL+H release (DPoser's preprocessing). The same motion differs by a few degrees between the two fits, so every pose
here is shifted against the training data in the same way. The 800 poses of the four validation datasets are the
control for that shift: their ranking of models against PoseD-Flow's own validation file shows what the SMPL-X fits
alone change. Preprocessing as DPoser: 30 Hz (every round(fps/30)-th frame), the first and last 10% of each sequence
dropped, body pose = joints 1 ... 21; equal weight per dataset, poses drawn uniformly within a dataset.

Written as PoseDFlow_valid.pt [1000, 22, 4] ([x, y, z, w], root the identity) into ~/data/AMASS_rotations_heldout, so
that evaluate.py reads it with --rotations ~/data/AMASS_rotations_heldout --split valid; labels.json has the dataset
of every pose in file order (valid_poses permutes them with seed 0; heldout_labels() undoes that).

    python explore/noise_expert/heldout_valid.py [--out <folder>]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import roma
import torch

RAW = Path("~/data/amass").expanduser()
OUT = Path("~/data/AMASS_rotations_heldout").expanduser()
DATASETS = ["HumanEva", "HDM05", "SFU", "MoSh", "WEIZMANN"]
PER_DATASET, SEED = 200, 0


def frames(ds):
    """(file, frame) of every candidate pose of a dataset, 30 Hz, the middle 80% of each sequence."""
    out = []
    for f in sorted(RAW.glob(f"{ds}/**/*_stageii.npz")):
        d = np.load(f)
        if "poses" not in d.files:
            continue
        n, fps = len(d["poses"]), float(d["mocap_frame_rate"])
        idx = np.arange(0, n, max(1, round(fps / 30)))
        idx = idx[(idx >= int(0.1 * n)) & (idx < int(0.9 * n))]
        out += [(f, int(i)) for i in idx]
    return out


def heldout_labels(n=1000, seed=0):
    """The dataset of each pose in the order valid_poses(rotations=OUT, n, seed) returns them."""
    labels = json.loads((OUT / "labels.json").read_text())
    pick = torch.randperm(len(labels), generator=torch.Generator().manual_seed(seed))[:n]
    return [labels[i] for i in pick]


def main():
    rng = np.random.default_rng(SEED)
    quats, labels = [], []
    for ds in DATASETS:
        cand = frames(ds)
        chosen = sorted(rng.choice(len(cand), PER_DATASET, replace=False))
        rows = {}
        for c in chosen:
            rows.setdefault(cand[c][0], []).append(cand[c][1])
        for f, idx in rows.items():
            p = np.load(f)["poses"][idx, 3:66]
            q = roma.rotvec_to_unitquat(torch.as_tensor(p).reshape(-1, 21, 3).double()).float()
            full = torch.zeros(len(idx), 22, 4)
            full[:, 0, 3] = 1.0
            full[:, 1:] = q
            quats.append(full)
            labels += [ds] * len(idx)
        print(f"{ds}: {len(cand):,} candidate poses, {PER_DATASET} drawn", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    torch.save(torch.cat(quats), OUT / "PoseDFlow_valid.pt")
    (OUT / "labels.json").write_text(json.dumps(labels))
    print(f"{OUT / 'PoseDFlow_valid.pt'}: {len(labels)} poses")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--out", default=str(OUT), help="the folder of the rotation file and labels.json (written)")
    OUT = Path(a.parse_args().out).expanduser()
    main()
