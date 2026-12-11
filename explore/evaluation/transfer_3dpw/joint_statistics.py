"""How do 3DPW poses differ from AMASS poses joint by joint, and do the feet explain the errors on 3DPW?

Three descriptive checks; nothing is chosen on them:

1. Exactly-identity joints: the share of rotations within 0.001 deg of the identity, per joint and data set (AMASS
   train, a random 300k of the full split; AMASS test; 3DPW test; the V4 validation datasets; the evaluated poses of
   the protocol), and the mean angle of feet, wrists, head and neck. AMASS stores the feet (toes) mostly as exactly
   identity, 3DPW never does. Our RSGM and DPoser models have 19 joints without the toes; PoseD-Flow has 21.
2. Per joint: the angle of each evaluated pose's rotation to the nearest training rotation of the same joint (a random
   200k training poses). If every joint on its own is covered, the shift of 3DPW is in the configuration.
3. 3DPW left_leg and legs: the excess mean MPVPE of DPoser, PoseD-Flow and kx123 over s10, by the angle of the visible
   right toe in the ground truth (from the completion caches).

    python explore/evaluation/transfer_3dpw/joint_statistics.py    # about 20 seconds on the Mac; reads the 6.5 GB split
"""
import json
from pathlib import Path

import numpy as np
import torch

DATA = Path("~/data").expanduser()
FULL = DATA / "AMASS_rotations_posedflow"
DPW = DATA / "AMASS_rotations_3dpw/PoseDFlow_test.pt"
V4 = DATA / "AMASS_rotations_v4"
CACHE_3DPW = DATA / "experiments/completion/cache_3dpw"
NAMES = ["root", "L_Hip", "R_Hip", "Spine1", "L_Knee", "R_Knee", "Spine2", "L_Ankle", "R_Ankle", "Spine3", "L_Foot",
         "R_Foot", "Neck", "L_Collar", "R_Collar", "Head", "L_Shoulder", "R_Shoulder", "L_Elbow", "R_Elbow", "L_Wrist",
         "R_Wrist"]  # the 22 quaternions of a pose (xyzw), root first


def quaternions(file: Path) -> torch.Tensor:
    return torch.as_tensor(torch.load(file, weights_only=True))


def angle_deg(q: torch.Tensor) -> torch.Tensor:
    """Rotation angle (deg) of unit quaternions in xyzw order."""
    return torch.rad2deg(2 * torch.acos(q[..., 3].double().abs().clamp(max=1)))


def identity_shares(train: torch.Tensor, test: torch.Tensor, dpw: torch.Tensor) -> None:
    sets = {"train (300k)": train, "AMASS test": test, "3DPW test": dpw,
            "AMASS test eval": test[::10][:5000], "3DPW eval": dpw[::10][:3500]}
    v4, labels = quaternions(V4 / "PoseDFlow_valid.pt"), json.loads((V4 / "labels.json").read_text())
    for name in ["HumanEva", "HDM05", "SFU", "MoSh"]:
        sets["V4 " + name] = v4[torch.tensor([i for i, label in enumerate(labels) if label == name])]
    shares = {k: (angle_deg(v) < 1e-3).double().mean(0) for k, v in sets.items()}
    joints = [j for j in range(22) if max(s[j] for s in shares.values()) > 0.01]
    print("1. share of exactly-identity rotations (%), joints above 1% in some set")
    print(f"{'set':16s} {'poses':>7s} " + " ".join(f"{NAMES[j][:8]:>8s}" for j in joints) + "  joints/pose")
    for k, s in shares.items():
        print(f"{k:16s} {len(sets[k]):7d} " + " ".join(f"{s[j] * 100:8.1f}" for j in joints) + f"  {s.sum():.2f}")
    print("mean angle (deg):")
    for k, v in sets.items():
        a = angle_deg(v).mean(0)
        print(f"{k:16s} " + " ".join(f"{NAMES[j]} {a[j]:5.1f}" for j in (10, 11, 20, 21, 15, 12)))


def nearest_angle(x: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    """Angle (deg) of every quaternion of x [n, 4] to the nearest one of ref [m, 4]."""
    out = [torch.rad2deg(2 * torch.acos((c @ ref.T).abs().amax(1).clamp(max=1))) for c in x.split(500)]
    return torch.cat(out)


def per_joint_coverage(train: torch.Tensor, test: torch.Tensor, dpw: torch.Tensor) -> None:
    print("\n2. angle to the nearest training rotation of the same joint (deg): median, share above 10 deg")
    print(f"{'joint':10s} {'test med':>8s} {'3dpw med':>8s} {'test>10':>8s} {'3dpw>10':>8s}")
    for j in range(1, 22):
        a, b = nearest_angle(test[:, j], train[:, j]), nearest_angle(dpw[:, j], train[:, j])
        print(f"{NAMES[j]:10s} {a.median():8.2f} {b.median():8.2f} {(a > 10).float().mean() * 100:7.1f}% "
              f"{(b > 10).float().mean() * 100:7.1f}%")


def toe_split(dpw_eval: torch.Tensor) -> None:
    right_toe = angle_deg(dpw_eval[:, 11])
    bins = [0, 1e-3, 5, 10, 20, 180]

    def per_pose(row: str, occlusion: str) -> torch.Tensor:
        m = torch.load(CACHE_3DPW / row / f"{occlusion}_metrics.pt", weights_only=True)["plain"]
        return torch.as_tensor(np.asarray(m["mpvpe"])).double().mean(1)

    for occlusion in ["left_leg", "legs"]:
        s10 = per_pose("s10_T_t14", occlusion)
        print(f"\n3. 3DPW {occlusion}: mean MPVPE minus s10 (mm), by the right toe angle (deg) of the ground truth")
        for row in ["DPoser:_their_full,_DPoser_method", "PoseD-Flow:_their_checkpoint", "kx123_T_t14"]:
            excess = per_pose(row, occlusion) - s10
            cells = []
            for lo, hi in zip(bins[:-1], bins[1:]):
                sel = (right_toe >= lo) & (right_toe < hi)
                if sel.any():
                    cells.append(f"[{lo:g},{hi:g}) n={int(sel.sum())}: {excess[sel].mean():+6.1f}")
            print(f"  {row[:28]:28s} " + " | ".join(cells))


def main() -> None:
    full_train = quaternions(FULL / "PoseDFlow_train.pt")
    train300k = full_train[torch.randperm(len(full_train), generator=torch.Generator().manual_seed(0))[:300000]]
    train200k = full_train[torch.randperm(len(full_train), generator=torch.Generator().manual_seed(1))[:200000]]
    del full_train
    test, dpw = quaternions(FULL / "PoseDFlow_test.pt"), quaternions(DPW)
    identity_shares(train300k, test, dpw)
    per_joint_coverage(train200k.float(), test[::10][:5000].float(), dpw[::10][:3500].float())
    toe_split(dpw[::10][:3500])


if __name__ == "__main__":
    main()
