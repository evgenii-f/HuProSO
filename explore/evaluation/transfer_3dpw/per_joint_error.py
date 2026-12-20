"""On 3DPW, which joints does the expert cascade kx123 complete worse than its base s10?

Per occlusion, the geodesic angle between every completed joint and the ground truth, averaged over the 10 hypotheses
and the 3500 3DPW test poses, for s10 t14 and kx123 t14 (cached completions of the protocol). Printed: the 8 joints with
the largest increase from s10 to kx123 and the 4 with the smallest. Visible joints keep the observation in both
(0.0 deg). Descriptive only.

    python explore/evaluation/transfer_3dpw/per_joint_error.py    # seconds
"""
from pathlib import Path

import roma
import torch

CACHE_3DPW = Path("~/data/experiments/completion/cache_3dpw").expanduser()
DPW = Path("~/data/AMASS_rotations_3dpw/PoseDFlow_test.pt").expanduser()
ROWS = ["s10_T_t14", "kx123_T_t14"]
NAMES = ["L_Hip", "R_Hip", "Spine1", "L_Knee", "R_Knee", "Spine2", "L_Ankle", "R_Ankle", "Spine3", "L_Foot", "R_Foot",
         "Neck", "L_Collar", "R_Collar", "Head", "L_Shoulder", "R_Shoulder", "L_Elbow", "R_Elbow", "L_Wrist", "R_Wrist"]


def main() -> None:
    q = torch.as_tensor(torch.load(DPW, weights_only=True))
    gt = roma.unitquat_to_rotmat(q[::10, 1:22].double())[:3500]
    for occlusion in ["left_leg", "legs", "arms", "trunk"]:
        errors = {}
        for row in ROWS:
            pred = torch.load(CACHE_3DPW / row / f"{occlusion}.pt", weights_only=True)["pred"].double()
            angle = torch.rad2deg(roma.rotmat_geodesic_distance(pred, gt[:, None].expand_as(pred)))
            errors[row] = angle.mean(1).mean(0)  # per joint, over hypotheses and poses
        s10, kx = errors["s10_T_t14"], errors["kx123_T_t14"]
        order = (kx - s10).argsort(descending=True)
        print(f"\n{occlusion}: per-joint angle error (deg), s10 -> kx123, largest increases first")
        print("  " + "; ".join(f"{NAMES[j]} {s10[j]:.1f}->{kx[j]:.1f}" for j in order[:8]))
        print("  smallest: " + "; ".join(f"{NAMES[j]} {s10[j]:.1f}->{kx[j]:.1f}" for j in order[-4:]))


if __name__ == "__main__":
    main()
