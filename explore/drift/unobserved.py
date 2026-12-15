"""Motion denoising: the joints whose own rotation moves none of the 22 joints of the data term (the wrists and the
head) are set by the prior alone. Does a constant do as well as SDS there? The SDS outputs of the drift runs
(explore/drift/denoising.py, usual start) with these joints replaced by the Karcher mean of 5000 training poses;
MPJPE / MPVPE (mm) of the test and the angle error (deg) of those joints. Validation only, the 100 chunks.

    PYTHONPATH=src python explore/drift/unobserved.py [~/data/experiments/drift]       # on the Mac, a few minutes
"""
import sys
from pathlib import Path

import roma
import torch

from common import KEEP, angle, karcher
from hp.evaluation.denoising import Body, gt_joints, metrics, noisy_joints, split_sequences, summary
from prior import train_poses

NAMES = {19: "left wrist", 20: "right wrist", 14: "head"}  # body_pose indices


def main():
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else "~/data/experiments/drift").expanduser()
    gt, _ = split_sequences("valid")
    body = Body()
    train = train_poses(5000)  # [n, 19, 3, 3]
    mean = torch.stack([karcher(train[:, j]) for j in range(19)])  # [19, 3, 3]
    truth = gt.flatten(0, 1).double()
    for sigma, mm in ((0.04, 40), (0.1, 100)):
        d = torch.load(folder / f"denoising_{mm}_sds_usual.pt", map_location="cpu", weights_only=True)
        noisy = noisy_joints(gt_joints(gt, body), sigma)
        pred = torch.eye(3, dtype=torch.float64).repeat(len(truth), 21, 1, 1)  # toes at rest, as the metrics
        pred[:, KEEP] = roma.rotvec_to_rotmat(d["final"].double())
        m = summary(metrics(pred.view(*gt.shape[:2], 21, 3, 3).float(), gt, noisy, body))
        print(f"{mm} mm, SDS as it is: MPJPE {m['mpjpe']:.2f}, MPVPE {m['mpvpe']:.2f}")
        for joints in ([19, 20], [14], [19, 20, 14]):
            q = pred.clone()
            for j in joints:
                q[:, j] = mean[KEEP.index(j)]
            m = summary(metrics(q.view(*gt.shape[:2], 21, 3, 3).float(), gt, noisy, body))
            errs = ", ".join(f"{NAMES[j]} {angle(pred[:, j], truth[:, j]).mean():.1f} -> "
                             f"{angle(q[:, j], truth[:, j]).mean():.1f} deg" for j in joints)
            print(f"  the training mean for the {', '.join(NAMES[j] for j in joints)}: MPJPE {m['mpjpe']:.2f}, "
                  f"MPVPE {m['mpvpe']:.2f}; {errs}")


if __name__ == "__main__":
    main()
