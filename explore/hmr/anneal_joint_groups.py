"""The error of anneal rows on EHF by joint group (test): per image the 22 body joints of a fit are aligned to the
ground truth by a similarity transform (as PA-MPJPE), and the error of each joint is averaged within the groups. One fit
is the mean over the particles and seeds of a row; PoseD-Flow is one start (mean over its three seeds). Also the turn of
the toe joints from rest. The later rows are compared with the first, and every row with PoseD-Flow, paired over the
images (95% bootstrap interval). Last, PA-MPJPE, PA-MPVPE and MPJPE of each row's one fit against one start of every
stored row (the references and the SDS rows of anneal_ehf.py), paired over the images.

    PYTHONPATH=src python explore/hmr/anneal_joint_groups.py kx123_330_14_w50 kx123_330_14_w50_toes
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import roma
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from anneal_ehf import FIT, IMAGES, KEYPOINTS, OTHERS, REFERENCES, SEEDS, STORED, interval  # noqa: E402
from hp.hmr.body import SMPLX  # noqa: E402
from hp.hmr.ehf import EHF_ROTATION, load_ehf  # noqa: E402
from hp.hmr.results import load_row  # noqa: E402

GROUPS = {"pelvis, hips": [0, 1, 2], "spine, neck, head": [3, 6, 9, 12, 15], "knees": [4, 5], "ankles": [7, 8],
          "feet": [10, 11], "collars, shoulders": [13, 14, 16, 17], "elbows": [18, 19], "wrists": [20, 21]}
TOES = [9, 10]  # the toe joints among the 21 of body_pose


def aligned_error(joints: torch.Tensor, gt: torch.Tensor) -> np.ndarray:
    """[n, 22] error (mm) of each joint after the similarity fit of all 22 to the ground truth."""
    a, b = joints - joints.mean(1, keepdim=True), gt - gt.mean(1, keepdim=True)
    u, s, vt = torch.linalg.svd(a.transpose(1, 2) @ b)
    d = torch.sign(torch.linalg.det(u @ vt))
    s, u = s.clone(), u.clone()
    s[:, -1] *= d
    u[:, :, -1] *= d[:, None]
    scale = s.sum(-1) / a.pow(2).sum((1, 2))
    return ((scale[:, None, None] * a @ (u @ vt)) - b).norm(dim=-1).numpy() * 1000


def main():
    p = argparse.ArgumentParser()
    p.add_argument("rows", nargs="+", help="anneal rows <folder>/<row>_s<seed>.pt")
    p.add_argument("--folder", default="~/data/experiments/hmr/anneal_ehf")
    args = p.parse_args()
    torch.set_num_threads(4)
    data, body = load_ehf(KEYPOINTS, IMAGES), SMPLX(device="cpu")

    def joints(fit):
        with torch.no_grad():
            v, _, _ = body(fit["root"], fit["body_pose"], fit["betas"], torch.zeros(len(fit["root"]), 3))
        j = body.body_joints(v).double()
        return j - j[:, :1]

    with torch.no_grad():
        gt = body.body_joints(data.vertices @ roma.rotvec_to_rotmat(torch.tensor(EHF_ROTATION)).T.float()).double()
    gt = gt - gt[:, :1]
    error, toes, metrics = {}, {}, {}
    for row in args.rows:
        runs = [torch.load(Path(args.folder).expanduser() / f"{row}_s{seed}.pt", map_location="cpu",
                           weights_only=True) for seed in SEEDS]
        assert all(r["names"] == data.names for r in runs), "other images"
        metrics[row] = {key: np.stack([r["particles"][key].double().numpy() for r in runs]).mean((0, 1))
                        for key in ("pa_mpjpe", "pa_mpvpe", "mpjpe")}
        error[row] = np.mean([aligned_error(joints({k: r["fits"][k][q].float() for k in FIT}), gt)
                              for r in runs for q in range(r["fits"]["root"].shape[0])], 0)
        pose = torch.cat([r["fits"]["body_pose"] for r in runs]).reshape(-1, len(data), 21, 3)
        toes[row] = np.degrees(pose[:, :, TOES].norm(dim=-1).double().numpy()).mean()
    stored = load_row(STORED, ["posedflow"])
    assert stored.images == data.names
    error["PoseD-Flow"] = np.mean([aligned_error(joints({k: stored.fits[k][s] for k in FIT}), gt)
                                   for s in range(len(stored.seeds))], 0)
    toes["PoseD-Flow"] = np.degrees(stored.fits["body_pose"].reshape(len(stored.seeds), -1, 21, 3)[:, :, TOES]
                                    .norm(dim=-1).double().numpy()).mean()
    names = list(error)
    print(f"EHF (test), {len(data)} images, seeds {list(SEEDS)}: error by joint group after a similarity fit of the 22 "
          f"joints (mm); anneal rows one fit (mean over particles and seeds), PoseD-Flow one start")
    print(f"{'':20s}" + "".join(f"{k:>24s}" for k in names))
    print(f"{'all 22':20s}" + "".join(f"{error[k].mean():24.2f}" for k in names))
    for group, g in GROUPS.items():
        print(f"{group:20s}" + "".join(f"{error[k][:, g].mean():24.2f}" for k in names))
    print(f"{'toes turn, deg':20s}" + "".join(f"{toes[k]:24.1f}" for k in names))
    first = args.rows[0]
    for row in args.rows[1:]:
        print(f"\n{row} minus {first}, paired over the images")
        for group, g in {"all 22": list(range(22)), **GROUPS}.items():
            print(f"  {group:20s} {interval(error[row][:, g].mean(1) - error[first][:, g].mean(1))}")
    for row in args.rows:
        print(f"\n{row} minus PoseD-Flow, paired over the images")
        for group, g in {"all 22": list(range(22)), **GROUPS}.items():
            print(f"  {group:20s} {interval(error[row][:, g].mean(1) - error['PoseD-Flow'][:, g].mean(1))}")
    for row in args.rows:
        print(f"\n{row}, one fit minus one start (mean over the stored row's seeds), paired over the images (mm)")
        print(f"  {'':20s} {'PA-MPJPE':>22s} {'PA-MPVPE':>22s} {'MPJPE':>22s}")
        for label, name in {**REFERENCES, **OTHERS}.items():
            other = load_row(STORED, [name])
            assert other.images == data.names, label
            print(f"  {label:20s} " + " ".join(
                f"{interval(metrics[row][key] - np.asarray(other.metrics[key], dtype=float).mean(0)):>22s}"
                for key in ("pa_mpjpe", "pa_mpvpe", "mpjpe")))


if __name__ == "__main__":
    main()
