"""Where the MPJPE (pelvis aligned, no Procrustes) of the anneal on EHF comes from, against the stored rows. For every
fit, the 22 body joints are centred on the pelvis and split into three parts:

  - turn: the rotation that best puts the fit onto the ground truth (least squares about the pelvis), in degrees, and
    its pieces about the camera axes: x (lean towards or away from the camera), y (turn about the vertical), z (tilt
    in the image plane);
  - MPJPE after that rotation only (no scale): what is left once the whole body is turned right;
  - MPJPE after rotation and scale: the pose and the proportions.

MPJPE minus "after rotation" is what the turn of the whole body costs. "torso": the lean of pelvis to neck towards
the camera, in degrees, of the fits (the ground truth in the header). EHF test files, already run; nothing is
chosen here.

    PYTHONPATH=src python explore/hmr/anneal_mpjpe.py ~/data/experiments/hmr/anneal_ehf
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import roma
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "explore" / "hmr")]

from anneal_ehf import FIT, IMAGES, KEYPOINTS, STORED, interval, mean_fit  # noqa: E402
from hp.hmr.body import SMPLX  # noqa: E402
from hp.hmr.ehf import EHF_ROTATION, load_ehf  # noqa: E402
from hp.hmr.results import load_row  # noqa: E402

ROWS = {"PoseD-Flow": "posedflow", "fact_RDW SDS": "rsgm_rdw_s10", "fact_RDW D-Flow": "rsgm_rdw_s10_dflow",
        "DPoser (ours, s10)": "dposer_ours_s10", "no prior": "no_prior"}


def joints_of(body, fit, truth):
    """Pelvis-centred body joints [n, 22, 3] of a fit (dict of [n, ...]) and of the ground truth (camera frame)."""
    with torch.no_grad():
        n = len(fit["root"])
        vertices, _, _ = body(fit["root"], fit["body_pose"], fit["betas"], torch.zeros(n, 3))
        joints = body.body_joints(vertices).double()
    return joints - joints[:, :1], truth


def split(pred, gt):
    """Per image: MPJPE, after the best rotation about the pelvis, after rotation and scale (mm); the rotation
    (rotation vector in the camera frame, degrees)."""
    u, s, vt = torch.linalg.svd(pred.transpose(1, 2) @ gt)
    d = torch.sign(torch.linalg.det(vt.transpose(1, 2) @ u.transpose(1, 2)))
    fix = torch.diag_embed(torch.stack([torch.ones_like(d), torch.ones_like(d), d], -1))
    rot = vt.transpose(1, 2) @ fix @ u.transpose(1, 2)  # gt = rot @ pred
    turned = pred @ rot.transpose(1, 2)
    scale = (turned * gt).sum((1, 2)) / turned.pow(2).sum((1, 2))
    err = lambda p: (p - gt).norm(dim=-1).mean(-1).numpy() * 1000
    return (err(pred), err(turned), err(scale[:, None, None] * turned), np.degrees(roma.rotmat_to_rotvec(rot).numpy()),
            lean(pred))


def lean(joints):
    """Angle (degrees) of pelvis -> neck (joint 12) towards the camera (-z), from the image's up (-y)."""
    v = joints[:, 12]
    return np.degrees(np.arctan2(-v[:, 2], -v[:, 1]).numpy())


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("folder", help="the folder of anneal_ehf.py run (smc_t050_s*.pt)")
    parser.add_argument("--setting", default="smc_t050")
    args = parser.parse_args()
    folder, data, body = Path(args.folder).expanduser(), load_ehf(KEYPOINTS, IMAGES), SMPLX(device="cpu")
    rot = roma.rotvec_to_rotmat(torch.tensor(EHF_ROTATION, dtype=torch.float32))
    with torch.no_grad():
        gt = body.body_joints(data.vertices @ rot.T).double()
    gt = gt - gt[:, :1]
    rows = {}
    runs = [torch.load(f, map_location="cpu", weights_only=True) for f in sorted(folder.glob(f"{args.setting}_s*.pt"))]
    assert runs and all(r["names"] == data.names for r in runs)
    particles = [split(*joints_of(body, {key: r["fits"][key][k].float() for key in FIT}, gt))
                 for r in runs for k in range(len(r["fits"]["root"]))]
    rows[f"{args.setting}, one particle"] = particles
    rows[f"{args.setting}, Karcher mean of 8"] = [
        split(*joints_of(body, mean_fit({key: r["fits"][key].float() for key in FIT}), gt)) for r in runs]
    for label, name in ROWS.items():
        row = load_row(STORED, [name])
        assert row.images == data.names, label
        rows[label + ", one start"] = [split(*joints_of(body, {key: row.fits[key][s] for key in FIT}, gt))
                                       for s in range(len(row.seeds))]
    print(f"EHF, 100 images; mm and degrees, mean over images, then over seeds and particles or starts\n"
          f"{'':34s} {'MPJPE':>7s} {'turned':>7s} {'+scale':>7s} {'turn':>6s} {'x':>6s} {'y':>6s} {'z':>6s} "
          f"{'torso':>6s}   (torso of the ground truth {lean(gt).mean():.2f})")
    means = {}
    for label, fits in rows.items():
        mp, tu, sc = (np.mean([f[i] for f in fits], 0) for i in range(3))
        angle = np.mean([np.linalg.norm(f[3], axis=-1) for f in fits], 0)
        axes = np.mean([np.abs(f[3]) for f in fits], 0)
        torso = np.mean([f[4] for f in fits], 0)
        means[label] = dict(mpjpe=mp, turned=tu, scaled=sc, angle=angle, x=axes[:, 0], torso=torso)
        signed = np.mean([f[3] for f in fits], (0, 1))
        print(f"{label:34s} {mp.mean():7.2f} {tu.mean():7.2f} {sc.mean():7.2f} {angle.mean():6.2f} "
              + " ".join(f"{a:6.2f}" for a in axes.mean(0)) + f" {torso.mean():6.2f}   mean signed x, y, z "
              + " ".join(f"{a:+.2f}" for a in signed))
    mine, theirs = means[f"{args.setting}, one particle"], means["PoseD-Flow, one start"]
    print("\none particle minus one PoseD-Flow start, paired over the images [95%]")
    for key in ("mpjpe", "turned", "scaled", "angle", "x"):
        print(f"  {key:7s} {interval(mine[key] - theirs[key])}")


if __name__ == "__main__":
    main()
