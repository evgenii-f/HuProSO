"""Point estimates from the particles of the annealed posterior fitting (explore/hmr/anneal_fit.py) on the 66 images of
the 3DPW validation set (every 5th): the particle chosen by the posterior score S against estimates that use all K
particles, which a posterior sampler offers and a single fit does not.

    PYTHONPATH=src python explore/hmr/anneal_estimators.py

Estimates per image, PA-MPJPE (mm) on the 22 body joints as in hp.hmr.ehf.metrics_joints:
    chosen by S     the particle of the lowest S (the rule's estimate)
    Karcher mean    the mean on SO(3)^J of the particles' joint rotations (per joint, the Karcher mean), the mean shape;
                    a pose, the estimate of least squared geodesic error under the particles
    joint mean      the mean of the particles' 3D joints after aligning them to each other (generalized Procrustes, 3
                    rounds); not a pose, the estimate of least squared joint error under the particles
    medoid          the particle of the smallest summed PA distance to the others
and the spread, the mean PA distance between two particles of an image. The same means over the three seeds of the
stored fact_RDW D-Flow row show what averaging gives to a fit that is not a sampler (three starts cost three times one).
Then, for the Tweedie run, the error by group of joints (one PA alignment over the 22 joints, as the metric) next to SDS
and D-Flow, and SMPLify's angle prior on elbows and knees (hp.hmr.fit.angle_prior), which SDS and D-Flow add to their
objective and the anneal does not.
The root does not enter: PA-MPJPE removes the global rotation. Validation only; these estimates were looked at after
the rule failed, so they are design changes on the 66 images.
"""
import sys
from pathlib import Path

import numpy as np
import roma
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "explore" / "hmr")]

from phase_numbers import V, ci  # noqa: E402
from hp.hmr.body import SMPLX  # noqa: E402
from hp.hmr.ehf import load_valid, procrustes  # noqa: E402
from hp.hmr.fit import angle_prior  # noqa: E402
from hp.hmr.results import load_row  # noqa: E402

VALID = "~/data/hmr_valid/3dpw_valid_330.pt"
IMAGES = list(range(0, 330, 5))
RUNS = {"annealed, isotropic Adam step": "anneal_sub66_k8",
        "annealed, Tweedie Gauss-Newton step": "anneal_sub66_k8_tweedie",
        "  the same, sigma_y 0.05": "anneal_sub66_k8_tweedie_y005"}
SDS = ["v3_rsgm_rdw_s10_cam01"]
DFLOW = ["v3_rsgm_rdw_s10_dflow", "v3_rsgm_rdw_s10_dflow_s12"]
GROUPS = {"pelvis, hips": [0, 1, 2], "knees": [4, 5], "ankles": [7, 8], "feet": [10, 11],
          "spine, neck, head": [3, 6, 9, 12, 15], "collars, shoulders": [13, 14, 16, 17], "elbows": [18, 19],
          "wrists": [20, 21]}  # SMPL body joints


def karcher(rot: torch.Tensor, iterations: int = 50, weights: torch.Tensor = None) -> torch.Tensor:
    """The Karcher mean over the first axis of rotation matrices [K, ..., 3, 3] -> [..., 3, 3]; weights [K, N]
    (rot [K, N, ...]) make it the weighted mean, normalised over K (None: equal weights)."""
    rot = rot.double()
    if weights is None:
        average = lambda v: v.mean(0)
    else:
        w = weights.double() / weights.double().sum(0, keepdim=True)
        average = lambda v: (w.reshape(*w.shape, *[1] * (v.dim() - w.dim())) * v).sum(0)
    m = roma.special_procrustes(average(rot))
    for _ in range(iterations):
        step = average(roma.rotmat_to_rotvec(m.transpose(-1, -2).unsqueeze(0) @ rot))
        m = m @ roma.rotvec_to_rotmat(step)
        if step.norm(dim=-1).max() < 1e-10:
            break
    return m


def joints(body, root, body_pose, betas) -> torch.Tensor:
    """The 22 body joints [B, 22, 3] (m) at zero translation, as hp.hmr.ehf.metrics_joints."""
    with torch.no_grad():
        _, skeleton, _ = body(root.float(), body_pose.float(), betas.float(), torch.zeros(len(root), 3))
    return skeleton[:, :22].double()


def pa(pred, gt) -> np.ndarray:
    """PA-MPJPE (mm) per image of pred, gt [B, 22, 3]."""
    return ((procrustes(pred, gt) - gt).norm(dim=-1).mean(-1) * 1000).numpy()


def per_joint(body, gt, root, body_pose, betas) -> np.ndarray:
    """Errors [N, 22] (mm) of one fit per image after one PA alignment over the 22 joints."""
    j = joints(body, root, body_pose, betas)
    return ((procrustes(j, gt) - gt).norm(dim=-1) * 1000).numpy()


def estimates(body, gt, root, body_pose, betas, score=None) -> dict:
    """Errors [N] of the estimates from K fits per image: root [K, N, 3], body_pose [K, N, 63], betas [K, N, 10]."""
    k, n = body_pose.shape[:2]
    each = joints(body, root.reshape(k * n, 3), body_pose.reshape(k * n, 63), betas.reshape(k * n, 10))
    each = each.reshape(k, n, 22, 3)
    error = np.stack([pa(each[p], gt) for p in range(k)])
    out = {"particles": error}
    if score is not None:
        out["chosen by S"] = error[score.argmin(0), np.arange(n)]
    rot = roma.rotvec_to_rotmat(body_pose.reshape(k, n, 21, 3).double())
    mean_pose = roma.rotmat_to_rotvec(karcher(rot)).reshape(n, 63)
    out["Karcher mean"] = pa(joints(body, root[0], mean_pose, betas.double().mean(0)), gt)
    out["Karcher pose"] = (root[0], mean_pose, betas.double().mean(0))
    reference = each[0]
    for _ in range(3):
        aligned = torch.stack([procrustes(each[p], reference) for p in range(k)])
        reference = aligned.mean(0)
    out["joint mean"] = pa(reference, gt)
    dist = torch.zeros(k, k, n, dtype=torch.float64)
    for a in range(k):
        for b in range(k):
            if a != b:
                dist[a, b] = (procrustes(each[a], each[b]) - each[b]).norm(dim=-1).mean(-1) * 1000
    out["medoid"] = error[dist.sum(1).argmin(0).numpy(), np.arange(n)]
    out["spread"] = (dist.sum((0, 1)) / (k * (k - 1))).numpy()
    return out


def main():
    full = load_valid(VALID)
    gt = full.joints[IMAGES][:, :22].double()
    body = SMPLX(device="cpu")
    names = ("chosen by S", "Karcher mean", "joint mean", "medoid")
    print(f"{'PA-MPJPE (mm), 66 images':38s} {'mean':>7s} " + " ".join(f"{x:>12s}" for x in names)
          + f" {'oracle':>7s} {'spread':>7s}")
    found, fits_of = {}, {}
    for label, stem in RUNS.items():
        file = V / f"{stem}.pt"
        if not file.is_file():
            print(f"{label}: no file")
            continue
        out = torch.load(file, map_location="cpu", weights_only=True)
        assert out["images"] == IMAGES, "not the 66 images"
        k, fit = out["particles"], out["fitted"]
        shape = lambda v: v.reshape(k, len(IMAGES), -1)  # particle-major rows p * n + i
        r = estimates(body, gt, shape(fit["root"]), shape(fit["body_pose"]), shape(fit["betas"]),
                      np.asarray(out["score"], dtype=float))
        stored = np.asarray(out["metrics"]["pa_mpjpe"], dtype=float)
        assert np.abs(r["particles"] - stored).max() < 0.05, "particle errors differ from the run's"
        found[label] = r
        pick = np.asarray(out["score"], dtype=float).argmin(0), np.arange(len(IMAGES))
        fits_of[label] = {key: shape(fit[key])[pick] for key in ("root", "body_pose", "betas")}
        print(f"{label:38s} {r['particles'].mean():7.2f} " + " ".join(f"{r[x].mean():12.2f}" for x in names)
              + f" {r['particles'].min(0).mean():7.2f} {r['spread'].mean():7.2f}")
    rows = {}
    for label, files in (("SDS, camera lr 0.1, seed 0", SDS), ("fact_RDW D-Flow, seeds 0-2", DFLOW)):
        row = load_row(V, files)
        fits = {key: v[:, IMAGES] for key, v in row.fits.items()}
        r = estimates(body, gt, fits["root"], fits["body_pose"], fits["betas"]) if len(row.seeds) > 1 else \
            {"particles": np.stack([pa(joints(body, fits["root"][0], fits["body_pose"][0], fits["betas"][0]), gt)])}
        stored = row.metrics["pa_mpjpe"][:, IMAGES]
        assert np.abs(r["particles"] - stored).max() < 0.05, f"{label}: errors differ from the stored ones"
        rows[label] = r
        fits_of[label] = fits
        cells = " ".join(f"{r[x].mean():12.2f}" if x in r else f"{'-':>12s}" for x in names)
        tail = f" {r['particles'].min(0).mean():7.2f} {r['spread'].mean():7.2f}" if "spread" in r else ""
        print(f"{label:38s} {r['particles'].mean():7.2f} {cells}{tail}")
    print("(mean: over the particles or seeds; oracle: the best of them per image, a ceiling; spread: the mean PA "
          "distance between two of them)")
    sds = rows["SDS, camera lr 0.1, seed 0"]["particles"][0]
    dflow = rows["fact_RDW D-Flow, seeds 0-2"]
    print("\npaired differences (mm, mean [95% bootstrap interval] over the 66 images)")
    for label, r in found.items():
        print(f"  {label.strip()}:")
        print(f"    Karcher mean minus chosen by S   {ci(r['Karcher mean'] - r['chosen by S'])}")
        print(f"    Karcher mean minus SDS            {ci(r['Karcher mean'] - sds)}")
        print(f"    Karcher mean minus one D-Flow start (mean of seeds) "
              f"{ci(r['Karcher mean'] - dflow['particles'].mean(0))}")
        print(f"    Karcher mean minus D-Flow's Karcher mean of 3 seeds "
              f"{ci(r['Karcher mean'] - dflow['Karcher mean'])}")
    tweedie = "annealed, Tweedie Gauss-Newton step"
    if tweedie not in found:
        return
    columns = {"Tweedie, chosen": fits_of[tweedie], "Tweedie, Karcher mean": found[tweedie]["Karcher pose"],
               "SDS, seed 0": fits_of["SDS, camera lr 0.1, seed 0"],
               "D-Flow, seeds 0-2": fits_of["fact_RDW D-Flow, seeds 0-2"]}
    errors, energy = {}, {}
    for label, fit in columns.items():
        root, pose, betas = (fit[key] for key in ("root", "body_pose", "betas")) if isinstance(fit, dict) else fit
        if pose.dim() == 3:  # seeds: the mean of one start
            errors[label] = np.mean([per_joint(body, gt, root[i], pose[i], betas[i]) for i in range(len(pose))], 0)
            energy[label] = np.median(angle_prior(pose.reshape(-1, 63).double()).numpy())
        else:
            errors[label] = per_joint(body, gt, root, pose, betas)
            energy[label] = np.median(angle_prior(pose.double()).numpy())
    print(f"\n{'PA error by joint (mm), 66 images':34s}" + "".join(f"{x:>23s}" for x in columns))
    for group, idx in GROUPS.items():
        print(f"  {group:32s}" + "".join(f"{e[:, idx].mean():23.1f}" for e in errors.values()))
    print(f"  {'all 22 joints':32s}" + "".join(f"{e.mean():23.1f}" for e in errors.values()))
    print(f"  {'angle prior, median':32s}" + "".join(f"{v:23.2f}" for v in energy.values()))


if __name__ == "__main__":
    main()
