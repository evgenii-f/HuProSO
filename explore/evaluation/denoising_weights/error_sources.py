"""Where does the error of the tuned RSGM denoising come from? A diagnostic on VALIDATION sequences only, from the
unfiltered predictions that smooth_edge.py cached (the best trials of rsgm_rdw_weights_{40,100}mm, 200 chunks,
post_smooth 0, half precision). Nothing is optimized here; every row is a cheap edit of the cached predictions.

- filtered: the study's filter (smooth_poses, sigma 2, window 3) gives the study's value back (a check).
- oracles: rotations of some joints replaced by the ground truth after the filter. "leaf" are the joints whose
  rotation moves none of the 22 observed joints (head, wrists); "twist" replaces, for every joint with one child among
  the 22, the twist about its rest-pose bone by the ground truth's and keeps the predicted swing.
- parts: MPVPE split by the joint that moves a vertex most (argmax of the skinning weights; fingers count as the
  wrist, jaw and eyes as the head): the mean error of the part's vertices and its share of the total (its vertices' summed error / all vertices' summed error).
- frames: MPJPE and MPVPE by frame position in the chunk (first, second, middle, last).
- joints_only: the noisy joints filtered over the frames by a Gaussian (same truncation as smooth_poses), no body
  model and no prior: how far a pure temporal filter gets on MPJPE.
- filter_bias: the filter applied to the ground truth itself (its bias floor).

Run from the root (CPU, a few minutes):

    PYTHONPATH=src python explore/evaluation/denoising_weights/error_sources.py \\
        --out ~/data/experiments/denoising/error_sources
"""
import argparse
import json
from pathlib import Path

import numpy as np
import roma
import torch

from hp.evaluation.completion import TOES, at_rest
from hp.evaluation.denoising import Body, gt_joints, noisy_joints, sequences
from hp.models.motion_denoising import smooth_poses

STUDIES = {0.04: "rsgm_rdw_weights_40mm", 0.1: "rsgm_rdw_weights_100mm"}
CACHE = "~/data/experiments/denoising/smooth_edge"
# SMPL-X parents of joints 0..21; body pose index j is joint j + 1
PARENTS = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19]
NAMES = ["pelvis", "l_hip", "r_hip", "spine1", "l_knee", "r_knee", "spine2", "l_ankle", "r_ankle", "spine3", "l_foot",
         "r_foot", "neck", "l_collar", "r_collar", "head", "l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist",
         "r_wrist"]
HEAD, WRISTS, ANKLES = [14], [19, 20], [6, 7]  # body pose indices
PARTS = {"head+neck": [12, 15], "hands (wrists)": [20, 21], "forearms (elbows)": [18, 19],
         "upper arms (shoulders)": [16, 17], "collars": [13, 14], "torso (pelvis, spine)": [0, 3, 6, 9],
         "thighs (hips)": [1, 2], "shins (knees)": [4, 5], "feet (ankles, feet)": [7, 8, 10, 11]}


def errors(pred, gt, body, joints_too=True):
    """Per frame and vertex errors (mm) as metrics() of hp.evaluation.denoising: vertices with the toes at rest."""
    v, _ = body(at_rest(pred.flatten(0, 1), TOES))
    v_gt, _ = body(at_rest(gt.flatten(0, 1), TOES))
    out = {"vertex": ((v - v_gt).norm(dim=-1) * 1000).view(*gt.shape[:2], -1)}
    if joints_too:
        _, j = body(pred.flatten(0, 1))
        _, j_gt = body(gt.flatten(0, 1))
        out["joint"] = ((j - j_gt).norm(dim=-1) * 1000).view(*gt.shape[:2], -1)
    return out


def summary(e):
    return {"mpjpe": float(e["joint"].mean()) if "joint" in e else None, "mpvpe": float(e["vertex"].mean())}


def swing_twist_replace(pred, gt, bone):
    """pred, gt [..., 3, 3] local rotations; bone [3] the rest-pose direction to the only child. The predicted swing
    with the ground truth's twist about the bone."""
    axis = bone / bone.norm()

    def split(r):
        q = roma.rotmat_to_unitquat(r)  # (x, y, z, w)
        proj = (q[..., :3] * axis).sum(-1, keepdim=True) * axis
        twist = torch.cat([proj, q[..., 3:]], dim=-1)
        twist = twist / twist.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        swing = roma.quat_product(q, roma.quat_conjugation(twist))
        return swing, twist

    swing_p, _ = split(pred)
    _, twist_g = split(gt)
    return roma.unitquat_to_rotmat(roma.quat_product(swing_p, twist_g))


def gaussian_filter_frames(x, sigma, window):
    """x [S, T, ...] filtered over T as smooth_poses (truncated at the ends and renormalized)."""
    t = x.shape[1]
    offsets = torch.arange(-window, window + 1, dtype=torch.float64)
    kernel = torch.exp(-0.5 * (offsets / sigma) ** 2)
    out, norm = torch.zeros_like(x, dtype=torch.float64), torch.zeros(t, dtype=torch.float64)
    for k, o in zip(kernel, offsets.long().tolist()):
        lo, hi = max(0, -o), min(t, t - o)
        out[:, lo:hi] += k * x[:, lo + o:hi + o].double()
        norm[lo:hi] += k
    return out / norm.view(1, t, *([1] * (x.dim() - 2)))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sequences", type=int, default=200)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    body = Body(device="cpu")
    gt, names = sequences("valid", n_valid=200)
    gt, names = gt[:args.sequences].double(), names[:args.sequences]
    j_gt = gt_joints(gt, body)
    rest_joints = body(torch.eye(3, dtype=torch.float64).expand(1, 21, 3, 3))[1][0]  # [22, 3]
    lbs = body.model.weights.detach().cpu()  # [V, J], J = 55 (jaw, eyes and fingers too)
    parents = body.model.kintree_table[0].long().cpu().tolist()
    part_of = lbs.argmax(1)
    for _ in range(4):  # a vertex of a finger, jaw or eye joint belongs to its body joint (wrist, head)
        part_of = torch.where(part_of > 21, torch.tensor(parents)[part_of], part_of)
    report = {}
    for sigma, study in STUDIES.items():
        rows = {}
        pred = torch.load(Path(CACHE).expanduser() / f"{study}.pt", weights_only=True)[:args.sequences].double()
        filt = smooth_poses(pred, 2.0, 3)
        e = errors(filt, gt, body)
        rows["filtered (sigma 2, window 3)"] = summary(e)
        rows["unfiltered"] = summary(errors(pred, gt, body))
        rows["filter on the ground truth (bias)"] = summary(errors(smooth_poses(gt, 2.0, 3), gt, body))

        def oracle(idx, base=filt):
            p = base.clone()
            p[:, :, idx] = gt[:, :, idx]
            return summary(errors(p, gt, body))

        rows["oracle head"] = oracle(HEAD)
        rows["oracle wrists"] = oracle(WRISTS)
        rows["oracle head + wrists"] = oracle(HEAD + WRISTS)
        twisted = filt.clone()
        for joint in range(1, 22):
            children = [c for c, p in enumerate(PARENTS) if p == joint]
            if len(children) != 1:
                continue
            bone = rest_joints[children[0]] - rest_joints[joint]
            twisted[:, :, joint - 1] = swing_twist_replace(filt[:, :, joint - 1], gt[:, :, joint - 1], bone)
        rows["oracle twist (one-child joints)"] = summary(errors(twisted, gt, body))
        both = twisted.clone()
        both[:, :, HEAD + WRISTS] = gt[:, :, HEAD + WRISTS]
        rows["oracle twist + head + wrists"] = summary(errors(both, gt, body))

        verts = e["vertex"]  # [S, T, V]
        total = float(verts.sum())
        parts = {}
        for part, joints in PARTS.items():
            mask = torch.isin(part_of, torch.tensor(joints))
            parts[part] = {"vertices": int(mask.sum()), "mpvpe": float(verts[..., mask].mean()),
                           "share": float(verts[..., mask].sum()) / total}
        frames = {}
        for label, idx in [("first", [0]), ("second", [1]), ("third", [2]), ("middle 10-49", list(range(10, 50))),
                           ("third last", [57]), ("second last", [58]), ("last", [59])]:
            frames[label] = {"mpjpe": float(e["joint"][:, idx].mean()), "mpvpe": float(e["vertex"][:, idx].mean())}
        middle = {k: float(e[k][:, 10:50].mean()) for k in ("joint", "vertex")}
        rows["ends as good as the middle (bound)"] = {
            "mpjpe": float(torch.cat([e["joint"][:, 3:57].flatten(), torch.full((len(gt) * 6 * 22,), middle["joint"],
                                                                                   dtype=torch.float64)]).mean()),
            "mpvpe": None}
        per_joint = {NAMES[j]: float(e["joint"][..., j].mean()) for j in range(22)}

        noisy = noisy_joints(j_gt, sigma).double()
        noisy[:, :, 0] = j_gt[:, :, 0]  # the pelvis is known (the poses cannot move it)
        joints_only = {}
        for window in [3, 5, 8, 12]:
            for s in [1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0]:
                if s > window:
                    continue
                f = gaussian_filter_frames(noisy, s, window)
                joints_only[f"window {window} sigma {s}"] = float(((f - j_gt).norm(dim=-1) * 1000).mean())
        rows["input (noisy joints)"] = {"mpjpe": float(((noisy - j_gt).norm(dim=-1) * 1000).mean()), "mpvpe": None}

        datasets = {}
        for ds in sorted({n.split("/")[0] for n in names}):
            idx = [i for i, n in enumerate(names) if n.split("/")[0] == ds]
            datasets[ds] = {"chunks": len(idx), "mpjpe": float(e["joint"][idx].mean()),
                            "mpvpe": float(e["vertex"][idx].mean())}
        report[study] = dict(sigma=sigma, rows=rows, parts=parts, frames=frames, per_joint=per_joint,
                             joints_only=joints_only, datasets=datasets)
        print(f"\n== {study} (validation, {len(gt)} chunks) ==")
        for k, v in rows.items():
            mpjpe = "   -  " if v["mpjpe"] is None else f"{v['mpjpe']:6.2f}"
            mpvpe = "   -  " if v["mpvpe"] is None else f"{v['mpvpe']:6.2f}"
            print(f"{k:38s} MPJPE {mpjpe}  MPVPE {mpvpe}")
        print("parts (filtered):")
        for k, v in parts.items():
            print(f"  {k:26s} {v['vertices']:5d} vertices  MPVPE {v['mpvpe']:6.2f}  share {100 * v['share']:5.1f}%")
        print("frames (filtered):", {k: (round(v["mpjpe"], 2), round(v["mpvpe"], 2)) for k, v in frames.items()})
        print("per joint MPJPE (filtered):", {k: round(v, 1) for k, v in per_joint.items()})
        best = min(joints_only, key=joints_only.get)
        print(f"joints only, best: {best} MPJPE {joints_only[best]:.2f};",
              {k: round(v, 2) for k, v in joints_only.items()})
        print("datasets:", {k: (v["chunks"], round(v["mpjpe"], 2), round(v["mpvpe"], 2)) for k, v in datasets.items()})
    (out / "error_sources.json").write_text(json.dumps(dict(args=vars(args), report=report), indent=1))
    print("written", out / "error_sources.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
