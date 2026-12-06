"""Where is the error of motion denoising with RSGM's SDS, and what do the terms of the optimization give? A diagnostic
on VALIDATION sequences (no choice is made from it), before the study of the weights (config/denoising_tuning/
rsgm_rdw_weights_{40,100}mm.yaml).

The settings "ours" (scripts/evaluate_denoising.py SDS, tuned on RSGM 512x4 c10) on fact_RDW beta 0, and variants of
them, each one change:

    ours            as tuned
    no prior        no prior term (the same optimization, the temporal and data terms only)
    no temporal     temp_weight 0
    temporal x0.5   temp_weight 0.5
    temporal x2     temp_weight 2
    temporal x4     temp_weight 4
    flat data       data_decay 0 (data weight 100 in every iteration, DPoser's decays to 100 / 5)
    final 50        50 steps without the prior term at the end

and, on the output of "ours" without a new run, post-smoothing in time (DPoser's post_smooth, smooth_poses of
hp.models.motion_denoising: a Gaussian filter of the axis-angle poses over the frames, window 3, sigma 2 as theirs
and 1). Per variant: MPJPE and MPVPE (mm) over all frames; for "ours" also the MPJPE per joint and per frame of
the chunk (the ends of a chunk have one neighbour). Run from the root (cuda, both noise levels, 200 sequences:
about 30 minutes):

    PYTHONPATH=src python explore/evaluation/denoising_weights/diagnostic.py --device cuda:0 \\
        --out ~/data/experiments/denoising/weights_diagnostic
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
from evaluate_denoising import SDS  # noqa: E402

from hp.evaluation.denoising import Body, build, gt_joints, metrics, noisy_joints, run, sequences  # noqa: E402
from hp.models.motion_denoising import smooth_poses  # noqa: E402

RUN = "~/data/experiments/factorial/rsgm_posedflow_fact_RDW_s10/run_0001"
VARIANTS = {
    "ours": {},
    "no prior": {"prior": None},
    "no temporal": {"temp_weight": 0.0},
    "temporal x0.5": {"temp_weight": 0.5},
    "temporal x2": {"temp_weight": 2.0},
    "temporal x4": {"temp_weight": 4.0},
    "flat data": {"data_decay": 0.0},
    "final 50": {"final_steps": 50},
}
JOINTS = ["pelvis", "l_hip", "r_hip", "spine1", "l_knee", "r_knee", "spine2", "l_ankle", "r_ankle", "spine3",
          "l_foot", "r_foot", "neck", "l_collar", "r_collar", "head", "l_shoulder", "r_shoulder", "l_elbow",
          "r_elbow", "l_wrist", "r_wrist"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", default=RUN)
    parser.add_argument("--sequences", type=int, default=200)
    parser.add_argument("--sigmas", type=float, nargs="+", default=[0.04, 0.1])
    parser.add_argument("--variants", nargs="+", default=list(VARIANTS))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    body = Body(device=args.device)
    gt, names = sequences("valid", n_valid=args.sequences)
    joints_gt = gt_joints(gt, body)
    model = build({"run": args.run}, args.device)
    rows = []
    for sigma in args.sigmas:
        noisy = noisy_joints(joints_gt, sigma)
        for name in args.variants:
            change = dict(VARIANTS[name])
            prior = model if change.pop("prior", model) is not None else None
            start = time.perf_counter()
            pred = run(prior, gt, noisy, sigma, body, "dposer", 10, progress=False, **{**SDS[sigma], **change})
            minutes = (time.perf_counter() - start) / 60
            preds = {name: pred}
            if name == "ours":
                torch.save(pred.half(), out / f"ours_{int(sigma * 1000)}mm.pt")
                preds.update({f"ours + smooth sigma {s:g}": smooth_poses(pred, s) for s in (1.0, 2.0)})
            for label, p in preds.items():
                m = metrics(p, gt, noisy, body)
                row = dict(sigma_mm=int(round(sigma * 1000)), variant=label, mpjpe=float(m["mpjpe"].mean()),
                           mpvpe=float(m["mpvpe"].mean()), minutes=minutes if label == name else 0.0)
                if label == "ours":
                    _, j = body(p.flatten(0, 1))
                    err = (j.view(*gt.shape[:2], 22, 3) - joints_gt).norm(dim=-1) * 1000  # [N, T, 22]
                    row["per_joint"] = dict(zip(JOINTS, err.mean((0, 1)).tolist()))
                    row["per_frame"] = err.mean((0, 2)).tolist()
                    row["input_mpjpe"] = float(m["input_mpjpe"].mean())
                rows.append(row)
                print(f"{row['sigma_mm']:3d} mm  {label:24s} MPJPE {row['mpjpe']:6.2f}  MPVPE {row['mpvpe']:6.2f}"
                      f"  ({minutes:.1f} min)", flush=True)
            (out / "diagnostic.json").write_text(json.dumps(dict(args=vars(args), names=names, rows=rows), indent=1))
    print("written", out / "diagnostic.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
