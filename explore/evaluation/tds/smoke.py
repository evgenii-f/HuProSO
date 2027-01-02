"""Smoke test of twisted SMC for inpainting (hp.models.inpainting, particles > 1) on the cascade kx123: does the
population degenerate, how often is it resampled, what does it cost. A few V4 poses, one occlusion, K = 2; the
error in deg of the hidden joints is a rough check only, not a choice (choices are made on V4 with MPVPE).

    PYTHONPATH=src python explore/evaluation/tds/smoke.py --poses 50 --device mps
"""
import argparse
import time
from pathlib import Path

import numpy as np
import roma
import torch

from hp.evaluation.completion import OCCLUSIONS, run, valid_poses
from hp.models.io import load_model

KX123 = Path("~/data/experiments/noise_expert/band/kx123").expanduser()
V4 = "~/data/AMASS_rotations_v4"
T91R5 = dict(schedule="edm", steps=400, replace=False, guidance=0.03330060246460422)
VARIANTS = {
    "t91r5 (RePaint r 5)": dict(T91R5, resample=5),
    "DPS r 1 (no repeats)": dict(T91R5, resample=1),
    "TDS dps P5 twist 0.01": dict(T91R5, particles=5, twist=0.01),
    "TDS dps P5 twist 0.03": dict(T91R5, particles=5, twist=0.03),
    "TDS dps P5 twist 0.1": dict(T91R5, particles=5, twist=0.1),
    "TDS dps P5 twist 1": dict(T91R5, particles=5, twist=1.0),
    "TDS dps P5 twist 10": dict(T91R5, particles=5, twist=10.0),
    "TDS twist P5 twist 1": dict(T91R5, particles=5, twist=1.0, proposal="twist"),
    "TDS twist P5 twist 10": dict(T91R5, particles=5, twist=10.0, proposal="twist"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--poses", type=int, default=50)
    parser.add_argument("--occlusion", default="legs")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--only", nargs="*", help="variants to run (default: all)")
    args = parser.parse_args()
    model = load_model(KX123, args.device, weights="weights_ema")
    gt = valid_poses(V4, 1000)[:args.poses]
    hidden = list(OCCLUSIONS[args.occlusion])
    print(f"kx123, {args.poses} V4 poses, {args.occlusion}, K = 2\n")
    print("| variant | s | hidden error (deg) | spread of K (deg) | mean ESS/P | resampled | ESS/P at t>0.5, 0.06-0.5, "
          "<0.06 | ancestors | ESS/P end |")
    print("|---|---|---|---|---|---|---|---|---|")
    for name, prior in VARIANTS.items():
        if args.only and name not in args.only:
            continue
        trace = {}
        prior = dict(prior, trace=trace) if prior.get("particles", 1) > 1 else prior
        start = time.time()
        pred = run(model, gt, args.occlusion, k=2, method="inpaint", progress=False, batch=args.poses,
                   together=True, prior=prior)
        sec = time.time() - start
        err = np.degrees(roma.rotmat_geodesic_distance(pred[:, :, hidden], gt[:, None, hidden]).mean().item())
        spread = np.degrees(roma.rotmat_geodesic_distance(pred[:, 0, hidden], pred[:, 1, hidden]).mean().item())
        if trace:
            t, e = np.array(trace["t"]), np.array(trace["ess"])
            bands = " / ".join(f"{e[m].mean():.2f}" if m.any() else "-"
                               for m in (t > 0.5, (t > 0.06) & (t <= 0.5), t <= 0.06))
            rest = (f"{e.mean():.2f} | {np.mean(trace['resampled']):.2f} | {bands} | "
                    f"{np.mean(trace['ancestors']):.1f} | {trace['ess_end']:.2f}")
        else:
            rest = "- | - | - | - | -"
        print(f"| {name} | {sec:.0f} | {err:.2f} | {spread:.2f} | {rest} |", flush=True)


if __name__ == "__main__":
    main()
