"""A schedule of the guidance in the inpainting of RSGM fact_RDW (rsgm_inpaint guidance_low / guidance_below): does a
stronger DPS guidance below t_c, with the single pass of the method there, give the gain in error that the repeats
below t_c give (late_repeats_control.py: -3 to -17 mm given the state at t_c), and at what cost in APD?

Settings (validation poses, K = 10, as tune_completion: together=True, the mean of the four occlusions): the bases
t_c t34 (r 10, t_c 0.005, guidance 0.054) and t33 (r 10, t_c 0.02, guidance 0.026) of rsgm_inpaint_mean_apd_rdw_b0_tc,
each with the guidance below t_c multiplied by k in --factors (1: the base itself); and the reference t13 of
rsgm_inpaint_mean_apd_rdw_b0_wide (r 10, t_c 0, guidance 0.0599: repeats at every step), on the same poses. Run from
the root (Mac, MPS):

    PYTHONPATH=src python explore/evaluation/completion_diagnostics/guidance_schedule_probe.py \\
        --out ~/data/experiments/rsgm_guidance_schedule/probe.json
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from hp.evaluation.completion import OCCLUSIONS, Body, build, metrics, run, valid_poses
from hp.models.inpainting import resample_calls

RUN = "~/data/experiments/factorial/rsgm_posedflow_fact_RDW_s10/run_0001"
FIXED = dict(steps=400, schedule="edm", replace=False)
BASES = {"t34": dict(resample=10, resample_above=0.005, guidance=0.05439383116478818),
         "t33": dict(resample=10, resample_above=0.02, guidance=0.026359504778072862)}
REFERENCE = {"t13 (t_c 0)": dict(resample=10, resample_above=0.0, guidance=0.059887721615271915)}


def settings(factors):
    out = dict(REFERENCE)
    for name, base in BASES.items():
        for k in factors:
            extra = {} if k == 1 else dict(guidance_low=k * base["guidance"], guidance_below=base["resample_above"])
            out[f"{name} x{k:g}"] = dict(base, **extra)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", default=RUN)
    parser.add_argument("--poses", type=int, default=200)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--factors", type=float, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--batch", type=int, default=200)
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    model = build({"run": args.run}, args.device)
    gt, body, rows = valid_poses(n=args.poses), Body(), []
    for name, prior in settings(args.factors).items():
        prior = dict(FIXED, **prior)
        start, per = time.time(), {}
        for occ in OCCLUSIONS:
            torch.manual_seed(0)
            m = metrics(run(model, gt, occ, args.k, batch=args.batch, together=True, progress=False, method="inpaint",
                            prior=prior), gt, occ, body)
            per[occ] = dict(mean=float(m["mpvpe"].mean()), best_of_k=float(m["mpvpe"].min(1).mean()),
                            apd=float(m["apd"].mean()))
        row = dict(setting=name, prior=prior, minutes=(time.time() - start) / 60,
                   calls=resample_calls(model, 400, "edm", prior["resample"], prior["resample_above"]),
                   **{key: float(np.mean([p[key] for p in per.values()])) for key in ("mean", "best_of_k", "apd")},
                   occlusions=per)
        rows.append(row)
        print(f"{name:14s} mean {row['mean']:.2f} best {row['best_of_k']:.2f} APD {row['apd']:.2f} "
              f"calls {row['calls']} ({row['minutes']:.1f} min)", flush=True)
    out = Path(args.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(args=vars(args), rows=rows), indent=1))
    print("written", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
