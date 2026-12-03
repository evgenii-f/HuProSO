"""Inpainting, then a short optimization of each hypothesis: does a refinement by the score at small noise, started
from the K hypotheses of RSGM's inpainting (where the sampler has chosen the mode), lower the error of completion, and
at what cost in APD?

Starts (validation poses, K = 10, as tune_completion: together=True, mean of the four occlusions): the inpainting of
RSGM fact_RDW beta 0 at the t_c points t34 (r 10, t_c 0.005) and t33 (r 10, t_c 0.02) of
rsgm_inpaint_mean_apd_rdw_b0_tc. Each start is computed once and refined by every setting (paired, the same start):

    none          the inpainting itself
    sds_gate      RSGM's own SDS (hp.models.score_completion.rsgm_complete) with the setting of the gate of section
                  26.1 of the score network report for fact_RDW: t 0.0292 -> 0.0035, 2 x 100 steps, lr 0.1, weights
                  100 / 0.1, scale "std"; only the start differs (the inpainted hypotheses instead of noise)
    sds_short     one iteration of 100 steps from t 0.01 and lr 0.01: a refinement that should not move the mode (Adam
                  moves each coordinate by about lr per step, so lr 0.1 over 100-200 steps travels several radians
                  scaled by the joint's std, far enough to forget the start)
    dposer        DPoser c10's own optimization (dposer_complete) with its defaults (t 0.15 -> 0.05, 2 x 100), the
                  hidden entries starting at the inpainted hypotheses in DPoser's normalized axis-angle
    dposer_short  one iteration of 100 steps from t 0.08 and lr 0.01 (the same reason)

Two fixed settings per refinement, no search. --grid instead: RSGM's own SDS only, one iteration, t_min 0.0035,
lr x steps x t_max over GRIDS["mild"] (12 settings, named sds_lr<lr>_n<steps>_t<t_max>), to trace the front of the
refinement on validation; --grid strong (12 more: lr 0.03, 0.1 x 100, 200 steps x t_max up to 0.02) looks for its
left branch, where the error rises again (the minimum of the front), --grid all runs both. --rsgm picks the model,
e.g. the 1536 x 6 MLP (~/data/experiments/rsgm_posedflow_s10/run_0001), whose test point t2 of
rsgm_inpaint_mean_apd_1536_c10_low has the settings of t34 (two settings of lr 0.03 x 100 steps are in both grids).
--split test: the test poses (test_poses, 5000), run once. The rule, written before the test (2026-12-03): the
settings of the grid from t34 that lie on the front (mean against APD) of the validation trials of RSGM fact_RDW b0
inpainting together with the grid, that is TEST_REFINE; the test reports them and t34 itself.
sds against dposer separates the procedure from the denoiser: if only dposer gains, the gap is RSGM's score at
small noise. Writes the means (json) and the per-pose metrics (.pt, for paired bootstraps). Run from the root:

    PYTHONPATH=src python explore/evaluation/completion_diagnostics/refine_probe.py --device cuda:0 \\
        --out ~/data/experiments/rsgm_refine_probe/probe.json
    PYTHONPATH=src python explore/evaluation/completion_diagnostics/refine_probe.py --device cuda:0 --grid \\
        --out ~/data/experiments/rsgm_refine_probe/grid.json
    PYTHONPATH=src python explore/evaluation/completion_diagnostics/refine_probe.py --device cuda:0 --grid strong \\
        --starts t34 --out ~/data/experiments/rsgm_refine_probe/grid_strong.json
    PYTHONPATH=src python explore/evaluation/completion_diagnostics/refine_probe.py --device cuda:0 --grid all \\
        --starts t34 --rsgm ~/data/experiments/rsgm_posedflow_s10/run_0001 \\
        --out ~/data/experiments/rsgm_refine_probe/grid_1536.json
    PYTHONPATH=src python explore/evaluation/completion_diagnostics/refine_probe.py --device cuda:0 --split test \\
        --out ~/data/experiments/rsgm_refine_probe/test.json
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from hp.evaluation.completion import (KEEP, OCCLUSIONS, TOES, Body, at_rest, build, metrics, pose_statistics, run,
                                      test_poses, valid_poses)
from hp.models.score_completion import dposer_complete, rsgm_complete

RSGM_RUN = "~/data/experiments/factorial/rsgm_posedflow_fact_RDW_s10/run_0001"
DPOSER_RUN = "~/data/experiments/dposer_posedflow_rsgm_budget_s10/run_0001"
FIXED = dict(steps=400, schedule="edm", replace=False)
STARTS = {"t34": dict(resample=10, resample_above=0.005, guidance=0.05439383116478818),
          "t33": dict(resample=10, resample_above=0.02, guidance=0.026359504778072862)}
SDS = dict(lr=0.1, data_weight=100.0, prior_weight=0.1)
REFINE = {"sds_gate": ("sds", dict(SDS, t_max=0.0292, t_min=0.0035, iterations=2, steps_per_iter=100)),
          "sds_short": ("sds", dict(SDS, lr=0.01, t_max=0.01, t_min=0.0035, iterations=1, steps_per_iter=100)),
          "dposer": ("dposer", dict(t_max=0.15, t_min=0.05, iterations=2, steps_per_iter=100)),
          "dposer_short": ("dposer", dict(lr=0.01, t_max=0.08, t_min=0.05, iterations=1, steps_per_iter=100))}

TEST_REFINE = ["sds_lr0.01_n100_t0.01", "sds_lr0.01_n100_t0.005", "sds_lr0.03_n30_t0.01", "sds_lr0.003_n100_t0.01",
               "sds_lr0.01_n30_t0.01", "sds_lr0.003_n100_t0.005", "sds_lr0.01_n30_t0.005", "sds_lr0.003_n30_t0.01",
               "sds_lr0.003_n30_t0.005"]
GRIDS = {"mild": dict(lr=(0.003, 0.01, 0.03), steps=(30, 100), t_max=(0.005, 0.01)),
         "strong": dict(lr=(0.03, 0.1), steps=(100, 200), t_max=(0.005, 0.01, 0.02))}


def grid(which: str = "mild") -> dict:
    out = {}
    for name in (("mild", "strong") if which == "all" else (which,)):
        g = GRIDS[name]
        out.update({f"sds_lr{lr:g}_n{n}_t{t:g}": ("sds", dict(SDS, lr=lr, t_max=t, t_min=0.0035, iterations=1,
                                                               steps_per_iter=n))
                    for lr in g["lr"] for n in g["steps"] for t in g["t_max"]})
    return out


def refine(kind, model, gt, hyp, visible, options, chunk, seed):
    """hyp [N, K, 21, 3, 3] refined hypothesis by hypothesis; the visible joints stay observed."""
    n, k = hyp.shape[:2]
    joints = list(range(21)) if model.num_joints == 21 else KEEP
    obs = gt[:, None].expand(n, k, 21, 3, 3).reshape(n * k, 21, 3, 3)[:, joints]
    start = hyp.reshape(n * k, 21, 3, 3)[:, joints]
    vis, out = visible[joints], []
    for i in range(0, n * k, chunk):
        torch.manual_seed(seed + i)
        o, s = obs[i:i + chunk], start[i:i + chunk]
        if kind == "sds":
            filled = rsgm_complete(model, o, vis, s, **options)
        else:
            filled = dposer_complete(model, o, vis, model.normalize(s.to(model.device, model.dtype)), **options)
        out.append(filled.float().cpu())
    full = hyp.clone()
    full[:, :, joints] = torch.cat(out).view(n, k, len(joints), 3, 3)
    if len(joints) != 21:
        hidden_toes = [t for t in TOES if not visible[t]]
        full = at_rest(full, hidden_toes) if hidden_toes else full
    return full


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rsgm", default=RSGM_RUN)
    parser.add_argument("--dposer", default=DPOSER_RUN)
    parser.add_argument("--poses", type=int, default=1000)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--starts", nargs="+", default=list(STARTS))
    parser.add_argument("--refine", nargs="+", default=None, help="names of REFINE (default: all)")
    parser.add_argument("--grid", nargs="?", const="mild", choices=("mild", "strong", "all"), default=None,
                        help="an SDS grid of GRIDS instead of REFINE (no value: mild; all: mild and strong)")
    parser.add_argument("--split", choices=("valid", "test"), default="valid",
                        help="test: the test poses, with the grid and the starts and settings of the rule")
    parser.add_argument("--batch", type=int, default=200, help="poses per inpainting batch")
    parser.add_argument("--chunk", type=int, default=4000, help="hypotheses per refinement batch")
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if args.split == "test":  # the rule written before the test
        args.grid, args.starts, args.refine = "mild", ["t34"], list(TEST_REFINE)
    table = grid(args.grid) if args.grid else REFINE
    args.refine = list(table) if args.refine is None else args.refine
    rsgm, dposer = build({"run": args.rsgm}, args.device), build({"run": args.dposer}, args.device)
    _, std = pose_statistics()
    models = {"sds": rsgm, "dposer": dposer}
    gt, body = (test_poses() if args.split == "test" else valid_poses(n=args.poses)), Body()
    out = Path(args.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    rows, per_pose = [], {}
    for start_name in args.starts:
        prior = dict(FIXED, **STARTS[start_name])
        per = {name: {} for name in ["none"] + args.refine}
        minutes = {name: 0.0 for name in per}
        for occ in OCCLUSIONS:
            visible = torch.ones(21, dtype=torch.bool)
            visible[list(OCCLUSIONS[occ])] = False
            t0 = time.time()
            torch.manual_seed(0)
            hyp = run(rsgm, gt, occ, args.k, batch=args.batch, together=True, progress=False, method="inpaint",
                      prior=prior)
            minutes["none"] += (time.time() - t0) / 60
            for name in per:
                t0 = time.time()
                if name == "none":
                    pred = hyp
                else:
                    kind, options = table[name]
                    options = dict(options, scale=std) if kind == "sds" else options
                    pred = refine(kind, models[kind], gt, hyp, visible, options, args.chunk, seed=1)
                    minutes[name] += (time.time() - t0) / 60
                m = metrics(pred, gt, occ, body)
                per[name][occ] = dict(mean=m["mpvpe"].mean(1), best_of_k=m["mpvpe"].min(1), apd=m["apd"])
            print(f"{start_name} {occ}: " + " | ".join(
                f"{name} {per[name][occ]['mean'].mean():.2f}/{per[name][occ]['apd'].mean():.2f}" for name in per),
                flush=True)
        for name in per:
            avg = {key: np.mean([per[name][o][key] for o in OCCLUSIONS], 0) for key in ("mean", "best_of_k", "apd")}
            per_pose[f"{start_name} {name}"] = {key: torch.as_tensor(v) for key, v in avg.items()}
            row = dict(start=start_name, refine=name, minutes=minutes[name],
                       **{key: float(v.mean()) for key, v in avg.items()},
                       occlusions={o: {key: float(per[name][o][key].mean()) for key in avg} for o in OCCLUSIONS})
            rows.append(row)
            print(f"{start_name} {name:13s} mean {row['mean']:.2f} best {row['best_of_k']:.2f} APD {row['apd']:.2f} "
                  f"({row['minutes']:.1f} min)", flush=True)
        out.write_text(json.dumps(dict(args=vars(args), starts=STARTS, refine=table, rows=rows), indent=1))
        torch.save(per_pose, out.with_suffix(".pt"))
    print("written", out, out.with_suffix(".pt"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
