"""Test-fit of mesh recovery on EHF: the settings of SDS and of D-Flow for RSGM s10, fitted on the test.
AN EXPERIMENT ON THE TEST IMAGES (common.py), never a choice for the main tables.

    python explore/test_fit/hmr.py fit --row rsgm_sds --device cuda:0
    python explore/test_fit/hmr.py confirm --row rsgm_sds --device cuda:0
    python explore/test_fit/hmr.py summary

Protocol "theirs" of scripts/evaluate_hmr.py (ViTPose keypoints, fitting from scratch, their weights), all 100 images
of EHF. One noise draw of one setting moves the mean PA-MPJPE by about 1 mm, as much as the settings do, and EHF has
no more images; so a trial fits every image with several noise draws ("seeds", 9 for SDS, 4 for D-Flow) and averages
them. Objective: PA-MPJPE + 0.2 PA-MPVPE (mm): PA-MPJPE counts, PA-MPVPE decides between equal values.

rows        procedure                                  searched
rsgm_sds    DPoser's SMPLify, RSGM's SDS prior         t_hi, t_lo / t_hi, prior scale, lr
rsgm_dflow  PoseD-Flow's D-Flow (Euler, 100 steps)     lr, running weight, start mix

First the points that exist: the authors' settings (trial 0) and the best trials of the studies on 3DPW and, for SDS,
on synthetic keypoints. confirm: trial 0 and the TOP trials with CONFIRM_SEEDS fresh noise draws; the fitted number
is that of the fresh draws.
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import optuna
import torch

from common import ROOT, common_summary, complete, crossfit, folder, open_study, optimize, save_errors
from hp.hmr.body import SMPLX
from hp.hmr.ehf import EHF, initial, load_ehf, score
from hp.hmr.fit import DFlowFitter, DFlowSettings, Fitter, FitSettings
from hp.hmr.priors import RSGMPrior
from hp.models.dflow import ScorePrior
from hp.models.io import load_model

KEYPOINTS = "~/data/ehf/posedflow_zip/data/ehf/EHF_keypoints/vitpose_keypoints/predictions"
IMAGES = "~/data/ehf/EHF"
MEAN_PARAMS = "~/data/ehf/dposer_data/smpl_mean_params.npz"
BEND_POSE = "~/data/ehf/dposer_data/bend_pose.npz"
DPOSER_NORMALIZER = "~/data/pretrained/dposer/github/data/body_data/body_normalizer/axis_normalize2.pt"
MODEL = "~/data/experiments/factorial/rsgm_posedflow_fact_RDW_s10/run_0001"
ROWS = ("rsgm_sds", "rsgm_dflow")
MPVPE_WEIGHT = 0.2  # mm per mm
TOP, CONFIRM_SEEDS, CONFIRM_FROM = 5, 9, 1000
METRICS = ("pa_mpjpe", "pa_mpvpe", "pck50", "mpjpe")
TRIALS = {"rsgm_sds": 60, "rsgm_dflow": 40}
SEEDS = {"rsgm_sds": 9, "rsgm_dflow": 4}
TOGETHER = {"rsgm_sds": 9, "rsgm_dflow": 2}  # noise draws fitted in one batch (memory)
FIRST = {
    "rsgm_sds": [dict(t_hi=0.01935860414911807, ratio=0.47740416670536223, scale=1.0, lr=0.01),  # DPoser's map
                 dict(t_hi=0.041531856260995446, ratio=0.31643989055244065, scale=2.3833044967055077,
                      lr=0.0067527949116300565),                                                  # 3DPW, trial 48
                 dict(t_hi=0.02908266840295795, ratio=0.3199974989779917, scale=1.9361558410841473,
                      lr=0.006183152990517592),                                                   # 3DPW, trial 22
                 dict(t_hi=0.038690660606229534, ratio=0.32083072457752626, scale=1.8118630460675205,
                      lr=0.007902536238078784),                                                   # 3DPW, trial 35
                 dict(t_hi=0.10614872498007336, ratio=0.2185570706615375, scale=5.434918124069665,
                      lr=0.049828592073554535)],                                                  # synthetic, trial 54
    "rsgm_dflow": [dict(lr=0.1, running=50.0, guess=0.75),                                        # PoseD-Flow's
                   dict(lr=0.22041085267048577, running=84.26957161679154, guess=0.9675587883269189),   # 3DPW, 31
                   dict(lr=0.1662224922206359, running=63.53089414141465, guess=0.8761661315833407),    # 3DPW, 30
                   dict(lr=0.14691037854511846, running=62.85048260388223, guess=0.8728039778050306),   # 3DPW, 33
                   dict(lr=0.0801935800522185, running=35.46271607367915, guess=0.9578110588859681)],   # 3DPW, 7
}


def suggest(trial, row: str) -> dict:
    if row == "rsgm_dflow":
        return dict(lr=trial.suggest_float("lr", 0.01, 0.4, log=True),
                    running=trial.suggest_float("running", 2.0, 500.0, log=True),
                    guess=trial.suggest_float("guess", 0.25, 1.0))
    return dict(t_hi=trial.suggest_float("t_hi", 0.005, 0.2, log=True),
                ratio=trial.suggest_float("ratio", 0.1, 1.0), scale=trial.suggest_float("scale", 0.1, 10.0, log=True),
                lr=trial.suggest_float("lr", 0.003, 0.06, log=True))


class Row:
    """A model in its procedure on EHF: fit(settings, seeds) gives the metrics [seeds, images]."""

    def __init__(self, row: str, device: str, limit: int = None, quick: bool = False):
        self.row, self.device, self.quick = row, device, quick
        data = load_ehf(KEYPOINTS, IMAGES)
        self.data = data.take(limit) if limit else data
        self.body = SMPLX(device=device)
        self.start = initial(self.data, self.body, "theirs", MEAN_PARAMS, BEND_POSE)
        path = Path(MODEL).expanduser()
        self.model = load_model(path, device=device,
                                weights="weights_ema" if (path / "weights_ema.pt").is_file() else "weights")
        if row == "rsgm_sds":
            self.std = torch.load(Path(DPOSER_NORMALIZER).expanduser(), map_location="cpu",
                                  weights_only=True)["std_poses"]

    def fitter(self, p: dict, seed: int) -> Fitter:
        iters = dict(camera_iters=3, body_iters=2) if self.quick else {}
        if self.row == "rsgm_dflow":
            prior = ScorePrior(self.model, 100, sampler="euler", schedule="uniform", guess_weight=p["guess"])
            dflow = DFlowSettings(running_weight=p["running"], **(dict(iters=2) if self.quick else {}))
            return DFlowFitter(self.body, prior, FitSettings(lr=p["lr"], camera_lr=0.1, **iters), dflow, seed)
        prior = RSGMPrior(self.model, self.std, times=(p["t_hi"], p["ratio"] * p["t_hi"]), scale=p["scale"])
        return Fitter(self.body, prior, FitSettings(lr=p["lr"], **iters))

    def fit(self, p: dict, seeds: int, first_seed: int = 0) -> dict:
        out, n = {key: [] for key in METRICS}, len(self.data)
        for i in range(0, seeds, TOGETHER[self.row]):
            m = min(TOGETHER[self.row], seeds - i)  # the images m times in one batch: m independent noise draws
            many = lambda x: x.repeat(m, *[1] * (x.dim() - 1))
            s = {key: many(value) for key, value in self.start.items()}
            data = EHF(self.data.names * m, many(self.data.keypoints), many(self.data.height), many(self.data.width),
                       vertices=many(self.data.vertices))
            torch.manual_seed(first_seed + i)
            fitted = self.fitter(p, first_seed + i).fit(data.keypoints.to(self.device), s["root"], s["body_pose"],
                                                        s["betas"], s["transl"], s["focal"], s["center"])
            for key, value in score(self.body, fitted, data).items():
                out[key].append(value.view(m, n).double().numpy())
        return {key: np.concatenate(value) for key, value in out.items()}


def line(e: dict) -> str:
    per_seed = e["pa_mpjpe"].mean(1)
    spread = per_seed.std(ddof=1) if len(per_seed) > 1 else float("nan")
    return (f"PA-MPJPE {per_seed.mean():.2f} (sd over seeds {spread:.2f}) PA-MPVPE {e['pa_mpvpe'].mean():.2f} "
            f"PCK {e['pck50'].mean():.2f} MPJPE {e['mpjpe'].mean():.2f}")


def fit(args) -> None:
    name, seeds = f"ehf_{args.row}", args.seeds or SEEDS[args.row]
    row = Row(args.row, args.device, args.limit, args.quick)

    def objective(trial):
        p, tic = suggest(trial, args.row), time.perf_counter()
        e = row.fit(p, seeds)
        save_errors(name, trial.number, **{key: value.astype(np.float32) for key, value in e.items()})
        for key, value in e.items():
            trial.set_user_attr(key, float(value.mean()))
        trial.set_user_attr("minutes", (time.perf_counter() - tic) / 60)
        print(f"{name} trial {trial.number}: {line(e)} ({trial.user_attrs['minutes']:.1f} min) "
              + ", ".join(f"{k} {v:.4g}" for k, v in p.items()), flush=True)
        value = float(e["pa_mpjpe"].mean() + MPVPE_WEIGHT * e["pa_mpvpe"].mean())
        if not math.isfinite(value):
            raise optuna.TrialPruned("the fit diverged")  # a bad setting, not a failure of the study
        return value

    optimize(name, objective, args.trials or TRIALS[args.row], FIRST[args.row], 12,
             dict(model=MODEL, images=len(row.data), seeds=seeds, split="test", mpvpe_weight=MPVPE_WEIGHT))


def confirm(args) -> None:
    name = f"ehf_{args.row}"
    trials = sorted(complete(open_study(name, create=False)), key=lambda t: t.value)
    chosen = trials[:TOP] + [t for t in trials[TOP:] if t.number == 0]
    row, seeds = Row(args.row, args.device, args.limit, args.quick), args.seeds or CONFIRM_SEEDS
    (folder(name) / "confirm").mkdir(exist_ok=True)
    for t in chosen:
        e = row.fit(t.params, seeds, CONFIRM_FROM)
        np.savez_compressed(folder(name) / "confirm" / f"{t.number:03d}.npz", **e)
        print(f"{name} confirm trial {t.number}: {line(e)}", flush=True)
    (folder(name) / "confirm" / "trials.json").write_text(json.dumps({t.number: t.params for t in chosen}, indent=1))


def summary(args) -> None:
    for row in ROWS:
        name = f"ehf_{row}"
        if not (ROOT / name / "study.db").is_file():
            continue
        study, numbers, e = common_summary(name, METRICS)
        if not numbers:
            continue
        c = crossfit(e["pa_mpjpe"].mean(1), e["pa_mpvpe"].mean(1), MPVPE_WEIGHT)
        print(f"  PA-MPJPE (mm): start {c['start']:.2f}, fitted {c['fitted']:.2f} (trial {numbers[c['best']]}), "
              f"cross-fit over the images {c['crossfit']:.2f}")
        files = sorted((ROOT / name / "confirm").glob("*.npz"))
        if files:
            print("  fresh noise draws:")
            rows = {int(f.stem): dict(np.load(f)) for f in files}
            key = lambda n: rows[n]["pa_mpjpe"].mean() + MPVPE_WEIGHT * rows[n]["pa_mpvpe"].mean()
            for n in sorted(rows, key=key):
                print(f"    trial {n}{' (start)' if n == 0 else ''}: {line(rows[n])}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=("fit", "confirm", "summary"))
    parser.add_argument("--row", choices=ROWS)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--trials", type=int, help="complete trials to reach (default: 60 SDS, 40 D-Flow)")
    parser.add_argument("--seeds", type=int, help="noise draws per image (default: 9 SDS, 4 D-Flow; confirm 9)")
    parser.add_argument("--limit", type=int, help="first n images (smoke tests only)")
    parser.add_argument("--quick", action="store_true", help="2 or 3 steps per stage (smoke tests only)")
    args = parser.parse_args()
    if args.stage != "summary" and not args.row:
        parser.error("--row is needed")
    {"fit": fit, "confirm": confirm, "summary": summary}[args.stage](args)


if __name__ == "__main__":
    main()
