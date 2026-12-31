"""Optuna study of the SDS settings of an RSGM prior for mesh recovery, on a validation set (--valid: synthetic,
scripts/make_hmr_valid.py, or 3DPW, scripts/make_hmr_valid_3dpw.py), never on EHF. DPoser's procedure (two stages, 5 x 100 body steps) with four settings
searched:

    t_hi   our time at the first body step, log-uniform 0.005 ... 0.1    (DPoser's map: 0.0194)
    ratio  t_lo / t_hi, uniform 0.1 ... 1                                 (0.476)
    scale  factor of the prior energy, log-uniform 0.1 ... 10             (1)
    lr     Adam in both stages, log-uniform 0.003 ... 0.03               (0.01)

The ranges can be widened (--t-hi-range, --scale-range, --lr-range); --seed-from copies the complete trials of an
earlier study into a new one as known points, so the rule applies to all of them.

The first trial is the setting of the no-tuning row (DPoser's map, scale 1, lr 0.01). One seed of the prior noise per
trial; the objective is the mean PA-MPJPE (mm) over the images. Rule of choice, fixed before the test: the trial with
the lowest objective; among the trials within 0.3 mm of it, the one with scale closest to 1 (|log scale| smallest).

    python scripts/tune_hmr.py --study hmr_rsgm_rdw --model ~/data/experiments/factorial/rsgm_posedflow_fact_RDW_s10/run_0001 --trials 40
    python scripts/tune_hmr.py --study hmr_rsgm_rdw --summary
    python scripts/tune_hmr.py --study hmr_rsgm_rdw_wide --seed-from hmr_rsgm_rdw --model <run> --trials 60 \
        --t-hi-range 0.005 0.3 --scale-range 0.1 30 --lr-range 0.003 0.1

--procedure dflow searches instead the settings of PoseD-Flow's D-Flow procedure (DFlowFitter, one body stage of 400
steps, camera stage lr 0.1) for the RSGM model, the authors' values first:

    lr       body stage (latent, root, shape), log-uniform 0.01 ... 0.3     (0.1)
    running  weight of the running cost, log-uniform 0.5 ... 500           (50)
    guess    start mix w of sqrt(w) F(y_0) + sqrt(1 - w) noise, 0.25 ... 1 (0.75)
    ode      the ODE: euler-uniform-100 | euler-edm-100 | heun-edm-50      (euler-uniform-100; equal cost)

Its rule of choice: the trial with the lowest objective; it is then checked on seeds 1 and 2 (scripts/evaluate_hmr.py,
the command --summary prints) against the authors' setting on the same seeds.

    python scripts/tune_hmr.py --study hmr_dflow_rdw_3dpw --procedure dflow --valid ~/data/hmr_valid/3dpw_valid_330.pt \
        --model ~/data/experiments/factorial/rsgm_posedflow_fact_RDW_s10/run_0001 --trials 40 --device cuda:0

Database: ~/data/experiments/hmr/optuna/<study>.db.
"""
import argparse
import math
import time
from pathlib import Path

import optuna
import torch

from hp.hmr.body import SMPLX
from hp.hmr.ehf import initial, load_valid, score
from hp.hmr.fit import DFlowFitter, DFlowSettings, Fitter, FitSettings
from hp.hmr.priors import RSGMPrior
from hp.models.dflow import ScorePrior
from hp.models.io import load_model

VALID = "~/data/hmr_valid/synthetic_200.pt"
OPTUNA = "~/data/experiments/hmr/optuna"
MEAN_PARAMS = "~/data/ehf/dposer_data/smpl_mean_params.npz"
BEND_POSE = "~/data/ehf/dposer_data/bend_pose.npz"
DPOSER_NORMALIZER = "~/data/pretrained/dposer/github/data/body_data/body_normalizer/axis_normalize2.pt"
MARGIN = 0.3  # mm, the rule of choice (SDS)
ODES = {"euler-uniform-100": ("euler", "uniform", 100), "euler-edm-100": ("euler", "edm", 100),
        "heun-edm-50": ("heun", "edm", 50)}
DFLOW_AUTHORS = {"lr": 0.1, "running": 50.0, "guess": 0.75, "ode": "euler-uniform-100"}


def storage(study: str) -> str:
    folder = Path(OPTUNA).expanduser()
    folder.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{folder / study}.db"


def chosen(study: optuna.Study) -> optuna.trial.FrozenTrial:
    done = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    best = min(t.value for t in done)
    if "ode" in done[0].params:  # D-Flow: the lowest objective
        return min(done, key=lambda t: t.value)
    near = [t for t in done if t.value <= best + MARGIN]
    return min(near, key=lambda t: (abs(math.log(t.params["scale"])), t.value))


def summary(name: str):
    study = optuna.load_study(study_name=name, storage=storage(name))
    done = sorted([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE], key=lambda t: t.value)
    print(f"{name}: {len(done)} complete trials of {len(study.trials)}")
    print("trial  pa_mpjpe  pck50   mpjpe  minutes  settings")
    for t in done[:10] + [t for t in done if t.number == 0 and t not in done[:10]]:
        a = t.user_attrs
        print(f"{t.number:5d}  {t.value:8.2f}  {a['pck50']:5.2f}  {a['mpjpe']:6.2f}  {a.get('minutes', float('nan')):7.2f}  "
              + ", ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in t.params.items()))
    c = chosen(study)
    print(f"chosen by the rule: trial {c.number}, {c.value:.2f} mm, {c.params}")
    if "ode" in c.params:
        p = c.params
        sampler, schedule, steps = ODES[p["ode"]]
        print("check on seeds 1 and 2 (validation):\n  python scripts/evaluate_hmr.py --name v3_rsgm_rdw_s10_dflow_tuned_s12 "
              f"--prior rsgm-dflow --model {study.user_attrs.get('model')} --valid {study.user_attrs.get('valid')} "
              f"--seeds 1 2 --out ~/data/experiments/hmr/valid3dpw --lr {p['lr']!r} --camera-lr 0.1 --running-weight "
              f"{p['running']!r} --guess-weight {p['guess']!r} --ode-sampler {sampler} --ode-schedule {schedule} "
              f"--ode-steps {steps}")


def main():
    global OPTUNA
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--study", required=True)
    parser.add_argument("--model", help="RSGM run folder")
    parser.add_argument("--trials", type=int, default=40)
    parser.add_argument("--valid", default=VALID)
    parser.add_argument("--seed", type=int, default=0, help="seed of the prior noise in every trial")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--summary", action="store_true")
    parser.add_argument("--t-hi-range", type=float, nargs=2, default=[0.005, 0.1])
    parser.add_argument("--scale-range", type=float, nargs=2, default=[0.1, 10.0])
    parser.add_argument("--lr-range", type=float, nargs=2, default=[0.003, 0.03])
    parser.add_argument("--seed-from", help="an earlier study whose complete trials are copied in first")
    parser.add_argument("--procedure", choices=["sds", "dflow"], default="sds")
    parser.add_argument("--limit", type=int, help="first n images (smoke tests only)")
    parser.add_argument("--study-dir", default=OPTUNA, help="the folder of the Optuna databases")
    args = parser.parse_args()
    OPTUNA = args.study_dir
    if args.summary:
        return summary(args.study)

    data = load_valid(args.valid)
    if args.limit:
        data = data.take(args.limit)
    body = SMPLX(device=args.device)
    path = Path(args.model).expanduser()
    weights = "weights_ema" if (path / "weights_ema.pt").is_file() else "weights"
    model = load_model(path, device=args.device, weights=weights)
    if args.procedure == "sds":
        std = torch.load(Path(DPOSER_NORMALIZER).expanduser(), map_location="cpu", weights_only=True)["std_poses"]
        default = RSGMPrior(model, std)
        t_hi0, t_lo0 = float(default.time(0.12)), float(default.time(0.08))
    start = initial(data, body, "theirs", MEAN_PARAMS, None if data.boxes is not None else BEND_POSE)
    keypoints = data.keypoints.to(args.device)

    def objective(trial: optuna.Trial) -> float:
        t_hi = trial.suggest_float("t_hi", *args.t_hi_range, log=True)
        ratio = trial.suggest_float("ratio", 0.1, 1.0)
        scale = trial.suggest_float("scale", *args.scale_range, log=True)
        lr = trial.suggest_float("lr", *args.lr_range, log=True)
        prior = RSGMPrior(model, std, times=(t_hi, ratio * t_hi), scale=scale)
        fitter = Fitter(body, prior, FitSettings(lr=lr))
        torch.manual_seed(args.seed)
        tic = time.time()
        fitted = fitter.fit(keypoints, start["root"], start["body_pose"], start["betas"], start["transl"],
                            start["focal"], start["center"])
        m = {k: float(v.mean()) for k, v in score(body, fitted, data, rotation=[0.0, 0.0, 0.0]).items()}
        for k, v in m.items():
            trial.set_user_attr(k, v)
        trial.set_user_attr("minutes", round((time.time() - tic) / 60, 2))
        print(f"trial {trial.number}: pa_mpjpe {m['pa_mpjpe']:.2f} pck50 {m['pck50']:.2f} "
              f"| t_hi {t_hi:.4f} ratio {ratio:.3f} scale {scale:.3f} lr {lr:.4f}", flush=True)
        return m["pa_mpjpe"]

    def dflow(trial: optuna.Trial) -> float:
        lr = trial.suggest_float("lr", 0.01, 0.3, log=True)
        running = trial.suggest_float("running", 0.5, 500.0, log=True)
        guess = trial.suggest_float("guess", 0.25, 1.0)
        ode = trial.suggest_categorical("ode", list(ODES))
        sampler, schedule, steps = ODES[ode]
        prior = ScorePrior(model, steps, sampler=sampler, schedule=schedule, guess_weight=guess)
        fitter = DFlowFitter(body, prior, FitSettings(lr=lr, camera_lr=0.1), DFlowSettings(running_weight=running),
                             args.seed)
        torch.manual_seed(args.seed)
        tic = time.time()
        fitted = fitter.fit(keypoints, start["root"], start["body_pose"], start["betas"], start["transl"],
                            start["focal"], start["center"])
        m = {k: float(v.mean()) for k, v in score(body, fitted, data, rotation=[0.0, 0.0, 0.0]).items()}
        for k, v in m.items():
            trial.set_user_attr(k, v)
        trial.set_user_attr("reprojection", float(fitted["reprojection"].mean()))
        trial.set_user_attr("minutes", round((time.time() - tic) / 60, 2))
        print(f"trial {trial.number}: pa_mpjpe {m['pa_mpjpe']:.2f} pck50 {m['pck50']:.2f} | lr {lr:.4f} running "
              f"{running:.3g} guess {guess:.3f} {ode} | {(time.time() - tic) / 60:.1f} min", flush=True)
        return m["pa_mpjpe"]

    study = optuna.create_study(study_name=args.study, storage=storage(args.study), direction="minimize",
                                sampler=optuna.samplers.TPESampler(seed=0), load_if_exists=True)
    if not study.trials:
        study.set_user_attr("model", str(path))
        study.set_user_attr("valid", args.valid)
        study.set_user_attr("procedure", args.procedure)
        if args.procedure == "dflow":
            if args.seed_from:
                raise SystemExit("--seed-from is for SDS studies.")
            study.enqueue_trial(DFLOW_AUTHORS)
        elif args.seed_from:
            study.set_user_attr("seed_from", args.seed_from)
            dists = {"t_hi": optuna.distributions.FloatDistribution(*args.t_hi_range, log=True),
                     "ratio": optuna.distributions.FloatDistribution(0.1, 1.0),
                     "scale": optuna.distributions.FloatDistribution(*args.scale_range, log=True),
                     "lr": optuna.distributions.FloatDistribution(*args.lr_range, log=True)}
            old = optuna.load_study(study_name=args.seed_from, storage=storage(args.seed_from))
            for t in old.trials:
                if t.state == optuna.trial.TrialState.COMPLETE:
                    study.add_trial(optuna.trial.create_trial(params=t.params, distributions=dists, value=t.value,
                                                              user_attrs={**t.user_attrs, "from": t.number}))
        else:
            study.enqueue_trial({"t_hi": t_hi0, "ratio": t_lo0 / t_hi0, "scale": 1.0, "lr": 0.01})
    left = args.trials - len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE])
    if left > 0:
        study.optimize(dflow if args.procedure == "dflow" else objective, n_trials=left)
    summary(args.study)


if __name__ == "__main__":
    main()
