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
from hp.hmr.fit import Fitter, FitSettings
from hp.hmr.priors import RSGMPrior
from hp.models.io import load_model

VALID = "~/data/hmr_valid/synthetic_200.pt"
OPTUNA = "~/data/experiments/hmr/optuna"
MEAN_PARAMS = "~/data/ehf/dposer_data/smpl_mean_params.npz"
BEND_POSE = "~/data/ehf/dposer_data/bend_pose.npz"
DPOSER_NORMALIZER = "~/data/pretrained/dposer/github/data/body_data/body_normalizer/axis_normalize2.pt"
MARGIN = 0.3  # mm, the rule of choice


def storage(study: str) -> str:
    folder = Path(OPTUNA).expanduser()
    folder.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{folder / study}.db"


def chosen(study: optuna.Study) -> optuna.trial.FrozenTrial:
    done = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    best = min(t.value for t in done)
    near = [t for t in done if t.value <= best + MARGIN]
    return min(near, key=lambda t: (abs(math.log(t.params["scale"])), t.value))


def summary(name: str):
    study = optuna.load_study(study_name=name, storage=storage(name))
    done = sorted([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE], key=lambda t: t.value)
    print(f"{name}: {len(done)} complete trials of {len(study.trials)}")
    print("trial  pa_mpjpe  pa_mpvpe  pck50   mpjpe   t_hi     ratio  scale   lr")
    for t in done[:10] + [t for t in done if t.number == 0 and t not in done[:10]]:
        a, p = t.user_attrs, t.params
        print(f"{t.number:5d}  {t.value:8.2f}  {a.get('pa_mpvpe', float('nan')):8.2f}  {a['pck50']:5.2f}  {a['mpjpe']:6.2f}  "
              f"{p['t_hi']:.4f}  {p['ratio']:.3f}  {p['scale']:6.3f}  {p['lr']:.4f}")
    c = chosen(study)
    print(f"chosen by the rule: trial {c.number}, {c.value:.2f} mm, {c.params}")


def main():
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
    args = parser.parse_args()
    if args.summary:
        return summary(args.study)

    data = load_valid(args.valid)
    body = SMPLX(device=args.device)
    path = Path(args.model).expanduser()
    weights = "weights_ema" if (path / "weights_ema.pt").is_file() else "weights"
    model = load_model(path, device=args.device, weights=weights)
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

    study = optuna.create_study(study_name=args.study, storage=storage(args.study), direction="minimize",
                                sampler=optuna.samplers.TPESampler(seed=0), load_if_exists=True)
    if not study.trials:
        study.set_user_attr("model", str(path))
        study.set_user_attr("valid", args.valid)
        if args.seed_from:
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
        study.optimize(objective, n_trials=left)
    summary(args.study)


if __name__ == "__main__":
    main()
