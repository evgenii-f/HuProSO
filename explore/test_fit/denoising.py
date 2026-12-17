"""Test-fit of motion denoising on HumanEva: the settings of DPoser's optimization for the expert cascade of the
completion studies and, as a control with the same budget, for DPoser itself, fitted on the test.
AN EXPERIMENT ON THE TEST SEQUENCES (common.py), never a choice for the main tables.

    python explore/test_fit/denoising.py fit --row cascade --mm 40 --device cuda:0
    python explore/test_fit/denoising.py confirm --row cascade --mm 40 --device cuda:0
    python explore/test_fit/denoising.py summary

Protocol of hp.evaluation.denoising: all 190 sequences of 60 frames, noise of 40 or 100 mm on the joints (the same for
every model and trial), a study for each noise level. Objective: MPJPE + 0.1 MPVPE (mm): MPJPE counts, MPVPE decides
between equal values. Searched as in the validation studies rsgm_rdw_window_{40,100}mm: the time window, lr, the
weight of the prior, the weight of the temporal term, the decay of the data weight and the Gaussian filter over the
frames (0: none); the steps are those of the settings in use.

First the points that exist: trial 0 the settings in use with the tuned weights and the filter (chosen on the
validation), trial 1 those without both, then the best of the window study (RSGM at 100 mm). The filter is
post-processing and not part of the prior; the published numbers have none, so the summary also gives the best trial
without it. confirm: trials 0, 1 and the best one with another seed of the optimization (the noise on the joints is
fixed by the protocol).
"""
import argparse
import math
import time

import numpy as np
import optuna
import torch

from common import ROOT, common_summary, complete, crossfit, folder, open_study, optimize, save_errors
from hp.evaluation.denoising import Body, build, gt_joints, metrics, noisy_joints, run, sequences

MODELS = {"cascade": "~/data/experiments/regularization/cascade/trials/trial_0018/composite",
          "dposer": "~/data/experiments/full/dposer_posedflow_s10/run_0001"}
MPVPE_WEIGHT, TRIALS, CONFIRM_SEED = 0.1, 30, 100_000  # mm per mm
STEPS = {("cascade", 40): 67, ("cascade", 100): 133, ("dposer", 40): 133, ("dposer", 100): 267}  # per iteration of 3
SPACE = {  # t_max and the weight of the prior, whose scales differ between the models (log)
    ("cascade", 40): ((0.01, 0.3), (3.0, 60.0)), ("cascade", 100): ((0.01, 0.3), (3.0, 60.0)),
    ("dposer", 40): ((0.03, 0.8), (0.1, 10.0)), ("dposer", 100): ((0.03, 0.8), (0.03, 3.0))}


def point(t_max, ratio, lr, sds_weight, temp_weight=1.0, data_decay=1.0, post_smooth=0.0) -> dict:
    return dict(t_max=t_max, ratio=ratio, lr=lr, sds_weight=sds_weight, temp_weight=temp_weight, data_decay=data_decay,
                post_smooth=post_smooth)


FIRST = {
    ("cascade", 40): [
        point(0.05949959532179853, 0.38708311854899335, 0.04133605348828209, 16.050408440858934, 0.41169106786596477,
              0.24171122108410492, 2.0),
        point(0.05949959532179853, 0.38708311854899335, 0.04133605348828209, 7.7486572605596375)],
    ("cascade", 100): [
        point(0.05147455761154559, 0.8807515453505762, 0.042200143285960834, 14.839354251312955, 2.036058137908667,
              0.09305833580752915, 2.0),
        point(0.05147455761154559, 0.8807515453505762, 0.042200143285960834, 4.381518863971957),
        point(0.030021142852295315, 0.6825421660341648, 0.04987017366166839, 27.946544769547373, 1.5386277380736189,
              0.32365405509247014, 2.0)],
    ("dposer", 40): [
        point(0.2244177443120188, 0.3508951887230231, 0.0406711936379964, 1.1711246141045364, 0.4328333966192212,
              0.8254215546760014, 1.5),
        point(0.2244177443120188, 0.3508951887230231, 0.0406711936379964, 0.7582837766246451)],
    ("dposer", 100): [
        point(0.37543588378633885, 0.4846267739770443, 0.021884365766058848, 0.25871879051429686, 0.4243584486845519,
              0.8347824690385761, 1.5),
        point(0.37543588378633885, 0.4846267739770443, 0.021884365766058848, 0.15444642587070062)],
}


class Row:
    """A model on the test sequences at a noise level: denoise(settings, seed) gives the errors [1, sequences]."""

    def __init__(self, row: str, mm: int, device: str, limit: int = None, batch: int = 10):
        self.steps, self.batch, self.sigma = STEPS[row, mm], batch, mm / 1000
        self.gt = sequences("test")[0][:limit]
        self.body = Body(device=device)
        self.noisy = noisy_joints(gt_joints(self.gt, self.body), self.sigma)
        self.model = build({"run": MODELS[row]}, device)

    def denoise(self, p: dict, seed: int = 0) -> dict:
        settings = dict(t_max=p["t_max"], t_min=p["ratio"] * p["t_max"], steps_per_iter=self.steps,
                        **{k: p[k] for k in ("lr", "sds_weight", "temp_weight", "data_decay", "post_smooth")})
        pred = run(self.model, self.gt, self.noisy, self.sigma, self.body, "dposer", self.batch, seed, progress=False,
                   **settings)
        m = metrics(pred, self.gt, self.noisy, self.body)
        return {key: m[key].mean(1)[None] for key in ("mpjpe", "mpvpe")}


def fit(args) -> None:
    name, row = f"denoising_{args.row}_{args.mm}mm", Row(args.row, args.mm, args.device, args.limit, args.batch)
    t_max, sds = SPACE[args.row, args.mm]

    def objective(trial):
        p = dict(t_max=trial.suggest_float("t_max", *t_max, log=True), ratio=trial.suggest_float("ratio", 0.05, 0.95),
                 lr=trial.suggest_float("lr", 0.01, 0.1, log=True),
                 sds_weight=trial.suggest_float("sds_weight", *sds, log=True),
                 temp_weight=trial.suggest_float("temp_weight", 0.25, 8.0, log=True),
                 data_decay=trial.suggest_float("data_decay", 0.0, 1.0),
                 post_smooth=trial.suggest_categorical("post_smooth", [0.0, 1.0, 1.5, 2.0, 2.5, 3.0]))
        tic = time.perf_counter()
        e = row.denoise(p)
        save_errors(name, trial.number, **{key: value.astype(np.float32) for key, value in e.items()})
        for key, value in e.items():
            trial.set_user_attr(key, float(value.mean()))
        trial.set_user_attr("minutes", (time.perf_counter() - tic) / 60)
        print(f"{name} trial {trial.number}: MPJPE {e['mpjpe'].mean():.2f} MPVPE {e['mpvpe'].mean():.2f} "
              f"({trial.user_attrs['minutes']:.1f} min) " + ", ".join(f"{k} {v:.4g}" for k, v in p.items()), flush=True)
        value = float(e["mpjpe"].mean() + MPVPE_WEIGHT * e["mpvpe"].mean())
        if not math.isfinite(value):
            raise optuna.TrialPruned("the fit diverged")
        return value

    optimize(name, objective, args.trials or TRIALS, FIRST[args.row, args.mm], 10,
             dict(model=MODELS[args.row], sequences=len(row.gt), mm=args.mm, steps=row.steps, split="test",
                  mpvpe_weight=MPVPE_WEIGHT))


def confirm(args) -> None:
    name = f"denoising_{args.row}_{args.mm}mm"
    trials = complete(open_study(name, create=False))
    best = min(trials, key=lambda t: t.value).number
    row = Row(args.row, args.mm, args.device, args.limit, args.batch)
    (folder(name) / "confirm").mkdir(exist_ok=True)
    for t in [t for t in trials if t.number in (0, 1, best)]:
        e = row.denoise(t.params, CONFIRM_SEED)
        np.savez_compressed(folder(name) / "confirm" / f"{t.number:03d}.npz", **e)
        print(f"{name} confirm trial {t.number}: MPJPE {e['mpjpe'].mean():.2f} MPVPE {e['mpvpe'].mean():.2f}",
              flush=True)


def summary(args) -> None:
    for row, mm in STEPS:
        name = f"denoising_{row}_{mm}mm"
        if not (ROOT / name / "study.db").is_file():
            continue
        study, numbers, e = common_summary(name, ("mpjpe", "mpvpe"))
        if not numbers:
            continue
        c = crossfit(e["mpjpe"][:, 0], e["mpvpe"][:, 0], MPVPE_WEIGHT)
        print(f"  MPJPE (mm): start {c['start']:.2f}, fitted {c['fitted']:.2f} (trial {numbers[c['best']]}), cross-fit "
              f"over the sequences {c['crossfit']:.2f}")
        plain = [t for t in complete(study) if t.params["post_smooth"] == 0]
        if plain:
            t = min(plain, key=lambda t: t.value)
            print(f"  without the filter, {len(plain)} trials: best {t.user_attrs['mpjpe']:.2f} / "
                  f"{t.user_attrs['mpvpe']:.2f} (trial {t.number})")
        for file in sorted((ROOT / name / "confirm").glob("*.npz")):
            x = np.load(file)
            print(f"  another seed, trial {int(file.stem)}: {x['mpjpe'].mean():.2f} / {x['mpvpe'].mean():.2f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=("fit", "confirm", "summary"))
    parser.add_argument("--row", choices=list(MODELS))
    parser.add_argument("--mm", type=int, choices=(40, 100), help="the noise on the joints")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--trials", type=int, help=f"complete trials to reach (default {TRIALS})")
    parser.add_argument("--batch", type=int, default=10, help="sequences at a time (memory)")
    parser.add_argument("--limit", type=int, help="first n sequences (smoke tests only)")
    args = parser.parse_args()
    if args.stage != "summary" and not (args.row and args.mm):
        parser.error("--row and --mm are needed")
    {"fit": fit, "confirm": confirm, "summary": summary}[args.stage](args)


if __name__ == "__main__":
    main()
