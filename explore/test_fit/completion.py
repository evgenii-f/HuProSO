"""Test-fit of pose completion: the settings of RSGM's inpainting and of a short SDS refinement, fitted on the test.
AN EXPERIMENT ON THE TEST POSES (common.py), never a choice for the main tables.

    python explore/test_fit/completion.py inpaint --device cuda:0     # a worker; a second one on another GPU may join
    python explore/test_fit/completion.py refine --device cuda:0      # waits for the inpainting study
    python explore/test_fit/completion.py confirm --occlusions left_leg legs --device cuda:0   # waits for both
    python explore/test_fit/completion.py confirm --occlusions arms trunk --device cuda:1
    python explore/test_fit/completion.py valid --device cuda:0             # five rows on the validation, no search
    python explore/test_fit/completion.py dposer --device cuda:1            # the control: the same budget for DPoser
    python explore/test_fit/completion.py dposer-confirm --device cuda:1
    python explore/test_fit/completion.py summary

Model: trial 18 of the regularization study "cascade" (s10 with three experts of small noise, MODEL); on the test at
t14, its setting from the validation: mean MPVPE 75.07 mm, best of 10 41.99 mm, APD 5.53 cm (5000 poses).
Objective: the mean MPVPE over the hypotheses, poses and the four occlusions, minus 0.3 mm per cm of APD: the mean
counts, the APD decides between equal means.

inpaint   30 trials on POSES (a fixed draw of 1000 of the 5000 test poses), K = 10, 400 EDM steps, no replacement:
          repeats r, the time t_c above which they are made, guidance. First the points that exist: the tested
          points of s10 and the best trials of the test-fit studies of 2026-12-03 (s10 and the 1536 x 6 MLP).
          The completions of every trial are kept for the refinement.
refine    60 trials: RSGM's own SDS (rsgm_complete), one iteration, started at the completions of one of the TOP
          inpainting trials: lr, steps, t_max and t_min / t_max. First the points of the grids of 2026-12-03, which
          lowered the mean of s10 on the validation from 84.45 to 79.94 mm at APD 6.04 to 4.29 cm, and on the test
          from 82.57 to 80.11 mm (a milder setting).
confirm   the best inpainting trial and the best refinement, once on all 5000 test poses (the start setting has been
          run there, the row above).
valid     VALID_ROWS (the start, the fitted inpainting and three of its refinements) once on the 1000 poses of the
          validation V4, where the cascade was chosen: is the gain there too? Rule, written before the run: the row
          with the lowest J replaces the start if its mean is lower by more than two paired standard errors. The test
          had been seen before this check, which has to be said wherever the row is used.
dposer    the control: DPoser retrained on their full data, in its own optimization, as many trials as both studies
          above together (90), the same poses, hypotheses and objective; the space of the validation study
          dposer_full_method_mean_apd. First its points that exist: t3 (the tuned row of the test, the setting in
          use), the authors' defaults, and the trials of that study with the lowest mean, which hardly keep any
          diversity (APD 1.6 to 4.4 cm). dposer-confirm: the best trial and t3 on all 5000 test poses.
"""
import argparse
import json
import time

import numpy as np
import roma
import torch

from common import ROOT, common_summary, complete, crossfit, folder, optimize, save_errors, wait
from hp.evaluation.completion import (KEEP, OCCLUSIONS, TOES, Body, at_rest, build, metrics, pose_statistics, run,
                                      test_poses, valid_poses)
from hp.models.score_completion import rsgm_complete

MODEL = "~/data/experiments/regularization/cascade/trials/trial_0018/composite"
POSES, K, BATCH, CHUNK = 1000, 10, 250, 2500  # CHUNK: hypotheses per refinement batch
APD_WEIGHT = -0.3  # mm per cm
VALID = "~/data/AMASS_rotations_v4"
DPOSER, DPOSER_MODEL, DPOSER_TRIALS = "completion_dposer", "~/data/experiments/full/dposer_posedflow_s10/run_0001", 90
START_TEST = "75.07 / 41.99 / 5.53 (test.json of the study cascade)"
INPAINT, REFINE = "completion_inpaint", "completion_refine"
INPAINT_TRIALS, REFINE_TRIALS, TOP = 30, 60, 4
FIXED = dict(steps=400, schedule="edm", replace=False)
SDS = dict(iterations=1, data_weight=100.0, prior_weight=0.1)
INPAINT_FIRST = [
    dict(resample=15, resample_above=0.0, guidance=0.059887721615271915),    # t14, the setting in use
    dict(resample=20, resample_above=0.01, guidance=0.044694447030934156),   # best test-fit of s10
    dict(resample=15, resample_above=0.005, guidance=0.05587761744800446),   # best test-fit of the 1536 x 6 MLP
    dict(resample=10, resample_above=0.0, guidance=0.059887721615271915),    # t13
    dict(resample=20, resample_above=0.005, guidance=0.05439383116478818),   # second test-fit of s10
    dict(resample=10, resample_above=0.005, guidance=0.05439383116478818),   # t34
    dict(resample=10, resample_above=0.02, guidance=0.026359504778072862),   # t33
]
REFINE_FIRST = [dict(start=0, lr=lr, steps=steps, t_max=t_max, t_ratio=0.0035 / t_max) for lr, steps, t_max in (
    (0.03, 100, 0.02), (0.03, 200, 0.02), (0.01, 100, 0.01), (0.03, 100, 0.01), (0.01, 100, 0.005), (0.1, 100, 0.02))]


class DeviceBody(Body):
    """Body with the SMPL-X model on the device of the study (on the CPU the metrics cost more than a refinement)."""

    def __init__(self, device: str):
        super().__init__()
        self.device, self.model = device, self.model.to(device)

    @torch.no_grad()
    def __call__(self, poses: torch.Tensor, chunk: int = 500):
        verts, joints = [], []
        for i in range(0, len(poses), chunk):
            p = poses[i:i + chunk].float().to(self.device)
            out = self.model(pose_body=roma.rotmat_to_rotvec(p).reshape(len(p), 63))
            verts.append(out.v.cpu())
            joints.append(out.Jtr[:, :22].cpu())
        return torch.cat(verts).double(), torch.cat(joints).double()


DPOSER_FIRST = [dict(lr=lr, t_max=t_max, t_ratio=ratio, iterations=iterations, steps=steps)
                for lr, t_max, ratio, iterations, steps in (
    (0.1, 0.15, 1 / 3, 3, 200),                                                    # t3, the setting in use
    (0.1, 0.15, 1 / 3, 2, 100),                                                    # the authors' defaults
    (0.05629992140717769, 0.15306593588120562, 0.5928167389933715, 3, 100),        # t12, the lowest mean
    (0.1, 0.3, 1 / 3, 2, 100),                                                     # t2
    (0.18169786122076306, 0.2339312738755849, 0.6695335918680322, 3, 100))]        # t30
FITTED = dict(resample=30, resample_above=0.0, guidance=0.05248811939574123)  # trial 29 of the inpainting study
VALID_ROWS = {  # name: (inpainting, refinement), the refinements in the order of their APD on the test
    "start": (INPAINT_FIRST[0], None),
    "inpaint": (FITTED, None),
    "refine6": (FITTED, dict(lr=0.006563968574578696, steps=100, t_max=0.011786341666442643,
                             t_ratio=0.08201886684812815)),
    "refine32": (FITTED, dict(lr=0.006928614803545696, steps=200, t_max=0.008654364725430937,
                              t_ratio=0.25777458924624597)),
    "refine48": (FITTED, dict(lr=0.009504885666107122, steps=200, t_max=0.01608854148571365,
                              t_ratio=0.0979619151852449)),
}


def fit_poses() -> torch.Tensor:
    test = test_poses()
    return test[torch.randperm(len(test), generator=torch.Generator().manual_seed(0))[:POSES].sort().values]


def errors_of(pred: torch.Tensor, gt: torch.Tensor, occlusion: str, body: Body) -> dict:
    m = metrics(pred, gt, occlusion, body)
    return {"mean": m["mpvpe"].mean(1), "best": m["mpvpe"].min(1), "apd": m["apd"]}


def inpaint(model, gt, occlusion, options) -> torch.Tensor:
    return run(model, gt, occlusion, K, batch=BATCH, together=True, progress=False, method="inpaint",
               prior=dict(FIXED, **options))


def refine(model, gt, hyp, occlusion, options, scale) -> torch.Tensor:
    """hyp [N, K, 21, 3, 3] refined hypothesis by hypothesis by RSGM's SDS; the visible joints stay observed."""
    n, k = hyp.shape[:2]
    visible = torch.ones(21, dtype=torch.bool)
    visible[list(OCCLUSIONS[occlusion])] = False
    observed = gt[:, None].expand(n, k, 21, 3, 3).reshape(n * k, 21, 3, 3)[:, KEEP]
    start, out = hyp.reshape(n * k, 21, 3, 3)[:, KEEP], []
    sds = dict(SDS, lr=options["lr"], steps_per_iter=options["steps"], t_max=options["t_max"],
               t_min=max(options["t_max"] * options["t_ratio"], model.eps), scale=scale)
    for i in range(0, n * k, CHUNK):
        torch.manual_seed(1 + i)
        out.append(rsgm_complete(model, observed[i:i + CHUNK], visible[KEEP], start[i:i + CHUNK], **sds).float().cpu())
    full = hyp.clone()
    full[:, :, KEEP] = torch.cat(out).view(n, k, len(KEEP), 3, 3)
    hidden_toes = [t for t in TOES if not visible[t]]
    return at_rest(full, hidden_toes) if hidden_toes else full


def record(trial, name: str, per: dict, start: float) -> float:
    """Save the errors per occlusion and pose of a trial; its objective."""
    errors = {key: np.stack([per[o][key] for o in OCCLUSIONS]) for key in ("mean", "best", "apd")}
    save_errors(name, trial.number, **errors)
    for key, value in errors.items():
        trial.set_user_attr(key, float(value.mean()))
    trial.set_user_attr("minutes", (time.perf_counter() - start) / 60)
    print(f"{name} trial {trial.number}: mean {errors['mean'].mean():.2f} best {errors['best'].mean():.2f} "
          f"APD {errors['apd'].mean():.2f} ({trial.user_attrs['minutes']:.1f} min) {trial.params}", flush=True)
    return float(errors["mean"].mean() + APD_WEIGHT * errors["apd"].mean())


def completions_file(number: int):
    return folder(INPAINT) / "completions" / f"{number:03d}.pt"


def study_inpaint(args) -> None:
    model, gt, body = build({"run": args.model}, args.device), fit_poses()[: args.poses], DeviceBody(args.device)
    completions_file(0).parent.mkdir(exist_ok=True)

    def objective(trial):
        options = dict(resample=trial.suggest_categorical("resample", [10, 15, 20, 30]),
                       resample_above=trial.suggest_categorical("resample_above", [0.0, 0.005, 0.01, 0.02]),
                       guidance=trial.suggest_float("guidance", 0.02, 0.12, log=True))
        start, per, keep = time.perf_counter(), {}, {}
        for occlusion in OCCLUSIONS:
            pred = inpaint(model, gt, occlusion, options)
            per[occlusion] = errors_of(pred, gt, occlusion, body)
            keep[occlusion] = roma.rotmat_to_unitquat(pred.double()).float()
        torch.save(keep, completions_file(trial.number))
        return record(trial, INPAINT, per, start)

    optimize(INPAINT, objective, args.trials or INPAINT_TRIALS, INPAINT_FIRST, 12,
             dict(model=args.model, poses=len(gt), k=K, split="test", apd_weight=APD_WEIGHT))


def top_inpaint(study) -> list:
    return [t.number for t in sorted(complete(study), key=lambda t: t.value)[:TOP]]


def study_refine(args) -> None:
    starts = top_inpaint(wait(INPAINT, args.inpaint_trials))
    model, gt, body = build({"run": args.model}, args.device), fit_poses()[: args.poses], DeviceBody(args.device)
    scale = pose_statistics()[1]
    hyps = [{o: roma.unitquat_to_rotmat(q.double()).float() for o, q in
             torch.load(completions_file(n), weights_only=True).items()} for n in starts]

    def objective(trial):
        options = dict(lr=trial.suggest_float("lr", 0.003, 0.1, log=True),
                       steps=trial.suggest_categorical("steps", [50, 100, 200]),
                       t_max=trial.suggest_float("t_max", 0.004, 0.08, log=True),
                       t_ratio=trial.suggest_float("t_ratio", 0.04, 1.0, log=True))
        index, start = trial.suggest_int("start", 0, len(starts) - 1), time.perf_counter()
        per = {o: errors_of(refine(model, gt, hyps[index][o], o, options, scale), gt, o, body) for o in OCCLUSIONS}
        return record(trial, REFINE, per, start)

    optimize(REFINE, objective, args.trials or REFINE_TRIALS, REFINE_FIRST, 15,
             dict(model=args.model, poses=len(gt), k=K, split="test", apd_weight=APD_WEIGHT, inpaint_trials=starts))


def confirm(args) -> None:
    """Two rows on all test poses: the best inpainting trial, and the best refinement from its inpainting trial."""
    inpaint_study, refine_study = wait(INPAINT, args.inpaint_trials), wait(REFINE, args.refine_trials)
    trials = {t.number: t for t in complete(inpaint_study)}
    starts, best = refine_study.user_attrs["info"]["inpaint_trials"], min(complete(refine_study), key=lambda t: t.value)
    rows = {"inpaint": top_inpaint(inpaint_study)[0], "refine": starts[best.params["start"]]}
    print(f"confirm: inpainting trials {rows}, refinement trial {best.number} {best.params}", flush=True)
    model, gt, body = build({"run": args.model}, args.device), test_poses(), DeviceBody(args.device)
    gt, scale = gt[: args.poses] if args.poses < POSES else gt, pose_statistics()[1]
    out = folder("completion_confirm")
    (out / "rows.json").write_text(json.dumps(dict(rows=rows, refine=best.params,
                                                   inpaint={n: trials[n].params for n in set(rows.values())})))
    for occlusion in args.occlusions:
        file, per = out / f"{occlusion}.npz", {}
        if file.is_file():
            print(f"confirm {occlusion}: done before", flush=True)
            continue
        for number in sorted(set(rows.values())):
            pred = inpaint(model, gt, occlusion, trials[number].params)
            for row in [r for r, n in rows.items() if n == number]:
                done = refine(model, gt, pred, occlusion, best.params, scale) if row == "refine" else pred
                per.update({f"{row}_{key}": v for key, v in errors_of(done, gt, occlusion, body).items()})
                print(f"confirm {occlusion} {row}: mean {per[f'{row}_mean'].mean():.2f} best "
                      f"{per[f'{row}_best'].mean():.2f} APD {per[f'{row}_apd'].mean():.2f}", flush=True)
        np.savez_compressed(file, **per)


def valid(args) -> None:
    model, body, scale = build({"run": args.model}, args.device), DeviceBody(args.device), pose_statistics()[1]
    gt, out, inpainted = valid_poses(VALID)[: args.poses], folder("completion_valid"), {}
    for row, (options, refinement) in VALID_ROWS.items():
        file, per, start = out / f"{row}.npz", {}, time.perf_counter()
        if file.is_file():
            print(f"valid {row}: done before", flush=True)
            continue
        for occlusion in OCCLUSIONS:
            key = (json.dumps(options), occlusion)
            if key not in inpainted:
                inpainted[key] = inpaint(model, gt, occlusion, options)
            pred = inpainted[key]
            pred = pred if refinement is None else refine(model, gt, pred, occlusion, refinement, scale)
            per[occlusion] = errors_of(pred, gt, occlusion, body)
        errors = {key: np.stack([per[o][key] for o in OCCLUSIONS]) for key in ("mean", "best", "apd")}
        np.savez_compressed(file, **errors)
        print(f"valid {row}: mean {errors['mean'].mean():.2f} best {errors['best'].mean():.2f} APD "
              f"{errors['apd'].mean():.2f} ({(time.perf_counter() - start) / 60:.1f} min)", flush=True)


def dposer_complete(model, gt, occlusion, p: dict) -> torch.Tensor:
    return run(model, gt, occlusion, K, batch=BATCH, together=True, progress=False, method="dposer",
               prior=dict(lr=p["lr"], t_max=p["t_max"], t_min=p["t_ratio"] * p["t_max"], iterations=p["iterations"],
                          steps_per_iter=p["steps"]))


def study_dposer(args) -> None:
    model, gt, body = build({"run": DPOSER_MODEL}, args.device), fit_poses()[: args.poses], DeviceBody(args.device)

    def objective(trial):
        p = dict(lr=trial.suggest_float("lr", 0.01, 0.3, log=True),
                 t_max=trial.suggest_float("t_max", 0.03, 0.5, log=True),
                 t_ratio=trial.suggest_float("t_ratio", 0.05, 0.9),
                 iterations=trial.suggest_categorical("iterations", [1, 2, 3]),
                 steps=trial.suggest_categorical("steps", [50, 100, 200]))
        start = time.perf_counter()
        per = {o: errors_of(dposer_complete(model, gt, o, p), gt, o, body) for o in OCCLUSIONS}
        return record(trial, DPOSER, per, start)

    optimize(DPOSER, objective, args.trials or DPOSER_TRIALS, DPOSER_FIRST, 20,
             dict(model=DPOSER_MODEL, poses=len(gt), k=K, split="test", apd_weight=APD_WEIGHT))


def confirm_dposer(args) -> None:
    trials = complete(wait(DPOSER, args.trials or DPOSER_TRIALS))
    best = min(trials, key=lambda t: t.value)
    model, body, out = build({"run": DPOSER_MODEL}, args.device), DeviceBody(args.device), folder("completion_confirm")
    gt = test_poses()[: args.poses] if args.poses < POSES else test_poses()
    for row, trial in (("start", next(t for t in trials if t.number == 0)), ("fitted", best)):
        per = {o: errors_of(dposer_complete(model, gt, o, trial.params), gt, o, body) for o in OCCLUSIONS}
        errors = {key: np.stack([per[o][key] for o in OCCLUSIONS]) for key in ("mean", "best", "apd")}
        np.savez_compressed(out / f"dposer_{row}.npz", **errors)
        print(f"confirm DPoser {row} (trial {trial.number}): mean {errors['mean'].mean():.2f} best "
              f"{errors['best'].mean():.2f} APD {errors['apd'].mean():.2f}", flush=True)


def summary(args) -> None:
    for name in (INPAINT, REFINE, DPOSER):
        if not (ROOT / name / "study.db").is_file():
            continue
        study, numbers, e = common_summary(name, ("mean", "best", "apd"))
        if not numbers:
            continue
        pooled = crossfit(e["mean"].mean(1), e["apd"].mean(1), APD_WEIGHT)
        per = [crossfit(e["mean"][:, i], e["apd"][:, i], APD_WEIGHT) for i in range(len(OCCLUSIONS))]
        print(f"  mean MPVPE (mm), one setting for all occlusions: first trial {pooled['start']:.2f}, fitted "
              f"{pooled['fitted']:.2f} (trial {numbers[pooled['best']]}), cross-fit {pooled['crossfit']:.2f}")
        print(f"  a setting per occlusion: fitted {np.mean([p['fitted'] for p in per]):.2f}, cross-fit "
              f"{np.mean([p['crossfit'] for p in per]):.2f}, APD "
              f"{np.mean([e['apd'][p['best'], i].mean() for i, p in enumerate(per)]):.2f}; trials "
              + ", ".join(f"{o} {numbers[p['best']]} ({p['fitted']:.1f})" for o, p in zip(OCCLUSIONS, per)))
    files = {o: ROOT / "completion_confirm" / f"{o}.npz" for o in OCCLUSIONS}
    if all(f.is_file() for f in files.values()):
        data = {o: np.load(f) for o, f in files.items()}
        fit = torch.randperm(5000, generator=torch.Generator().manual_seed(0))[:POSES].numpy()
        print("\nall test poses (mean / best of 10 in mm, APD in cm; mean of the poses outside the fit)")
        print(f"  start    {START_TEST}")
        for row in ("inpaint", "refine"):
            mean, best, apd = ([data[o][f"{row}_{key}"] for o in OCCLUSIONS] for key in ("mean", "best", "apd"))
            line = f"  {row:8s} {np.mean(mean):.2f} / {np.mean(best):.2f} / {np.mean(apd):.2f}"
            if len(mean[0]) == 5000:
                line += f"; outside {np.delete(np.mean(mean, 0), fit).mean():.2f}"
            print(line + "; " + ", ".join(f"{o} {m.mean():.1f}" for o, m in zip(OCCLUSIONS, mean)))
    fit = torch.randperm(5000, generator=torch.Generator().manual_seed(0))[:POSES].numpy()
    for row in ("start", "fitted"):
        file = ROOT / "completion_confirm" / f"dposer_{row}.npz"
        if file.is_file():
            e = np.load(file)
            line = f"  DPoser {row}: {e['mean'].mean():.2f} / {e['best'].mean():.2f} / {e['apd'].mean():.2f}"
            print(line + (f"; outside {np.delete(e['mean'].mean(0), fit).mean():.2f}" if e["mean"].shape[1] == 5000
                          else ""))
    rows = {row: ROOT / "completion_valid" / f"{row}.npz" for row in VALID_ROWS}
    if rows["start"].is_file():
        print("\nvalidation V4 (mean / best of 10 in mm, APD in cm; mean minus the start +- paired standard error)")
        start = np.load(rows["start"])["mean"].mean(0)
        for row, file in rows.items():
            if file.is_file():
                e = np.load(file)
                d = e["mean"].mean(0) - start
                print(f"  {row:9s} {e['mean'].mean():.2f} / {e['best'].mean():.2f} / {e['apd'].mean():.2f}; J "
                      f"{e['mean'].mean() + APD_WEIGHT * e['apd'].mean():.2f}; {d.mean():+.2f} +- "
                      f"{d.std(ddof=1) / len(d) ** 0.5:.2f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=("inpaint", "refine", "confirm", "valid", "dposer", "dposer-confirm",
                                          "summary"))
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--occlusions", nargs="+", default=list(OCCLUSIONS), choices=list(OCCLUSIONS))
    parser.add_argument("--trials", type=int,
                        help="complete trials to reach (default: inpaint 30, refine 60, dposer 90)")
    parser.add_argument("--inpaint-trials", type=int, default=INPAINT_TRIALS, help="trials the later stages wait for")
    parser.add_argument("--refine-trials", type=int, default=REFINE_TRIALS, help="trials confirm waits for")
    parser.add_argument("--poses", type=int, default=POSES, help="fewer than 1000: a smoke test")
    args = parser.parse_args()
    {"inpaint": study_inpaint, "refine": study_refine, "confirm": confirm, "valid": valid, "dposer": study_dposer,
     "dposer-confirm": confirm_dposer, "summary": summary}[args.stage](args)


if __name__ == "__main__":
    main()
