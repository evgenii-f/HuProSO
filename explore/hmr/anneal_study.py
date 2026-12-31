"""Optuna study of the anneal's search with the expert cascade kx123 (fact_RDW s10 as the base above t 0.06, three
experts below; the model of all tests from 2026-12-20). Announced and agreed on 2026-12-20, before any run:

    30 trials (TPE), each on the 66 choice images of the 3DPW validation set (every 5th) at seeds 0, 1, 2. The
    objective is the PA-MPJPE of one fit (the error of the 8 particles averaged, the expected error of a run that
    keeps one), the mean over the seeds. The first trial is the current setting (t050) with kx123.
    Searched: temperature [0.25, 0.7]; explore_particles 8 / 16 / 32 / 64; explore_until [0.3, 0.8] rad of sqrt(s);
    sigma_y [0.07, 0.2] (log); weight_power [0.1, 1] (log).
    Fixed: 100 steps, K = 8, the camera of the camera stage frozen, MidHip in the data term, joint off, GMoF 100 px,
    800 exploring rows per batch. The Karcher mean of the 8 and MPJPE are recorded, not optimized.
    The ranges follow the runs with plain s10 (docs/experiments/2026-12-08_hmr_ehf.md, sections 2 and 6), which carry
    over: while exploring (sqrt(s) above 0.3) the cascade is s10 itself. T: one fit 79.4 to 79.6 mm at 0.3 to 0.5,
    80.8 at 0.7, 83.2 at 1, collapse at 0. joint: no effect on s10 (+0.74 mm one fit, -0.61 Karcher, the torso lean
    not cured), so left out. sigma_y: 0.05 was 4.4 mm worse than 0.1; above 0.1 not tried. N, explore_until and the
    weight power were never varied (N: only SMC 32 -> 8 against no SMC).

The rule after the study, fixed before it (--confirm): the best trial runs on the other 264 images at seeds 0, 1, 2
against t050 with kx123. It passes if its one fit is more than 1 mm lower at each seed and the 95% bootstrap interval
of the paired difference over the images (each image: the mean of the seeds) lies below 0. Only a setting that
passes goes to the EHF test, once. The 66 images have served several choices before (SMC, the temperature, MidHip),
so the best trial's value on them is optimistic; the 264 are the check.

The control --control s10 runs t050 with plain s10 on the same 66 images and seeds: what the cascade changes at the
current setting (its experts act only below sqrt(s) = 0.116 rad, the last 51 of the 100 steps).

The N grid --grid-n (agreed on 2026-12-21, after 20 trials): the settings of one trial (--like, #17) with only N
changed, on the same 66 images and seeds. In the study N = 64 had 13 trials and the best other settings, so its
best-per-N curve flatters large N; this grid asks whether the gain of N saturates. Validation only; it chooses
nothing by itself. Each N is written as it ends, and a rerun skips the N already done.

The refining study --refine (agreed on 2026-12-21, after the 30 trials): three settings of the best trials sat at the
edge of their range (explore_until 0.30-0.32 at 0.3, sigma_y 0.073-0.076 at 0.07, lambda 0.12-0.17 near 0.1).
20 trials (TPE) on the same 66 images and seeds; the first is #23 of anneal_kx123. Searched: temperature
[0.3, 0.6]; explore_until [0.15, 0.4] (not below: under sqrt(s) = 0.116 the experts act); sigma_y [0.04, 0.1] (log);
weight_power [0.02, 0.5] (log). N fixed at 64 (the N grid: no gain above 64).

The rule, amended on 2026-12-21 before either run: --confirm --like 17 takes #17 (not the nominal best #23, 0.07 mm
apart; #17 is the one the N grid checked) to the 264 now, by the user's choice. The refine's best goes to the 264 as
well only if it is more than 1 mm below #17 on the 66 images. A setting passes as before; if two pass, the one lower
on the 264 goes to EHF (then the 264 has chosen, and that is said with the result).

#17 failed the rule on the 264 (one fit -0.66 [-2.09, +0.83] mm): 241 images gained about 2.3 mm, 17 hard ones lost
about 46 mm. The check --confirm --like 17 --set sigma_y=0.1 (agreed on 2026-12-21) asks whether the lower sigma_y
makes that tail: #17 with sigma_y as in t050, all else the same, on the same 264 images and seeds. It is a diagnosis,
not a new candidate for EHF; its output name carries the override.

The study on all 330 images --all (agreed on 2026-12-22, after the refine and the sigma_y check): the 66 images hold
about 4 hard ones and chose sigma_y too low, so the choice moves to all 330 validation images at seeds 0, 1, 2.
16 trials (TPE), the first #17 with sigma_y 0.1. Searched: temperature [0.3, 0.6]; explore_until [0.25, 0.45];
sigma_y [0.07, 0.2] (log); weight_power [0.1, 0.5] (log); N fixed at 64. t050 on the 330 is not rerun: its rows are
the first study's trial 0 (the 66) and the --confirm runs (the 264), the same code and seeds.
The rule, fixed before the run: the best trial's one fit goes to the EHF test, once, if it is more than 1 mm below t050
on the 330 (mean over images and seeds); otherwise EHF keeps t050. There is no held-out check before the test any more:
every validation image has now helped to choose, and EHF is the check.

The rule, amended on 2026-12-22 while the study ran, before any of its results were seen (the user's choice; it
replaces the rule above). The mean of the 8 costs about as much as one particle (0.54 against 0.49 min per 100 images)
and is compared with one PoseD-Flow start, so it counts as much as one fit. Up to three rows go to the EHF test, each
once, and every row that runs is reported; row 1 is the main row, fixed before the test:
    1. best mean of 8: the trial with the lowest Karcher mean on the 330, if more than 1 mm below t050's;
    2. best one fit: the trial with the lowest one fit on the 330, if more than 1 mm below t050's (one row with 1 if
       one trial is both);
    3. cheap: the settings of row 1 with N = 16, run once on the 330 (--all --grid-n 16 --like <row 1>; one setting,
       not a search), if row 1 goes and this row is within 1 mm of row 1 in both one fit and Karcher.
Cost is counted, not timed (the GPUs are shared): score Jacobians per image, N per exploring step and K per refining
step. t050 1424; N = 64 at explore_until 0.3 (35 exploring steps) 2760; N = 16 there 1080. Inside the study (N = 64)
cost moves only with explore_until (2368 at 0.45, 2928 at 0.25), so a cheap row needs a smaller N. --summary prints
the top (the trials within 1 mm of the best one fit or the best Karcher) with their cost. 1 mm is about the noise
between runs: t050 on the 330 in one fresh run (explore/hmr/anneal_oracle.py, experimental/anneal-selection) gave
84.83 / 83.07 mm against 84.45 / 82.76 assembled from the stored runs; the assembled values stay, the stricter base.
Note: the study's objective is one fit and the Karcher mean is only recorded, so row 1 is chosen among trials the
search steered by one fit; the two are closely related. If N becomes a choice (row 3), a short refining study over N
follows (not agreed yet).
How it ran (workstation1, both GPUs shared with another user's jobs): the GPU 0 worker failed at its start (no
anneal_kx123.db on workstation1 for the first trial), so the GPU 1 worker began alone with a sampled trial 0. A duplicate
of it, killed at once, left trial 1 RUNNING for ever. The first trial (#17 with sigma_y 0.1) was added by hand and ran
as trial 2 once the GPU 0 worker was restarted. The count of 16 includes trial 1, so 15 trials completed.

    # one worker per GPU; another worker on another GPU shares the database and the count of trials:
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src python -u explore/hmr/anneal_study.py --trials 30 --device cuda:0
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src python -u explore/hmr/anneal_study.py --control s10 --device cuda:0
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src python -u explore/hmr/anneal_study.py --grid-n 16 32 64 128 --like 17 --device cuda:0
    PYTHONPATH=src python explore/hmr/anneal_study.py --summary
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src python -u explore/hmr/anneal_study.py --refine --trials 20 --device cuda:0
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTHONPATH=src python -u explore/hmr/anneal_study.py --confirm --like 17 --device cuda:0
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTHONPATH=src python -u explore/hmr/anneal_study.py --confirm --like 17 --set sigma_y=0.1 --device cuda:0
    PYTHONPATH=src python explore/hmr/anneal_study.py --study anneal_kx123_refine --summary
    # all 330: start the GPU 0 worker first (it adds the first trial), the second a minute later
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src python -u explore/hmr/anneal_study.py --all --trials 16 --sampler-seed 0 --device cuda:0
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTHONPATH=src python -u explore/hmr/anneal_study.py --all --trials 16 --sampler-seed 1 --device cuda:0
    PYTHONPATH=src python explore/hmr/anneal_study.py --all --summary
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src python -u explore/hmr/anneal_study.py --all --grid-n 16 --like <row 1> --device cuda:0
--out (default ~/data/experiments/hmr): where the study's database (optuna/<study>.db), its json files (optuna/) and
the --confirm file (valid3dpw/) are written and read again. --stored (default ~/data/experiments/hmr): where the
earlier results it starts from or compares with are read (the database of anneal_kx123, its confirm file).
"""
import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "explore" / "hmr")]

from anneal_ehf import CHOSEN, FIT, MODEL, interval, mean_fit, take  # noqa: E402
from anneal_fit import VALID  # noqa: E402
from evaluate_hmr import MEAN_PARAMS  # noqa: E402
from hp.hmr.anneal import AnnealFitter, AnnealSettings, anneal_times  # noqa: E402
from hp.hmr.body import SMPLX  # noqa: E402
from hp.hmr.ehf import initial, load_valid, score  # noqa: E402
from hp.hmr.fit import FitSettings  # noqa: E402
from hp.models.io import load_model  # noqa: E402

KX123 = "~/data/experiments/noise_expert/band/kx123"
MODELS = {"kx123": KX123, "s10": MODEL}
HMR = Path("~/data/experiments/hmr").expanduser()  # --out: what this run writes (and reads again)
STORED = HMR  # --stored: the earlier studies and runs it starts from or compares with
STUDY = "anneal_kx123"
REFINE, REFINE_START = "anneal_kx123_refine", 23  # the refining study and the trial of STUDY it starts from
ALL, ALL_START = "anneal_kx123_330", (17, {"sigma_y": 0.1})  # the study on all 330 images; its first trial
SEEDS = (0, 1, 2)
ROWS = 800  # exploring rows per batch, as in the EHF test
KEYS = ("root", "body_pose", "betas", "transl", "focal", "center")
CURRENT = dict(temperature=0.5, explore_particles=32, explore_until=0.5, sigma_y=0.1, weight_power=1.0)
MARGIN = 1.0  # mm, the rule of --confirm and of the study on all 330
CHEAP_N = 16  # the N of the cheap row of the study on all 330


def settings_of(params: dict) -> AnnealSettings:
    return AnnealSettings(**{**CHOSEN["smc_t050"][1], **params})  # SMC, K = 8, the rest as t050


def suggest(trial) -> dict:
    return dict(temperature=trial.suggest_float("temperature", 0.25, 0.7),
                explore_particles=trial.suggest_categorical("explore_particles", [8, 16, 32, 64]),
                explore_until=trial.suggest_float("explore_until", 0.3, 0.8),
                sigma_y=trial.suggest_float("sigma_y", 0.07, 0.2, log=True),
                weight_power=trial.suggest_float("weight_power", 0.1, 1.0, log=True))


def suggest_refine(trial) -> dict:
    return dict(temperature=trial.suggest_float("temperature", 0.3, 0.6),
                explore_particles=trial.suggest_categorical("explore_particles", [64]),
                explore_until=trial.suggest_float("explore_until", 0.15, 0.4),
                sigma_y=trial.suggest_float("sigma_y", 0.04, 0.1, log=True),
                weight_power=trial.suggest_float("weight_power", 0.02, 0.5, log=True))


def suggest_all(trial) -> dict:
    return dict(temperature=trial.suggest_float("temperature", 0.3, 0.6),
                explore_particles=trial.suggest_categorical("explore_particles", [64]),
                explore_until=trial.suggest_float("explore_until", 0.25, 0.45),
                sigma_y=trial.suggest_float("sigma_y", 0.07, 0.2, log=True),
                weight_power=trial.suggest_float("weight_power", 0.1, 0.5, log=True))


def all_start() -> dict:
    number, override = ALL_START
    return {**load(STUDY, STORED).trials[number].params, **override}


def t050_330() -> dict:
    """t050 with kx123 on all 330 images, per image (the mean of seeds 0-2), from the stored runs."""
    first = load(STUDY, STORED).trials[0]
    rest = torch.load(STORED / "valid3dpw" / f"{STUDY}_confirm_like17.pt", weights_only=True)
    out = {}
    for key in ("one", "karcher"):
        rows = np.full(330, np.nan)
        rows[0::5] = first.user_attrs[f"{key}_images"]
        rows[rest["images"]] = rest[f"current_{key}"].numpy().mean(0)
        assert not np.isnan(rows).any()
        out[key] = rows
    return out


def cost(model, params: dict) -> int:
    """Score Jacobians per image: N per exploring step and K per refining step (t050: 32 x 26 + 8 x 74 = 1424)."""
    s = settings_of(params)
    levels = [float(model.s(t)) for t in anneal_times(model, s.steps, s.schedule, s.start_at)][:-1]
    exploring = sum(level ** 0.5 > s.explore_until for level in levels)
    return s.explore_particles * exploring + s.particles * (len(levels) - exploring)


def rule_330(done: list):
    """The rows of the study on all 330 that go to EHF, by the rule of 2026-12-22 (docstring)."""
    model = load_model(Path(KX123).expanduser(), device="cpu", weights="weights_ema")
    ref = t050_330()
    images = lambda t, key: np.array(t.user_attrs[f"{key}_images"])
    best = {key: min(images(t, key).mean() for t in done) for key in ("one", "karcher")}
    top = [t for t in done if any(images(t, key).mean() <= best[key] + MARGIN for key in best)]
    print(f"\nt050 on the 330 (stored runs): one fit {ref['one'].mean():.2f}, Karcher {ref['karcher'].mean():.2f}, "
          f"cost {cost(model, CURRENT)}")
    print(f"top, within {MARGIN} mm of the best one fit or Karcher (cost): "
          + ", ".join(f"#{t.number} ({cost(model, t.params)})" for t in top))
    rows = {}
    for row, (role, key) in enumerate((("best mean of 8", "karcher"), ("best one fit", "one")), 1):
        t = min(done, key=lambda t: images(t, key).mean())
        diff = images(t, key) - ref[key]
        goes = diff.mean() < -MARGIN
        print(f"row {row}, {role}: #{t.number}, {'Karcher' if key == 'karcher' else 'one fit'} - t050 "
              f"{interval(diff)} -> {'EHF' if goes else 'no EHF'} (must be below -{MARGIN})")
        if goes:
            rows.setdefault(t.number, []).append(row)
    lead = min(done, key=lambda t: images(t, "karcher").mean())
    path = HMR / "optuna" / f"{ALL}_grid_n_like{lead.number}.json"
    grid = json.loads(path.read_text()) if path.is_file() else {}
    if lead.number not in rows:
        print("row 3, cheap: not needed (row 1 does not go)")
    elif str(CHEAP_N) not in grid:
        print(f"row 3, cheap: N = {CHEAP_N} at the settings of #{lead.number} not run yet (--all --grid-n {CHEAP_N} "
              f"--like {lead.number}); cost {cost(model, {**lead.params, 'explore_particles': CHEAP_N})}")
    else:
        r, goes = grid[str(CHEAP_N)], lead.number in rows
        for key in ("one", "karcher"):
            diff = np.mean(r[key], 0) - images(lead, key)
            goes = goes and diff.mean() <= MARGIN
            print(f"row 3, cheap: N = {CHEAP_N} at #{lead.number} - #{lead.number}, {key}: {interval(diff)}")
        print(f"row 3 -> {'EHF' if goes else 'no EHF'} (row 1 goes, and within {MARGIN} mm of it in both); cost "
              f"{cost(model, r['params'])} against {cost(model, lead.params)}")
        if goes:
            rows[f"#{lead.number} with N {CHEAP_N}"] = [3]
    print("EHF, once each: " + (", ".join(f"{k if isinstance(k, str) else '#' + str(k)} (row {'/'.join(map(str, v))})"
                                          for k, v in rows.items()) or "none; t050 stays"))


def evaluate(model, body, data, images: list, settings: AnnealSettings, device: str, seeds=SEEDS) -> dict:
    """[seeds, N] arrays (mm) of one fit (the K particles averaged), the plain Karcher mean of the K, and the MPJPE
    of one fit; minutes."""
    k, n = settings.particles, len(images)
    fitter = AnnealFitter(body, FitSettings(camera_lr=0.1), model, settings)
    size = max(1, ROWS // settings.explore_particles)
    one, karcher, mpjpe = [], [], []
    tic = time.time()
    for seed in seeds:
        torch.manual_seed(seed)
        parts = []
        for lo in range(0, n, size):
            cols = images[lo:lo + size]
            part = take(data, [i for _ in range(k) for i in cols])  # particle-major
            start = initial(part, body, "theirs", MEAN_PARAMS, None)
            found = fitter.fit(part.keypoints.to(device), *(start[key] for key in KEYS))
            parts.append({key: found[key].detach().cpu().reshape(k, len(cols), *found[key].shape[1:]) for key in FIT})
        fits = {key: torch.cat([p[key] for p in parts], 1) for key in FIT}  # [K, N, ...]
        rows = take(data, [i for _ in range(k) for i in images])
        m = score(body, {key: v.reshape(k * n, *v.shape[2:]) for key, v in fits.items()}, rows)
        one.append(m["pa_mpjpe"].double().reshape(k, n).mean(0).cpu().numpy())
        mpjpe.append(m["mpjpe"].double().reshape(k, n).mean(0).cpu().numpy())
        karcher.append(score(body, mean_fit(fits), take(data, images))["pa_mpjpe"].double().cpu().numpy())
    return dict(one=np.stack(one), karcher=np.stack(karcher), mpjpe=np.stack(mpjpe), minutes=(time.time() - tic) / 60)


def storage(study: str, folder=None) -> str:
    """The database of a study in <folder>/optuna (default HMR, the folder of --out)."""
    folder = Path(folder or HMR).expanduser()
    (folder / "optuna").mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{folder / 'optuna' / study}.db"


def load(study: str, folder=None):
    import optuna
    return optuna.load_study(study_name=study, storage=storage(study, folder))


def run_study(args, model, body, data, images):
    import optuna
    from optuna.study import MaxTrialsCallback
    from optuna.trial import TrialState

    sampler = optuna.samplers.TPESampler(seed=args.sampler_seed, multivariate=True, n_startup_trials=10,
                                         constant_liar=True)
    study = optuna.create_study(study_name=args.study, storage=storage(args.study), direction="minimize",
                                sampler=sampler, load_if_exists=True)
    if not study.trials:
        if args.all:
            if args.sampler_seed == 0:  # one worker adds the first trial
                study.enqueue_trial(all_start())
        else:
            study.enqueue_trial(load(STUDY, STORED).trials[REFINE_START].params if args.refine else CURRENT)

    def objective(trial):
        params = (suggest_all if args.all else suggest_refine if args.refine else suggest)(trial)
        r = evaluate(model, body, data, images, settings_of(params), args.device, args.seeds)
        trial.set_user_attr("one_by_seed", r["one"].mean(1).tolist())
        trial.set_user_attr("karcher_by_seed", r["karcher"].mean(1).tolist())
        trial.set_user_attr("mpjpe_by_seed", r["mpjpe"].mean(1).tolist())
        trial.set_user_attr("one_images", r["one"].mean(0).round(3).tolist())
        trial.set_user_attr("karcher_images", r["karcher"].mean(0).round(3).tolist())
        trial.set_user_attr("minutes", r["minutes"])
        print(f"trial {trial.number}: one fit {r['one'].mean():.2f}, Karcher {r['karcher'].mean():.2f}, "
              f"MPJPE {r['mpjpe'].mean():.2f} mm, {r['minutes']:.1f} min; {params}", flush=True)
        return float(r["one"].mean())

    stop = MaxTrialsCallback(args.trials, states=(TrialState.COMPLETE, TrialState.RUNNING))
    study.optimize(objective, callbacks=[stop])


def summary(study_name: str):
    from optuna.trial import TrialState
    study = load(study_name)
    done = [t for t in study.trials if t.state == TrialState.COMPLETE]
    print(f"{study_name}: {len(done)} trials done; 3DPW validation, {330 if study_name == ALL else 66} images, "
          "seeds 0-2; mm\n")
    print(f"{'#':>3s} {'one fit':>8s} {'Karcher':>8s} {'MPJPE':>7s} {'min':>5s}  T     N  until sigma_y lambda")
    if study_name == ALL:  # the trial added by hand (enqueued), not trial 0 (see the docstring)
        first = next((t for t in done if "fixed_params" in t.system_attrs), None)
    else:
        first = done[0] if done and done[0].number == 0 else None
    top = sorted(done, key=lambda t: t.value)[:12]
    for t in top + ([first] if first and first not in top else []):
        p, a = t.params, t.user_attrs
        print(f"{t.number:3d} {t.value:8.2f} {np.mean(a['karcher_by_seed']):8.2f} {np.mean(a['mpjpe_by_seed']):7.2f} "
              f"{a['minutes']:5.1f}  {p['temperature']:.2f} {p['explore_particles']:3d} {p['explore_until']:.2f}  "
              f"{p['sigma_y']:.3f}  {p['weight_power']:.2f}"
              + ((f"   <- #{ALL_START[0]} of {STUDY}, sigma_y 0.1" if study_name == ALL else "   <- current (t050)"
                  if study_name == STUDY else f"   <- #{REFINE_START} of {STUDY}") if t is first else ""))
    if study_name == ALL and done:
        return rule_330(done)
    if first:
        best = study.best_trial
        for label, key in (("one fit", "one_images"), ("Karcher", "karcher_images")):
            diff = np.array(best.user_attrs[key]) - np.array(first.user_attrs[key])
            print(f"best (#{best.number}) - #0, {label}: {interval(diff)} (on the images it was chosen on)")
    control = HMR / "optuna" / f"{study_name}_control_s10.json"
    if control.is_file() and first:
        c = json.loads(control.read_text())
        for label, key in (("one fit", "one"), ("Karcher", "karcher")):
            diff = np.array(first.user_attrs[f"{key}_images"]) - np.mean(c[key], 0)
            print(f"kx123 - s10 at t050, {label}: {interval(diff)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--study", default=STUDY)
    parser.add_argument("--trials", type=int, default=30, help="trials in all, over every worker")
    parser.add_argument("--sampler-seed", type=int, default=0, help="give each worker its own")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--control", choices=["s10"], help="t050 with this model instead of the study")
    parser.add_argument("--confirm", action="store_true", help="the best trial and t050 on the other 264 images")
    parser.add_argument("--grid-n", type=int, nargs="+", help="these N at the settings of trial --like")
    parser.add_argument("--like", type=int, help="the trial whose settings --grid-n keeps or --confirm takes")
    parser.add_argument("--set", nargs="+", default=[], metavar="KEY=VALUE",
                        help="--confirm: override settings of the trial (floats)")
    parser.add_argument("--refine", action="store_true", help="the refining study (its own database)")
    parser.add_argument("--all", action="store_true", help="the study on all 330 images (its own database)")
    parser.add_argument("--summary", action="store_true")
    parser.add_argument("--limit", type=int, help="first n images (smoke tests only)")
    parser.add_argument("--steps", type=int, help="anneal steps (smoke tests only)")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", default="~/data/experiments/hmr", help="the folder written (optuna/, valid3dpw/)")
    parser.add_argument("--stored", default="~/data/experiments/hmr",
                        help="the folder of the earlier studies and runs read (optuna/, valid3dpw/)")
    args = parser.parse_args()
    global HMR, STORED
    HMR, STORED = Path(args.out).expanduser(), Path(args.stored).expanduser()
    if args.refine and args.study == STUDY:
        args.study = REFINE
    if args.all and args.study == STUDY:
        args.study = ALL
    if args.summary:
        return summary(args.study)
    data = load_valid(VALID)
    grid = set(range(0, len(data), 5))
    images = [i for i in range(len(data)) if args.all or (i in grid) != args.confirm][:args.limit]
    body = SMPLX(device=args.device)
    name = args.control or "kx123"
    model = load_model(Path(MODELS[name]).expanduser(), device=args.device, weights="weights_ema")
    if args.steps:  # smoke tests: fewer steps everywhere
        global settings_of
        full = settings_of
        settings_of = lambda params: dataclasses.replace(full(params), steps=args.steps)
    print(f"{name}, {len(images)} images, seeds {args.seeds}, {args.device}", flush=True)
    if args.control:
        out = HMR / "optuna" / f"{args.study}_control_{name}.json"
        if out.exists():
            raise SystemExit(f"exists: {out}")
        r = evaluate(model, body, data, images, settings_of(CURRENT), args.device, args.seeds)
        print(f"t050 with {name}: one fit {r['one'].mean():.2f}, Karcher {r['karcher'].mean():.2f}, "
              f"MPJPE {r['mpjpe'].mean():.2f} mm, {r['minutes']:.1f} min")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"images": images, "seeds": args.seeds, "minutes": r["minutes"],
                                   **{key: r[key].tolist() for key in ("one", "karcher", "mpjpe")}}))
        print("written", out)
    elif args.grid_n:
        out = HMR / "optuna" / f"{args.study}_grid_n_like{args.like}.json"
        done = json.loads(out.read_text()) if out.exists() else {}
        params = load(args.study).trials[args.like].params
        print(f"trial #{args.like} {params}; N {args.grid_n}; done {sorted(done)}", flush=True)
        for n in args.grid_n:
            if str(n) in done:
                continue
            r = evaluate(model, body, data, images, settings_of({**params, "explore_particles": n}), args.device,
                         args.seeds)
            print(f"N {n}: one fit {r['one'].mean():.2f}, Karcher {r['karcher'].mean():.2f}, "
                  f"MPJPE {r['mpjpe'].mean():.2f} mm, {r['minutes']:.1f} min", flush=True)
            done[str(n)] = {"params": {**params, "explore_particles": n}, "images": images, "seeds": args.seeds,
                            "minutes": r["minutes"],
                            **{key: r[key].tolist() for key in ("one", "karcher", "mpjpe")}}
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(done))
            print("written", out, flush=True)
    elif args.confirm:
        like = "" if args.like is None else f"_like{args.like}"
        override = {key: float(value) for key, value in (item.split("=") for item in args.set)}
        like += "".join(f"_{key}{value:g}" for key, value in override.items())
        out = HMR / "valid3dpw" / f"{args.study}_confirm{like}.pt"
        if out.exists():
            raise SystemExit(f"exists: {out}")
        best = load(args.study).best_trial if args.like is None else load(args.study).trials[args.like]
        if override:
            unknown = set(override) - set(best.params)
            if unknown:
                raise SystemExit(f"not a setting of the trial: {sorted(unknown)}")
            best = SimpleNamespace(number=best.number, params={**best.params, **override})
        rows = {"current": evaluate(model, body, data, images, settings_of(CURRENT), args.device, args.seeds),
                "best": evaluate(model, body, data, images, settings_of(best.params), args.device, args.seeds)}
        diff = rows["best"]["one"] - rows["current"]["one"]  # [seeds, N]
        draws = np.random.default_rng(0).integers(0, diff.shape[1], (10000, diff.shape[1]))
        high = np.percentile(diff.mean(0)[draws].mean(1), 97.5)
        passes = bool((diff.mean(1) < -MARGIN).all() and high < 0)
        print(f"best #{best.number} {best.params}")
        for key in ("one", "karcher", "mpjpe"):
            print(f"  {key:8s} current {rows['current'][key].mean(1).round(2)}  best {rows['best'][key].mean(1).round(2)}"
                  f"  best - current {interval((rows['best'][key] - rows['current'][key]).mean(0))}")
        print(f"rule: {'passes' if passes else 'fails'} (one fit more than {MARGIN} mm lower at each seed, "
              f"interval below 0)")
        torch.save({"images": images, "seeds": args.seeds, "best": best.number, "params": best.params,
                    "passes": passes, **{f"{row}_{key}": torch.from_numpy(v[key]) for row, v in rows.items()
                                         for key in ("one", "karcher", "mpjpe")}}, out)
        print("written", out)
    else:
        run_study(args, model, body, data, images)


if __name__ == "__main__":
    main()
