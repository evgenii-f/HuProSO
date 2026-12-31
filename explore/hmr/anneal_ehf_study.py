"""Cross-fitted Optuna search of the anneal's settings on EHF, with the expert cascade kx123.

Agreed on 2026-12-22 (the user's choice), after the best trial of the study on all 330 3DPW validation images
(anneal_kx123_330 #14) did not gain on EHF: one fit 54.96 against t050's 54.73 mm, +0.23 [-2.97, +3.84]. 3DPW does not
resolve gains of 1-3 mm on EHF, so the settings are chosen on EHF itself, by 2-fold cross-validation over its halves:

    two studies, one per half of EHF (images 01-50 and 51-100, as the earlier cross-fitting of explore/hmr/anneal_ehf.py),
    20 trials each (TPE), seeds 0, 1, 2, kx123. Objective: the PA-MPJPE of the Karcher mean of the 8 particles (the
    main row of the 330 rule), mean over the half's images and the seeds; one fit is recorded. The first three trials
    are #14, #15 and #12 of anneal_kx123_330. Searched: temperature [0.25, 0.6]; explore_until [0.15, 0.45] rad of
    sqrt(s); sigma_y [0.07, 0.2] (log); weight_power [0.1, 1] (log). Fixed: N = 64, K = 8, 100 steps, the camera of
    the camera stage frozen, MidHip in, 800 exploring rows per batch.
    After its trials, each study's best runs once on the other half (--read). The answer on EHF is the cross-fitted
    one: every image read under the setting chosen on the half it is not in, mean over the 100 images and the seeds,
    for the Karcher mean and for one fit. It is compared, paired over the images, with PoseD-Flow (one start; the
    Karcher mean of its 3 starts) and with the rows smc_t050 and kx123_330_14 of anneal_ehf.py.
    After this EHF is no longer an untouched test: the number is a 2-fold cross-validation on EHF, and is reported
    as such. Both halves show the same person.

    # one chain per half, both on one GPU (workstation1 GPU 1, shared):
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTHONPATH=src python -u explore/hmr/anneal_ehf_study.py --half 0 --trials 20 --device cuda:0
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTHONPATH=src python -u explore/hmr/anneal_ehf_study.py --read 0 --device cuda:0
    (the same with 1)
    PYTHONPATH=src python explore/hmr/anneal_ehf_study.py --summary
Writes ~/data/experiments/hmr/optuna/anneal_ehf_half{0,1}.db and anneal_ehf_half{0,1}_read.json (refuses to
overwrite a read), or the same under --out. --stored (default ~/data/experiments/hmr): where the earlier results are
read (the database of anneal_kx123_330 in optuna/, the EHF runs of anneal_ehf.py in anneal_ehf/, the stored rows).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "explore" / "hmr")]

from anneal_ehf import FIT, KX123, REFERENCES, SEEDS, STORED, interval, mean_fit, take  # noqa: E402
from anneal_study import ALL, HMR, load, settings_of, storage  # noqa: E402
from evaluate_hmr import BEND_POSE, IMAGES, KEYPOINTS, MEAN_PARAMS  # noqa: E402
from hp.hmr.anneal import AnnealFitter, AnnealSettings  # noqa: E402
from hp.hmr.body import SMPLX  # noqa: E402
from hp.hmr.ehf import EHF_ROTATION, initial, load_ehf, score  # noqa: E402
from hp.hmr.fit import FitSettings  # noqa: E402
from hp.hmr.results import load_row  # noqa: E402
from hp.models.io import load_model  # noqa: E402

START = (14, 15, 12)  # trials of anneal_kx123_330, enqueued first
ROWS = 800
KEYS = ("root", "body_pose", "betas", "transl", "focal", "center")
FOLDER = HMR / "anneal_ehf"  # the single EHF runs of anneal_ehf.py (under --stored)


def study_name(half: int) -> str:
    return f"anneal_ehf_half{half}"


def halves(data) -> list:
    number = np.array([int(name) for name in data.names])  # the names sort as strings
    return [list(np.flatnonzero(number <= 50)), list(np.flatnonzero(number > 50))]


def suggest(trial) -> dict:
    return dict(temperature=trial.suggest_float("temperature", 0.25, 0.6),
                explore_particles=trial.suggest_categorical("explore_particles", [64]),
                explore_until=trial.suggest_float("explore_until", 0.15, 0.45),
                sigma_y=trial.suggest_float("sigma_y", 0.07, 0.2, log=True),
                weight_power=trial.suggest_float("weight_power", 0.1, 1.0, log=True))


def evaluate(model, body, data, images: list, settings: AnnealSettings, device: str, seeds=SEEDS) -> dict:
    """[seeds, N] arrays (mm) of one fit (PA-MPJPE of the K particles averaged) and of the Karcher mean of the K, on
    the EHF images `images`; minutes. As anneal_ehf.py run, on a subset of the images."""
    k = settings.particles
    fitter = AnnealFitter(body, FitSettings(camera_lr=0.1), model, settings)
    size = max(1, ROWS // settings.explore_particles)
    one, karcher = [], []
    tic = time.time()
    for seed in seeds:
        torch.manual_seed(seed)
        parts, errors = [], []
        for lo in range(0, len(images), size):
            cols = images[lo:lo + size]
            rows = take(data, [i for _ in range(k) for i in cols])  # particle-major
            start = initial(rows, body, "theirs", MEAN_PARAMS, None if data.boxes is not None else BEND_POSE)
            fitted = fitter.fit(rows.keypoints.to(device), *(start[key] for key in KEYS))
            shape = lambda v: v.detach().cpu().reshape(k, len(cols), *v.shape[1:])
            parts.append({key: shape(fitted[key]) for key in FIT})
            errors.append(shape(score(body, fitted, rows, EHF_ROTATION)["pa_mpjpe"]))
        fits = {key: torch.cat([p[key] for p in parts], 1) for key in FIT}  # [K, N, ...]
        one.append(torch.cat(errors, 1).double().mean(0).numpy())
        karcher.append(score(body, mean_fit(fits), take(data, images), EHF_ROTATION)["pa_mpjpe"].double().numpy())
    return dict(one=np.stack(one), karcher=np.stack(karcher), minutes=(time.time() - tic) / 60)


def run_study(args, model, body, data, images):
    import optuna
    from optuna.study import MaxTrialsCallback
    from optuna.trial import TrialState

    name = study_name(args.half)
    sampler = optuna.samplers.TPESampler(seed=args.half, multivariate=True, n_startup_trials=8, constant_liar=True)
    study = optuna.create_study(study_name=name, storage=storage(name, HMR), direction="minimize", sampler=sampler,
                                load_if_exists=True)
    if not study.trials:
        for number in START:
            study.enqueue_trial(load(ALL, STORED).trials[number].params)

    def objective(trial):
        params = suggest(trial)
        r = evaluate(model, body, data, images, settings_of(params), args.device, args.seeds)
        trial.set_user_attr("one_by_seed", r["one"].mean(1).tolist())
        trial.set_user_attr("karcher_by_seed", r["karcher"].mean(1).tolist())
        trial.set_user_attr("one_images", r["one"].mean(0).round(3).tolist())
        trial.set_user_attr("karcher_images", r["karcher"].mean(0).round(3).tolist())
        trial.set_user_attr("minutes", r["minutes"])
        print(f"trial {trial.number}: Karcher {r['karcher'].mean():.2f}, one fit {r['one'].mean():.2f} mm, "
              f"{r['minutes']:.1f} min; {params}", flush=True)
        return float(r["karcher"].mean())

    study.optimize(objective, callbacks=[MaxTrialsCallback(args.trials, states=(TrialState.COMPLETE,
                                                                                    TrialState.RUNNING))])


def read(args, model, body, data, images):
    out = HMR / "optuna" / f"{study_name(args.read)}_read.json"
    if out.exists():
        raise SystemExit(f"exists: {out}")
    best = load(study_name(args.read), HMR).best_trial
    print(f"best of half {args.read}: #{best.number}, Karcher {best.value:.2f} on its half; {best.params}", flush=True)
    r = evaluate(model, body, data, images, settings_of(best.params), args.device, args.seeds)
    print(f"on the other half: Karcher {r['karcher'].mean():.2f}, one fit {r['one'].mean():.2f} mm, "
          f"{r['minutes']:.1f} min", flush=True)
    out.write_text(json.dumps({"trial": best.number, "params": best.params, "images": [int(i) for i in images],
                               "seeds": list(args.seeds), "minutes": r["minutes"],
                               **{key: r[key].tolist() for key in ("one", "karcher")}}))
    print("written", out)


def stored(name: str, data) -> dict:
    """Per image (mean over seeds 0-2) one fit and Karcher of a run of anneal_ehf.py."""
    runs = [torch.load(FOLDER / f"{name}_s{seed}.pt", map_location="cpu", weights_only=True) for seed in SEEDS]
    assert all(r["names"] == data.names for r in runs)
    return dict(one=np.mean([r["particles"]["pa_mpjpe"].double().mean(0).numpy() for r in runs], 0),
                karcher=np.mean([r["karcher"]["pa_mpjpe"].double().numpy() for r in runs], 0))


def summary():
    from optuna.trial import TrialState
    data = load_ehf(KEYPOINTS, IMAGES)
    parts = halves(data)
    crossed = {key: np.full(len(data.names), np.nan) for key in ("one", "karcher")}
    for half in (0, 1):
        study = load(study_name(half), HMR)
        done = sorted((t for t in study.trials if t.state == TrialState.COMPLETE), key=lambda t: t.value)
        print(f"\nhalf {half} (images {'01-50' if half == 0 else '51-100'}): {len(done)} trials; EHF, seeds 0-2, mm, "
              "on the half it was chosen on")
        print(f"{'#':>3s} {'Karcher':>8s} {'one fit':>8s} {'min':>5s}  T     until sigma_y lambda")
        for t in done[:8]:
            p, a = t.params, t.user_attrs
            print(f"{t.number:3d} {t.value:8.2f} {np.mean(a['one_by_seed']):8.2f} {a['minutes']:5.1f}  "
                  f"{p['temperature']:.2f}  {p['explore_until']:.2f}  {p['sigma_y']:.3f}  {p['weight_power']:.2f}")
        path = HMR / "optuna" / f"{study_name(half)}_read.json"
        if not path.is_file():
            print(f"half {half}: its best not read on the other half yet (--read {half})")
            continue
        r = json.loads(path.read_text())
        for key in crossed:
            crossed[key][r["images"]] = np.mean(r[key], 0)
        print(f"#{r['trial']} read on the other half: Karcher {np.mean(r['karcher']):.2f}, one fit "
              f"{np.mean(r['one']):.2f}")
    if np.isnan(crossed["karcher"]).any():
        return
    print(f"\ncross-fitted on EHF (100 images, seeds 0-2): Karcher {crossed['karcher'].mean():.2f}, one fit "
          f"{crossed['one'].mean():.2f} mm; paired differences over the images, mean [95% interval]")
    body = SMPLX(device="cpu")
    for label, name in REFERENCES.items():
        row = load_row(STORED, [name])
        assert row.images == data.names, label
        one = np.asarray(row.metrics["pa_mpjpe"], dtype=float).mean(0)
        three = score(body, mean_fit({key: row.fits[key] for key in FIT}), data)["pa_mpjpe"].double().numpy()
        print(f"  minus {label:16s} one fit - one start {interval(crossed['one'] - one)}; Karcher - Karcher of 3 "
              f"starts {interval(crossed['karcher'] - three)}")
    for name in ("smc_t050", "kx123_330_14", "kx123_330_14_n16"):
        if all((FOLDER / f"{name}_s{seed}.pt").exists() for seed in SEEDS):
            r = stored(name, data)
            print(f"  minus {name:16s} one fit {interval(crossed['one'] - r['one'])}; Karcher "
                  f"{interval(crossed['karcher'] - r['karcher'])}")


def main():
    global HMR, STORED, FOLDER
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--half", type=int, choices=(0, 1), help="run the study of this half")
    parser.add_argument("--read", type=int, choices=(0, 1), help="the best of this half's study on the other half")
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--summary", action="store_true")
    parser.add_argument("--limit", type=int, help="first n images of the half (smoke tests only)")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", default="~/data/experiments/hmr", help="the folder written (optuna/)")
    parser.add_argument("--stored", default="~/data/experiments/hmr", help="the folder of the earlier results read")
    args = parser.parse_args()
    HMR, STORED = Path(args.out).expanduser(), Path(args.stored).expanduser()
    FOLDER = STORED / "anneal_ehf"
    if args.summary:
        return summary()
    if (args.half is None) == (args.read is None):
        raise SystemExit("give --half or --read")
    data = load_ehf(KEYPOINTS, IMAGES)
    parts = halves(data)
    images = parts[args.half] if args.half is not None else parts[1 - args.read]
    images = images[:args.limit]
    body = SMPLX(device=args.device)
    model = load_model(Path(KX123).expanduser(), device=args.device, weights="weights_ema")
    print(f"kx123, EHF {len(images)} images, seeds {args.seeds}, {args.device}", flush=True)
    (run_study if args.half is not None else read)(args, model, body, data, images)


if __name__ == "__main__":
    main()
