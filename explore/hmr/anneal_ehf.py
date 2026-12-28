"""The search phase of the annealed posterior fitting (hp.hmr.anneal) on EHF: five fixed settings, three seeds, the
setting chosen by cross-fitting. An exception to "validation chooses, the test reports", for mesh recovery only and
agreed with the user on 2026-12-16: neither validation set orders the rows as EHF does, so the settings are compared
on EHF itself and the report must say so.

    PYTHONPATH=src python explore/hmr/anneal_ehf.py run --setting base --seed 0 --device cuda:0 --out ~/data/experiments/hmr/anneal_ehf
    sh explore/hmr/anneal_ehf.sh ~/data/experiments/hmr/anneal_ehf          # all 15 runs, existing files skipped
    PYTHONPATH=src python explore/hmr/anneal_ehf.py table ~/data/experiments/hmr/anneal_ehf

Settings (fact_RDW s10, AnnealSettings defaults otherwise; no other is tried):
    base         8 particles
    k32          32 particles to the end, no selection: more samples alone
    smc          32 exploring particles, weighted and resampled, 8 refine
    repeats      8 particles, every exploring step 3 times
    smc_repeats  both

Fixed before the first run:
    the answer of a setting is the Karcher mean of its particles on SO(3)^J (root, joints; the mean shape);
    the halves are the images 01-50 and 51-100;
    on each half the setting with the lowest PA-MPJPE (mean over images and seeds) is chosen, and its error is read on
    the other half; the mean over all 100 images is the number of the anneal.
EHF shows one person, so the halves do not test the transfer to other people.

One setting more, outside the cross-fitting, chosen on the 3DPW validation set with the camera frozen
(explore/hmr/anneal_temp.py, confirmed on the other 264 images by explore/hmr/anneal_confirm.py), with MidHip kept
in the data term as in every other row (the user's choice of 2026-12-20; on validation MidHip out gave about
-0.3 mm, within noise), and run on EHF once:
    smc_t050     smc with the exploring noise at temperature 0.5
Its answer is the Karcher mean, and the mean weighted by softmax(log p / 10) over the particles of an image (T_w
chosen on validation); both are reported, next to smc (temperature 1) and the stored rows.
    sh explore/hmr/anneal_ehf.sh ~/data/experiments/hmr/anneal_ehf smc_t050

One more, with the expert cascade kx123 (the model of all tests from 2026-12-20), chosen by the rule of the study on
all 330 3DPW validation images (explore/hmr/anneal_study.py --all --summary; rule fixed on 2026-12-22 before its
results), rows 1 and 2 (best mean of 8 and best one fit) both trial 14, run on EHF once:
    kx123_330_14  SMC 64 -> 8, T 0.334, explore_until 0.251, sigma_y 0.113, lambda 0.208
    sh explore/hmr/anneal_ehf.sh ~/data/experiments/hmr/anneal_ehf kx123_330_14
and row 3 (trial 14 with N = 16: on the 330 within 1 mm of trial 14, +0.20 one fit, +0.32 Karcher; cost 1096 against
2872 score Jacobians per image), run on EHF once:
    kx123_330_14_n16
    sh explore/hmr/anneal_ehf.sh ~/data/experiments/hmr/anneal_ehf kx123_330_14_n16

And #14 with the shape prior at the baselines' weight (agreed on 2026-12-23): shape_weight 50 px^2, the weight of
|beta|^2 against the data term in px^2 in PoseD-Flow's body stage and our D-Flow rows (DPoser's SMPLify steps it from
2500 to 4 px^2 over five stages; ours, N(0, I), weighs 172 px^2 on 3DPW validation and 300 on EHF). The session
"hmr improvement" found that with the camera frozen the anneal keeps the body too small and leans the legs towards
the camera instead; weight 50 fixed it with fact_RDW s10 at t050 (264 3DPW validation images: one particle -3.76 mm,
legs lean +10.2 -> +3.8 deg). The weight is not chosen on our data.
    kx123_330_14_w50  kx123_330_14 with shape_weight 50
Rule, fixed before the run: on all 330 3DPW validation images at seed 0, against kx123_330_14 at seed 0 (both by
`run --valid`, ~/data/experiments/hmr/valid3dpw/anneal_330_14/), it goes to the EHF test, once (seeds 0-2), if its
Karcher mean is lower, the 95% interval of the paired difference below 0. One fit, MPJPE and the lean are recorded.
    python explore/hmr/anneal_ehf.py run --setting kx123_330_14_w50 --seed 0 --valid ~/data/hmr_valid/3dpw_valid_330.pt --device cuda:0 --out ~/data/experiments/hmr/valid3dpw/anneal_330_14
    python explore/hmr/anneal_ehf.py compare ~/data/experiments/hmr/valid3dpw/anneal_330_14/kx123_330_14_s0.pt ~/data/experiments/hmr/valid3dpw/anneal_330_14/kx123_330_14_w50_s0.pt
It passed (Karcher -2.40 [-3.48, -1.34]); on EHF MPJPE fell by 16.34 mm. Then a grid over the weight (agreed on
2026-12-23), validation only: --shape-weight w for w in 6, 12, 25, 100 (50 is the row above), #14 otherwise, seeds 0
and 1, all 330 3DPW validation images (explore/hmr/anneal_shape_grid.sh). Rule, fixed before the runs: per image the
Karcher mean's PA-MPJPE averaged over the two seeds; the weight with the lowest mean is chosen. If it is not 50, it
goes to the EHF test once (seeds 0-2) only if its paired difference to 50 has a 95% interval below 0; otherwise 50
stays and EHF is not run. One fit, MPJPE, the lean and |beta| are recorded only.
    SEEDS="0 1" sh explore/hmr/anneal_shape_grid.sh ~/data/experiments/hmr/valid3dpw/anneal_330_14 6 12 50
    SEEDS="0 1" sh explore/hmr/anneal_shape_grid.sh ~/data/experiments/hmr/valid3dpw/anneal_330_14 25 100
    python explore/hmr/anneal_ehf.py compare --seeds 0,1 ~/data/experiments/hmr/valid3dpw/anneal_330_14/kx123_330_14_w{50,6,12,25,100}_s{}.pt
The grid kept 50. Then the toes at rest (agreed on 2026-12-23): w50 with toes_at_rest, the two joints the prior does
not have held at the identity, as 91.9% of the toe joints of the training poses are. The session "hmr improvement"
tested it on validation with a copy of the code built in memory (~/data/experiments/hmr/diagnostics/anneal_toes/,
Mac CPU, seed 0). Rule "not worse", fixed before the runs: PA-MPJPE of one fit, toes at rest minus free, paired over
the images; passes if the upper end of the 95% interval is below +1 mm. It passed on 66 images (-1.79 [-5.81, +0.39])
and on the other 264 (-0.35 [-1.16, +0.31]).
    kx123_330_14_w50_toes  kx123_330_14_w50 with toes_at_rest
The same rule on all 330 images with this code on the GPU, seeds 0 and 1 (one fit averaged over the seeds per
image), against kx123_330_14_w50; if it passes, the EHF test once (seeds 0-2).
    for s in 0 1; do python explore/hmr/anneal_ehf.py run --setting kx123_330_14_w50_toes --seed $s --valid ~/data/hmr_valid/3dpw_valid_330.pt --device cuda:0 --out ~/data/experiments/hmr/valid3dpw/anneal_330_14; done
    python explore/hmr/anneal_ehf.py compare --seeds 0,1 ~/data/experiments/hmr/valid3dpw/anneal_330_14/kx123_330_14_w50{,_toes}_s{}.pt
    sh explore/hmr/anneal_ehf.sh ~/data/experiments/hmr/anneal_ehf kx123_330_14_w50_toes

run writes <out>/<setting>_s<seed>.pt (per particle the fits, metrics, S; the metrics of the Karcher mean) and refuses
to overwrite. --valid <file> (with --limit n) runs on a validation set instead: for timing.
"""
import argparse
import dataclasses
import sys
import time
from pathlib import Path

import numpy as np
import roma
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "explore" / "hmr")]

from anneal_estimators import karcher  # noqa: E402
from evaluate_hmr import BEND_POSE, IMAGES, KEYPOINTS, MEAN_PARAMS  # noqa: E402
from hp.hmr.anneal import AnnealFitter, AnnealSettings  # noqa: E402
from hp.hmr.body import SMPLX  # noqa: E402
from hp.hmr.ehf import EHF, EHF_ROTATION, initial, load_ehf, load_valid, score  # noqa: E402
from hp.hmr.fit import FitSettings  # noqa: E402
from hp.hmr.results import load_row  # noqa: E402
from hp.models.io import load_model  # noqa: E402

MODEL = "~/data/experiments/factorial/rsgm_posedflow_fact_RDW_s10/run_0001"
KX123 = "~/data/experiments/noise_expert/band/kx123"
SMC = dict(particles=8, explore_particles=32, smc=True)
SETTINGS = {"base": (8, {}), "k32": (32, {}), "smc": (8, SMC), "repeats": (8, dict(explore_repeats=3)),
            "smc_repeats": (8, dict(**SMC, explore_repeats=3))}  # name: (particles that come back, AnnealSettings)
CHOSEN = {"smc_t050": (8, dict(**SMC, temperature=0.5)),  # chosen on validation, not in the cross-fitting
          "kx123_330_14": (8, dict(SMC, **{  # trial 14 of anneal_kx123_330, as stored
              "temperature": 0.3340227956708541, "explore_particles": 64, "explore_until": 0.25087910054640206,
              "sigma_y": 0.11329737393432493, "weight_power": 0.20831816678074452}))}
CHOSEN["kx123_330_14_n16"] = (8, {**CHOSEN["kx123_330_14"][1], "explore_particles": 16})  # row 3 of the rule
CHOSEN["kx123_330_14_w50"] = (8, {**CHOSEN["kx123_330_14"][1], "shape_weight": 50.0})  # the baselines' shape weight
CHOSEN["kx123_330_14_w50_toes"] = (8, {**CHOSEN["kx123_330_14_w50"][1], "toes_at_rest": True})
MODEL_OF = {"kx123_330_14": KX123, "kx123_330_14_n16": KX123, "kx123_330_14_w50": KX123,
            "kx123_330_14_w50_toes": KX123}  # MODEL otherwise
WEIGHT = 10.0  # T_w of the weighted mean, chosen on validation
SEEDS = (0, 1, 2)
STORED = "~/data/experiments/hmr"
REFERENCES = {"fact_RDW SDS": "rsgm_rdw_s10", "fact_RDW D-Flow": "rsgm_rdw_s10_dflow", "PoseD-Flow": "posedflow"}
OTHERS = {"DPoser (ours, s10)": "dposer_ours_s10", "DPoser-X": "dposer_x", "no prior": "no_prior"}  # SDS rows, shown
FIT = ("root", "body_pose", "betas")


def take(data: EHF, rows: list) -> EHF:
    cut = lambda v: None if v is None else v[rows]
    return EHF([data.names[i] for i in rows], data.keypoints[rows], data.height[rows], data.width[rows],
               cut(data.vertices), cut(data.joints), cut(data.boxes))


def mean_fit(fits: dict, weights: torch.Tensor = None) -> dict:
    """The Karcher mean of K fits per image: root [K, N, 3], body_pose [K, N, 63], betas [K, N, 10] -> [N, ...];
    weights [K, N] make it the weighted mean (betas with the same weights), e.g. softmax(log p / T, 0) (first used
    in explore/hmr/anneal_temp.py)."""
    k, n = fits["body_pose"].shape[:2]
    turn = lambda v, joints: roma.rotmat_to_rotvec(karcher(roma.rotvec_to_rotmat(
        v.reshape(k, n, joints, 3).double()), weights=weights)).reshape(n, 3 * joints).float()
    if weights is None:
        betas = fits["betas"].mean(0)
    else:
        w = (weights.double() / weights.double().sum(0, keepdim=True))[..., None]
        betas = (w * fits["betas"].double()).sum(0).float()
    return dict(root=turn(fits["root"], 1), body_pose=turn(fits["body_pose"], 21), betas=betas)


class OracleFitter(AnnealFitter):
    """AnnealFitter whose body stage starts from the true body pose (self.truth [rows, 63], set per batch in the
    order of the rows) instead of the camera stage's start pose; the camera stage is AnnealFitter's."""
    truth = None

    def _body_stage(self, k2d, conf, root, body_pose, betas, transl, focal, center) -> dict:
        return super()._body_stage(k2d, conf, root, self.truth.to(body_pose), betas, transl, focal, center)


def run(args):
    name = args.setting if args.shape_weight is None else f"{args.setting}_w{args.shape_weight:g}"
    name = name if args.floor is None else f"{name}_f{args.floor:g}"
    name = name if args.score_scale is None else f"{name}_a{args.score_scale}"
    out = Path(args.out).expanduser() / f"{name}_s{args.seed}.pt"
    if out.exists():
        raise SystemExit(f"exists: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    data = load_valid(args.valid) if args.valid else load_ehf(KEYPOINTS, IMAGES)
    data = data.take(args.limit) if args.limit else data
    rotation = [0.0, 0.0, 0.0] if args.valid else EHF_ROTATION
    k, options = {**SETTINGS, **CHOSEN}[args.setting]
    if args.shape_weight is not None:
        assert "shape_weight" not in options, f"{args.setting} has a shape weight already"
        options = {**options, "shape_weight": args.shape_weight}
    if args.floor is not None:
        options = {**options, "floor": args.floor}
    settings = AnnealSettings(**options)
    n, explorers = len(data), settings.explore_particles or k
    body = SMPLX(device=args.device)
    path = Path(args.model or MODEL_OF.get(args.setting, MODEL)).expanduser()
    weights = "weights_ema" if (path / "weights_ema.pt").is_file() else "weights"
    model = load_model(path, device=args.device, weights=weights)
    if args.score_scale is not None:
        sys.path.insert(0, str(ROOT / "explore" / "evaluation" / "band_oracle"))
        import score_scale
        score_scale.apply(model, args.score_scale)
    truth, t_grid = None, None
    if args.oracle_t is not None:  # band diagnostic (explore/evaluation/band_oracle): the body stage from the truth
        if not args.valid:
            raise SystemExit("--oracle-t needs --valid (the truth of 3DPW's validation set)")
        sys.path.insert(0, str(ROOT / "explore" / "evaluation" / "band_oracle"))
        from common import tail_settings
        settings, t_grid = tail_settings(model, settings, args.oracle_t)
        explorers = settings.explore_particles or k
        gt = torch.load(Path(args.truth).expanduser(), map_location="cpu", weights_only=True)
        where = {name: i for i, name in enumerate(gt["names"])}
        truth = gt["body_pose"][[where[name] for name in data.names]].float()
        print(f"oracle start at t {t_grid:.4f} (sqrt(s) {settings.start_at:.3f} rad), {settings.steps} steps, smc "
              f"{settings.smc}", flush=True)
    fitter = (OracleFitter if truth is not None else AnnealFitter)(body, FitSettings(camera_lr=0.1), model, settings)
    print(name, settings, f"{n} images, {k} particles, seed {args.seed}", flush=True)
    torch.manual_seed(args.seed)
    size = max(1, args.rows // explorers)  # images per batch
    tic, parts, metrics = time.time(), [], []
    for lo in range(0, n, size):
        images = list(range(lo, min(lo + size, n)))
        rows = take(data, images * k)  # particle-major
        if truth is not None:
            fitter.truth = truth[images * k]
        start = initial(rows, body, "theirs", MEAN_PARAMS, None if data.boxes is not None else BEND_POSE)
        fitted = fitter.fit(rows.keypoints.to(args.device), *(start[key] for key in (
            "root", "body_pose", "betas", "transl", "focal", "center")))
        shape = lambda v: v.detach().cpu().reshape(k, len(images), *v.shape[1:])
        parts.append({key: shape(v) for key, v in fitted.items()})
        metrics.append({key: shape(v) for key, v in score(body, fitted, rows, rotation).items()})
    minutes = (time.time() - tic) / 60
    join = lambda found: {key: torch.cat([p[key] for p in found], 1) for key in found[0]}
    fits, particles = join(parts), join(metrics)
    mean = score(body, mean_fit(fits), data, rotation)
    part = out.parent / (out.name + ".part")  # written whole, then renamed
    torch.save({"setting": name, "settings": dataclasses.asdict(settings), "seed": args.seed, "model": str(path),
                "oracle_t": args.oracle_t, "t_grid": t_grid, "score_scale": args.score_scale,
                "weights": weights, "names": data.names, "minutes": minutes, "fits": fits, "particles": particles,
                "karcher": mean}, part)
    part.replace(out)
    print(f"{minutes:.1f} min | PA-MPJPE (mm): one particle {particles['pa_mpjpe'].mean():.2f}, Karcher mean "
          f"{mean['pa_mpjpe'].mean():.2f}\nwritten {out}", flush=True)


def cross_fit(errors: dict, halves: list) -> tuple:
    """errors {setting: [S, N]}; halves: two index lists. The setting chosen on each half, and the errors [S, N] of
    every image under the setting chosen on the half it is not in."""
    chosen, out = [], np.full(next(iter(errors.values())).shape, np.nan)
    for own, other in (halves, halves[::-1]):
        best = min(errors, key=lambda name: errors[name][:, own].mean())
        chosen.append(best)
        out[:, other] = errors[best][:, other]
    return chosen, out


def interval(difference: np.ndarray) -> str:
    """The mean of [N] paired differences and its 95% bootstrap interval over the images."""
    draws = np.random.default_rng(0).integers(0, len(difference), (10000, len(difference)))
    low, high = np.percentile(difference[draws].mean(1), [2.5, 97.5])
    return f"{difference.mean():+.2f} [{low:+.2f}, {high:+.2f}]"


def table(args):
    folder, data = Path(args.folder).expanduser(), load_ehf(KEYPOINTS, IMAGES)
    body = SMPLX(device="cpu")
    number = np.array([int(name) for name in data.names])  # the names sort as strings
    halves = [list(np.flatnonzero(number <= 50)), list(np.flatnonzero(number > 50))]
    runs = {name: [torch.load(folder / f"{name}_s{seed}.pt", map_location="cpu", weights_only=True)
                   for seed in SEEDS] for name in SETTINGS}
    assert all(r["names"] == data.names for found in runs.values() for r in found), "other images"
    stack = lambda found, part, key: np.stack([r[part][key].double().numpy() for r in found])
    head = f"{'':24s} {'one fit':>8s} {'Karcher':>8s} {'PA-MPVPE':>9s} {'PCK@50':>7s} {'MPJPE':>7s} {'std':>5s} " \
           f"{'01-50':>7s} {'51-100':>7s} {'min':>6s}"
    print("EHF, 100 images, seeds 0-2; PA-MPJPE (mm) unless named; the columns after `one fit` are of the Karcher mean"
          f"\n{head}")

    def line(name, one, means, minutes):
        e = means["pa_mpjpe"]
        spread = e.mean(1).std(ddof=1) if len(e) > 1 else float("nan")
        print(f"{name:24s} {one:8.2f} {e.mean():8.2f} {means['pa_mpvpe'].mean():9.2f} {means['pck50'].mean():7.2f} "
              f"{means['mpjpe'].mean():7.2f} {spread:5.2f} {e[:, halves[0]].mean():7.2f} {e[:, halves[1]].mean():7.2f} "
              f"{minutes:6.1f}")

    errors = {}
    for name, found in runs.items():
        means = {key: stack(found, "karcher", key) for key in ("pa_mpjpe", "pa_mpvpe", "pck50", "mpjpe")}
        errors[name] = means["pa_mpjpe"]
        line(name, stack(found, "particles", "pa_mpjpe").mean(), means, np.mean([r["minutes"] for r in found]))
    references = {}
    for label, name in REFERENCES.items():  # three starts: one fit, and the Karcher mean of the three
        row = load_row(STORED, [name])
        assert row.images == data.names and row.seeds == list(SEEDS), label
        means = score(body, mean_fit({key: row.fits[key] for key in FIT}), data)
        references[label] = row.metrics["pa_mpjpe"].mean(0), means["pa_mpjpe"].numpy()
        line(f"{label}, 3 starts", row.metrics["pa_mpjpe"].mean(),
             {key: v.double().numpy()[None] for key, v in means.items()}, float("nan"))
    chosen, crossed = cross_fit(errors, halves)
    print(f"\ncross-fitted anneal: {crossed.mean():.2f} mm, std over seeds {crossed.mean(1).std(ddof=1):.2f} (chosen on "
          f"01-50: {chosen[0]}, on 51-100: {chosen[1]})")
    print("paired differences over the images (mm, mean [95% interval]), cross-fitted anneal minus")
    for label, (one, mean) in references.items():
        print(f"  {label:18s} one start {interval(crossed.mean(0) - one)}   Karcher mean of 3 starts "
              f"{interval(crossed.mean(0) - mean)}")
    print("and each setting minus base")
    for name in list(errors)[1:]:
        print(f"  {name:18s} {interval((errors[name] - errors['base']).mean(0))}")
    singles = {name: stack(found, "particles", "pa_mpjpe").mean((0, 1)) for name, found in runs.items()}
    for name in CHOSEN:
        if not all((folder / f"{name}_s{seed}.pt").exists() for seed in SEEDS):
            print(f"\n{name}: not run")
            continue
        found = [torch.load(folder / f"{name}_s{seed}.pt", map_location="cpu", weights_only=True) for seed in SEEDS]
        assert all(r["names"] == data.names for r in found), "other images"
        means = {key: stack(found, "karcher", key) for key in ("pa_mpjpe", "pa_mpvpe", "pck50", "mpjpe")}
        single = stack(found, "particles", "pa_mpjpe")
        weighted = []
        for r in found:
            fits = {key: r["fits"][key].float() for key in FIT}
            weights = torch.softmax(r["fits"]["log_p"].double() / WEIGHT, 0)
            weighted.append({key: v.double().numpy() for key, v in score(body, mean_fit(fits, weights), data).items()})
        w = {key: np.stack([m[key] for m in weighted]) for key in weighted[0]}
        print(f"\n{name} (chosen on validation, run once; not in the cross-fitting)\n{head}")
        line(name, single.mean(), means, np.mean([r["minutes"] for r in found]))
        line(f"{name}, weights {WEIGHT:g}", float("nan"), w, float("nan"))
        print("paired differences over the images (mm, mean [95% interval])")
        print(f"  {name} - smc: Karcher {interval((means['pa_mpjpe'] - errors['smc']).mean(0))}, one fit "
              f"{interval(single.mean((0, 1)) - singles['smc'])}")
        print(f"  weighted - plain: {interval((w['pa_mpjpe'] - means['pa_mpjpe']).mean(0))}")
        if name != "smc_t050" and all((folder / f"smc_t050_s{seed}.pt").exists() for seed in SEEDS):
            base = [torch.load(folder / f"smc_t050_s{seed}.pt", map_location="cpu", weights_only=True)
                    for seed in SEEDS]
            for label, part in (("one fit", "particles"), ("Karcher", "karcher")):
                mine_, theirs_ = stack(found, part, "pa_mpjpe"), stack(base, part, "pa_mpjpe")
                if part == "particles":
                    mine_, theirs_ = mine_.mean(1), theirs_.mean(1)
                print(f"  {name} - smc_t050, {label}: {interval((mine_ - theirs_).mean(0))}")
        for label, (one, mean) in references.items():
            print(f"  {label:18s} weighted minus one start {interval(w['pa_mpjpe'].mean(0) - one)}, minus the Karcher "
                  f"mean of 3 starts {interval(w['pa_mpjpe'].mean(0) - mean)}; one fit minus one start "
                  f"{interval(single.mean((0, 1)) - one)}")
        # one fit against one start, every metric: a particle at random against one start of a stored row
        keys = ("pa_mpjpe", "pa_mpvpe", "pck50", "mpjpe")
        mine = {key: stack(found, "particles", key).mean((0, 1)) for key in keys}
        print(f"\none fit (mean over seeds and particles) against one start (mean over seeds)\n{'':24s} "
              + " ".join(f"{key:>9s}" for key in keys))
        print(f"{name + ', one particle':24s} " + " ".join(f"{mine[key].mean():9.2f}" for key in keys))
        for label, row_name in {**REFERENCES, **OTHERS}.items():
            row = load_row(STORED, [row_name])
            assert row.images == data.names, label
            theirs = {key: np.asarray(row.metrics[key], dtype=float).mean(0) for key in keys}
            print(f"{label:24s} " + " ".join(f"{theirs[key].mean():9.2f}" for key in keys)
                  + "   one fit minus one start: " + ", ".join(f"{key} {interval(mine[key] - theirs[key])}"
                                                          for key in ("pa_mpvpe", "mpjpe")))


def compare(args):
    """Runs on the same images, each later one minus the first, paired over the images (mean [95% interval]): one fit
    (the particles' mean of PA-MPJPE), the Karcher mean, MPJPE of one fit (and PA-MPVPE where stored), the lean of one
    fit (pitch error, deg: anneal_polish.pitch_error, (torso - legs) / 2 against the truth) and |beta|. Files of
    `run --valid`, or EHF runs (--ehf); a path with {} stands for the seeds (--seeds; EHF: 0-2), averaged per image:
    python explore/hmr/anneal_ehf.py compare --ehf ~/data/experiments/hmr/anneal_ehf/kx123_330_14_s{}.pt ~/data/experiments/hmr/anneal_ehf/kx123_330_14_w50_s{}.pt
    """
    from anneal_polish import pitch_error
    from hp.hmr.body import SMPLX
    ehf = args.ehf
    seeds = args.seeds or (list(SEEDS) if ehf else [None])
    files = [args.first] + args.others
    runs = [[torch.load(Path(f.format(seed) if "{}" in f else f).expanduser(), map_location="cpu", weights_only=True)
             for seed in seeds] for f in files]
    assert all(r["names"] == runs[0][0]["names"] for found in runs for r in found)
    assert all([r["seed"] for r in found] == [r["seed"] for r in runs[0]] for found in runs), "other seeds"
    body = SMPLX(device="cpu")
    if ehf:
        data = load_ehf(KEYPOINTS, IMAGES)
        with torch.no_grad():
            verts = data.vertices @ roma.rotvec_to_rotmat(torch.tensor(EHF_ROTATION, dtype=torch.float32)).T
            gt = body.body_joints(verts).double()
    else:
        data = load_valid(args.valid)
        gt = data.joints[:, :22].double()
    assert data.names == runs[0][0]["names"]

    def summary(r):
        k, n = r["fits"]["root"].shape[:2]
        flat = {key: r["fits"][key].reshape(k * n, *r["fits"][key].shape[2:]).float() for key in FIT}
        out = {"one fit": r["particles"]["pa_mpjpe"].double().mean(0).numpy(),
               "Karcher": r["karcher"]["pa_mpjpe"].double().numpy(),
               "MPJPE": r["particles"]["mpjpe"].double().mean(0).numpy()}
        if "pa_mpvpe" in r["particles"]:
            out["PA-MPVPE"] = r["particles"]["pa_mpvpe"].double().mean(0).numpy()
        out["pitch"] = pitch_error(body, flat, gt.repeat(k, 1, 1), ehf).reshape(k, n).mean(0)
        out["|beta|"] = r["fits"]["betas"].double().norm(dim=-1).mean(0).numpy()
        return out

    def over_seeds(found):
        each = [summary(r) for r in found]
        return {key: np.mean([e[key] for e in each], 0) for key in each[0]}

    first = over_seeds(runs[0])
    where = ("EHF" if ehf else "3DPW validation") + ", seeds " + " ".join(str(r["seed"]) for r in runs[0])
    for found in runs[1:]:
        second = over_seeds(found)
        print(f"{len(data.names)} images, {where}: {found[0]['setting']} minus {runs[0][0]['setting']}")
        for key in first:
            print(f"  {key:8s} {first[key].mean():8.2f} -> {second[key].mean():8.2f}  "
                  f"{interval(second[key] - first[key])}")
        print(f"  |pitch|  {np.abs(first['pitch']).mean():8.2f} -> {np.abs(second['pitch']).mean():8.2f}  "
              f"{interval(np.abs(second['pitch']) - np.abs(first['pitch']))}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("run")
    p.add_argument("--setting", choices=list(SETTINGS) + list(CHOSEN), required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--rows", type=int, default=800, help="exploring particles per batch")
    p.add_argument("--valid", help="a validation set instead of EHF (timing)")
    p.add_argument("--limit", type=int, help="first n images (timing)")
    p.add_argument("--out", required=True)
    p.add_argument("--model", help="the prior's folder instead of the setting's (a new model at a chosen setting; "
                                    "give it its own --out)")
    p.add_argument("--shape-weight", type=float, help="the setting with this shape weight (px^2); named <setting>_w<w>")
    p.add_argument("--floor", type=float, help="the setting with this floor of I + s H (Tweedie); named <setting>_f<f>")
    p.add_argument("--score-scale", help="a curve of band_oracle/score_scale.py: the score times a(t); named "
                                         "<setting>_a<curve>")
    p.add_argument("--oracle-t", type=float, help="band diagnostic: the body stage starts at the first time <= T of "
                                                  "the anneal's grid from the true pose noised to it (needs --valid)")
    p.add_argument("--truth", default="~/data/hmr_valid/3dpw_valid_330_gt.pt", help="the true poses of --valid")
    commands.add_parser("table").add_argument("folder")
    c = commands.add_parser("compare")
    c.add_argument("first")
    c.add_argument("others", nargs="+")
    c.add_argument("--ehf", action="store_true", help="EHF runs (default: 3DPW validation)")
    c.add_argument("--seeds", type=lambda v: [int(x) for x in v.split(",")],
                   help="the seeds a {} in a path stands for, e.g. 0,1 (EHF: 0,1,2)")
    c.add_argument("--valid", default="~/data/hmr_valid/3dpw_valid_330.pt")
    args = parser.parse_args()
    {"run": run, "table": table, "compare": compare}[args.command](args)


if __name__ == "__main__":
    main()
