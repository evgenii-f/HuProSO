"""Annealed posterior fitting (hp.hmr.anneal) on every n-th image of the 3DPW validation set: K particles per image,
one setting (AnnealSettings defaults), chosen by the posterior score S; next to the stored rows on the same images.

    PYTHONPATH=src python explore/hmr/anneal_fit.py --every 5 --particles 8 --seed 0 --out ~/data/experiments/hmr/valid3dpw/anneal_sub66_k8_tweedie.pt

The runs on the 66 images so far (files in ~/data/experiments/hmr/valid3dpw/, logs next to them):
    anneal_sub66_k8.pt          --data-step adam                 the first setting
    anneal_sub66_k8_start05.pt  --data-step adam --start-at 0.5  one variant of it
    anneal_sub66_k8_tweedie.pt  (defaults)                       the second setting, the Tweedie covariance
    anneal_sub66_k8_tweedie_y005.pt  --sigma-y 0.05             the second with a tighter fit to the keypoints

    anneal_free/{base,joint,transl}.pt  what moves when; run by anneal_free.sh, read by anneal_free.py (its own rule)

The rule, fixed before the first run and kept for the second: on the 66 images (every 5th), the particle chosen by S
must have a mean PA-MPJPE below 74.26 mm, the one-start mean of fact_RDW D-Flow on the same images (seeds 0 to 2); then
the same setting runs on the other 264 images (--rest), and only then on EHF, once. If it fails, the design may be
changed on the 66 images (the 264 stay unseen) and the change is reported as such.

Per row: mean over the particles, the particle chosen by S, by the reprojection alone, by -log p alone, the oracle (a
ceiling, not a method), the share of fits over 150 mm, MPJPE. Validation only: EHF is not read.
"""
import argparse
import dataclasses
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from evaluate_hmr import MEAN_PARAMS  # noqa: E402
from hp.hmr.anneal import AnnealFitter, AnnealSettings  # noqa: E402
from hp.hmr.body import SMPLX  # noqa: E402
from hp.hmr.ehf import EHF, initial, load_valid, score  # noqa: E402
from hp.hmr.fit import FitSettings  # noqa: E402
from hp.hmr.results import load_row  # noqa: E402
from hp.models.io import load_model  # noqa: E402

MODEL = "~/data/experiments/factorial/rsgm_posedflow_fact_RDW_s10/run_0001"
VALID = "~/data/hmr_valid/3dpw_valid_330.pt"
STORED = Path("~/data/experiments/hmr/valid3dpw").expanduser()
ROWS = {"SDS, camera lr 0.1 (stored, seed 0)": (["v3_rsgm_rdw_s10_cam01"], [0]),
        "fact_RDW D-Flow (stored, seeds 0-2)": (["v3_rsgm_rdw_s10_dflow", "v3_rsgm_rdw_s10_dflow_s12"], [0, 1, 2]),
        "PoseD-Flow (stored, seeds 0-2)": (["v3_posedflow", "v3_posedflow_s12"], [0, 1, 2])}
RULE = 74.26  # mm


def line(name, error, mpjpe, chosen=None, by_reprojection=None, by_prior=None):
    """error, mpjpe [K, N]; the chosen values [N]."""
    f = lambda v: "      -" if v is None else f"{v.mean():7.2f}"
    oracle = error.min(0).mean() if len(error) > 1 else float("nan")
    print(f"{name:38s} {error.mean():7.2f} {f(chosen)} {f(by_reprojection)} {f(by_prior)} {oracle:7.2f} "
          f"{100 * (error > 150).mean():6.1f}% {mpjpe.mean():7.2f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--every", type=int, default=5)
    parser.add_argument("--rest", action="store_true", help="the images not on the every-n grid")
    parser.add_argument("--limit", type=int, help="first n images of the selection (smoke tests only)")
    parser.add_argument("--particles", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=AnnealSettings.steps)
    parser.add_argument("--start-at", type=float, help="sqrt(s) of the start, from the mean pose (None: t = 1)")
    parser.add_argument("--data-step", choices=["tweedie", "isotropic", "adam"], default=AnnealSettings.data_step)
    parser.add_argument("--sigma-y", type=float, default=AnnealSettings.sigma_y)
    parser.add_argument("--joint", action="store_true", help="root and shape move while exploring too")
    parser.add_argument("--free-transl", action="store_true", help="the camera translation moves while refining")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = Path(args.out).expanduser()
    if out.exists():
        raise SystemExit(f"exists: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)

    full = load_valid(VALID)
    grid = set(range(0, len(full), args.every))
    keep = [i for i in range(len(full)) if (i in grid) != args.rest][:args.limit]
    k, n = args.particles, len(keep)
    rep = [i for _ in range(k) for i in keep]  # particle-major: row p * n + i
    data = EHF([full.names[i] for i in rep], full.keypoints[rep], full.height[rep], full.width[rep],
               joints=full.joints[rep], boxes=full.boxes[rep])
    body = SMPLX(device=args.device)
    path = Path(MODEL).expanduser()
    weights = "weights_ema" if (path / "weights_ema.pt").is_file() else "weights"
    model = load_model(path, device=args.device, weights=weights)
    start = initial(data, body, "theirs", MEAN_PARAMS, None)
    settings = AnnealSettings(steps=args.steps, start_at=args.start_at, data_step=args.data_step,
                              sigma_y=args.sigma_y, joint=args.joint, free_transl=args.free_transl)
    print(settings, f"{n} images x {k} particles", flush=True)
    fitter = AnnealFitter(body, FitSettings(camera_lr=0.1), model, settings)
    torch.manual_seed(args.seed)
    tic = time.time()
    fitted = fitter.fit(data.keypoints.to(args.device), *(start[key] for key in ("root", "body_pose", "betas", "transl",
                                                                                 "focal", "center")))
    minutes = (time.time() - tic) / 60
    metrics = score(body, fitted, data)
    shape = lambda v: v.detach().cpu().double().reshape(k, n)
    error, mpjpe = shape(metrics["pa_mpjpe"]).numpy(), shape(metrics["mpjpe"]).numpy()
    s, reprojection, log_p = (shape(fitted[key]).numpy() for key in ("score", "reprojection", "log_p"))
    cols = np.arange(n)
    chosen = error[s.argmin(0), cols]
    by_reprojection = error[reprojection.argmin(0), cols]
    by_prior = error[(-log_p).argmin(0), cols]
    calls = f"{k * settings.steps} network calls" if settings.data_step != "tweedie" else \
        f"{k * settings.steps} score Jacobians (jacfwd, {3 * model.num_joints} directions each)"
    print(f"\n{minutes:.1f} min; per image {calls} (+ the judge: {k} likelihoods of {model.likelihood_steps} "
          f"midpoint steps)")
    print(f"\n{'PA-MPJPE (mm), 3DPW validation':38s} {'mean':>7s} {'by S':>7s} {'reproj':>7s} {'-log p':>7s} "
          f"{'oracle':>7s} {'> 150':>7s} {'MPJPE':>7s}")
    line(f"annealed, {k} particles", error, mpjpe, chosen, by_reprojection, by_prior)
    for name, (names, seeds) in ROWS.items():
        if not all((STORED / f"{f}{end}").is_file() for f in names for end in (".json", ".pt")):
            print(f"{name}: not on this machine")
            continue
        row = load_row(STORED, names)
        idx = [row.seed_index(x) for x in seeds]
        arrays = (row.metrics["pa_mpjpe"], row.reprojection, row.metrics["mpjpe"])
        e, r, m = (np.asarray(a)[idx][:, keep] for a in arrays)
        line(name, e, m, None, e[r.argmin(0), cols] if len(e) > 1 else None)
    if not args.rest and args.limit is None and args.every == 5:
        verdict = "passes" if chosen.mean() < RULE else "fails"
        print(f"\nrule: chosen {chosen.mean():.2f} mm against {RULE} mm: {verdict}")
    torch.save({"settings": dataclasses.asdict(settings), "images": keep, "particles": k, "seed": args.seed,
                "minutes": minutes, "metrics": {key: shape(v) for key, v in metrics.items()},  # tensors
                **{key: shape(fitted[key]) for key in ("score", "reprojection", "log_p", "loss")},
                "fitted": {key: v.detach().cpu() for key, v in fitted.items()}}, out)
    print("written", out)


if __name__ == "__main__":
    main()
