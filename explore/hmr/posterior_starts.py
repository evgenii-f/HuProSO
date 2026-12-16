"""Posterior starts for mesh recovery (hp.hmr.posterior) on every n-th image of the 3DPW validation set, one setting,
K draws per image: PA-MPJPE of the raw samples, after DPoser's body stage with the same RSGM prior, and of the control
(camera of the sample, mean pose); next to the stored rows on the same images and seeds.

    PYTHONPATH=src python explore/hmr/posterior_starts.py --every 5 --seeds 0 1 2 --out ~/data/experiments/hmr/valid3dpw/posterior_sub.pt

Several values of --guidance are a grid, run one after the other, each into its own file <out>_g<value>.pt:

    python explore/hmr/posterior_starts.py --guidance 0.2 0.4 0.8 1.6 3.2 --out ~/data/experiments/hmr/valid3dpw/posterior_sub66.pt

--sigma-y instead of --guidance: the guidance that follows the noise (hp.hmr.posterior), files <out>_y<value>.pt:

    python explore/hmr/posterior_starts.py --sigma-y 0.1 0.3 1.0 --out ~/data/experiments/hmr/valid3dpw/posterior_sub66.pt

--rest takes the other images instead (those not on the every-n grid), for the check of a setting chosen there.

Per row: the mean over the draws, best of K by the final reprojection, the oracle (lowest true error, a ceiling and
not a method), the share of fits over 150 mm, MPJPE. Validation only: EHF is not read.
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

from evaluate_hmr import MEAN_PARAMS, make_prior  # noqa: E402
from hp.hmr.body import IGNORED, SMPLX  # noqa: E402
from hp.hmr.ehf import EHF, initial, load_valid, score  # noqa: E402
from hp.hmr.fit import Fitter, FitSettings  # noqa: E402
from hp.hmr.posterior import PosteriorFitter, PosteriorSettings  # noqa: E402
from hp.hmr.results import load_row  # noqa: E402

MODEL = "~/data/experiments/factorial/rsgm_posedflow_fact_RDW_s10/run_0001"
VALID = "~/data/hmr_valid/3dpw_valid_330.pt"
STORED = {"SDS, mean pose (stored)": ["v3_rsgm_rdw_s10"],
          "fact_RDW D-Flow (stored)": ["v3_rsgm_rdw_s10_dflow", "v3_rsgm_rdw_s10_dflow_s12"],
          "PoseD-Flow (stored)": ["v3_posedflow", "v3_posedflow_s12"]}


def line(name, error, reprojection, mpjpe):
    """error, reprojection, mpjpe: [K, N]."""
    n = np.arange(error.shape[1])
    best = error[reprojection.argmin(0), n].mean() if len(error) > 1 else float("nan")
    oracle = error.min(0).mean() if len(error) > 1 else float("nan")
    print(f"{name:34s} {error.mean():8.2f} {best:10.2f} {oracle:8.2f} {100 * (error > 150).mean():7.1f}% "
          f"{mpjpe.mean():8.2f} {np.median(reprojection):9.0f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--every", type=int, default=5)
    parser.add_argument("--rest", action="store_true", help="the images not on the every-n grid")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--steps", type=int, default=PosteriorSettings.steps)
    parser.add_argument("--resample", type=int, default=PosteriorSettings.resample)
    parser.add_argument("--guidance", type=float, nargs="+", default=[PosteriorSettings.guidance])
    parser.add_argument("--sigma-y", type=float, nargs="+", default=None)
    parser.add_argument("--camera", choices=["stage", "solve"], default=PosteriorSettings.camera)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = Path(args.out).expanduser()
    key, tag, values = ("guidance", "g", args.guidance) if args.sigma_y is None else ("sigma_y", "y", args.sigma_y)
    files = [out] if len(values) == 1 else [out.with_name(f"{out.stem}_{tag}{v:g}.pt") for v in values]
    if any(f.exists() for f in files):
        raise SystemExit(f"exists: {[str(f) for f in files if f.exists()]}")
    out.parent.mkdir(parents=True, exist_ok=True)

    full = load_valid(VALID)
    grid = set(range(0, len(full), args.every))
    keep = [i for i in range(len(full)) if (i in grid) != args.rest]
    data = EHF([full.names[i] for i in keep], full.keypoints[keep], full.height[keep], full.width[keep],
               joints=full.joints[keep], boxes=full.boxes[keep])
    body = SMPLX(device=args.device)
    prior, _ = make_prior("rsgm", MODEL, args.device)
    start = initial(data, body, "theirs", MEAN_PARAMS, None)
    inputs = [data.keypoints.to(args.device)] + [start[k] for k in ("root", "body_pose", "betas", "transl", "focal",
                                                                     "center")]
    settings = FitSettings(camera_lr=0.1)
    scorer = Fitter(body, prior, settings)
    for value, file in zip(values, files):
        posterior = PosteriorSettings(steps=args.steps, resample=args.resample, camera=args.camera,
                                      **{key: value})
        print(posterior, f"{len(data)} images", flush=True)
        rows = {"posterior sample, raw": [], "posterior sample + SDS": [], "control: its camera, mean pose": []}
        for seed in args.seeds:
            tic = time.time()
            torch.manual_seed(seed)
            fitter = PosteriorFitter(body, prior, settings, prior.model, posterior)
            fitted = fitter.fit(*inputs)
            raw = fitter.samples
            with torch.no_grad():
                _, _, joints = body(raw["root"], raw["body_pose"], raw["betas"], torch.zeros_like(raw["transl"]))
                conf = inputs[0][..., 2].clone()
                conf[:, IGNORED] = 0.0
                raw["reprojection"] = scorer.reprojection(joints, raw["transl"], inputs[0][..., :2], conf, start["focal"],
                                                          start["center"])
            torch.manual_seed(seed)
            control = PosteriorFitter(body, prior, settings, prior.model, posterior, start_pose=False).fit(*inputs)
            for name, fit in zip(rows, (raw, fitted, control)):
                rows[name].append({**{k: v.cpu() for k, v in fit.items()},
                                   **{k: v.cpu() for k, v in score(body, fit, data).items()}})
            print(f"seed {seed}: {(time.time() - tic) / 60:.1f} min", flush=True)

        print(f"\n{'PA-MPJPE (mm), 3DPW validation':34s} {'mean':>8s} {'best of K':>10s} {'oracle':>8s} {'> 150':>8s} "
              f"{'MPJPE':>8s} {'reproj':>9s}")
        for name, fits in rows.items():
            line(name, *(torch.stack([f[k] for f in fits]).double().numpy() for k in ("pa_mpjpe", "reprojection", "mpjpe")))
        torch.save({"settings": dataclasses.asdict(posterior), "images": keep, "seeds": args.seeds, "rows": rows}, file)
        print("written", file, flush=True)
    stored = Path("~/data/experiments/hmr/valid3dpw").expanduser()
    print("\nstored rows, the same images")
    for name, names in STORED.items():
        if not all((stored / f"{f}{end}").is_file() for f in names for end in (".json", ".pt")):
            print(f"{name}: not on this machine")
            continue
        row = load_row(stored, names)
        seeds = [row.seed_index(s) for s in args.seeds if s in row.seeds]
        line(name, *(a[seeds][:, keep] for a in (row.metrics["pa_mpjpe"], row.reprojection, row.metrics["mpjpe"])))


if __name__ == "__main__":
    main()
