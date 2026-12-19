"""Mesh recovery on EHF (SMPL-X fitted to ViTPose keypoints) with a pose prior: one row, one setting, the authors'
weights (docs/hmr_plan.md). EHF is the test: run a row once; nothing here is chosen on it.

    python scripts/evaluate_hmr.py --name no_prior --prior none
    python scripts/evaluate_hmr.py --name dposer_x --prior dposer --model ~/data/pretrained/dposer/dposer_x_body
    python scripts/evaluate_hmr.py --name rsgm_1536_s10 --prior rsgm --model ~/data/experiments/rsgm_posedflow_s10/run_0001
    python scripts/evaluate_hmr.py --name posedflow --prior posedflow
    python scripts/evaluate_hmr.py --name smoke --prior none --images none --limit 4 --camera-iters 5 --body-iters 5

--prior posedflow is PoseD-Flow's own method with their settings (human_mesh_recovery.py, experiment/smplify.py): their
checkpoint (EMA weights, as their vecfield.eval()), lr 0.1 in both stages, one body stage of 400 D-Flow steps through
100 Euler steps of the flow, the start sqrt(3/4) F(y_0) + sqrt(1/4) noise, weights 50 (not squared) on the angle and
shape priors and the running cost. --body-iters sets its 400 steps, --ode-steps its 100.
--prior rsgm-dflow runs an RSGM model (--model) in exactly that procedure: D-Flow through its probability flow ODE
(hp.models.dflow.ScorePrior: 100 geodesic Euler steps from t = 1 to eps, uniform noise), the toes fitted freely.
--prior rsgm-dflow takes the settings of a D-Flow study (scripts/tune_hmr.py --procedure dflow) by --lr, --camera-lr,
--running-weight, --guess-weight, --ode-sampler, --ode-schedule and --ode-steps; the defaults are PoseD-Flow's.
--prior rsgm-posterior is rsgm-dflow started at a posterior sample of the same model given the keypoints
(hp.hmr.posterior.PosteriorDFlowFitter, --sigma-y; chosen on 3DPW, explore/hmr/posterior_dflow.py):

    python scripts/evaluate_hmr.py --name rsgm_rdw_s10_posterior --prior rsgm-posterior --sigma-y 0.1 --seeds 0 1 2 3 4 5 6 7 8 --model ~/data/experiments/factorial/rsgm_posedflow_fact_RDW_s10/run_0001

Writes <out>/<name>.json (settings, per seed the means and the per-image metrics) and <out>/<name>.pt (the fitted
parameters per seed). --valid <file.pt> (alias --synthetic) evaluates on a validation set instead of EHF: synthetic
(scripts/make_hmr_valid.py) or 3DPW (scripts/make_hmr_valid_3dpw.py: per-image boxes, no bend rule, joint metrics). --images none runs without the images and meshes (sizes 1600 x 1200, no metrics): a smoke test.
"""
import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import torch

from hp.hmr.body import SMPLX
from hp.hmr.ehf import initial, load_ehf, load_valid, score
from hp.hmr.fit import DFlowFitter, DFlowSettings, Fitter, FitSettings
from hp.hmr.posterior import PosteriorDFlowFitter, PosteriorSettings
from hp.hmr.priors import DPoserPrior, NoPrior, RSGMPrior
from hp.models.dflow import FlowPrior, ScorePrior
from hp.models.posedflow import PoseDFlowPretrained
from hp.models.io import load_model

KEYPOINTS = "~/data/ehf/posedflow_zip/data/ehf/EHF_keypoints/vitpose_keypoints/predictions"
IMAGES = "~/data/ehf/EHF"
MEAN_PARAMS = "~/data/ehf/dposer_data/smpl_mean_params.npz"
BEND_POSE = "~/data/ehf/dposer_data/bend_pose.npz"
DPOSER_NORMALIZER = "~/data/pretrained/dposer/github/data/body_data/body_normalizer/axis_normalize2.pt"
POSEDFLOW = "~/data/posedflow_ckpt/checkpoints/epoch-009_step-0_loss-0.0000.ckpt"


def make_prior(kind: str, model_dir, device, denoise_steps: int = 1, ode_steps: int = 100, times=None,
               scale: float = 1.0, guess_weight: float = 0.75, ode_sampler: str = "euler", ode_schedule: str = "uniform"):
    if kind == "none":
        return NoPrior(), None
    if kind == "posedflow":
        model = PoseDFlowPretrained(model_dir or POSEDFLOW, weights="ema").to(device)
        return FlowPrior(model, ode_steps, guess_weight=0.75), "ema"
    if kind in ("rsgm-dflow", "rsgm-posterior"):
        path = Path(model_dir).expanduser()
        weights = "weights_ema" if (path / "weights_ema.pt").is_file() else "weights"
        options = dict(guess_weight=guess_weight) if kind == "rsgm-dflow" else dict(invert=True, guess_weight=1.0)
        options.update(sampler=ode_sampler, schedule=ode_schedule)
        return ScorePrior(load_model(path, device=device, weights=weights), ode_steps, **options), weights
    path = Path(model_dir).expanduser()
    weights = "weights_ema" if (path / "weights_ema.pt").is_file() else "weights"
    model = load_model(path, device=device, weights=weights)
    if kind == "dposer":
        return DPoserPrior(model, denoise_steps), weights
    if kind == "rsgm":
        std = torch.load(Path(DPOSER_NORMALIZER).expanduser(), map_location="cpu", weights_only=True)["std_poses"]
        return RSGMPrior(model, std, times=tuple(times) if times else None, scale=scale), weights
    raise ValueError(f"prior must be none, dposer or rsgm, got {kind}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--name", required=True)
    parser.add_argument("--prior", choices=["none", "dposer", "rsgm", "posedflow", "rsgm-dflow",
                                                  "rsgm-posterior"], required=True)
    parser.add_argument("--model", help="model folder (model.json); runs use weights_ema.pt when it exists")
    parser.add_argument("--denoise-steps", type=int, default=1,
                        help="DPoser: 10 = the multi-step denoising of their first version (diagnostic)")
    parser.add_argument("--protocol", choices=["theirs", "clean"], default="theirs")
    parser.add_argument("--flip", choices=["batch", "image", "none"], help="default: batch (theirs), image (clean)")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--keypoints", default=KEYPOINTS)
    parser.add_argument("--source", choices=["vitpose", "openpose"], default="vitpose",
                        help="ViTPose (PoseD-Flow's files, default) or the OpenPose detections of EHF")
    parser.add_argument("--valid", "--synthetic", dest="valid",
                        help="a validation set (synthetic or 3DPW) instead of EHF")
    parser.add_argument("--images", default=IMAGES, help="EHF folder (images, meshes); 'none' for a smoke test")
    parser.add_argument("--limit", type=int, help="first n images (smoke tests only)")
    parser.add_argument("--camera-iters", type=int, default=100)
    parser.add_argument("--body-iters", type=int, help="default: 100 per stage (SDS), 400 (posedflow)")
    parser.add_argument("--times", type=float, nargs=2, metavar=("T_HI", "T_LO"),
                        help="rsgm: our own time schedule (a setting chosen by scripts/tune_hmr.py)")
    parser.add_argument("--scale", type=float, default=1.0, help="rsgm: factor of the prior energy")
    parser.add_argument("--lr", type=float, help="Adam lr (default: 0.01 for SDS, 0.1 for D-Flow)")
    parser.add_argument("--camera-lr", type=float, help="Adam lr of the camera stage (default: --lr)")
    parser.add_argument("--pose-optimizer", choices=["adam", "riemannian"], default="adam",
                        help="SDS priors: the optimizer of the body pose in stage 2 (riemannian: SO3Adam)")
    parser.add_argument("--pose-lr", type=float, help="lr of --pose-optimizer riemannian (default: --lr)")
    parser.add_argument("--ode-steps", type=int, default=100, help="posedflow: Euler steps of the flow")
    parser.add_argument("--running-weight", type=float, default=50.0, help="D-Flow: weight of the running cost")
    parser.add_argument("--guess-weight", type=float, default=0.75, help="rsgm-dflow: start mix w (PoseD-Flow 0.75)")
    parser.add_argument("--ode-sampler", choices=["euler", "heun"], default="euler", help="rsgm-dflow / -posterior")
    parser.add_argument("--ode-schedule", choices=["uniform", "edm"], default="uniform", help="rsgm-dflow / -posterior")
    parser.add_argument("--sigma-y", type=float, help="rsgm-posterior: noise of the keypoints of the sampler")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", default="~/data/experiments/hmr")
    args = parser.parse_args()

    images = None if args.images == "none" else args.images
    ehf = load_valid(args.valid) if args.valid else load_ehf(args.keypoints, images, args.source)
    rotation = [0.0, 0.0, 0.0] if args.valid else None
    if images is None:
        ehf.height.fill_(1200.0), ehf.width.fill_(1600.0)
    if args.limit:
        ehf = ehf.take(args.limit)
    body = SMPLX(device=args.device)
    prior, weights = make_prior(args.prior, args.model, args.device, args.denoise_steps, args.ode_steps, args.times,
                                args.scale, args.guess_weight, args.ode_sampler, args.ode_schedule)
    flip = args.flip or ("batch" if args.protocol == "theirs" else "image")
    dflow = args.prior in ("posedflow", "rsgm-dflow", "rsgm-posterior")
    if (args.prior == "rsgm-posterior") != (args.sigma_y is not None):
        parser.error("--sigma-y goes with --prior rsgm-posterior, and it needs it.")
    posterior = PosteriorSettings(sigma_y=args.sigma_y) if args.sigma_y is not None else None
    settings = FitSettings(lr=args.lr or (0.1 if dflow else 1e-2), camera_lr=args.camera_lr,
                           camera_iters=args.camera_iters,
                           body_iters=args.body_iters or 100, flip=flip, pose_optimizer=args.pose_optimizer,
                           pose_lr=args.pose_lr)
    dflow_settings = DFlowSettings(iters=args.body_iters or 400, running_weight=args.running_weight) if dflow else None
    start = initial(ehf, body, args.protocol, MEAN_PARAMS, None if ehf.boxes is not None else BEND_POSE)
    keypoints = ehf.keypoints.to(args.device)
    fitter = Fitter(body, prior, settings)

    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    record = {"name": args.name, "prior": args.prior, "model": args.model, "weights": weights,
              "protocol": args.protocol, "source": args.source, "synthetic": args.valid, "times": args.times, "scale": args.scale, "denoise_steps": args.denoise_steps, "settings": asdict(settings),
              "dflow": asdict(dflow_settings) if dflow else None, "ode_steps": args.ode_steps if dflow else None,
              "guess_weight": args.guess_weight if args.prior == "rsgm-dflow" else None,
              "ode_sampler": args.ode_sampler if dflow else None, "ode_schedule": args.ode_schedule if dflow else None,
              "posterior": asdict(posterior) if posterior else None,
              "images": len(ehf), "seeds": {}}
    fits = {}
    for seed in args.seeds:
        torch.manual_seed(seed)
        if posterior:
            fitter = PosteriorDFlowFitter(body, prior, settings, dflow_settings, seed, posterior)
        elif dflow:
            fitter = DFlowFitter(body, prior, settings, dflow_settings, seed)
        tic = time.time()
        fitted = fitter.fit(keypoints, start["root"], start["body_pose"], start["betas"], start["transl"],
                            start["focal"], start["center"])
        minutes = (time.time() - tic) / 60
        fits[seed] = {k: v.cpu() for k, v in fitted.items()}
        entry = {"minutes": round(minutes, 2), "flipped": int(fitted["flipped"].sum()),
                 "reprojection": float(fitted["reprojection"].mean())}
        if ehf.vertices is not None or ehf.joints is not None:
            m = score(body, fitted, ehf, **({"rotation": rotation} if rotation else {}))
            entry["mean"] = {k: float(v.mean()) for k, v in m.items()}
            entry["per_image"] = {k: [round(float(x), 3) for x in v] for k, v in m.items()}
        record["seeds"][str(seed)] = entry
        summary = entry.get("mean", {})
        print(f"seed {seed}: " + ", ".join(f"{k} {v:.2f}" for k, v in summary.items())
              + f" | reprojection {entry['reprojection']:.1f} | {minutes:.1f} min", flush=True)
    means = [r["mean"] for r in record["seeds"].values() if "mean" in r]
    if means:
        record["over_seeds"] = {k: {"mean": float(torch.tensor([m[k] for m in means]).mean()),
                                    "std": float(torch.tensor([m[k] for m in means]).std()) if len(means) > 1 else 0.0}
                                for k in means[0]}
        print("over seeds: " + ", ".join(f"{k} {v['mean']:.2f} +- {v['std']:.2f}"
                                          for k, v in record["over_seeds"].items()))
    record["names"] = ehf.names
    (out / f"{args.name}.json").write_text(json.dumps(record, indent=1))
    torch.save(fits, out / f"{args.name}.pt")
    print("written", out / f"{args.name}.json")


if __name__ == "__main__":
    main()
