"""The best of the K particles by the ground truth (an oracle), against what the anneal's own scores pick: does the
search already hold good poses that the scores fail to choose, or are the K particles wrong alike? A diagnostic of
one setting, t050 with the expert cascade kx123 (the control of anneal_select.py), on all 330 images of the 3DPW
validation set at seeds 0, 1, 2; it chooses nothing. --data synthetic runs the 200 images of scripts/make_hmr_valid.py
(AMASS poses, keypoints with noise and outliers) instead: the same question where the poses are those the prior was
trained on.

Per image and seed, PA-MPJPE (mm) of: the mean over the K particles (one fit), their Karcher mean, the best and the
worst particle by the ground truth, and the particle chosen by each score of the anneal: the posterior score S (the
lowest; hp.hmr.anneal.choose), log p (the highest), the loss L (the lowest) and the reprojection in pixels (the
lowest). Also the spread of the K (the standard deviation of their PA-MPJPE, and the mean angle of a joint to the
Karcher mean of the K, deg), and the rank correlation of S with PA-MPJPE over the K of an image. The particles
themselves (root, body_pose, betas) and the ground truth poses are stored, so that other priors can judge the same
particles (explore/hmr/anneal_judges.py).

    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTHONPATH=src python -u explore/hmr/anneal_oracle.py --data 3dpw --device cuda:0
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTHONPATH=src python -u explore/hmr/anneal_oracle.py --data synthetic --device cuda:0
    PYTHONPATH=src python explore/hmr/anneal_oracle.py --summary --out ~/data/experiments/hmr/select/oracle_3dpw.pt
Output: ~/data/experiments/hmr/select/oracle_<data>.pt (per particle, [seeds, K, N]); nothing is overwritten. The
first run (2026-12-21, 3DPW, without the poses) is oracle.pt.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import roma
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "explore" / "hmr")]

from anneal_ehf import FIT, interval, mean_fit, take  # noqa: E402
from anneal_fit import VALID  # noqa: E402
from anneal_study import CURRENT, KX123, ROWS, SEEDS, settings_of  # noqa: E402
from evaluate_hmr import MEAN_PARAMS  # noqa: E402
from hp.hmr.anneal import AnnealFitter  # noqa: E402
from hp.hmr.body import SMPLX  # noqa: E402
from hp.hmr.ehf import initial, load_valid, score  # noqa: E402
from hp.hmr.fit import FitSettings  # noqa: E402
from hp.models.io import load_model  # noqa: E402

SELECT = Path("~/data/experiments/hmr/select").expanduser()
DATA = {"3dpw": (VALID, "~/data/hmr_valid/3dpw_valid_330_gt.pt"), "synthetic": ("~/data/hmr_valid/synthetic_200.pt", None)}
KEYS = ("root", "body_pose", "betas", "transl", "focal", "center")
SCORES = ("score", "log_p", "loss", "reprojection")


def run(model, body, data, images, settings, device, rotation) -> dict:
    k, n = settings.particles, len(images)
    fitter = AnnealFitter(body, FitSettings(camera_lr=0.1), model, settings)
    size = max(1, ROWS // settings.explore_particles)
    out = {key: [] for key in ("pa_mpjpe", "mpjpe", "karcher", "spread_deg") + SCORES + FIT}
    tic = time.time()
    for seed in SEEDS:
        torch.manual_seed(seed)
        parts = []
        for lo in range(0, n, size):
            cols = images[lo:lo + size]
            part = take(data, [i for _ in range(k) for i in cols])  # particle-major
            start = initial(part, body, "theirs", MEAN_PARAMS, None)
            found = fitter.fit(part.keypoints.to(device), *(start[key] for key in KEYS))
            parts.append({key: found[key].detach().double().cpu().reshape(k, len(cols), *found[key].shape[1:])
                          for key in FIT + SCORES})
        fits = {key: torch.cat([p[key] for p in parts], 1) for key in FIT + SCORES}  # [K, N, ...]
        rows = take(data, [i for _ in range(k) for i in images])
        m = score(body, {key: fits[key].reshape(k * n, *fits[key].shape[2:]).float() for key in FIT}, rows, rotation)
        out["pa_mpjpe"].append(m["pa_mpjpe"].double().reshape(k, n))
        out["mpjpe"].append(m["mpjpe"].double().reshape(k, n))
        mean = mean_fit({key: fits[key].float() for key in FIT})
        out["karcher"].append(score(body, mean, take(data, images), rotation)["pa_mpjpe"].double())
        angle = roma.rotmat_geodesic_distance(
            roma.rotvec_to_rotmat(fits["body_pose"].reshape(k, n, 21, 3)),
            roma.rotvec_to_rotmat(mean["body_pose"].double().reshape(1, n, 21, 3)))
        out["spread_deg"].append(angle.mean((0, 2)).rad2deg())
        for key in SCORES:
            out[key].append(fits[key])
        for key in FIT:
            out[key].append(fits[key].float())
        print(f"seed {seed}: one fit {out['pa_mpjpe'][-1].mean():.2f} mm, {(time.time() - tic) / 60:.1f} min",
              flush=True)
    return {"images": images, "seeds": list(SEEDS), "minutes": (time.time() - tic) / 60,
            **{key: torch.stack(v) for key, v in out.items()}}


def ranks(x: torch.Tensor) -> torch.Tensor:
    return x.argsort(-2).argsort(-2).double()


def summary(path: Path):
    r = torch.load(path, weights_only=True)
    err = r["pa_mpjpe"]  # [seeds, K, N]
    s, k, n = err.shape
    pick = lambda index: err.gather(1, index[:, None]).squeeze(1)  # [seeds, N]
    rows = {"one fit (mean of the K)": err.mean(1), "Karcher mean of the K": r["karcher"],
            "best by ground truth (oracle)": err.min(1).values, "worst by ground truth": err.max(1).values,
            "chosen by S (lowest)": pick(r["score"].argmin(1)), "chosen by log p (highest)": pick(r["log_p"].argmax(1)),
            "chosen by L (lowest)": pick(r["loss"].argmin(1)),
            "chosen by reprojection (lowest)": pick(r["reprojection"].argmin(1))}
    print(f"{r.get('data', '3dpw')}, {n} images, seeds {r['seeds']}, K = {k}, kx123 at t050; PA-MPJPE, mm "
          f"({r['minutes']:.0f} min)\n")
    print(f"{'':34s} {'mean':>7s} {'by seed':>24s}   minus one fit")
    base = rows["one fit (mean of the K)"]
    for name, v in rows.items():
        diff = "" if v is base else interval((v - base).mean(0).numpy())
        print(f"{name:34s} {v.mean():7.2f} {str(v.mean(1).numpy().round(2)):>24s}   {diff}")
    rho = ((ranks(r["score"]) - (k - 1) / 2) * (ranks(err) - (k - 1) / 2)).sum(1) / (k * (k * k - 1) / 12)
    print(f"\nspread of the K: std of PA-MPJPE {err.std(1).mean():.2f} mm (median {err.std(1).median():.2f}), "
          f"mean joint angle to their Karcher mean {r['spread_deg'].mean():.2f} deg")
    print(f"rank correlation of S with PA-MPJPE over the K of an image: mean {rho.mean():.2f}, "
          f"median {rho.median():.2f}")
    gap = (base - rows["best by ground truth (oracle)"]).mean(0).numpy()
    print(f"one fit - oracle per image: median {np.median(gap):.2f} mm, 90th percentile {np.percentile(gap, 90):.2f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--summary", action="store_true")
    parser.add_argument("--data", choices=sorted(DATA), default="3dpw")
    parser.add_argument("--out", help="default: oracle_<data>.pt in " + str(SELECT))
    parser.add_argument("--limit", type=int, help="first n images (smoke tests only)")
    parser.add_argument("--steps", type=int, help="anneal steps (smoke tests only)")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    out = Path(args.out).expanduser() if args.out else SELECT / f"oracle_{args.data}.pt"
    if args.summary:
        return summary(out)
    if out.exists():
        raise SystemExit(f"exists: {out}")
    path, gt_path = DATA[args.data]
    data = load_valid(path)
    rotation = [0.0, 0.0, 0.0] if args.data == "synthetic" else None  # synthetic meshes are in the camera frame
    images = list(range(len(data)))[:args.limit]
    body = SMPLX(device=args.device)
    model = load_model(Path(KX123).expanduser(), device=args.device, weights="weights_ema")
    settings = settings_of(CURRENT)
    if args.steps:
        settings.steps = args.steps
    print(f"kx123 at t050, {len(images)} images, seeds {list(SEEDS)}, {args.device}", flush=True)
    r = run(model, body, data, images, settings, args.device, rotation)
    gt = torch.load(Path(gt_path or path).expanduser(), map_location="cpu", weights_only=True)
    r.update(data=args.data, **{f"gt_{key}": gt[key][images].float() for key in FIT})
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(r, out)
    print("written", out)
    summary(out)


if __name__ == "__main__":
    main()
