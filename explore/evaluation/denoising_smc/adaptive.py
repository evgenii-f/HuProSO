"""A weight of the acceleration term per chunk by the discrepancy principle (Morozov), VALIDATION, 200 chunks, 40 and
100 mm, SMC on kx123 with (E, K) = (1, 1).

Why: one weight W for all chunks oversmooths the fast ones (scale_check.py: chunks that failed at W gain 13-18 mm of
MPJPE at 0.25 W or 0.1 W; their fit residual is 1.09-1.24 sigma^2 at W, the others' 0.95-1.04). A fit that is not
oversmoothed leaves residuals of about the noise, sigma^2 per coordinate, and sigma is known.

Rule (written 2026-12-23, before the runs at 0.25 W and 0.1 W): per chunk, the largest scale of {1, 0.25, 0.1}
whose fit residual (the mean squared J - y per coordinate of joints 4-21 over sigma^2, of the anneal's answer) is at
most 1.0; 0.1 if none is. The adaptive row is taken if its paired MPJPE - that of scale 1 is below 0 with the 95%
interval below 0 at both levels; MPVPE is reported as measured. Then it gets its test, once.

Runs (anneal_denoise.py --model kx123 --particles 1 --explore 1 --temporal acceleration --scale s): smc_kx123_p1_e1
(s = 1, on the Mac), smc_kx123_p1_e1_s025 and smc_kx123_p1_e1_s010 (workstation1).

Run from the root (Mac):
    PYTHONPATH=src python explore/evaluation/denoising_smc/adaptive.py
"""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from anneal_denoise import to_body  # noqa: E402
from test_rows import CACHE, PUBLISHED  # noqa: E402

from hp.evaluation.denoising import Body, cache_path, gt_joints, metrics, noisy_joints, sequences  # noqa: E402
from hp.evaluation.denoising_results import paired  # noqa: E402
from hp.hmr.priors import joints_of  # noqa: E402
from hp.models.io import load_model  # noqa: E402

DATA = Path("~/data/experiments/denoising").expanduser()
KX123 = Path("~/data/experiments/noise_expert/band/kx123").expanduser()
RUNS = {1.0: "smc_kx123_p1_e1", 0.25: "smc_kx123_p1_e1_s025", 0.1: "smc_kx123_p1_e1_s010"}
LIMIT = 1.0  # sigma^2 per coordinate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=["valid", "test"], default="valid")
    parser.add_argument("--levels", type=int, nargs="+", default=[40, 100])
    parser.add_argument("--chunks", type=int, default=None, help="the first n only (a smoke run)")
    parser.add_argument("--data", type=Path, default=DATA, help="where the run folders are")
    args = parser.parse_args()
    own = joints_of(load_model(KX123))
    gt, names = sequences(args.split, n_valid=200)
    gt = gt[:args.chunks]
    body = Body(device="cpu")
    suffix = "" if args.split == "valid" else "_test"
    for mm in args.levels:
        sigma = mm / 1000
        noisy = noisy_joints(gt_joints(gt, body), sigma)
        preds, residual = {}, {}
        for scale, folder in RUNS.items():
            particles = torch.load(args.data.expanduser() / f"{folder}{suffix}" / f"{args.split}_{mm}mm.pt", weights_only=True)["particles"]
            pred = to_body(particles[0].double(), own).view(*gt.shape[:2], 21, 3, 3)  # K = 1: the particle itself
            joints = gt_joints(pred.float(), body)
            preds[scale] = pred
            residual[scale] = ((joints - noisy) ** 2)[:, :, 4:].mean((1, 2, 3)) / sigma ** 2  # [S]
        scales = sorted(RUNS)  # ascending, so the largest scale within the limit wins
        pick = torch.zeros(len(gt), dtype=torch.long)
        for i, scale in enumerate(scales):
            pick = torch.where(residual[scale] <= LIMIT, i, pick)
        chosen = torch.tensor(scales, dtype=torch.float64)[pick]
        adaptive = torch.stack([preds[scales[k]][i] for i, k in enumerate(pick.tolist())])
        rows = {f"scale {s:g}": preds[s] for s in sorted(RUNS, reverse=True)}
        rows["adaptive (residual <= 1)"] = adaptive
        if args.split == "test":  # the published rows on the same chunks and noise
            for label, row in PUBLISHED.items():
                saved = torch.load(cache_path(CACHE, row, "test", sigma), weights_only=True)
                if json.loads(saved["key"])["names"] != names[:args.chunks]:
                    raise SystemExit(f"{row}: other chunks")
                rows[label] = saved["pred"]
        errors = {}
        print(f"== {args.split}, {len(gt)} chunks, {mm} mm, no filter; MPJPE / MPVPE (mm) ==")
        print("  chunks per scale: " + ", ".join(f"{s:g}: {int((chosen == s).sum())}" for s in sorted(RUNS, reverse=True)))
        for label, pred in rows.items():
            m = metrics(pred.float(), gt, noisy, body)
            errors[label] = {key: m[key].mean(1) for key in ("mpjpe", "mpvpe")}
            print(f"  {label:26s} {errors[label]['mpjpe'].mean():6.2f} / {errors[label]['mpvpe'].mean():6.2f}")
        for label in rows:
            if label.startswith(("scale 0", "adaptive")):
                text = "  ".join(
                    f"{key} {p['mean']:+.2f} [{p['lo']:+.2f}, {p['hi']:+.2f}] {p['a_better']:.0%}"
                    for key in ("mpjpe", "mpvpe") for p in [paired(errors[label][key], errors["scale 1"][key])])
                print(f"  {label} - scale 1: {text}")
        for label in PUBLISHED if args.split == "test" else []:
            text = "  ".join(
                f"{key} {p['mean']:+.2f} [{p['lo']:+.2f}, {p['hi']:+.2f}] {p['a_better']:.0%}"
                for key in ("mpjpe", "mpvpe") for p in [paired(errors["adaptive (residual <= 1)"][key], errors[label][key])])
            print(f"  adaptive - {label}: {text}")


if __name__ == "__main__":
    main()
