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

--family sds (2026-12-24): the same rule on SDS with our solver at the weight 0.07 / s (sds_weight.py, c chosen at
scale 1 in section 12 of the report, kept at the other scales), validation only. Rule (written 2026-12-24 before the
runs at 0.25 W and 0.1 W): the adaptive SDS row is taken if its paired MPJPE - that of SDS at scale 1 is below 0 with
the interval below 0 at both levels. It then replaces the adaptive SMC as our denoising procedure if adaptive SDS -
adaptive SMC, paired MPJPE, is below 0 with the interval below 0 at both levels; otherwise the adaptive SMC stays.
MPVPE reported as measured. The row so chosen gets its test, once.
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
RUNS = {1.0: "smc_kx123_p1_e1", 0.25: "smc_kx123_p1_e1_s025", 0.1: "smc_kx123_p1_e1_s010"}  # --runs smc_kx123_p1_e1
SDS_C = 0.07
SDS_RUNS = {1.0: f"smc_sds_weight/valid_{{mm}}mm_c{SDS_C:g}.pt",
            0.25: f"smc_sds_weight/valid_{{mm}}mm_c{SDS_C:g}_s0.25.pt",
            0.1: f"smc_sds_weight/valid_{{mm}}mm_c{SDS_C:g}_s0.1.pt"}
LIMIT = 1.0  # sigma^2 per coordinate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=["valid", "test"], default="valid")
    parser.add_argument("--levels", type=int, nargs="+", default=[40, 100])
    parser.add_argument("--chunks", type=int, default=None, help="the first n only (a smoke run)")
    parser.add_argument("--data", type=Path, default=DATA, help="where the run folders are")
    parser.add_argument("--family", choices=["smc", "sds"], default="smc")
    parser.add_argument("--runs", default=None,
                        help="the run folder of scale 1 of another model, <runs>_s025 and <runs>_s010 the others")
    parser.add_argument("--against", default=None,
                        help="the scale-1 run folder of another set (<against>_s025, <against>_s010 the others): its "
                             "adaptive row is added and the paired difference printed")
    args = parser.parse_args()
    if args.runs:
        RUNS.update({1.0: args.runs, 0.25: f"{args.runs}_s025", 0.1: f"{args.runs}_s010"})
    if args.family == "sds" and args.split != "valid":
        raise SystemExit("--family sds: validation only so far")
    own = joints_of(load_model(KX123))
    gt, names = sequences(args.split, n_valid=200)
    gt = gt[:args.chunks]
    body = Body(device="cpu")
    suffix = "" if args.split == "valid" else "_test"
    for mm in args.levels:
        sigma = mm / 1000
        noisy = noisy_joints(gt_joints(gt, body), sigma)

        def family(files):  # {scale: file} -> the predictions per scale, the adaptive one, the scale per chunk
            preds, residual = {}, {}
            for scale, file in files.items():
                particles = torch.load(file, weights_only=True)["particles"]
                pred = to_body(particles[0].double(), own).view(-1, gt.shape[1], 21, 3, 3)[:len(gt)]  # K = 1
                joints = gt_joints(pred.float(), body)
                preds[scale] = pred
                residual[scale] = ((joints - noisy) ** 2)[:, :, 4:].mean((1, 2, 3)) / sigma ** 2  # [S]
            scales = sorted(files)  # ascending, so the largest scale within the limit wins
            pick = torch.zeros(len(gt), dtype=torch.long)
            for i, scale in enumerate(scales):
                pick = torch.where(residual[scale] <= LIMIT, i, pick)
            chosen = torch.tensor(scales, dtype=torch.float64)[pick]
            return preds, torch.stack([preds[scales[k]][i] for i, k in enumerate(pick.tolist())]), chosen

        data = args.data.expanduser()
        smc_files = {scale: data / f"{folder}{suffix}" / f"{args.split}_{mm}mm.pt" for scale, folder in RUNS.items()}
        preds, adaptive, chosen = family(smc_files if args.family == "smc" else
                                         {scale: data / f.format(mm=mm) for scale, f in SDS_RUNS.items()})
        rows = {f"scale {s:g}": preds[s] for s in sorted(preds, reverse=True)}
        rows["adaptive (residual <= 1)"] = adaptive
        if args.family == "sds":
            rows["SMC adaptive"] = family(smc_files)[1]
        if args.against:
            other = {1.0: args.against, 0.25: f"{args.against}_s025", 0.1: f"{args.against}_s010"}
            rows["adaptive of --against"] = family(
                {scale: data / f"{folder}{suffix}" / f"{args.split}_{mm}mm.pt" for scale, folder in other.items()})[1]
        if args.split == "test":  # the published rows on the same chunks and noise
            for label, row in PUBLISHED.items():
                saved = torch.load(cache_path(CACHE, row, "test", sigma), weights_only=True)
                if json.loads(saved["key"])["names"] != names[:args.chunks]:
                    raise SystemExit(f"{row}: other chunks")
                rows[label] = saved["pred"]
        errors = {}
        print(f"== {args.split}, {len(gt)} chunks, {mm} mm, no filter; MPJPE / MPVPE (mm) ==")
        print(f"  {args.family}; chunks per scale: "
              + ", ".join(f"{s:g}: {int((chosen == s).sum())}" for s in sorted(RUNS, reverse=True)))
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
        if args.family == "sds":
            text = "  ".join(
                f"{key} {p['mean']:+.2f} [{p['lo']:+.2f}, {p['hi']:+.2f}] {p['a_better']:.0%}"
                for key in ("mpjpe", "mpvpe")
                for p in [paired(errors["adaptive (residual <= 1)"][key], errors["SMC adaptive"][key])])
            print(f"  adaptive - SMC adaptive: {text}")
        if args.against:
            text = "  ".join(
                f"{key} {p['mean']:+.2f} [{p['lo']:+.2f}, {p['hi']:+.2f}] {p['a_better']:.0%}"
                for key in ("mpjpe", "mpvpe")
                for p in [paired(errors["adaptive (residual <= 1)"][key], errors["adaptive of --against"][key])])
            print(f"  adaptive - adaptive of {args.against}: {text}")
        for label in PUBLISHED if args.split == "test" else []:
            text = "  ".join(
                f"{key} {p['mean']:+.2f} [{p['lo']:+.2f}, {p['hi']:+.2f}] {p['a_better']:.0%}"
                for key in ("mpjpe", "mpvpe") for p in [paired(errors["adaptive (residual <= 1)"][key], errors[label][key])])
            print(f"  adaptive - {label}: {text}")


if __name__ == "__main__":
    main()
