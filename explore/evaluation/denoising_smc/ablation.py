"""Is it the anneal? An ablation of the SMC denoising on VALIDATION, 200 chunks, 40 and 100 mm, kx123, acceleration
term at scale 1, one particle.

Why (2026-12-23): against the published procedures the SMC row differs in three things at once: the temporal term
(acceleration against velocity), the solver (exact Gauss-Newton against Adam) and the use of the prior (an anneal
from t = 1 with the Tweedie covariance against SDS in a narrow window of small noise). On the first 100 validation
chunks the fit of data and term alone, without any prior (A), already beats DPoser and our SDS at 40 mm by 2.3 and
1.7 mm of MPJPE; at 100 mm it is behind them and the anneal gains 3.7 mm on it. Which part of that gain is the anneal?

Rows, the same solver, data term, acceleration term (W of the 200 validation chunks, scale 1) and network calls
(100 steps); one setting each, nothing tuned:
  A  no prior: damped Gauss-Newton on data + term from the rest pose (run smc_noprior), the start of B and C.
  B  SDS with this solver (--variant sds): from A, 100 steps, t from t_max down to t_min of our SDS's window at the
     level (settings of 11-21: sqrt(s) 0.115-0.045 rad at 40 mm, 0.100-0.088 at 100 mm); each step draws x_t around
     the current x, takes the Tweedie mean x0_hat and makes the Gauss-Newton step with the prior term
     |log(x^T x0_hat) - v|^2 / (2 s(t)) (isotropic, the Tweedie precision with H = 0).
  C  the anneal at small noise only (--variant low): from A times IGSO(3) noise at sqrt(s) = the top of the same
     window, 100 steps of the anneal (Tweedie covariance, deterministic refinement) down to eps.
  D  the full anneal: from uniform rotations at t = 1, 26 exploring steps above 0.5 rad (run smc_kx123_p1_e1).

Rule (written 2026-12-23 before the runs of B and C): "the anneal gives an advantage" if D - B and D - C, paired
MPJPE, are below 0 with the 95% interval below 0 at both levels; otherwise reported as measured, per pair. MPVPE is
reported. D - C says what the high-noise part of the anneal adds, C - B what the Tweedie covariance adds over an
isotropic pull at the same noise, B - A and C - A what the prior adds at small noise.

Run (workstation1; B on one GPU, C on the other):
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src python \
        explore/evaluation/denoising_smc/ablation.py --variant low --device cuda:0 \
        --out ~/data/experiments/denoising/smc_ablation_low
Evaluate (Mac, where A and D are):
    PYTHONPATH=src python explore/evaluation/denoising_smc/ablation.py --evaluate
"""
import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2] / "scripts"))
from anneal_denoise import CHOSEN, anneal_chunks, to_body, velocity_precision  # noqa: E402
from evaluate_denoising import SDS  # noqa: E402

from hp.evaluation.denoising import Body, gt_joints, metrics, noisy_joints, sequences  # noqa: E402
from hp.evaluation.denoising_results import paired  # noqa: E402
from hp.hmr.priors import joints_of  # noqa: E402
from hp.models.io import load_model  # noqa: E402

DATA = Path("~/data/experiments/denoising").expanduser()
KX123 = Path("~/data/experiments/noise_expert/band/kx123").expanduser()
ROWS = {"A no prior": "smc_noprior", "B SDS, this solver": "smc_ablation_sds",
        "C anneal at small noise": "smc_ablation_low", "D full anneal": "smc_kx123_p1_e1"}


def run(args) -> None:
    settings = dataclasses.replace(CHOSEN, particles=1, explore_particles=1)
    gt, names = sequences("valid", n_valid=200)
    gt, names = gt[:args.chunks], names[:args.chunks]
    body = Body(device="cpu")
    model = load_model(KX123, device=args.device)
    own = joints_of(model)
    skeleton = body.skeleton.to(args.device)
    all_gt, _ = sequences("valid", n_valid=200)
    inv_var = velocity_precision(gt_joints(all_gt, body), order=2)
    out = args.out.expanduser()
    out.mkdir(parents=True, exist_ok=True)
    report = {}
    for mm in args.levels:
        sigma = mm / 1000
        window = SDS[sigma]
        t_hi, t_lo = window["t_max"], window["t_min"]
        top = float(model.s(torch.tensor(t_hi, dtype=torch.float64))) ** 0.5
        torch.manual_seed(args.seed)
        noisy = noisy_joints(gt_joints(gt, body), sigma)
        parts, stats, start = [], {}, time.time()
        for lo in range(0, len(gt), args.chunks_per_batch):
            y = noisy[lo:lo + args.chunks_per_batch]
            init = anneal_chunks(model, skeleton, y, sigma, inv_var, s=settings, order=2, prior=False)[0]
            if args.variant == "sds":
                x = anneal_chunks(model, skeleton, y, sigma, inv_var, s=settings, stats=stats, order=2, init=init,
                                  sds_window=(t_hi, t_lo))
            else:
                low = dataclasses.replace(settings, start_at=top)
                x = anneal_chunks(model, skeleton, y, sigma, inv_var, s=low, stats=stats, order=2, init=init)
            parts.append(x.cpu())
            print(f"  {mm} mm: {sum(p.shape[1] for p in parts)}/{gt.shape[0] * gt.shape[1]} frames, "
                  f"{time.time() - start:.0f} s, fit {stats['fit_rms_mm'][-1]:.1f} mm", flush=True)
        seconds = time.time() - start
        torch.save(dict(particles=torch.cat(parts, 1), seconds=seconds, stats=stats, names=names,
                        variant=args.variant, window=(t_hi, t_lo), start_at=top), out / f"valid_{mm}mm.pt")
        report[f"{mm}mm"] = dict(seconds=seconds, window=(t_hi, t_lo), start_at=top)
    (out / "report.json").write_text(json.dumps(report, indent=1))
    print("written", out)


def evaluate(args) -> None:
    own = joints_of(load_model(KX123))
    gt, names = sequences("valid", n_valid=200)
    gt = gt[:args.chunks]
    body = Body(device="cpu")
    for mm in args.levels:
        noisy = noisy_joints(gt_joints(gt, body), mm / 1000)
        errors = {}
        print(f"== validation, {len(gt)} chunks, {mm} mm, no filter; MPJPE / MPVPE (mm) ==")
        for label, folder in ROWS.items():
            file = DATA / folder / f"valid_{mm}mm.pt"
            if not file.is_file():
                print(f"  {label}: {file} missing")
                continue
            particles = torch.load(file, weights_only=True)["particles"]
            pred = to_body(particles[0].double(), own).view(200, gt.shape[1], 21, 3, 3)[:len(gt)].float()
            m = metrics(pred, gt, noisy, body)
            errors[label] = {key: m[key].mean(1) for key in ("mpjpe", "mpvpe")}
            print(f"  {label:26s} {errors[label]['mpjpe'].mean():6.2f} / {errors[label]['mpvpe'].mean():6.2f}")
        pairs = [("D full anneal", "B SDS, this solver"), ("D full anneal", "C anneal at small noise"),
                 ("C anneal at small noise", "B SDS, this solver"), ("B SDS, this solver", "A no prior"),
                 ("C anneal at small noise", "A no prior"), ("D full anneal", "A no prior")]
        for a, b in pairs:
            if a in errors and b in errors:
                text = "  ".join(f"{key} {p['mean']:+.2f} [{p['lo']:+.2f}, {p['hi']:+.2f}]"
                                 for key in ("mpjpe", "mpvpe") for p in [paired(errors[a][key], errors[b][key])])
                print(f"  {a} - {b}: {text}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--variant", choices=["sds", "low"])
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--levels", type=int, nargs="+", default=[100, 40])
    parser.add_argument("--chunks", type=int, default=200)
    parser.add_argument("--chunks-per-batch", type=int, default=10)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.evaluate:
        evaluate(args)
    elif args.variant and args.out:
        run(args)
    else:
        raise SystemExit("give --variant and --out, or --evaluate")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
