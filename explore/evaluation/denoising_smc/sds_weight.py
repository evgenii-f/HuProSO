"""The weight of the prior in SDS with our solver (row B of ablation.py) on VALIDATION, 200 chunks, 40 and 100 mm,
kx123, acceleration term at scale 1: does the anneal still beat SDS when SDS's weight is tuned?

Why (2026-12-23): B of ablation.py pulls to the Tweedie mean with the weight 1/s(t), one untuned setting, and is worse
than no prior at all; "the anneal beats SDS" held for that variant only. Here the prior term is
c |log(x^T x0_hat) - v|^2 / (2 s(t)) with c on a grid (--weights), everything else as B: start from the fit without
prior (A), 100 steps over our SDS's window, one particle. A is computed once per batch and shared by the weights.

Rule (written 2026-12-23 before the runs): per level c* is the weight with the lowest mean MPJPE over the 200 chunks
(chosen on the chunks it is compared on, which favours B). "The anneal beats SDS with a tuned weight" if D - B(c*),
paired MPJPE, is below 0 with the 95% interval below 0 at both levels; otherwise reported as measured. MPVPE reported.

Run (one GPU):
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src python \
        explore/evaluation/denoising_smc/sds_weight.py --weights 0.1 0.03 0.01 --device cuda:0 \
        --out ~/data/experiments/denoising/smc_sds_weight
With --scale s the acceleration term's weights are s W (the start A is then the fit at s W too) and the files get
the suffix _s<s>; the adaptive weight of these runs is applied by adaptive.py --family sds (2026-12-24).

Evaluate (Mac, where A and D are):
    PYTHONPATH=src python explore/evaluation/denoising_smc/sds_weight.py --evaluate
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
OUT = "smc_sds_weight"


def tag(c: float, scale: float = 1.0) -> str:
    return f"{c:g}" if scale == 1.0 else f"{c:g}_s{scale:g}"


def run(args) -> None:
    settings = dataclasses.replace(CHOSEN, particles=1, explore_particles=1)
    gt, names = sequences("valid", n_valid=200)
    gt, names = gt[:args.chunks], names[:args.chunks]
    body = Body(device="cpu")
    model = load_model(KX123, device=args.device)
    skeleton = body.skeleton.to(args.device)
    all_gt, _ = sequences("valid", n_valid=200)
    inv_var = velocity_precision(gt_joints(all_gt, body), order=2) * args.scale
    out = args.out.expanduser()
    out.mkdir(parents=True, exist_ok=True)
    report_file = out / "report.json"
    report = json.loads(report_file.read_text()) if report_file.is_file() else {}
    for mm in args.levels:
        sigma = mm / 1000
        todo = [c for c in args.weights if not (out / f"valid_{mm}mm_c{tag(c, args.scale)}.pt").is_file()]
        if not todo:
            continue
        window = (SDS[sigma]["t_max"], SDS[sigma]["t_min"])
        torch.manual_seed(args.seed)
        noisy = noisy_joints(gt_joints(gt, body), sigma)
        parts = {c: [] for c in todo}
        seconds = {c: 0.0 for c in todo}
        start = time.time()
        for lo in range(0, len(gt), args.chunks_per_batch):
            y = noisy[lo:lo + args.chunks_per_batch]
            init = anneal_chunks(model, skeleton, y, sigma, inv_var, s=settings, order=2, prior=False)[0]
            for c in todo:
                tic = time.time()
                x = anneal_chunks(model, skeleton, y, sigma, inv_var, s=settings, order=2, init=init,
                                  sds_window=window, sds_weight=c)
                parts[c].append(x.cpu())
                seconds[c] += time.time() - tic
            print(f"  {mm} mm: {min(lo + args.chunks_per_batch, len(gt))}/{len(gt)} chunks, "
                  f"{time.time() - start:.0f} s", flush=True)
        for c in todo:
            file = out / f"valid_{mm}mm_c{tag(c, args.scale)}.pt"
            tmp = file.with_suffix(".tmp")
            torch.save(dict(particles=torch.cat(parts[c], 1), seconds=seconds[c], names=names, weight=c,
                            window=window, scale=args.scale), tmp)
            tmp.rename(file)
            report[f"{mm}mm_c{tag(c, args.scale)}"] = dict(seconds=seconds[c], weight=c, window=window, scale=args.scale)
        report_file.write_text(json.dumps(report, indent=1))
    print("written", out)


def evaluate(args) -> None:
    own = joints_of(load_model(KX123))
    gt, _ = sequences("valid", n_valid=200)
    gt = gt[:args.chunks]
    body = Body(device="cpu")

    def errors(file):
        particles = torch.load(file, weights_only=True)["particles"]
        pred = to_body(particles[0].double(), own).view(-1, gt.shape[1], 21, 3, 3)[:len(gt)].float()
        m = metrics(pred, gt, noisy, body)
        return {key: m[key].mean(1) for key in ("mpjpe", "mpvpe")}

    for mm in args.levels:
        noisy = noisy_joints(gt_joints(gt, body), mm / 1000)
        print(f"== validation, {len(gt)} chunks, {mm} mm, no filter; MPJPE / MPVPE (mm) ==")
        rows = {"A no prior": DATA / "smc_noprior" / f"valid_{mm}mm.pt",
                "B c=1": DATA / "smc_ablation_sds" / f"valid_{mm}mm.pt"}
        scale_one = [f for f in (DATA / OUT).glob(f"valid_{mm}mm_c*.pt") if "_s" not in f.stem.split("_c")[1]]
        for file in sorted(scale_one, key=lambda f: -float(f.stem.split("_c")[1])):
            rows[f"B c={file.stem.split('_c')[1]}"] = file
        rows["D full anneal"] = DATA / "smc_kx123_p1_e1" / f"valid_{mm}mm.pt"
        table = {label: errors(file) for label, file in rows.items() if file.is_file()}
        for label, e in table.items():
            print(f"  {label:16s} {e['mpjpe'].mean():6.2f} / {e['mpvpe'].mean():6.2f}")
        best = min((label for label in table if label.startswith("B")), key=lambda k: table[k]["mpjpe"].mean())
        print(f"  c* = {best}")
        for a, b in [("D full anneal", best), (best, "A no prior")]:
            if a in table and b in table:
                text = "  ".join(f"{key} {p['mean']:+.2f} [{p['lo']:+.2f}, {p['hi']:+.2f}]"
                                 for key in ("mpjpe", "mpvpe") for p in [paired(table[a][key], table[b][key])])
                print(f"  {a} - {b}: {text}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", type=float, nargs="+")
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--levels", type=int, nargs="+", default=[100, 40])
    parser.add_argument("--chunks", type=int, default=200)
    parser.add_argument("--chunks-per-batch", type=int, default=10)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--scale", type=float, default=1.0, help="factor on the term's weights W")
    parser.add_argument("--out", type=Path, default=DATA / OUT)
    args = parser.parse_args()
    if args.evaluate:
        evaluate(args)
    elif args.weights:
        run(args)
    else:
        raise SystemExit("give --weights, or --evaluate")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
