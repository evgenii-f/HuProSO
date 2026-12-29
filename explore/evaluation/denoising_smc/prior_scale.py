"""The weight of the prior in the anneal's data step on VALIDATION, 200 chunks, 40 and 100 mm, kx123, (E, K) = (1, 1),
acceleration term at scale 1: was the anneal compared with SDS at an untuned balance of data and prior?

Why (2026-12-29): section 12 of the report tuned the weight of SDS's prior term (c / s, optimum c = 0.07, 14 times
weaker than 1 / s) and found SDS with our solver better than the anneal and than a tuned anneal (-0.55 / -1.29 mm of
MPJPE at 40 / 100 mm). The anneal's study searched explore_until, temperature, gn_iters, floor and max_turn, not the
balance: its data step is
    min_v |J(x_t e^v) - y|^2 / (2 sigma^2) + term + c (v - u)^T P (v - u) / 2,    P = (s (I + s H))^-1,
always with c = 1, and P is at least 1 / s in every direction. In mesh recovery sigma_y sets this balance and is the
most sensitive setting; here sigma is the known noise, so nothing set it. A reason to expect c below 1: the prior
is of single poses and is applied to each of the 60 frames as if they were independent draws of it.

Here c is on a grid (--weights), everything else as row D (the full anneal from t = 1, 100 steps, the settings of
anneal_denoise.CHOSEN, one particle). c = 1 is run again as a control of the stored D (smc_kx123_p1_e1; other random
numbers and batches). Every c starts from the same seed.

Fixed on 2026-12-29, before the runs:
  grid    c = 2, 1 (control), 0.5, 0.25, 0.12, 0.06, 0.03: seven settings x two levels x 200 chunks. The value above
          1 is there because a smoke on 2 chunks at 100 mm (c = 1 and 0.25; not a result) had c = 0.25 behind c = 1.
  rule 1  per level c* is the c with the lowest mean MPJPE over the 200 chunks (chosen on the chunks it is compared
          on, as SDS's c* was). The balance is a lever of the anneal if c* is not 1 and D(c*) - D(c = 1, this run),
          paired MPJPE, is below 0 with the 95% interval below 0, at both levels.
  rule 2  the anneal with its balance tuned is level with or ahead of SDS with its weight tuned if D(c*) - B(0.07),
          paired MPJPE, has a mean at or below 0 at both levels; the interval is reported. MPVPE as measured.
  edge    if c* is 0.03 at a level, 0.015 and 0.008 are added there; if it is 2, 4 and 8. Once, before anything
          else is concluded.
  after   nothing follows from this alone: the adaptive weight (adaptive.py) with c* and a test row are agreed
          separately. If rule 1 fails the line is reported as measured.

Run (one GPU; 0.76 s per chunk at 30 chunks per batch on a free RTX 4090, section 9 of the report: about 2.5 min per
setting and level, 35 min for the grid; on the Mac's CPU 6.5 s per chunk, 22 min per setting and level):
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src python -u \
        explore/evaluation/denoising_smc/prior_scale.py --weights 2 1 0.5 0.25 0.12 0.06 0.03 \
        --chunks-per-batch 30 --device cuda:0
A setting whose file is there is skipped ("there"); files are written whole (a temporary name, then renamed).

Evaluate (Mac, where A, B and D are):
    PYTHONPATH=src python explore/evaluation/denoising_smc/prior_scale.py --evaluate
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
from anneal_denoise import CHOSEN, anneal_chunks, to_body, velocity_precision  # noqa: E402

from hp.evaluation.denoising import Body, gt_joints, metrics, noisy_joints, sequences  # noqa: E402
from hp.evaluation.denoising_results import paired  # noqa: E402
from hp.hmr.priors import joints_of  # noqa: E402
from hp.models.io import load_model  # noqa: E402

DATA = Path("~/data/experiments/denoising").expanduser()
KX123 = Path("~/data/experiments/noise_expert/band/kx123").expanduser()
OUT = "smc_prior_scale"
SDS_C = 0.07  # c* of sds_weight.py at both levels


def run(args) -> None:
    settings = dataclasses.replace(CHOSEN, particles=1, explore_particles=1)
    gt, names = sequences("valid", n_valid=200)
    gt, names = gt[:args.chunks], names[:args.chunks]
    body = Body(device="cpu")
    model = load_model(KX123, device=args.device)
    skeleton = body.skeleton.to(args.device)
    all_gt, _ = sequences("valid", n_valid=200)
    inv_var = velocity_precision(gt_joints(all_gt, body), order=2)
    out = args.out.expanduser()
    out.mkdir(parents=True, exist_ok=True)
    report_file = out / "report.json"
    for mm in args.levels:
        sigma = mm / 1000
        for c in args.weights:
            file = out / f"valid_{mm}mm_c{c:g}.pt"
            if file.is_file():
                print(f"  there: {file}", flush=True)
                continue
            torch.manual_seed(args.seed)  # the same noisy joints, starts and exploring noise for every c
            noisy = noisy_joints(gt_joints(gt, body), sigma)
            parts, stats, start = [], {}, time.time()
            for lo in range(0, len(gt), args.chunks_per_batch):
                parts.append(anneal_chunks(model, skeleton, noisy[lo:lo + args.chunks_per_batch], sigma, inv_var,
                                           s=settings, stats=stats, order=2, prior_scale=c).cpu())
                print(f"  {mm} mm, c {c:g}: {min(lo + args.chunks_per_batch, len(gt))}/{len(gt)} chunks, "
                      f"{time.time() - start:.0f} s, fit {stats['fit_rms_mm'][-1]:.1f} mm", flush=True)
            seconds = time.time() - start
            tmp = file.with_suffix(".tmp")
            torch.save(dict(particles=torch.cat(parts, 1), seconds=seconds, names=names, prior_scale=c,
                            chunks_per_batch=args.chunks_per_batch, seed=args.seed), tmp)
            tmp.rename(file)
            report = json.loads(report_file.read_text()) if report_file.is_file() else {}
            report[f"{mm}mm_c{c:g}"] = dict(seconds=seconds, prior_scale=c, chunks=len(gt))
            report_file.write_text(json.dumps(report, indent=1))
    print("written", out)


def evaluate(args) -> None:
    own = joints_of(load_model(KX123))
    gt, _ = sequences("valid", n_valid=200)
    gt = gt[:args.chunks]
    body = Body(device="cpu")
    out = args.out.expanduser()

    def errors(file):
        particles = torch.load(file, weights_only=True)["particles"]
        pred = to_body(particles[0].double(), own).view(-1, gt.shape[1], 21, 3, 3)[:len(gt)].float()
        m = metrics(pred, gt, noisy, body)
        return {key: m[key].mean(1) for key in ("mpjpe", "mpvpe")}

    def difference(a, b):
        return "  ".join(f"{key} {p['mean']:+.2f} [{p['lo']:+.2f}, {p['hi']:+.2f}] {p['a_better']:.0%}"
                         for key in ("mpjpe", "mpvpe") for p in [paired(table[a][key], table[b][key])])

    holds = {1: [], 2: []}
    for mm in args.levels:
        noisy = noisy_joints(gt_joints(gt, body), mm / 1000)
        print(f"== validation, {len(gt)} chunks, {mm} mm, no filter; MPJPE / MPVPE (mm) ==")
        rows = {"A no prior": DATA / "smc_noprior" / f"valid_{mm}mm.pt",
                f"B c={SDS_C:g}": DATA / "smc_sds_weight" / f"valid_{mm}mm_c{SDS_C:g}.pt",
                "D stored": DATA / "smc_kx123_p1_e1" / f"valid_{mm}mm.pt"}
        for file in sorted(out.glob(f"valid_{mm}mm_c*.pt"), key=lambda f: -float(f.stem.split("_c")[1])):
            rows[f"D c={file.stem.split('_c')[1]}"] = file
        table = {label: errors(file) for label, file in rows.items() if file.is_file()}
        for label, e in table.items():
            print(f"  {label:16s} {e['mpjpe'].mean():6.2f} / {e['mpvpe'].mean():6.2f}")
        grid = [label for label in table if label.startswith("D c=")]
        if not grid:
            continue
        best = min(grid, key=lambda k: table[k]["mpjpe"].mean())
        edge = {"D c=0.03": "0.015 and 0.008", "D c=2": "4 and 8"}.get(best)
        print(f"  c* = {best}" + (f"  (the edge of the grid: add {edge})" if edge else ""))
        for a, b in [("D c=1", "D stored"), (best, "D c=1"), (best, f"B c={SDS_C:g}"), (best, "A no prior")]:
            if a in table and b in table and a != b:
                print(f"  {a} - {b}: {difference(a, b)}")
        if "D c=1" in table:
            p = paired(table[best]["mpjpe"], table["D c=1"]["mpjpe"])
            holds[1].append(best != "D c=1" and p["mean"] < 0 and p["hi"] < 0)
        if f"B c={SDS_C:g}" in table:
            holds[2].append(paired(table[best]["mpjpe"], table[f"B c={SDS_C:g}"]["mpjpe"])["mean"] <= 0)
    for rule, text in ((1, "the balance is a lever of the anneal"),
                       (2, "the tuned anneal is level with or ahead of tuned SDS")):
        if len(holds[rule]) == len(args.levels):
            print(f"rule {rule} ({text}, both levels): {'holds' if all(holds[rule]) else 'fails'}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", type=float, nargs="+")
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--levels", type=int, nargs="+", default=[100, 40])
    parser.add_argument("--chunks", type=int, default=200)
    parser.add_argument("--chunks-per-batch", type=int, default=10)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=0)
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
