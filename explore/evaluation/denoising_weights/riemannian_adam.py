"""Does RSGM's score distillation in denoising gain from a Riemannian optimizer? VALIDATION sequences only.

The best trials of rsgm_rdw_weights_{40,100}mm (fact_RDW s10, their <name>.json in the Optuna folder) with one change:
the optimizer of the pose, Adam per coordinate of the axis-angle (the study's) replaced by SO3Adam
(hp.models.dflow.SO3Adam, PoseD-Flow's RiemannianAdam: steps R <- R exp(-lr m / (sqrt(v) + eps)), one second moment per
joint). Everything else (times, weights, steps, seeds, the 200 chunks and their noise) is the study's.

The lr does not carry over: Adam moves every coordinate by about lr per step, a joint by up to sqrt(3) lr; SO3Adam
moves a joint by about lr / sqrt(2). Equal first steps need lr_R = sqrt(6) lr_A. A grid of 3 values per noise level,
lr_R = f sqrt(6) lr_A with f in --factors (default 0.5, 1, 2): 6 runs of one setting each.

Compared per chunk (95% bootstrap over chunks) with the study's own RSGM run (smooth_edge/<name>.pt, Adam), all with
the filter of the RSGM rows (Gaussian, sigma 2 frames). Rule, written before the run: SO3Adam is worth a test row if
its best factor at a noise level is better than Adam by more than 0.3 mm MPJPE or 0.5 mm MPVPE there (the rule of the
2026-12-17 ideas); otherwise Adam stays. Run from the root (cuda: about 30-90 minutes):

    PYTHONPATH=src python explore/evaluation/denoising_weights/riemannian_adam.py --device cuda:0 \\
        --out ~/data/experiments/denoising/riemannian_adam
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import roma
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
from tune_denoising import BATCH, STUDY_DIR, spec_of  # noqa: E402

from hp.evaluation.denoising import Body, build, gt_joints, metrics, noisy_joints, run, sequences  # noqa: E402
from hp.evaluation.denoising_results import paired  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from robust_filter import apply  # noqa: E402
from smooth_edge import settings_of  # noqa: E402

DATA = Path("~/data/experiments/denoising").expanduser()
FILTER = ("gauss", 2.0)  # the filter of the RSGM rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--factors", type=float, nargs="+", default=[0.5, 1.0, 2.0],
                        help="lr of SO3Adam = factor * sqrt(6) * the study's lr")
    parser.add_argument("--sigmas", type=int, nargs="+", default=[40, 100], help="mm")
    parser.add_argument("--sequences", type=int, default=200, help="the first n chunks (fewer: a smoke test)")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    body_run, body = Body(device=args.device), Body(device="cpu")
    gt = sequences("valid", n_valid=200)[0][:args.sequences]
    report = {}

    def errors(pred, noisy):
        smooth = roma.rotvec_to_rotmat(apply(roma.rotmat_to_rotvec(pred.double()), FILTER)[0])
        m = metrics(smooth.float(), gt, noisy, body)
        return {k: m[k].mean(1) for k in ("mpjpe", "mpvpe")}  # per chunk [N]

    for mm in args.sigmas:
        name = f"rsgm_rdw_weights_{mm}mm"
        best = json.loads((Path(STUDY_DIR).expanduser() / f"{name}.json").read_text())
        config, study = best["config"], settings_of(best)
        noisy = noisy_joints(gt_joints(gt, body), config["sigma"])
        model = build(spec_of(config["model"]), args.device)
        adam = errors(torch.load(DATA / f"smooth_edge/{name}.pt", weights_only=True)[:len(gt)], noisy)
        for factor in args.factors:
            settings = {**study, "optimizer": "riemannian", "lr": factor * math.sqrt(6) * study["lr"]}
            start = time.perf_counter()
            pred = run(model, gt, noisy, config["sigma"], body_run, config["method"], BATCH, seed=0, progress=False,
                       **settings)
            minutes = (time.perf_counter() - start) / 60
            torch.save(pred.half(), out / f"so3adam_f{factor:g}_{mm}mm.pt")
            mine = errors(pred, noisy)
            report[f"f{factor:g}_{mm}mm"] = entry = dict(
                settings=settings, minutes=minutes, sequences=len(gt),
                rows={r: {k: float(v.mean()) for k, v in e.items()} for r, e in (("so3adam", mine), ("adam", adam))},
                paired={k: paired(mine[k], adam[k]) for k in mine})
            print(f"== {mm} mm, SO3Adam lr {settings['lr']:.4f} (factor {factor:g}; validation, {len(gt)} chunks, "
                  f"{minutes:.1f} min) ==")
            for r, e in entry["rows"].items():
                print(f"  {r:8s} MPJPE {e['mpjpe']:6.2f}  MPVPE {e['mpvpe']:6.2f}")
            print("  so3adam - adam " + "  ".join(f"{k} {p['mean']:+.2f} [{p['lo']:+.2f}, {p['hi']:+.2f}]"
                                                  for k, p in entry["paired"].items()), flush=True)
            (out / "riemannian_adam.json").write_text(json.dumps(dict(args=vars(args), report=report), indent=1))
    print("written", out / "riemannian_adam.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
