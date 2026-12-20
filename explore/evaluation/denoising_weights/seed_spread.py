"""How much of the error of the tuned RSGM denoising is the randomness of the optimization (the SDS noise and the
start), and does averaging runs with different seeds help (a step from a MAP-like towards a posterior-mean estimate)?
VALIDATION sequences only.

The best trials of rsgm_rdw_weights_{40,100}mm (their <name>.json in the Optuna folder) run without the filter on
the first --sequences validation chunks, once per seed (run()'s seed; 0 is the study's own draw). Then, after the
study's filter (sigma 2, window 3): MPJPE / MPVPE of every seed, the mean distance between the seeds' joints, and the
error of the average of the first K seeds (per joint the rotation closest to the mean rotation matrix), filtered after
averaging. Run from the root:

    PYTHONPATH=src python explore/evaluation/denoising_weights/seed_spread.py --device mps --sequences 40 \\
        --seeds 0 1000 2000 3000 --out ~/data/experiments/denoising/seed_spread
"""
import argparse
import json
import sys
import time
from itertools import combinations
from pathlib import Path

import roma
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
from tune_denoising import BATCH, STUDY_DIR, spec_of  # noqa: E402

from hp.evaluation.denoising import Body, build, gt_joints, metrics, noisy_joints, run, sequences  # noqa: E402
from hp.models.motion_denoising import smooth_poses  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from smooth_edge import settings_of  # noqa: E402

STUDIES = ("rsgm_rdw_weights_40mm", "rsgm_rdw_weights_100mm")


def summary(pred, gt, noisy, body):
    m = metrics(smooth_poses(pred, 2.0, 3), gt, noisy, body)
    return {"mpjpe": float(m["mpjpe"].mean()), "mpvpe": float(m["mpvpe"].mean())}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--studies", nargs="+", default=list(STUDIES))
    parser.add_argument("--sequences", type=int, default=40)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1000, 2000, 3000])
    parser.add_argument("--device", default="mps")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    body_run, body = Body(device=args.device), Body(device="cpu")
    report = {}
    for name in args.studies:
        best = json.loads((Path(STUDY_DIR).expanduser() / f"{name}.json").read_text())
        config, settings = best["config"], settings_of(best)
        gt, _ = sequences("valid", n_valid=200)
        gt = gt[:args.sequences]
        noisy = noisy_joints(gt_joints(gt, body), config["sigma"])
        model = build(spec_of(config["model"]), args.device)
        preds = []
        for seed in args.seeds:
            start = time.perf_counter()
            pred = run(model, gt, noisy, config["sigma"], body_run, config["method"], BATCH, seed=seed,
                       progress=False, **settings)
            preds.append(pred.double())
            print(f"{name} seed {seed}: {(time.perf_counter() - start) / 60:.1f} min, "
                  f"{summary(pred, gt, noisy, body)}", flush=True)
        torch.save(torch.stack(preds).half(), out / f"{name}.pt")
        seeds = [summary(p, gt, noisy, body) for p in preds]
        joints = [body(smooth_poses(p, 2.0, 3).flatten(0, 1))[1] for p in preds]
        spread = [float((joints[a] - joints[b]).norm(dim=-1).mean() * 1000) for a, b in combinations(range(len(preds)), 2)]
        averaged = {}
        for k in range(1, len(preds) + 1):
            mean = roma.special_procrustes(torch.stack(preds[:k]).mean(0))
            averaged[k] = summary(mean, gt, noisy, body)
        report[name] = dict(seeds=dict(zip(args.seeds, seeds)), spread_mm=spread, averaged=averaged)
        print(f"== {name} (validation, {len(gt)} chunks, filtered) ==")
        for s, v in zip(args.seeds, seeds):
            print(f"  seed {s:5d}: MPJPE {v['mpjpe']:6.2f}  MPVPE {v['mpvpe']:6.2f}")
        print(f"  joints between seeds: {sum(spread) / len(spread):.2f} mm (pairs {[round(x, 2) for x in spread]})")
        for k, v in averaged.items():
            print(f"  average of {k} seeds: MPJPE {v['mpjpe']:6.2f}  MPVPE {v['mpvpe']:6.2f}")
        (out / "seed_spread.json").write_text(json.dumps(dict(args=vars(args), report=report), indent=1))
    print("written", out / "seed_spread.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
