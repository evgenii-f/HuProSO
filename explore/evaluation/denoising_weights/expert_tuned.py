"""Stage 0 of the band search for denoising: does the noise-expert cascade kx123 (experts below t 0.06, its E3 on
t 0.02-0.06 covers both SDS windows) change the tuned RSGM denoising? VALIDATION sequences only.

The best trials of rsgm_rdw_weights_{40,100}mm (their <name>.json in the Optuna folder) run with s10 (the study's
model) and with kx123 in its place, the same settings, seed and noise, on the first --sequences validation chunks;
then the study's filter (sigma 2, window 3). Paired kx123 - s10 per chunk, 95% bootstrap over chunks. The rule written
before the run: a band expert is worth a grid of its own only if kx123 gains at least 0.2 mm MPVPE or 0.1 mm MPJPE at
one noise level (the gate of stage 1: 0.3 mm MPJPE or 0.5 mm MPVPE). kx123 needs src/hp/models/band.py of the branch
experimental/noise-expert. Run from the root:

    PYTHONPATH=src python explore/evaluation/denoising_weights/expert_tuned.py --device mps \\
        --out ~/data/experiments/denoising/expert_tuned
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
from tune_denoising import BATCH, STUDY_DIR, spec_of  # noqa: E402

from hp.evaluation.denoising import Body, build, gt_joints, metrics, noisy_joints, run, sequences  # noqa: E402
from hp.evaluation.denoising_results import paired  # noqa: E402
from hp.models.motion_denoising import smooth_poses  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from smooth_edge import settings_of  # noqa: E402

STUDIES = ("rsgm_rdw_weights_40mm", "rsgm_rdw_weights_100mm")
EXPERT = "~/data/experiments/noise_expert/band/kx123"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--studies", nargs="+", default=list(STUDIES))
    parser.add_argument("--expert", default=EXPERT)
    parser.add_argument("--sequences", type=int, default=200)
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
        rows = {}
        for label, model in (("s10", config["model"]), ("kx123", args.expert)):
            start = time.perf_counter()
            pred = run(build(spec_of(model), args.device), gt, noisy, config["sigma"], body_run, config["method"],
                       BATCH, seed=0, progress=False, **settings)
            torch.save(pred.half(), out / f"{name}_{label}.pt")
            m = metrics(smooth_poses(pred, 2.0, 3), gt, noisy, body)
            rows[label] = {k: m[k].mean(1) for k in ("mpjpe", "mpvpe")}  # per chunk [N]
            print(f"{name} {label}: {(time.perf_counter() - start) / 60:.1f} min, MPJPE {rows[label]['mpjpe'].mean():.2f}"
                  f"  MPVPE {rows[label]['mpvpe'].mean():.2f}", flush=True)
        report[name] = {
            "sigma": config["sigma"], "sequences": len(gt), "study_value": best["value"],
            "rows": {label: {k: float(v.mean()) for k, v in r.items()} for label, r in rows.items()},
            "paired_kx123_minus_s10": {k: paired(rows["kx123"][k], rows["s10"][k]) for k in ("mpjpe", "mpvpe")},
        }
        for k, p in report[name]["paired_kx123_minus_s10"].items():
            print(f"  {k} kx123 - s10: {p['mean']:+.2f} [{p['lo']:+.2f}, {p['hi']:+.2f}], kx123 better on "
                  f"{100 * p['a_better']:.0f}% of chunks", flush=True)
        (out / "expert_tuned.json").write_text(json.dumps(dict(args=vars(args), report=report), indent=1))
    print("written", out / "expert_tuned.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
