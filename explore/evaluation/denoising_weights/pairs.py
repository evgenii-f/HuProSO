"""Do the joint pairs (inputs "local+pairs", l = 1) help RSGM's denoising at the tuned settings? VALIDATION only.

The pairs were closed on 2026-11-25 at older denoising settings (architecture report, section 22). Here every model
runs the best trial of rsgm_rdw_weights_{40,100}mm (tuned for fact_RDW s10, Adam, the Optuna folder's <name>.json)
unchanged, on its 200 validation chunks and their noise, with the filter of the RSGM rows (Gaussian, sigma 2 frames):

  control s10   factorial/rsgm_posedflow_fact_RDW_s10 (the study's own model, run again like the others)
  control s11   factorial/rsgm_posedflow_fact_RDW_s11
  pairs s10     pairs/rsgm_posedflow_fact_RDW_s10
  pairs s11     pairs/rsgm_posedflow_fact_RDW_s11

Paired per chunk (95% bootstrap over chunks), pairs minus the control of the same seed. Rule, written before the run
(docs/experiments/2026-11-14_score_network_architectures.md, the re-check of 2026-12-19): the pairs help denoising if
at a noise level they are better than the control by more than 0.3 mm MPJPE or 0.5 mm MPVPE in both seeds. The
settings are tuned for s10, which favours the controls. Run from the root (cuda: about 30 minutes):

    PYTHONPATH=src python explore/evaluation/denoising_weights/pairs.py --device cuda:0 \\
        --out ~/data/experiments/denoising/pairs_recheck
"""
import argparse
import json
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

EXP = "~/data/experiments"
FILTER = ("gauss", 2.0)  # the filter of the RSGM rows
MODELS = {f"{kind}_s{seed}": f"{EXP}/{folder}/rsgm_posedflow_fact_RDW_s{seed}/run_0001"
          for kind, folder in (("control", "factorial"), ("pairs", "pairs")) for seed in (10, 11)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sigmas", type=int, nargs="+", default=[40, 100], help="mm")
    parser.add_argument("--sequences", type=int, default=200, help="the first n chunks (fewer: a smoke test)")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    missing = [p for p in MODELS.values() if not (Path(p).expanduser() / "weights_ema.pt").exists()]
    if missing:
        raise SystemExit(f"not on this host: {missing}")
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
        config, settings = best["config"], settings_of(best)
        noisy = noisy_joints(gt_joints(gt, body), config["sigma"])
        rows = {}
        for label, path in MODELS.items():
            file = out / f"{label}_{mm}mm.pt"
            if file.exists():
                pred, minutes = torch.load(file, weights_only=True), 0.0
            else:
                model = build(spec_of(path), args.device)
                start = time.perf_counter()
                pred = run(model, gt, noisy, config["sigma"], body_run, config["method"], BATCH, seed=0,
                           progress=False, **settings)
                minutes = (time.perf_counter() - start) / 60
                torch.save(pred.half(), file)
            rows[label] = errors(pred.float(), noisy)
            print(f"{mm} mm {label}: MPJPE {float(rows[label]['mpjpe'].mean()):.2f} MPVPE "
                  f"{float(rows[label]['mpvpe'].mean()):.2f} ({minutes:.1f} min)", flush=True)
        entry = report[f"{mm}mm"] = dict(
            settings=settings, sequences=len(gt),
            rows={r: {k: float(v.mean()) for k, v in e.items()} for r, e in rows.items()},
            paired={f"s{s}": {k: paired(rows[f"pairs_s{s}"][k], rows[f"control_s{s}"][k]) for k in ("mpjpe", "mpvpe")}
                    for s in (10, 11)})
        for s, p in entry["paired"].items():
            print(f"== {mm} mm, pairs - control, {s} (validation, {len(gt)} chunks): " + "  ".join(
                f"{k} {v['mean']:+.2f} [{v['lo']:+.2f}, {v['hi']:+.2f}]" for k, v in p.items()), flush=True)
        (out / "pairs.json").write_text(json.dumps(dict(args=vars(args), models=MODELS, report=report), indent=1))
    print("written", out / "pairs.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
