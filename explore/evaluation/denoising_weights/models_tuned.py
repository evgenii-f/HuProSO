"""Models compared at the tuned denoising settings of s10, paired per chunk. VALIDATION only.

Every model runs the best trial of rsgm_rdw_weights_{40,100}mm (tuned for fact_RDW s10, Adam, the Optuna folder's
<name>.json) unchanged, on its 200 validation chunks and their noise, with the filter of the RSGM rows (Gaussian,
sigma 2 frames), as explore/evaluation/denoising_weights/pairs.py does for the pairs. --models label=folder (a run
or a model folder with weights_ema.pt); --pairs new=control: the differences reported (95% bootstrap over chunks).
--wait: minutes to wait for a model folder that is still being written (a training of the same chain on another
GPU). The rule of a comparison lives in the script that calls this one (e.g. explore/evaluation/rsgm_optimizers/
edm2.py on experimental/rsgm-optimizers). Run from the root (cuda: about 20 minutes per model for both levels):

    PYTHONPATH=src python explore/evaluation/denoising_weights/models_tuned.py --device cuda:0 \\
        --models control_s10=~/data/experiments/factorial/rsgm_posedflow_fact_RDW_s10/run_0001 E_s10=<folder> \\
        --pairs E_s10=control_s10 --out ~/data/experiments/denoising/edm2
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

FILTER = ("gauss", 2.0)  # the filter of the RSGM rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", required=True, help="label=folder")
    parser.add_argument("--pairs", nargs="*", default=[], help="new=control")
    parser.add_argument("--sigmas", type=int, nargs="+", default=[40, 100], help="mm")
    parser.add_argument("--sequences", type=int, default=200, help="the first n chunks (fewer: a smoke test)")
    parser.add_argument("--wait", type=float, default=0.0, help="minutes to wait for a missing model folder")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    models = dict(m.split("=", 1) for m in args.models)
    pairs = [tuple(p.split("=", 1)) for p in args.pairs]
    body_run, body = Body(device=args.device), Body(device="cpu")
    gt = sequences("valid", n_valid=200)[0][:args.sequences]
    report = {}

    def errors(pred, noisy):
        smooth = roma.rotvec_to_rotmat(apply(roma.rotmat_to_rotvec(pred.double()), FILTER)[0])
        m = metrics(smooth.float(), gt, noisy, body)
        return {k: m[k].mean(1) for k in ("mpjpe", "mpvpe")}  # per chunk [N]

    def ready(path):
        deadline = time.time() + 60 * args.wait
        while not (Path(path).expanduser() / "weights_ema.pt").exists():
            if time.time() > deadline:
                raise SystemExit(f"not there: {path}")
            time.sleep(60)
        return path

    for mm in args.sigmas:
        name = f"rsgm_rdw_weights_{mm}mm"
        best = json.loads((Path(STUDY_DIR).expanduser() / f"{name}.json").read_text())
        config, settings = best["config"], settings_of(best)
        noisy = noisy_joints(gt_joints(gt, body), config["sigma"])
        rows = {}
        for label, path in models.items():
            file = out / f"{label}_{mm}mm.pt"
            if file.exists():
                pred, minutes = torch.load(file, weights_only=True), 0.0
            else:
                model = build(spec_of(ready(path)), args.device)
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
            paired={f"{a} - {b}": {k: paired(rows[a][k], rows[b][k]) for k in ("mpjpe", "mpvpe")} for a, b in pairs})
        for pair, p in entry["paired"].items():
            print(f"== {mm} mm, {pair} (validation, {len(gt)} chunks): " + "  ".join(
                f"{k} {v['mean']:+.2f} [{v['lo']:+.2f}, {v['hi']:+.2f}]" for k, v in p.items()), flush=True)
        (out / "models_tuned.json").write_text(json.dumps(dict(args=vars(args), models=models, report=report),
                                                          indent=1))
    print("written", out / "models_tuned.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
