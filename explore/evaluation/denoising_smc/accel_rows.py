"""Does the acceleration term of the SMC denoising help the other procedures too? VALIDATION, the first 100 chunks
(where the published rows are cached), 40 and 100 mm, nothing chosen from it.

Each procedure runs as published (steps, lr, weights, schedule), with its own velocity term (DPoser's on the vertices,
PoseD-Flow's geodesic one on the rotations) replaced by the SMC's acceleration term on the joints, with the ratio to the
data term that the exact Gaussian likelihood gives it (accel = sigma^2 W, W from the true joints of the 200 validation
chunks as anneal_denoise.py; hp.models.motion_denoising, accel). One variant per row, no tuning. Rows:

- DPoser: their full checkpoint, DPoser's method, the authors' settings;
- PoseD-Flow: their checkpoint, D-Flow, their settings;
- ours: SDS (DPoser's method) on RSGM 1536x6 c10 (rsgm_posedflow_s10), the settings of 11-21;
- kx123: SDS on the expert cascade with the settings of 11-21 (not tuned for it), as published and + accel: against
  the SMC anneal on kx123 (anneal_denoise.py --model kx123, (E, K) = (1, 1)) on one model. Rule (written before the
  runs): the anneal wins over SDS on kx123 if its paired MPJPE - that of kx123 SDS + accel is below 0 with the 95%
  interval below 0 at both levels; otherwise reported as measured.

The published rows of the first three are read from the denoising cache (on the Mac); every row + accel is paired
against its published row.

What was run (2026-12-22, Mac, a smoke, not the rows above): the full rows were dropped. The baselines run as
published, and the acceleration term with its Gauss-Newton step is part of our procedure. On the first 2 chunks at
100 mm (MPJPE / MPVPE, mm), the term at the SMC's weight stalls the first-order optimizers within their budgets:
DPoser 118.7 / 130.7 (published 33.6 / 53.0), PoseD-Flow 180.5 / 221.8 (31.9 / 50.7), SDS on kx123 99.9 / 112.4.
DPoser's method without a prior, 2 chunks: velocity term (published) 49.4 / 75.6, none 79.3 / 128.2, accel x1
116.0 / 127.1, x1 with 5 times the steps 86.0 / 96.0 (still converging), x0.1 77.5 / 87.9, x0.01 50.4 / 68.2. The
weights W span 100-7000 per joint (the spine near the fixed root is stiff); Adam does not reach the optimum that the
exact solve reaches (no prior, 200 chunks: 33.9 mm at 100 mm). Too few chunks for more than that.

Run (one row and level per call or all; workstation1, CUDA):
    PYTHONPATH=src python explore/evaluation/denoising_smc/accel_rows.py --rows dposer posedflow ours kx123 kx123_accel \\
        --levels 100 40 --device cuda:0 --out ~/data/experiments/denoising/accel_rows
Evaluate (Mac, where the published rows and the SMC runs are):
    PYTHONPATH=src python explore/evaluation/denoising_smc/accel_rows.py --evaluate \\
        --out ~/data/experiments/denoising/accel_rows
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from anneal_denoise import karcher, to_body, velocity_precision  # noqa: E402

from hp.evaluation.denoising import (Body, build, cache_path, gt_joints, metrics, noisy_joints, run,  # noqa: E402
                                     sequences)
from hp.evaluation.denoising_results import paired  # noqa: E402

CACHE = "~/data/experiments/denoising/cache"
OURS_SETTINGS = {  # the settings of 11-21 ("ours", RSGM 1536x6 c10)
    40: dict(t_max=0.05949959532179853, t_min=0.02303128890956487, sds_weight=7.7486572605596375,
             lr=0.04133605348828209, steps_per_iter=67),
    100: dict(t_max=0.05147455761154559, t_min=0.045336296162606045, sds_weight=4.381518863971957,
              lr=0.042200143285960834, steps_per_iter=133)}
DPOSER = {"run": "~/data/experiments/full/dposer_posedflow_s10/run_0001", "method": "dposer"}
POSEDFLOW = {"posedflow": "~/data/posedflow_ckpt/checkpoints/epoch-009_step-0_loss-0.0000.ckpt"}
OURS = {"run": "~/data/experiments/rsgm_posedflow_s10/run_0001", "method": "dposer"}
KX123 = {"run": "~/data/experiments/noise_expert/band/kx123", "method": "dposer"}
# name: (spec, settings per level, accel, published row: its cache label or the name of the row run here)
ROWS = {
    "dposer": (DPOSER, {}, True, "DPoser: their full, DPoser method"),
    "posedflow": (POSEDFLOW, {}, True, "PoseD-Flow: their checkpoint"),
    "ours": (OURS, OURS_SETTINGS, True, "RSGM 1536x6: their c10, DPoser method"),
    "kx123": (KX123, OURS_SETTINGS, False, None),
    "kx123_accel": (KX123, OURS_SETTINGS, True, "kx123"),
}
SMC = {"SMC s10 (32, 8)": "smc_accel", "SMC s10 (1, 1)": "smc_p1_e1", "SMC kx123 (1, 1)": "smc_kx123_p1_e1"}
N = 100


def accel_weights(mm: int) -> torch.Tensor:
    """sigma^2 W [22]: W from the true joints of the 200 validation chunks, as the SMC anneal."""
    all_gt, _ = sequences("valid", n_valid=200)
    w = velocity_precision(gt_joints(all_gt, Body(device="cpu")), order=2)
    return (w * (mm / 1000) ** 2).float()


def compute(name: str, mm: int, device: str, out: Path, n: int = N) -> None:
    spec, settings, accel, _ = ROWS[name]
    file = out / name / f"valid_{mm}mm.pt"
    if file.is_file():
        print(f"  {name} {mm} mm: done", flush=True)
        return
    gt, names = sequences("valid", n_valid=200)
    gt, names = gt[:n], names[:n]
    body = Body(device=device)
    noisy = noisy_joints(gt_joints(gt, body), mm / 1000)
    conf = dict(settings.get(mm, {}))
    if accel:
        conf["accel"] = accel_weights(mm)
    key = json.dumps(dict(spec=spec, settings=settings.get(mm, {}), accel=accel, mm=mm, names=names))
    start = time.time()
    pred = run(build(spec, device), gt, noisy, mm / 1000, body, spec.get("method", "dflow"), batch=10,
               partial=file.with_suffix(".partial"), key=key, **conf)
    file.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(key=key, pred=pred.half(), seconds=time.time() - start), file)
    file.with_suffix(".partial").unlink(missing_ok=True)
    print(f"  {name} {mm} mm: {(time.time() - start) / 60:.1f} min", flush=True)


def evaluate(out: Path, levels) -> None:
    from anneal_denoise import PRIOR
    from hp.hmr.priors import joints_of
    from hp.models.io import load_model

    gt, names = sequences("valid", n_valid=200)
    gt, names = gt[:N], names[:N]
    body = Body(device="cpu")
    own = {}
    for mm in levels:
        noisy = noisy_joints(gt_joints(gt, body), mm / 1000)
        preds = {}
        for name, (_, _, _, published) in ROWS.items():
            if published is not None and published in ROWS:
                pass
            elif published is not None:
                saved = torch.load(cache_path(CACHE, published, "valid", mm / 1000), weights_only=True)
                if json.loads(saved["key"])["names"] != names:
                    raise SystemExit(f"{published}: other chunks")
                preds[f"{name} (published)"] = saved["pred"].float()
            file = out / name / f"valid_{mm}mm.pt"
            if file.is_file():
                saved = torch.load(file, weights_only=True)
                preds[name + (" + accel" if ROWS[name][2] else " (published)")] = saved["pred"].float()
        for label, folder in SMC.items():
            file = Path("~/data/experiments/denoising").expanduser() / folder / f"valid_{mm}mm.pt"
            if file.is_file():
                saved = torch.load(file, weights_only=True)
                model = Path(saved.get("model", str(PRIOR)))
                if model not in own:
                    own[model] = joints_of(load_model(model))
                rot = karcher(saved["particles"][:, :N * gt.shape[1]].double())
                preds[label] = to_body(rot, own[model]).view(*gt.shape[:2], 21, 3, 3).float()
        errors = {}
        print(f"== validation, first {N} chunks, {mm} mm, no filter; MPJPE / MPVPE (mm) ==")
        for label, pred in preds.items():
            m = metrics(pred, gt, noisy, body)
            errors[label] = {key: m[key].mean(1) for key in ("mpjpe", "mpvpe")}
            print(f"  {label:32s} {errors[label]['mpjpe'].mean():6.2f} / {errors[label]['mpvpe'].mean():6.2f}")
        pairs = [(f"{n} + accel", f"{n} (published)") for n in ("dposer", "posedflow", "ours")]
        pairs += [("kx123_accel + accel", "kx123 (published)"), ("SMC kx123 (1, 1)", "kx123_accel + accel"),
                  ("SMC kx123 (1, 1)", "SMC s10 (1, 1)")]
        print("  paired a - b, mean [95% interval], share of chunks where a is better:")
        for a, b in pairs:
            if a in errors and b in errors:
                text = "  ".join(f"{key} {p['mean']:+.2f} [{p['lo']:+.2f}, {p['hi']:+.2f}] {p['a_better']:.0%}"
                                 for key in ("mpjpe", "mpvpe") for p in [paired(errors[a][key], errors[b][key])])
                print(f"    {a} - {b}: {text}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rows", nargs="+", choices=list(ROWS), default=list(ROWS))
    parser.add_argument("--levels", type=int, nargs="+", default=[100, 40])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", required=True)
    parser.add_argument("--chunks", type=int, default=N, help="fewer for a smoke run")
    parser.add_argument("--evaluate", action="store_true", help="evaluate what is saved (Mac)")
    args = parser.parse_args()
    out = Path(args.out).expanduser()
    if args.evaluate:
        evaluate(out, args.levels)
        return
    for mm in args.levels:
        for name in args.rows:
            compute(name, mm, args.device, out, args.chunks)


if __name__ == "__main__":
    main()
