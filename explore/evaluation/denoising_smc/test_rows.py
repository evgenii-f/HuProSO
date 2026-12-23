"""TEST (HumanEva, 190 chunks, 40 and 100 mm, no filter): SMC on kx123, (E, K) = (1, 1), acceleration term with W of
validation (anneal_denoise.py --split test, run once, 2026-12-23), against the published rows on the same chunks and
noise: DPoser (their full checkpoint, DPoser's method), PoseD-Flow (their checkpoint), "ours" (SDS on RSGM 1536x6 c10,
settings of 11-21). Paired differences per chunk.

Run from the root (Mac):
    PYTHONPATH=src python explore/evaluation/denoising_smc/test_rows.py
"""
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from anneal_denoise import to_body  # noqa: E402

from hp.evaluation.denoising import Body, cache_path, gt_joints, metrics, noisy_joints, sequences  # noqa: E402
from hp.evaluation.denoising_results import paired  # noqa: E402
from hp.hmr.priors import joints_of  # noqa: E402
from hp.models.io import load_model  # noqa: E402

DATA = Path("~/data/experiments/denoising").expanduser()
CACHE = "~/data/experiments/denoising/cache"
KX123 = Path("~/data/experiments/noise_expert/band/kx123").expanduser()
PUBLISHED = {"DPoser": "DPoser: their full, DPoser method", "PoseD-Flow": "PoseD-Flow: their checkpoint",
             "ours (SDS 11-21)": "RSGM 1536x6: their c10, DPoser method"}
SMC = "SMC kx123 (1, 1)"


def main() -> None:
    own = joints_of(load_model(KX123))
    gt, names = sequences("test", n_valid=200)
    body = Body(device="cpu")
    for mm in (40, 100):
        noisy = noisy_joints(gt_joints(gt, body), mm / 1000)
        preds = {}
        particles = torch.load(DATA / "smc_kx123_p1_e1_test" / f"test_{mm}mm.pt", weights_only=True)["particles"]
        preds[SMC] = to_body(particles[0].double(), own).view(*gt.shape[:2], 21, 3, 3).float()
        for label, row in PUBLISHED.items():
            saved = torch.load(cache_path(CACHE, row, "test", mm / 1000), weights_only=True)
            if json.loads(saved["key"])["names"] != names:
                raise SystemExit(f"{row}: other chunks")
            preds[label] = saved["pred"].float()
        errors = {}
        print(f"== test, {len(gt)} HumanEva chunks, {mm} mm, no filter; MPJPE / MPVPE (mm) ==")
        for label, pred in preds.items():
            m = metrics(pred, gt, noisy, body)
            errors[label] = {key: m[key].mean(1) for key in ("mpjpe", "mpvpe")}
            print(f"  {label:20s} {errors[label]['mpjpe'].mean():6.2f} / {errors[label]['mpvpe'].mean():6.2f}")
        for label in PUBLISHED:
            text = "  ".join(f"{key} {p['mean']:+.2f} [{p['lo']:+.2f}, {p['hi']:+.2f}] {p['a_better']:.0%}"
                             for key in ("mpjpe", "mpvpe") for p in [paired(errors[SMC][key], errors[label][key])])
            print(f"  {SMC} - {label}: {text}")


if __name__ == "__main__":
    main()
