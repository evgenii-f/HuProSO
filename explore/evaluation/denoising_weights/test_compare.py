"""The TEST rows of the weights phase (docs/experiments/2026-11-16_motion_denoising_rsgm_vs_dposer.md, section
2026-12-06), compared over the same 190 HumanEva chunks: MPJPE / MPVPE (mm) of each row, and paired differences of
RSGM with tuned weights against the other rows (mean, 95% bootstrap interval over the chunks, share of chunks where
the RSGM row is better; hp.evaluation.denoising_results.paired). Reads the cached predictions only, runs nothing:

    PYTHONPATH=src python explore/evaluation/denoising_weights/test_compare.py
"""
import json
from pathlib import Path

import torch

from hp.evaluation.denoising_results import paired

DATA = Path("~/data/experiments").expanduser()
ROWS = {
    "RSGM fact_RDW s10, tuned weights": DATA / "denoising/tuned_weights_test/RSGM_fact_RDW_s10_tuned_weights",
    "DPoser, tuned weights": DATA / "denoising/tuned_weights_test/DPoser_tuned_weights",
    "RSGM fact_RDW s10, ours": DATA / "noise_expert/denoising_ws2/s10",
    "RSGM cascade kx123, ours": DATA / "noise_expert/denoising_ws2/kx123",
    "RSGM 1536x6, ours": DATA / "denoising/cache/RSGM_1536x6:_their_c10,_DPoser_method",
    "DPoser, tuned": DATA / "denoising/cache/DPoser:_their_full,_DPoser_method,_tuned",
    "PoseD-Flow, their checkpoint": DATA / "denoising/cache/PoseD-Flow:_their_checkpoint",
}
REFERENCE = "RSGM fact_RDW s10, tuned weights"
AGAINST = ["DPoser, tuned weights", "RSGM fact_RDW s10, ours", "DPoser, tuned"]


def load(folder: Path, mm: int):
    file = folder / f"test_{mm}mm.pt"
    if not file.exists():
        return None, None
    d = torch.load(file, weights_only=True)
    key = json.loads(d["key"]) if isinstance(d["key"], str) else d["key"]
    return {m: d["metrics"][m].double().mean(1).numpy() for m in ("mpjpe", "mpvpe")}, key["names"]


def main() -> int:
    for mm in (40, 100):
        rows = {label: load(folder, mm) for label, folder in ROWS.items()}
        names = rows[REFERENCE][1]
        print(f"\ntest, {mm} mm, MPJPE / MPVPE (mm)")
        for label, (m, n) in rows.items():
            if m is None:
                print(f"  {label:32s} missing")
                continue
            if n != names:
                raise SystemExit(f"{label}: other chunks than {REFERENCE}")
            print(f"  {label:32s} {m['mpjpe'].mean():6.2f} / {m['mpvpe'].mean():6.2f}")
        ref = rows[REFERENCE][0]
        for other in AGAINST:
            for metric in ("mpjpe", "mpvpe"):
                p = paired(ref[metric], rows[other][0][metric])
                print(f"  {REFERENCE} - {other}, {metric}: {p['mean']:+.2f} [{p['lo']:+.2f}, {p['hi']:+.2f}], "
                      f"better in {100 * p['a_better']:.0f}%")
        for metric in ("mpjpe", "mpvpe"):
            p = paired(rows["DPoser, tuned weights"][0][metric], rows["DPoser, tuned"][0][metric])
            print(f"  DPoser, tuned weights - DPoser, tuned, {metric}: {p['mean']:+.2f} [{p['lo']:+.2f}, {p['hi']:+.2f}]")
            p = paired(rows["RSGM cascade kx123, ours"][0][metric], rows["RSGM fact_RDW s10, ours"][0][metric])
            print(f"  kx123 - s10 (ours), {metric}: {p['mean']:+.2f} [{p['lo']:+.2f}, {p['hi']:+.2f}], "
                  f"better in {100 * p['a_better']:.0f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
