"""Does the faster anneal code fit as the old one did? The new code (feature/hmr after 3435785) runs the same method
with fewer GPU kernels and no host syncs in the steps: KeypointBody level by level of the tree on the 25 joints the
keypoints need (human_body_prior's lbs synced with the host at each of 54 joints), rodrigues instead of
roma.rotvec_to_rotmat, the Gauss-Newton Jacobian and the residuals in one forward-mode pass, the three cuts of the line
search in one batch, solve without its error check. Rounding differs, and the anneal amplifies it: a change of 1e-6
of the keypoints already gives other SMC ancestors within 6 steps in the old code itself, so the runs cannot match bit
for bit, and the check is statistical. The EHF setting (SMC 32 -> 8, T = 0.5, MidHip in, camera frozen, 25 images
per batch) on all 330 images of the 3DPW validation set, seeds 0, 1, 2, by the old code and the new one, interleaved
on the same GPU (explore/hmr/anneal_equivalence.sh).

    PYTHONPATH=src python explore/hmr/anneal_equivalence.py ~/data/experiments/hmr/valid3dpw/anneal_equivalence

The rule, fixed before the runs: the new code counts as equivalent if the 95% bootstrap interval over the images of
the paired difference new - old (each image: the mean over the 3 seeds) lies within [-1, +1] mm for both the
PA-MPJPE of one fit (the 8 particles averaged) and that of the plain Karcher mean of the 8. An interval that holds 0
but leaves [-1, +1] is inconclusive; one that excludes 0 means the code changed the method. For scale, the same
difference between two seeds of one code is shown. Validation only; the EHF test is not run again.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "explore" / "hmr")]

from anneal_ehf import FIT, interval, mean_fit, take  # noqa: E402
from anneal_fit import VALID  # noqa: E402
from hp.hmr.body import SMPLX  # noqa: E402
from hp.hmr.ehf import load_valid, score  # noqa: E402

SEEDS = (0, 1, 2)
CODES = ("old", "new")
MARGIN = 1.0  # mm


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("folder")
    args = parser.parse_args()
    folder = Path(args.folder).expanduser()
    runs = {(code, seed): torch.load(folder / f"{code}_s{seed}.pt", map_location="cpu", weights_only=True)
            for code in CODES for seed in SEEDS}
    images = runs["old", 0]["images"]
    assert all(r["images"] == images and r["settings"] == runs["old", 0]["settings"] for r in runs.values()), \
        "the runs differ in images or settings"
    body, data = SMPLX(device="cpu"), take(load_valid(VALID), images)
    one, karcher = {}, {}  # (code, seed) -> [N] PA-MPJPE, mm
    for key, r in runs.items():
        k, n = r["particles"], len(images)
        one[key] = r["metrics"]["pa_mpjpe"].double().numpy().mean(0)
        fits = {name: r["fitted"][name].reshape(k, n, -1).float() for name in FIT}
        karcher[key] = score(body, mean_fit(fits), data)["pa_mpjpe"].double().numpy()
    print(f"3DPW validation, {len(images)} images, the EHF setting; PA-MPJPE in mm, minutes per run\n")
    print(f"{'code':6s} {'seed':>4s} {'one fit':>8s} {'Karcher':>8s} {'minutes':>8s}")
    for code in CODES:
        for seed in SEEDS:
            print(f"{code:6s} {seed:4d} {one[code, seed].mean():8.2f} {karcher[code, seed].mean():8.2f} "
                  f"{runs[code, seed]['minutes']:8.2f}")
        mean = lambda table: np.mean([table[code, s] for s in SEEDS], 0)
        print(f"{code:6s} {'all':>4s} {mean(one).mean():8.2f} {mean(karcher).mean():8.2f}")
    print("\npaired over the images, mean [95% interval], mm:")
    verdicts = []
    for label, table in (("one fit", one), ("Karcher", karcher)):
        diff = np.mean([table["new", s] - table["old", s] for s in SEEDS], 0)
        draws = np.random.default_rng(0).integers(0, len(diff), (10000, len(diff)))
        low, high = np.percentile(diff[draws].mean(1), [2.5, 97.5])
        verdicts.append("equivalent" if -MARGIN <= low and high <= MARGIN else
                        "changed" if low > 0 or high < 0 else "inconclusive")
        print(f"  {label:8s} new - old (mean of 3 seeds): {interval(diff)}  -> {verdicts[-1]}")
        for code in CODES:
            print(f"  {label:8s} {code} seed 1 - seed 0, for scale:  {interval(table[code, 1] - table[code, 0])}")
    print(f"\nrule: {'equivalent' if set(verdicts) == {'equivalent'} else 'not shown equivalent'} "
          f"(both intervals within +-{MARGIN} mm)")


if __name__ == "__main__":
    main()
