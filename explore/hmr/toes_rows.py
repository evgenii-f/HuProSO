"""The toes at rest in the SDS and D-Flow rows of our 19-joint priors (scripts/evaluate_hmr.py --toes-at-rest),
against the same row with free toes: paired over the images, each image's error averaged over the seeds (one start
per seed).

Rule, set before the runs, as for the anneal (docs/experiments/2026-12-08_hmr_ehf.md, "The joints the prior does
not have, held at rest"): on 3DPW validation (330 images, seeds 0-2) the change passes if the upper end of the 95%
bootstrap interval of toes minus free, PA-MPJPE, is below +1 mm ("not worse"; validation has no keypoints of the
feet). Only a row that passes is run on EHF, once. `check` exits with 1 when the rule fails, so a launch chain stops
there; `compare` only prints.

    python explore/hmr/toes_rows.py check v3_sds_kx123_ctl v3_sds_kx123_toes --folder ~/data/experiments/hmr/valid3dpw
    python explore/hmr/toes_rows.py check v3_sds_kx123_ctl v3_sds_kx123_toes --folder ~/hmr_toes/valid3dpw --free-folder ~/data/experiments/hmr/valid3dpw
    python explore/hmr/toes_rows.py compare rsgm_kx123 rsgm_kx123_toes

--folder holds both rows; --free-folder, if given, holds the row with free toes instead.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from anneal_ehf import interval  # noqa: E402
from hp.hmr.results import load_row  # noqa: E402
from hp.models.posedflow import TOES  # noqa: E402

BOUND = 1.0  # mm, upper end of the interval of toes minus free, PA-MPJPE


def toes_turn(row) -> str:
    """Mean turn of the two toe joints from rest over seeds and images, degrees, and the share above 30 degrees."""
    pose = row.fits["body_pose"].reshape(*row.fits["body_pose"].shape[:2], 21, 3)[..., list(TOES), :]
    degrees = np.degrees(pose.norm(dim=-1).double().numpy())
    return f"{degrees.mean():5.1f} deg ({100 * (degrees > 30).mean():4.1f}% above 30)"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=["check", "compare"])
    parser.add_argument("free", help="result name of the row with free toes")
    parser.add_argument("toes", help="result name of the same row with --toes-at-rest")
    parser.add_argument("--folder", default="~/data/experiments/hmr")
    parser.add_argument("--free-folder", help="the folder of the row with free toes (default: --folder)")
    args = parser.parse_args()
    free, toes = load_row(args.free_folder or args.folder, [args.free]), load_row(args.folder, [args.toes])
    if free.images != toes.images or free.seeds != toes.seeds:
        raise ValueError(f"{args.free} and {args.toes} differ in images or seeds")
    print(f"{args.toes} - {args.free}: {len(free.images)} images, seeds {free.seeds}; one start, mean over seeds, mm")
    for metric in ("pa_mpjpe", "pa_mpvpe", "mpjpe"):
        if metric in free.metrics:
            a, b = free.metrics[metric].mean(0), toes.metrics[metric].mean(0)
            print(f"  {metric:9s} {a.mean():7.2f} -> {b.mean():7.2f}   {interval(b - a)}")
    print(f"  toes turn: free {toes_turn(free)}, at rest {toes_turn(toes)}")
    if args.mode == "check":
        difference = toes.metrics["pa_mpjpe"].mean(0) - free.metrics["pa_mpjpe"].mean(0)
        draws = np.random.default_rng(0).integers(0, len(difference), (10000, len(difference)))
        high = np.percentile(difference[draws].mean(1), 97.5)
        passed = high < BOUND
        print(f"  rule: upper end {high:+.2f} mm {'<' if passed else '>='} +{BOUND:.0f} mm -> "
              f"{'passes, EHF next' if passed else 'fails, no EHF run'}")
        sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
