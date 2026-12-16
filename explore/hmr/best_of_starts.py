"""Best of K starts for mesh recovery: per image, of K fits that differ only in the seed of the prior noise, keep the
one with the smallest final reprojection loss (no ground truth used in the choice); hp.hmr.results.best_of.

Rule (fixed on the 3DPW validation set, 2026-12-08, before any EHF number of it was computed): K = 3; group g uses
the seeds 3g, 3g + 1, 3g + 2; the row reports the mean and std over the groups. Applied the same way to every row.

    python explore/hmr/best_of_starts.py --dir ~/data/experiments/hmr/valid3dpw --rows v3_rsgm_rdw_s10_dflow,v3_rsgm_rdw_s10_dflow_s12 v3_posedflow,v3_posedflow_s12
    python explore/hmr/best_of_starts.py --dir ~/data/experiments/hmr --rows rsgm_rdw_s10_dflow,rsgm_rdw_s10_dflow_s3_8 posedflow,posedflow_s3_8

A row is a comma-separated list of result names (<dir>/<name>.json and .pt) whose seeds are merged.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from hp.hmr.results import K, best_of, load_row, summary  # noqa: E402


def text(numbers: dict) -> str:
    return ", ".join(f"{k} {m:.2f}" + (f" +- {s:.2f}" if n > 1 else "") for k, (m, s, n) in numbers.items())


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dir", required=True)
    parser.add_argument("--rows", nargs="+", required=True)
    args = parser.parse_args()
    for names in args.rows:
        row = load_row(args.dir, names.split(","))
        best = best_of(row, K)
        print(f"{names}: {len(best['groups'])} group(s) {best['groups']}")
        print(f"  plain {text(summary(row))}")
        print(f"  best  {text(best['summary'])}")


if __name__ == "__main__":
    main()
