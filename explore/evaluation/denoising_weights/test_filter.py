"""The 100 mm rows of the tuned weights with the post-filter that validation chose for each prior. The choice was made
by robust_filter.py (rule in its docstring: another filter replaces the study's Gaussian only if it is better by more
than 0.3 mm of validation MPJPE), and is fixed here before the test:

- DPoser: huber 1.5 3.0 (28.05 against 28.81 mm with the study's Gaussian of sigma 1.5: replaced);
- RSGM fact_RDW s10: the study's Gaussian of sigma 2 (the best other filter gains 0.13 mm: kept).

At 40 mm no filter passed the rule for either prior, so those test rows stay as they are.

Input: predictions WITHOUT the filter (scripts/evaluate.py denoising ... --set ... post_smooth=0.0). Printed: the
study's filter on them (for the test it must reproduce the rows of tuned_weights_test), the chosen filter, and the
paired difference RSGM - DPoser over the chunks (95% bootstrap interval). No other filter is looked at on the test.
Run from the root (CPU, about 2 minutes):

    PYTHONPATH=src python explore/evaluation/denoising_weights/test_filter.py --split test \\
        --out ~/data/experiments/denoising/robust_filter/test_100mm.json

--split valid does the same on the validation predictions of smooth_edge.py. As of 2026-12-09 only that was run: the
test needs a new run of both rows without the filter (folder tuned_weights_test_nofilter), which was put off.
"""
import argparse
import json
import sys
from pathlib import Path

import roma
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from robust_filter import apply  # noqa: E402

from hp.evaluation.denoising import Body, gt_joints, metrics, noisy_joints, sequences  # noqa: E402
from hp.evaluation.denoising_results import paired  # noqa: E402

DATA = Path("~/data/experiments/denoising").expanduser()
SIGMA = 0.1
ROWS = {  # label: study filter, chosen filter, unfiltered predictions, the test row with the study's filter
    "RSGM": dict(study=("gauss", 2.0), chosen=("gauss", 2.0),
                 valid=DATA / "smooth_edge/rsgm_rdw_weights_100mm.pt",
                 test=DATA / "tuned_weights_test_nofilter/RSGM_fact_RDW_s10_tuned_weights_no_filter/test_100mm.pt",
                 before=DATA / "tuned_weights_test/RSGM_fact_RDW_s10_tuned_weights/test_100mm.pt"),
    "DPoser": dict(study=("gauss", 1.5), chosen=("huber", 1.5, 3.0),
                   valid=DATA / "smooth_edge_dposer/dposer_weights_100mm.pt",
                   test=DATA / "tuned_weights_test_nofilter/DPoser_tuned_weights_no_filter/test_100mm.pt",
                   before=DATA / "tuned_weights_test/DPoser_tuned_weights/test_100mm.pt"),
}


def load(file: Path, split: str, names: list) -> torch.Tensor:
    saved = torch.load(file, weights_only=True)
    if split == "valid":
        return saved.double()
    key = json.loads(saved["key"])
    if key["names"] != names or key["sigma"] != SIGMA or key["settings"].get("post_smooth", 0.0) != 0:
        raise SystemExit(f"{file}: other chunks or noise, or already filtered")
    return saved["pred"].double()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=["valid", "test"], required=True)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    gt, names = sequences(args.split, n_valid=200)
    body = Body(device="cpu")
    noisy = noisy_joints(gt_joints(gt, body), SIGMA)
    per_chunk, report = {}, {}
    print(f"{args.split}, {len(gt)} chunks, {1000 * SIGMA:.0f} mm, MPJPE / MPVPE (mm)")
    for label, row in ROWS.items():
        rv = roma.rotmat_to_rotvec(load(row[args.split], args.split, names))
        for which in ("study", "chosen"):
            if which == "chosen" and row["chosen"] == row["study"]:
                per_chunk[label, which] = per_chunk[label, "study"]
            else:
                m = metrics(roma.rotvec_to_rotmat(apply(rv, row[which])[0]), gt, noisy, body)
                per_chunk[label, which] = {k: m[k].mean(1) for k in ("mpjpe", "mpvpe")}
            mean = {k: float(v.mean()) for k, v in per_chunk[label, which].items()}
            report[f"{label} {which}"] = dict(filter=row[which], **mean)
            print(f"  {label:7s} {which:7s} {' '.join(map(str, row[which])):15s} "
                  f"{mean['mpjpe']:6.2f} / {mean['mpvpe']:6.2f}")
        if args.split == "test":
            m = torch.load(row["before"], weights_only=True)["metrics"]
            print(f"  {label:7s} test row of tuned_weights_test  {float(m['mpjpe'].mean()):6.2f} / "
                  f"{float(m['mpvpe'].mean()):6.2f} (the study row above must agree)")
    for which in ("study", "chosen"):
        for metric in ("mpjpe", "mpvpe"):
            p = paired(per_chunk["RSGM", which][metric], per_chunk["DPoser", which][metric])
            report[f"RSGM - DPoser, {which}, {metric}"] = {k: float(v) for k, v in p.items()}
            print(f"  RSGM - DPoser, {which} filters, {metric}: {p['mean']:+.2f} [{p['lo']:+.2f}, {p['hi']:+.2f}], "
                  f"RSGM better in {100 * p['a_better']:.0f}%")
    if args.out:
        out = Path(args.out).expanduser()
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(dict(split=args.split, sigma=SIGMA, report=report), indent=1))
        print("written", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
