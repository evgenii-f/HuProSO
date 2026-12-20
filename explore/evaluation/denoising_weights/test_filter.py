"""The test of the filters and of the averaging of similar frames that validation chose, for RSGM, DPoser and
PoseD-Flow at 40 and 100 mm. No model is run here: the input is the predictions WITHOUT a filter. Everything below was
fixed on 2026-12-17, before those predictions existed for the test.

Filter (robust_filter.py and filter_probes.py; rule: the best Gaussian, another filter only if it is more than 0.3 mm
of validation MPJPE better; a study's own sigma is replaced only by more than 0.3 mm too):

- RSGM fact_RDW s10: Gaussian, sigma 2, at both noise levels;
- DPoser: Gaussian, sigma 1.5, at 40 mm; Huber 1.5, sigma 3, at 100 mm;
- PoseD-Flow's checkpoint: Gaussian, sigma 1.5, at both (chosen on the first 100 validation chunks).

Averaging of similar frames before the filter (nonlocal_average of filter_probes.py, without mirrored frames): the
number of matches k with the lowest validation MPJPE: RSGM 3 at 40 mm, 2 at 100 mm; DPoser 3 and 1. For PoseD-Flow k
was not searched: it gets RSGM's 3 at 40 mm, and no averaging at 100 mm, where RSGM's 2 makes it 0.70 mm worse.

What is compared, per noise level (RSGM minus the other, paired over the chunks, MPJPE, 95% bootstrap interval):

- main rows: the filter alone at 40 mm; averaging and the filter at 100 mm, the only level where averaging passed its
  validation rule for RSGM (more than 0.3 mm MPJPE). The other variant is printed beside them as a secondary result;
- "better" is said only if the interval of the main row excludes 0; otherwise the two count as level.

The test rows of RSGM and DPoser with the studies' filters were known before (tuned_weights_test); the filter alone at
40 mm repeats them, and the "study" rows here must reproduce them. Run from the root (CPU, a few minutes):

    PYTHONPATH=src python explore/evaluation/denoising_weights/test_filter.py --split test \\
        --out ~/data/experiments/denoising/test_filter/test.json

--split valid does the same on the validation predictions (smooth_edge.py; PoseD-Flow: its cache, 100 chunks).
"""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from filter_probes import CHOSEN, H, filtered, nonlocal_average  # noqa: E402

from hp.evaluation.denoising import Body, gt_joints, metrics, noisy_joints, sequences  # noqa: E402
from hp.evaluation.denoising_results import paired  # noqa: E402

DATA = Path("~/data/experiments/denoising").expanduser()
NOFILTER, STUDY = DATA / "tuned_weights_test_nofilter", DATA / "tuned_weights_test"
POSEDFLOW = "cache/PoseD-Flow:_their_checkpoint"
ROWS = {  # study: the filter of the study; chosen: of validation; k: matches (0: none); before: the known test row
    "RSGM": dict(study={40: ("gauss", 2.0), 100: ("gauss", 2.0)}, chosen=CHOSEN["RSGM"], k={40: 3, 100: 2},
                 valid=str(DATA / "smooth_edge/rsgm_rdw_weights_{}mm.pt"),
                 test=str(NOFILTER / "RSGM_fact_RDW_s10_tuned_weights_no_filter/test_{}mm.pt"),
                 before=str(STUDY / "RSGM_fact_RDW_s10_tuned_weights/test_{}mm.pt")),
    "DPoser": dict(study={40: ("gauss", 1.5), 100: ("gauss", 1.5)}, chosen=CHOSEN["DPoser"], k={40: 3, 100: 1},
                   valid=str(DATA / "smooth_edge_dposer/dposer_weights_{}mm.pt"),
                   test=str(NOFILTER / "DPoser_tuned_weights_no_filter/test_{}mm.pt"),
                   before=str(STUDY / "DPoser_tuned_weights/test_{}mm.pt")),
    "PoseD-Flow": dict(study={40: None, 100: None}, chosen={40: ("gauss", 1.5), 100: ("gauss", 1.5)},
                       k={40: 3, 100: 0}, valid=str(DATA / POSEDFLOW / "valid_{}mm.pt"),
                       test=str(DATA / POSEDFLOW / "test_{}mm.pt"), before=str(DATA / POSEDFLOW / "test_{}mm.pt")),
}
MAIN = {40: "chosen", 100: "averaged"}
VARIANTS = ("study", "chosen", "averaged")


def load(file: str, mm: int, names: list) -> torch.Tensor:
    """Predictions [S, T, 21, 3, 3] without a filter, for the first S of the chunks `names`."""
    saved = torch.load(file, weights_only=True)
    if isinstance(saved, torch.Tensor):  # smooth_edge.py: the 200 validation chunks
        return saved.double()
    key = json.loads(saved["key"])
    if key["names"] != list(names[:len(key["names"])]) or key["sigma"] != mm / 1000:
        raise SystemExit(f"{file}: other chunks or another noise level")
    if key.get("settings", {}).get("post_smooth", 0.0) != 0:
        raise SystemExit(f"{file}: already filtered")
    return saved["pred"].double()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=["valid", "test"], required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    gt, names = sequences(args.split, n_valid=200)
    body = Body(device="cpu")
    report = {}
    for mm in (40, 100):
        noisy = noisy_joints(gt_joints(gt, body), mm / 1000)
        errors, entry = {}, {"rows": {}, "paired": {}}
        print(f"== {args.split}, {mm} mm, MPJPE / MPVPE (mm); main rows: {MAIN[mm]} ==")
        for label, row in ROWS.items():
            raw = load(row[args.split].format(mm), mm, names)
            n = len(raw)

            def score(pred):
                m = metrics(pred.float(), gt[:n], noisy[:n], body)
                return {name: m[name].mean(1) for name in ("mpjpe", "mpvpe")}  # per chunk

            chosen = filtered(raw, row["chosen"][mm])
            k, averaged = row["k"][mm], chosen
            if k:
                similar = nonlocal_average(raw, gt_joints(chosen.float(), body).double(), k, H[mm], False)[0]
                averaged = filtered(similar, row["chosen"][mm])
            study = row["study"][mm]
            poses = dict(study=raw if study is None else filtered(raw, study), chosen=chosen,
                         averaged=averaged)
            settings = dict(study=study, chosen=row["chosen"][mm], averaged=(*row["chosen"][mm], f"k={k}"))
            for variant in VARIANTS:
                errors[label, variant] = e = score(poses[variant])
                mean = {k: float(v.mean()) for k, v in e.items()}
                entry["rows"][f"{label}, {variant}"] = dict(chunks=n, filter=settings[variant], **mean)
                print(f"  {label:10s} {variant:8s} {str(settings[variant]):28s} {n:3d} chunks  "
                      f"{mean['mpjpe']:6.2f} / {mean['mpvpe']:6.2f}", flush=True)
            if args.split == "test":
                m = torch.load(row["before"].format(mm), weights_only=True)["metrics"]
                print(f"  {label:10s} known test row {float(m['mpjpe'].mean()):6.2f} / {float(m['mpvpe'].mean()):6.2f} "
                      "(the study row must agree)")
        pairs = [(("RSGM", v), (other, v)) for v in VARIANTS[1:] for other in ("DPoser", "PoseD-Flow")]
        pairs += [((label, "averaged"), (label, "chosen")) for label in ROWS]
        for a, b in pairs:
            n = min(len(errors[a]["mpjpe"]), len(errors[b]["mpjpe"]))
            p = {k: {s: float(v) for s, v in paired(errors[a][k][:n], errors[b][k][:n]).items()}
                 for k in ("mpjpe", "mpvpe")}
            name = f"{', '.join(a)} - {', '.join(b)}"
            entry["paired"][name] = p
            main_row = a[0] != b[0] and a[1] == MAIN[mm]
            print(f"  {'* ' if main_row else '  '}{name:46s} " + "  ".join(
                f"{k} {v['mean']:+.2f} [{v['lo']:+.2f}, {v['hi']:+.2f}] {100 * v['a_better']:.0f}%"
                for k, v in p.items()), flush=True)
        report[f"{mm}mm"] = entry
    out = Path(args.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(split=args.split, main=MAIN, report=report), indent=1))
    print("written", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
