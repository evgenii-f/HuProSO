"""Summarize the completed runs and print validation tables from the repository root.

    PYTHONPATH=src python -m explore.evaluation.joint_fm_summary --out docs/experiments/2026-12-26_joint_fm_score.json

Use --pilot-only while the 1536 x 6 models are training.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from explore.training.joint_fm_score import ROOT, SEEDS
from explore.training.joint_fm_full import FULL


def read(path):
    return json.loads(path.read_text())


def summarize(folder):
    generations = [read(folder / f"generation_{seed}.json") for seed in SEEDS]
    motions = [read(folder / f"motion_{seed}.json") for seed in SEEDS]
    assert all(m["sequences"] == motions[0]["sequences"] for m in motions)
    assert len(motions[0]["sequences"]) == 20
    out = {}
    for label in generations[0]["20"]:
        row = {}
        for n in ("10", "20", "50", "100"):
            values = [g[n][label] for g in generations]
            assert all(len(item["fid"]) == len(item["apd_cm"]) == 10 and len(item["w_deg"]) == 2 for item in values)
            row[n] = {k: [float(np.mean(item[k])) for item in values] for k in values[0]}
        if label in motions[0]["mpjpe_mm"]:
            row["mpjpe_mm"] = [float(np.mean(m["mpjpe_mm"][label])) for m in motions]
        out[label] = row
    return out


def tables(data):
    for name, results in data.items():
        print(name)
        for label, row in results["validation"].items():
            print(
                "|",
                label,
                "|",
                " | ".join(
                    " / ".join(
                        f"{np.mean(row[n][k]):.{digits}f}" for k, digits in [("fid", 5), ("apd_cm", 2), ("w_deg", 2)]
                    )
                    for n in ("10", "20", "50", "100")
                ),
                "|",
                f"{np.mean(row['mpjpe_mm']):.2f}" if "mpjpe_mm" in row else "—",
                "|",
            )
        for label in ("joint", "joint_sde"):
            a, b = ("sfm", "joint") if label == "joint" else ("joint", "joint_sde")
            for metric in ("fid", "w_deg", "apd_cm"):
                delta = np.subtract(results["validation"][b]["20"][metric], results["validation"][a]["20"][metric])
                print(b, "minus", a, metric, delta, delta.mean())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--full-root", type=Path, default=FULL)
    parser.add_argument("--pilot-only", action="store_true")
    args = parser.parse_args()
    data = dict(
        pilot=dict(
            training_seeds=SEEDS,
            validation=summarize(ROOT),
            validation_losses={seed: read(ROOT / f"{seed}.json") for seed in SEEDS},
        )
    )
    if not args.pilot_only:
        history = read(args.full_root / "history.json")
        assert history[-1]["step"] == 30000
        data["full"] = dict(
            training_seeds=[10],
            sampling_repeats=SEEDS,
            validation=summarize(args.full_root),
            loss_order=["sfm_velocity", "joint_velocity", "joint_scaled_score"],
            history=history,
        )
    tables(data)
    if args.out:
        with args.out.open("x") as f:
            json.dump(data, f, indent=2, allow_nan=False)
            f.write("\n")
