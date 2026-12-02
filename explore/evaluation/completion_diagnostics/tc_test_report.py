"""The test of the t_c phase of the inpainting of RSGM fact_RDW beta 0 (resampling only above t_c, study
rsgm_inpaint_mean_apd_rdw_b0_tc): the band means of the fronts before and after it, on validation (the whole front of
all trials and the points of the rule) and on the test (the points of the rule), and the paired difference of each new
point against the point it replaced, pose by pose on the test (95% bootstrap interval over the 5000 poses).

The points before the t_c study are those of config/completion_test_points.yaml at commit 0bd6bec, after it those of
the current file. Test values from the cached metrics (~/data/experiments/completion/cache/<label>/<occl>_metrics.pt).
Run from the root:

    PYTHONPATH=src python explore/evaluation/completion_diagnostics/tc_test_report.py
"""
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import optuna
import torch
import yaml

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
from select_test_points import candidates  # noqa: E402
from tune_completion import STUDY_DIR  # noqa: E402

from hp.evaluation.fronts import hypervolume  # noqa: E402

CACHE = Path("~/data/experiments/completion/cache").expanduser()
OCC = ["left_leg", "legs", "arms", "trunk"]
BEFORE = "0bd6bec"  # the points file before the t_c study
PAIRS = [("rsgm_inpaint_mean_apd_rdw_b0_tc t34", "rsgm_inpaint_mean_apd_rdw_b0 t99"),
         ("rsgm_inpaint_mean_apd_rdw_b0_tc t33", "rsgm_inpaint_mean_apd_rdw_b0 t40"),
         ("rsgm_inpaint_mean_apd_rdw_b0_tc t10", "rsgm_inpaint_mean_apd_rdw_b0 t65")]
PREFIX = "RDW b0 factorial/rsgm_posedflow_fact_RDW_s10, "


def per_pose(label: str) -> dict:
    """Per test pose, averaged over the four occlusions: mean and best of 10 MPVPE (mm), APD (cm)."""
    folder = CACHE / re.sub(r"[ /]", "_", label)
    ms = [torch.load(folder / f"{o}_metrics.pt", weights_only=True)["plain"] for o in OCC]
    return dict(mean=np.mean([m["mpvpe"].mean(1).numpy() for m in ms], 0),
                best_of_k=np.mean([m["mpvpe"].min(1).values.numpy() for m in ms], 0),
                apd=np.mean([m["apd"].numpy() for m in ms], 0))


def averages(label: str) -> dict:
    return {k: float(v.mean()) for k, v in per_pose(label).items()}


def band(rows, metric="mean") -> float:
    ref = {"mean": 115.0, "best_of_k": 65.0}[metric]
    return ref - hypervolume(rows, metric) / 4.5


def main() -> int:
    optuna.logging.set_verbosity(optuna.logging.ERROR)
    old = yaml.safe_load(subprocess.run(["git", "show", f"{BEFORE}:config/completion_test_points.yaml"], cwd=ROOT,
                                        capture_output=True, text=True, check=True).stdout)
    new = yaml.safe_load((ROOT / "config" / "completion_test_points.yaml").read_text())
    c = candidates(Path(STUDY_DIR).expanduser())
    rdw = c["RDW b0", "inpaint"]
    fronts = {"RDW b0 inpaint, before t_c": ([p for p in rdw if not p["study"].endswith("_tc")], old["RDW b0 inpaint"]),
              "RDW b0 inpaint, with t_c": (rdw, new["RDW b0 inpaint"]),
              "DPoser, own optimization": (c["DPoser", "dposer"], new["DPoser dposer"]),
              "PoseD-Flow, D-Flow": (c["PoseD-Flow", "dflow"], new["PoseD-Flow dflow"])}
    print("band mean / band best of 10 (mm; 115 / 65 - HV / 4.5 over APD 4.0-8.5)")
    print("| front | validation, all trials | validation, points | test, points |")
    print("|---|---|---|---|")
    for name, (trials, points) in fronts.items():
        valid_points = [p["validation"] for p in points]
        test_points = [averages(p["label"]) for p in points]
        cells = [f"{band(rows):.2f} / {band(rows, 'best_of_k'):.2f}" for rows in (trials, valid_points, test_points)]
        print(f"| {name} | " + " | ".join(cells) + " |")
    rng = np.random.default_rng(0)
    print("\nnew point - replaced point, test, pose by pose (95% bootstrap interval)")
    print("| new | replaced | mean | best of 10 | APD |")
    print("|---|---|---|---|---|")
    for a, b in PAIRS:
        x, y = per_pose(PREFIX + a), per_pose(PREFIX + b)
        cells = []
        for key in ("mean", "best_of_k", "apd"):
            d = x[key] - y[key]
            boot = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
            cells.append(f"{d.mean():+.2f} [{np.percentile(boot, 2.5):+.2f}, {np.percentile(boot, 97.5):+.2f}]")
        print(f"| {a.split('_')[-1]} | {b.split('_')[-1]} | " + " | ".join(cells) + " |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
