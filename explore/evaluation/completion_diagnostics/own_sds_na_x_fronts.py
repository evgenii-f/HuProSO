"""Fronts of RSGM's own SDS with the per-axis noise (study rsgm_sds_mean_apd_na_x on fact_NA_x) against the other
completion fronts, on validation and on the test (2026-11-29; section 26 of
docs/experiments/2026-11-14_score_network_architectures.md).

Validation: the candidates of scripts/select_test_points.py (1000 validation poses, K = 10), per family x method
and per study (the rule of the study compares against dposer_c10_method_mean_apd alone). Test: the points of
config/completion_test_points.yaml read from the completion cache (5000 test poses, K = 10). Band mean =
115 mm - hypervolume / 4.5 cm over APD 4.0-8.5 (hp.evaluation.fronts.hypervolume); HV best = hypervolume of best
of 10 against 65 mm. Run from the root:

    PYTHONPATH=src python explore/evaluation/completion_diagnostics/own_sds_na_x_fronts.py
"""
import re
import sys
from pathlib import Path

import numpy as np
import optuna
import yaml

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
from select_test_points import candidates  # noqa: E402

from hp.evaluation.completion_results import load_test  # noqa: E402
from hp.evaluation.fronts import hypervolume  # noqa: E402

CACHE = Path("~/data/experiments/completion/cache").expanduser()
STUDIES = Path("~/data/experiments/completion/optuna").expanduser()
THRESHOLDS = np.arange(4.0, 8.51, 0.5)


def band(rows):
    return 115 - hypervolume(rows) / 4.5, hypervolume(rows, "best_of_k")


def stair(rows):
    return " ".join(f"{min([r['mean'] for r in rows if r['apd'] >= a], default=float('nan')):6.1f}"
                    for a in THRESHOLDS)


def main() -> int:
    optuna.logging.set_verbosity(optuna.logging.ERROR)
    valid = candidates(STUDIES)
    print("VALIDATION (1000 poses): band mean / HV best of 10 of the whole fronts")
    for (family, method), rows in sorted(valid.items()):
        print(f"  {family + ' ' + method:20s} {len(rows):4d} trials  {band(rows)[0]:6.2f} / {band(rows)[1]:6.2f}")
    by_study = {}
    for rows in valid.values():
        for r in rows:
            by_study.setdefault(r["study"], []).append(r)
    for study in ("rsgm_sds_mean_apd_na_x", "dposer_c10_method_mean_apd", "dposer_full_method_mean_apd",
                  "rsgm_sds_mean_apd_rdw_b0", "rsgm_sds_mean_apd_rdw_b3p3"):
        rows = by_study.get(study, [])
        print(f"  study {study:30s} {len(rows):4d} trials  {band(rows)[0]:6.2f} / {band(rows)[1]:6.2f}")
    print("  staircase on validation, lowest mean (mm) at APD >= a (cm)")
    print(f"  {'a':32s}" + " ".join(f"{a:6.1f}" for a in THRESHOLDS))
    for study in ("rsgm_sds_mean_apd_na_x", "dposer_c10_method_mean_apd", "rsgm_sds_mean_apd_rdw_b0"):
        print(f"  {study:32s}" + stair(by_study[study]))

    norm = lambda s: re.sub(r"[ /_]+", " ", s).strip()  # a cache folder is its label with "_" for " " and "/"
    records = {norm(r["model"] + (", " + r["setting"] if r["setting"] != "default" else "")): r
               for r in load_test(CACHE)}
    points = yaml.safe_load((ROOT / "config" / "completion_test_points.yaml").read_text())
    test, missing = {}, []
    for name, front in points.items():
        test[name] = []
        for p in front:
            r = records.get(norm(p["label"]))
            if r is None:
                missing.append(p["label"])
                continue
            test[name].append(dict(mean=r["mean"], best_of_k=r["best_of_k"], apd=r["apd"], label=p["label"],
                                   validation=p["validation"]))
    print("\nTEST (5000 poses): band mean / HV best of 10 of the points of the rule; the same points on validation")
    for name, rows in test.items():
        v = band([r["validation"] for r in rows])
        shift = np.mean([r["mean"] - r["validation"]["mean"] for r in rows])
        apd = np.mean([r["apd"] - r["validation"]["apd"] for r in rows])
        print(f"  {name:20s} {len(rows):2d} points  test {band(rows)[0]:6.2f} / {band(rows)[1]:6.2f}   validation "
              f"{v[0]:6.2f} / {v[1]:6.2f}   per point test - validation: mean {shift:+5.2f} mm, APD {apd:+5.2f} cm")
    if missing:
        print("  not in the cache:", *missing, sep="\n    ")
    print("\nNA_x points (test): mean / best of 10 / APD, validation in brackets")
    for r in sorted(test["NA_x dposer"], key=lambda r: r["apd"]):
        v = r["validation"]
        print(f"  {r['mean']:7.2f} {r['best_of_k']:6.2f} {r['apd']:5.2f}   ({v['mean']:.2f} {v['best_of_k']:.2f} "
              f"{v['apd']:.2f})  {r['label'].rsplit(' ', 1)[1]}")
    print("\nstaircase on the test, lowest mean (mm) at APD >= a (cm)")
    print(f"  {'a':20s}" + " ".join(f"{a:6.1f}" for a in THRESHOLDS))
    for name in ("NA_x dposer", "DPoser dposer", "RDW b0 dposer", "RDW b3p3 dflow", "RDW b3p3 inpaint",
                 "RSGM inpaint", "DPoser inpaint"):
        print(f"  {name:20s}" + stair(test[name]))
    dp = test["DPoser dposer"]
    for part in ("c10", "full"):
        rows = [r for r in dp if part in r["label"]]
        print(f"\nDPoser dposer, only its {part} points ({len(rows)}): test {band(rows)[0]:.2f} / {band(rows)[1]:.2f}")
    print("\nunions on the test")
    for names in (["NA_x dposer", "RDW b3p3 inpaint"], ["NA_x dposer", "RDW b3p3 dflow"],
                  ["NA_x dposer", "RDW b3p3 inpaint", "RDW b3p3 dflow"], ["RDW b3p3 inpaint", "RDW b3p3 dflow"]):
        rows = sum((test[n] for n in names), [])
        print(f"  {' + '.join(names):50s} {band(rows)[0]:6.2f} / {band(rows)[1]:6.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
