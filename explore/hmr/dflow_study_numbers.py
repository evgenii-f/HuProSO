"""The numbers of the 2026-12-11 to 12-12 section of docs/experiments/2026-12-08_hmr_ehf.md (D-Flow settings tuned for
the RSGM model), read from the Optuna study and the stored rows; nothing is fitted here.

    PYTHONPATH=src python explore/hmr/dflow_study_numbers.py

PA-MPJPE in mm. 3DPW: validation (330 images). EHF: test (100 images, seeds 0 to 8, best of 3 over the groups
(0, 1, 2), (3, 4, 5), (6, 7, 8)). Paired intervals: 95% bootstrap over images (10000 draws, numpy seed 0).
"""
import sys
from pathlib import Path

import numpy as np
import optuna

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from hp.hmr.results import FAILURE, best_of, load_row, summary  # noqa: E402
from phase_numbers import HMR, ci, pick, stored  # noqa: E402

STUDY = "hmr_dflow_rdw_3dpw"


def main():
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.load_study(study_name=STUDY, storage=f"sqlite:///{HMR / 'optuna' / STUDY}.db")
    done = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    print(f"Study {STUDY}, 3DPW validation, 330 images, seed 0: {len(done)} trials, "
          f"{np.median([t.user_attrs['minutes'] for t in done]):.1f} min per trial (median)")
    ranked = sorted(done, key=lambda t: t.value)
    print(f"  trial 0 (the authors' setting): {study.trials[0].value:.2f}, rank {ranked.index(study.trials[0]) + 1}")
    for t in ranked[:5]:
        print(f"  trial {t.number:2d}: {t.value:.2f}  {t.params}")
    for ode in ("euler-uniform-100", "euler-edm-100", "heun-edm-50"):
        v = sorted(t.value for t in done if t.params["ode"] == ode)
        print(f"  {ode:18s} {len(v):2d} trials, best {v[0]:.2f}, median {np.median(v):.2f}, worst {v[-1]:.2f}")
    print("  importance (fANOVA):", {k: round(v, 2) for k, v in optuna.importance.get_param_importances(study).items()})
    print("  by the running weight (all grids; read in the 2026-12-12 section, the annealed posterior fitting):")
    for low, high in ((0, 10), (10, 35), (35, 90), (90, 1000)):
        v = sorted(t.value for t in done if low <= t.params["running"] < high)
        print(f"    {low:3d} to {high:4d}: {len(v):2d} trials, best {v[0]:.2f}, median {np.median(v):.2f}, "
              f"worst {v[-1]:.2f}")

    print("\nCheck on seeds 1 and 2 (3DPW validation, 330 images)")
    rows = {"trial 31": ["v3_rsgm_rdw_s10_dflow_tuned_s12"], "authors' setting": ["v3_rsgm_rdw_s10_dflow_s12"],
            "PoseD-Flow": ["v3_posedflow_s12"]}
    got = {}
    for name, names in rows.items():
        e, r, m = got[name] = stored(names, [1, 2])
        print(f"  {name:17s} seeds {np.round(e.mean(1), 2)}, mean {e.mean():.2f}, best of 2 {pick(e, r).mean():.2f}, "
              f"oracle {e.min(0).mean():.2f}, fits > {FAILURE:.0f} {100 * (e > FAILURE).mean():.1f}%, "
              f"reprojection median {np.median(r):.0f}")
    d = got["trial 31"][0].mean(0) - got["authors' setting"][0].mean(0)
    print(f"  trial 31 - authors' setting, mean of the two seeds: {ci(d)}")

    print("\nEHF test, 100 images, seeds 0-8")
    rows = {"D-Flow, trial 31": ["rsgm_rdw_s10_dflow_tuned3dpw"],
            "D-Flow, authors' setting": ["rsgm_rdw_s10_dflow", "rsgm_rdw_s10_dflow_s3_8"],
            "PoseD-Flow": ["posedflow", "posedflow_s3_8"],
            "posterior sample + D-Flow": ["rsgm_rdw_s10_posterior"]}
    one, best, fails = {}, {}, {}
    for name, names in rows.items():
        row = load_row(HMR, names)
        b = best_of(row)
        e = row.metrics["pa_mpjpe"]
        one[name], best[name], fails[name] = e.mean(0), b["metrics"]["pa_mpjpe"].mean(0), (e > FAILURE).any(0)
        s, t = summary(row), b["summary"]
        print(f"  {name:26s} one start {s['pa_mpjpe'][0]:.2f} +- {s['pa_mpjpe'][1]:.2f} | best of 3 "
              + ", ".join(f"{k} {m:.2f} +- {sd:.2f}" for k, (m, sd, _) in t.items())
              + f" | oracle of 9 {e.min(0).mean():.2f} | fits > {FAILURE:.0f}: {int((e > FAILURE).sum())} of {e.size}"
              f" on {int(fails[name].sum())} images, chosen fits > {FAILURE:.0f}: "
              f"{int((b['metrics']['pa_mpjpe'] > FAILURE).sum())} of {b['metrics']['pa_mpjpe'].size}")
    a = "D-Flow, trial 31"
    for b in ("D-Flow, authors' setting", "PoseD-Flow", "posterior sample + D-Flow"):
        clean = ~(fails[a] | fails[b])
        print(f"  {a} - {b}: one start {ci(one[a] - one[b])}; best of 3 {ci(best[a] - best[b])}; best of 3 without "
              f"the {int((~clean).sum())} images with a failure in either {ci((best[a] - best[b])[clean])}")


if __name__ == "__main__":
    main()
