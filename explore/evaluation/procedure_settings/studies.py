"""The studies behind docs/procedure_settings.md: search space, start, chosen trials, edges and spread of every study.

Only reads the Optuna databases under ~/data/experiments/{completion,denoising,hmr}/optuna; runs no model.

    python explore/evaluation/procedure_settings/studies.py [completion] [denoising] [hmr]

For a study with one objective the 10 best trials are summarised; for a study with two (mean MPVPE down, APD up) the
Pareto front. "low"/"high" count the summarised trials within 5% of the range from an edge (on the log scale where the
range is one), or at the first/last choice of a list: many there means that the range was too narrow.
"""
import math
import sys
from pathlib import Path

import optuna

ROOT = Path("~/data/experiments").expanduser()
# trials named in the document; every other study is summarised by its best trial or its front
CHOSEN = {
    "rsgm_inpaint_mean_apd_rdw_b0": [111, 105, 56],
    "rsgm_inpaint_mean_apd_rdw_b0_wide": [14, 13],
    "rsgm_inpaint_mean_apd_rdw_b0_tc": [34, 33, 10],
    "rsgm_dflow_mean_apd_rdw_b0": [0, 48],
    "rsgm_sds_mean_apd_rdw_b0": [],
    "dposer_full_method_mean_apd": [0, 3],
    "dposer_c10_method_mean_apd": [0, 3, 29],
    "dposer_full_inpaint_mean_apd": [56, 90],
    "dposer_c10_inpaint_mean_apd": [],
    "posedflow_dflow_mean_apd": [0, 17],
    "posedflow_dflow_guess_mean_apd": [14, 4],
}


def rounded(params: dict) -> dict:
    return {k: float(f"{v:.4g}") if isinstance(v, float) else v for k, v in params.items()}


def front(trials: list) -> list:
    """Trials that no other trial beats in both the mean (lower) and the APD (higher)."""
    def beaten(t):
        m, a = t.values
        return any(u.values[0] <= m and u.values[1] >= a and u.values != t.values for u in trials)
    return sorted((t for t in trials if not beaten(t)), key=lambda t: t.values[1])


def edges(trials: list, distributions: dict) -> None:
    for name, d in distributions.items():
        values = [t.params[name] for t in trials if name in t.params]
        if hasattr(d, "choices"):
            space, low, high = list(d.choices), values.count(d.choices[0]), values.count(d.choices[-1])
        else:
            scale = math.log if d.log else float
            span = scale(d.high) - scale(d.low)
            place = [(scale(v) - scale(d.low)) / span for v in values]
            space, low, high = [d.low, d.high], sum(p < 0.05 for p in place), sum(p > 0.95 for p in place)
        try:
            shown = f"{min(values):.4g} to {max(values):.4g}"
        except (TypeError, ValueError):
            shown = str(sorted(set(map(str, values))))
        print(f"    {name:18s} space {space}, used {shown}, low {low}, high {high} of {len(values)}")


def report(path: Path) -> None:
    url = f"sqlite:///{path}"
    for name in optuna.get_all_study_names(url):
        study = optuna.load_study(study_name=name, storage=url)
        done = [t for t in study.trials if t.state.name == "COMPLETE"]
        if not done:
            continue
        config = study.user_attrs.get("config") or {}
        print(f"== {name}: {len(done)} of {len(study.trials)} trials finished, poses {config.get('poses')}, "
              f"fixed {config.get('fixed')}")
        # the space of every parameter over all trials (studies may be widened on the way)
        distributions = {}
        for t in done:
            distributions.update(t.distributions)
        if len(done[0].values) == 2:
            group = front(done)
            print(f"  front: {len(group)} points, APD {group[0].values[1]:.2f} to {group[-1].values[1]:.2f}")
        else:
            group = sorted(done, key=lambda t: t.value)[:10]
            median = sorted(t.value for t in done)[len(done) // 2]
            print(f"  10 best {group[0].value:.2f} to {group[-1].value:.2f}, median {median:.2f}, best trial "
                  f"{group[0].number} {rounded(group[0].params)}")
        edges(group, distributions)
        for number in CHOSEN.get(path.stem, [0]):
            t = study.trials[number]
            if t.values:
                print(f"  t{number}: {[round(v, 2) for v in t.values]} {rounded(t.params)}")


def main() -> None:
    optuna.logging.set_verbosity(optuna.logging.ERROR)
    for task in sys.argv[1:] or ["completion", "denoising", "hmr"]:
        print(f"\n######## {task}")
        for path in sorted((ROOT / task / "optuna").glob("*.db")):
            if task != "completion" or path.stem in CHOSEN:
                report(path)


if __name__ == "__main__":
    main()
