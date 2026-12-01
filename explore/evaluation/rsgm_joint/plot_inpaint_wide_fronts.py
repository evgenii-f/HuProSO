"""The completion fronts of the leaders against RSGM fact_RDW inpainting before and after the wider study (resample up
to 15), validation only (the 1000 poses of the studies, K = 10): mean MPVPE and best of 10 against APD. Every finished
trial is a faint point, the staircase is the Pareto front of each family (mean down, APD up); the large markers are
the papers' own settings on the same poses (PoseD-Flow's D-Flow protocol, DPoser's defaults), trial 0 of the leaders'
studies. Run from the root:

    PYTHONPATH=src python explore/evaluation/rsgm_joint/plot_inpaint_wide_fronts.py --out fronts_wide.png

Mean and best of 10 in mm, APD in cm, each the mean over the four occlusions (tune_completion.averages).
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import optuna  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
from tune_completion import STUDY_DIR, averages, open_study  # noqa: E402

from hp.evaluation.fronts import front  # noqa: E402
from hp.visualization.fronts import draw_front  # noqa: E402

FAMILIES = [  # (label, studies, colour, marker, line style)
    ("RSGM fact_RDW, inpainting, r ≤ 5 (old)", ["rsgm_inpaint_mean_apd_rdw_b0"], "tab:cyan", "o", ":"),
    ("RSGM fact_RDW, inpainting, r ≤ 15 (new)", ["rsgm_inpaint_mean_apd_rdw_b0", "rsgm_inpaint_mean_apd_rdw_b0_wide"],
     "tab:blue", "o", "-"),
    ("DPoser full, its own optimization", ["dposer_full_method_mean_apd"], "tab:orange", "^", "--"),
    ("PoseD-Flow, D-Flow", ["posedflow_dflow_mean_apd", "posedflow_dflow_guess_mean_apd"], "tab:red", "s", "--"),
]
PAPERS = [  # (label, study, trial, colour, marker): the papers' own settings
    ("DPoser, its defaults", "dposer_full_method_mean_apd", 0, "tab:orange", "*"),
    ("PoseD-Flow, their protocol", "posedflow_dflow_mean_apd", 0, "tab:red", "*"),
]
PANELS = (("mean", "mean MPVPE (mm) ↓"), ("best_of_k", "best of 10 MPVPE (mm) ↓"))


def trials(name: str, study_dir: Path) -> list:
    """Finished trials of a study, without those copied from another study (they are there already)."""
    study = open_study(name, study_dir)
    return [dict(averages(t), number=t.number, study=name) for t in study.trials
            if t.state == optuna.trial.TrialState.COMPLETE and "imported_from" not in t.user_attrs]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--study-dir", default=STUDY_DIR)
    parser.add_argument("--apd", nargs=2, type=float, default=(4.0, 7.5))
    parser.add_argument("--mean", nargs=2, type=float, default=(78.0, 100.0))
    parser.add_argument("--best", nargs=2, type=float, default=(44.0, 60.0))
    parser.add_argument("--out", default="fronts_wide.png")
    args = parser.parse_args()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study_dir = Path(args.study_dir).expanduser()
    cache = {}

    def rows_of(name):
        if name not in cache:
            cache[name] = trials(name, study_dir)
        return cache[name]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for ax, (key, ylabel) in zip(axes, PANELS):
        for label, studies, colour, marker, ls in FAMILIES:
            rows = [r for s in studies for r in rows_of(s)]
            # the new family: only the points of the wide study, the old ones are drawn by the old family
            own = rows_of(studies[-1]) if "(new)" in label else rows
            ax.plot([r["apd"] for r in own], [r[key] for r in own], ls="", marker=marker, color=colour, ms=4,
                    alpha=0.3, mec="none")
            f = front(rows, ("mean", "min"), ("apd", "max"))  # the front of mean and APD, drawn in both panels
            f = sorted(f, key=lambda r: r["apd"])
            draw_front(ax, [r["apd"] for r in f], [r[key] for r in f], color=colour, ls=ls, lw=1.8, corner="x")
            ax.plot([], [], color=colour, ls=ls, marker=marker, label=label)
        for label, study, number, colour, marker in PAPERS:
            r = next(r for r in rows_of(study) if r["number"] == number)
            ax.plot(r["apd"], r[key], marker=marker, ms=18, color=colour, mec="black", mew=0.8, ls="", zorder=5,
                    label=label)
        ax.set_xlim(*args.apd)
        ax.set_ylim(*(args.mean if key == "mean" else args.best))
        ax.set_xlabel("APD (cm) → more diverse")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8, loc="upper left")
    fig.suptitle("Completion fronts on validation (1000 poses, K = 10; staircase: front of mean against APD)",
                 fontsize=11)
    fig.tight_layout()
    out = Path(args.out).expanduser()
    fig.savefig(out, dpi=150)
    print(f"saved {out}")
    for label, studies, *_ in FAMILIES:
        rows = [r for s in studies for r in rows_of(s)]
        f = sorted(front(rows, ("mean", "min"), ("apd", "max")), key=lambda r: r["apd"])
        print(label)
        for r in f:
            if args.apd[0] <= r["apd"] <= args.apd[1]:
                print(f"  {r['study']} t{r['number']}: mean {r['mean']:.2f} best {r['best_of_k']:.2f} APD {r['apd']:.2f}")
    for label, study, number, *_ in PAPERS:
        r = next(r for r in rows_of(study) if r["number"] == number)
        print(f"{label}: mean {r['mean']:.2f} best {r['best_of_k']:.2f} APD {r['apd']:.2f}")


if __name__ == "__main__":
    main()
