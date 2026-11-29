"""The trials of the joint RSGM training search (scripts/tune_rsgm_joint.py) on three planes, validation only:
the two objectives of the study (inpainting mean against W of generation), and the completion planes of the other
studies (mean against APD, best of 10 against APD). Every complete trial is a point coloured by its width and marked
by its dropout, labelled by its number; the dashed staircase is the Pareto front of the plane; the reference trial 0
(fact_RDW) is a star, the rule's choice a ring; the dotted line is the APD constraint. Run from the root:

    PYTHONPATH=src python explore/evaluation/rsgm_joint/plot_fronts.py --out ~/data/experiments/rsgm_joint/fronts.png

Mean and best of 10 in mm, APD in cm (means over the four occlusions, point t99 of fact_RDW, 1000 poses, K = 10),
W in deg per joint (own sampler, 8601 poses).
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import tune_rsgm_joint as T  # noqa: E402

from hp.evaluation.fronts import front  # noqa: E402
from hp.visualization.fronts import draw_front, place_labels  # noqa: E402

COLOURS = {512: "tab:green", 1024: "tab:blue", 1536: "tab:orange", 2048: "tab:red"}
MARKERS = {0.0: "o", 0.05: "s", 0.1: "^", 0.2: "D"}
PLANES = [  # (x key, x direction, y key, y direction, x label, y label)
    ("w", "min", "mean", "min", "W of generation (deg)", "inpainting mean (mm)"),
    ("apd", "max", "mean", "min", "inpainting APD (cm)", "inpainting mean (mm)"),
    ("apd", "max", "best_of_k", "min", "inpainting APD (cm)", "inpainting best of 10 (mm)"),
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--study", default=T.STUDY_NAME)
    parser.add_argument("--study-dir", default=T.STUDY_DIR)
    parser.add_argument("--out", default="rsgm_joint_fronts.png")
    args = parser.parse_args()
    args.study_dir = Path(args.study_dir).expanduser()

    rows = [r for r in T.rows_of(T.create_study(args)) if r["state"] == "COMPLETE"]
    reference = next(r for r in rows if r["number"] == 0)
    chosen = T.choose(rows, reference["w"])
    fig, axes = plt.subplots(1, len(PLANES), figsize=(6 * len(PLANES), 5.2))
    labels = {}
    for ax, (xk, xd, yk, yd, xl, yl) in zip(axes, PLANES):
        for r in rows:
            ax.plot(r[xk], r[yk], ls="", marker=MARKERS[r["dropout"]], color=COLOURS[r["net_width"]], ms=6,
                    alpha=0.85, mec="none", zorder=2)
        feasible = [r for r in rows if r["apd"] > T.APD_MIN]
        f = front(feasible, (yk, yd), (xk, xd))
        draw_front(ax, [r[xk] for r in f], [r[yk] for r in f], corner="x")
        ax.plot(reference[xk], reference[yk], marker="*", ms=16, color="black", ls="", zorder=4)
        if chosen:
            ax.plot(chosen[0][xk], chosen[0][yk], marker="o", ms=14, mfc="none", mec="black", mew=1.5, ls="", zorder=4)
        if xk == "apd":
            ax.axvline(T.APD_MIN, ls=":", color="0.4", lw=1)
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        ax.grid(alpha=0.3)
        labels[ax] = [(r[xk], r[yk], str(r["number"])) for r in rows]
    handles = [plt.Line2D([], [], ls="", marker="o", color=c, label=f"width {w}") for w, c in COLOURS.items()]
    handles += [plt.Line2D([], [], ls="", marker=m, color="0.3", label=f"dropout {d}") for d, m in MARKERS.items()]
    handles += [plt.Line2D([], [], ls="", marker="*", ms=12, color="black", label="trial 0, fact_RDW"),
                plt.Line2D([], [], ls="", marker="o", ms=10, mfc="none", mec="black", label="rule's choice"),
                plt.Line2D([], [], ls="--", color="0.25", label="Pareto front (APD > 5)")]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), fontsize=8, frameon=False)
    fig.suptitle(f"{args.study}: {len(rows)} complete trials, validation (inpainting t99, 1000 poses, K = 10; "
                 "generation 8601 poses)", fontsize=11)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    place_labels(fig, labels, fontsize=6.5)
    out = Path(args.out).expanduser()
    fig.savefig(out, dpi=150)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
