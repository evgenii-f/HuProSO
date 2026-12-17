"""Figures of the test-fit studies beside the test rows of the other models (reference only, see common.py).

    python explore/test_fit/figures.py        # ROOT/figures/completion_fronts.png and ehf.png

completion: every trial of the two studies, mean and best of 10 against the APD, with the front over both studies. The
other models: all their test rows in the completion cache, whose settings were chosen on the validation, on the same
1000 poses as our trials, and the published numbers (5000 poses, mean and APD only).
EHF: every trial, PA-MPVPE against PA-MPJPE, the five best trials with fresh noise draws, and the rows of the others.
"""
import json
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from common import ROOT, complete, open_study  # noqa: E402
from hp.evaluation.completion import OCCLUSIONS, PAPER  # noqa: E402

CACHE = Path("~/data/experiments/completion/cache").expanduser()
HMR = Path("~/data/experiments/hmr").expanduser()
OURS, DPOSER, POSEDFLOW = "#e34948", "#7b3fa0", "#2a78d6"  # the families of completion_fronts.ipynb
INK, MUTED, GRID = "#1f1f1f", "#666666", "#e6e6e6"
POSES = 1000
BEST = ({"DPoser": (44, -22), "PoseD-Flow": (-58, 24)}, {"DPoser": (-92, -2), "PoseD-Flow": (12, 30)})  # label offsets


def front(x, y) -> np.ndarray:
    """The indices of the points with no other point of higher or equal x (APD) and lower y, by falling x."""
    order, best, keep = sorted(range(len(x)), key=lambda i: (-x[i], y[i])), np.inf, []
    for i in order:
        if y[i] < best:
            best = y[i]
            keep.append(i)
    return np.array(keep)


def rows_of(prefix: str) -> dict:
    """{label: (mean, best, apd)} of the test rows of a family in the cache, on the poses of the fit."""
    fit = torch.randperm(5000, generator=torch.Generator().manual_seed(0))[:POSES].sort().values.numpy()
    out = {}
    for folder in sorted(CACHE.glob(prefix + "*")):
        files = [folder / f"{o}_metrics.pt" for o in OCCLUSIONS]
        if not all(f.is_file() for f in files):
            continue
        data = [{k: np.asarray(v) for k, v in torch.load(f, weights_only=True)["plain"].items()} for f in files]
        if any(len(d["apd"]) != 5000 or d["mpvpe"].shape[1] != 10 for d in data):
            continue
        out[folder.name] = tuple(float(np.mean(v)) for v in (
            [d["mpvpe"][fit].mean(1) for d in data], [d["mpvpe"][fit].min(1) for d in data],
            [d["apd"][fit] for d in data]))
    return out


def style(ax, xlabel, ylabel) -> None:
    ax.set_xlabel(xlabel, color=INK)
    ax.set_ylabel(ylabel, color=INK)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, length=0)
    for side, spine in ax.spines.items():
        spine.set_visible(side in ("left", "bottom"))
        spine.set_color("#bbbbbb")


def note(ax, xy, text, offset, color=INK, ha="left") -> None:
    ax.annotate(text, xy, xytext=offset, textcoords="offset points", fontsize=8.5, color=color, ha=ha, va="center",
                arrowprops=dict(arrowstyle="-", color="#aaaaaa", lw=0.7, shrinkA=0, shrinkB=4))


def completion(path: Path) -> None:
    trials = [(name, t) for name in ("completion_inpaint", "completion_refine")
              for t in complete(open_study(name, create=False))]
    ours = {key: np.array([t.user_attrs[key] for _, t in trials]) for key in ("mean", "best", "apd")}
    refined = np.array([name.endswith("refine") for name, _ in trials])
    others = {"DPoser": (DPOSER, rows_of("DPoser")), "PoseD-Flow": (POSEDFLOW, rows_of("PoseD-Flow"))}
    start = next(i for i, (name, t) in enumerate(trials) if t.number == 0 and not refined[i])
    inpaint = min(np.flatnonzero(~refined), key=lambda i: trials[i][1].value)
    refine = min(np.flatnonzero(refined), key=lambda i: trials[i][1].value)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.4))
    for ax, key, column, limits, label in ((axes[0], "mean", 0, (66, 95), "mean MPVPE of 10 hypotheses (mm)"),
                                           (axes[1], "best", 1, (38, 56), "best of 10 MPVPE (mm)")):
        style(ax, "APD (cm): more diverse →", label + "   ↓ better")
        for name, (color, rows) in others.items():
            values = np.array(list(rows.values()))
            x, y = values[:, 2], values[:, column]
            keep, best = front(x, y), int(y.argmin())
            ax.scatter(x, y, s=34, color=color, alpha=0.35, lw=0, zorder=2)
            note(ax, (x[best], y[best]), f"{name}, best\n{y[best]:.1f}", BEST[column][name])
            ax.plot(x[keep], y[keep], ls="--", lw=1.8, color=color, marker="o", ms=6.5, mec="white", mew=1, zorder=3,
                    label=f"{name}: {len(x)} test rows, settings chosen on validation")
        x, y = ours["apd"], ours[key]
        for mask, marker, what in ((~refined, "o", "inpainting"), (refined, "D", "with refinement")):
            ax.scatter(x[mask], y[mask], s=26, marker=marker, color=OURS, alpha=0.28, lw=0, zorder=2,
                       label=f"Ours, {what}: {mask.sum()} trials fitted on the test")
        keep = front(x, y)
        ax.plot(x[keep], y[keep], lw=2.2, color=OURS, zorder=4, label="Ours: front of all trials")
        for i, text, offset in ((start, "before the fit", (34, -24)),
                                (inpaint, "fitted inpainting", (-6 - 62 * column, -40)),
                                (refine, "+ refinement", (-22 - 44 * column, -30))):
            ax.scatter(x[i], y[i], s=95, marker="D" if refined[i] else "o", color=OURS, ec="white", lw=1.5, zorder=6)
            note(ax, (x[i], y[i]), f"{text}\n{y[i]:.1f}", offset)
        if column == 0:
            for name, published, color, offset in (("PoseRFM", "PoseD-Flow", POSEDFLOW, (-44, 34)),
                                                   ("DPoser", "DPoser", DPOSER, (-34, 44))):
                m, _, a = np.mean([PAPER[name][o] for o in OCCLUSIONS], axis=0)
                ax.scatter(a, m, s=190, marker="*", fc="white", ec=color, lw=1.6, zorder=7,
                           label=f"{published}: published")
                note(ax, (a, m), f"published\n{m:.1f}", offset)
        ax.set_xlim(2.9, 7.7)
        ax.set_ylim(*limits)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.suptitle("Pose completion on the AMASS test: our settings fitted on the test, reference only", x=0.06,
                 ha="left", fontsize=13, color=INK)
    fig.text(0.06, 0.915, f"The same {POSES} test poses and 10 hypotheses for all points, mean of the four occlusions; "
             "published numbers: 5000 poses.", fontsize=9.5, color=MUTED)
    fig.subplots_adjust(left=0.06, right=0.985, top=0.87, bottom=0.2, wspace=0.16)
    fig.savefig(path, dpi=170)
    for name, (_, rows) in others.items():
        print(name)
        for label, v in sorted(rows.items(), key=lambda kv: kv[1][2]):
            print("  %.2f / %.2f / %.2f  %s" % (*v, label))


def ehf(path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9.5, 6.6))
    style(ax, "PA-MPJPE (mm)   ← better", "PA-MPVPE (mm)   ↓ better")
    for row, marker, what in (("rsgm_sds", "o", "SDS"), ("rsgm_dflow", "^", "D-Flow")):
        trials = complete(open_study(f"ehf_{row}", create=False))
        ax.scatter([t.user_attrs["pa_mpjpe"] for t in trials], [t.user_attrs["pa_mpvpe"] for t in trials], s=30,
                   marker=marker, color=OURS, alpha=0.28, lw=0, zorder=2, label=f"Ours, {what}: {len(trials)} trials")
        chosen = min(trials, key=lambda t: t.value).number
        for file in sorted((ROOT / f"ehf_{row}" / "confirm").glob("*.npz")):
            e, number = np.load(file), int(file.stem)
            x, y = e["pa_mpjpe"].mean(1), e["pa_mpvpe"].mean(1)
            first = number == 0
            bars = dict(xerr=x.std(ddof=1), yerr=y.std(ddof=1)) if first or number == chosen else {}
            ax.errorbar(x.mean(), y.mean(), **bars, fmt=marker, ms=10, lw=1, color=OURS, mfc="white" if first else OURS,
                        mec=OURS if first else "white", mew=1.5, zorder=5)
            if first or number == chosen:
                offset = {("rsgm_dflow", True): (36, 62), ("rsgm_dflow", False): (-104, 62),
                          ("rsgm_sds", True): (40, -62), ("rsgm_sds", False): (10, -58)}[row, first]
                note(ax, (x.mean(), y.mean()),
                     f"{what}, {'before the fit' if first else 'chosen trial'}\n{x.mean():.1f}", offset)
    for files, color, marker, name, offset in (
            (("posedflow", "posedflow_s3_8"), POSEDFLOW, "s", "PoseD-Flow", (-74, -24)),
            (("dposer_ours_s10",), DPOSER, "s", "DPoser, retrained", (60, -14)),
            (("dposer_x",), DPOSER, "P", "DPoser-X, released", (30, 34))):
        e = {key: np.array([np.mean(s["per_image"][key]) for f in files for s in
                            json.loads((HMR / f"{f}.json").read_text())["seeds"].values()])
             for key in ("pa_mpjpe", "pa_mpvpe")}
        x, y = e["pa_mpjpe"], e["pa_mpvpe"]
        ax.errorbar(x.mean(), y.mean(), xerr=x.std(ddof=1), yerr=y.std(ddof=1), fmt=marker, ms=11, lw=1, color=color,
                    mec="white", mew=1.5, zorder=6, label=f"{name}: authors' settings, {len(x)} runs")
        note(ax, (x.mean(), y.mean()), f"{name}\n{x.mean():.1f}", offset)
    for x, color, name in ((54.85, POSEDFLOW, "PoseD-Flow, published 54.85"),
                           (56.05, DPOSER, "DPoser, published 56.05")):
        ax.axvline(x, color=color, lw=1.2, ls=":", zorder=1)
        ax.text(x + 0.06, 0.985, name, color=MUTED, fontsize=8.5, rotation=90, va="top",
                transform=ax.get_xaxis_transform())
    ax.set_xlim(52.5, 63)
    ax.set_ylim(50.5, 63.5)
    fig.legend(loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.suptitle("Mesh recovery on EHF, from scratch: our settings fitted on the test, reference only", x=0.075,
                 ha="left", fontsize=13, color=INK)
    fig.text(0.075, 0.915, "100 images. Large markers: the five best trials and the start with 9 fresh noise draws, "
             "bars: sd over the draws. The uncertainty\nfrom the choice of images is larger, about 4 mm for a "
             "difference of two methods.",
             fontsize=9.5, color=MUTED, va="center")
    fig.subplots_adjust(left=0.075, right=0.98, top=0.87, bottom=0.18)
    fig.savefig(path, dpi=170)


if __name__ == "__main__":
    out = ROOT / "figures"
    out.mkdir(exist_ok=True)
    completion(out / "completion_fronts.png")
    ehf(out / "ehf.png")
