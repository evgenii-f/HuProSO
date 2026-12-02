"""Completion fronts after the t_c study (resampling only above t_c), mean MPVPE against APD: validation (all trials of
the configured studies, 1000 poses) and test (the points of the rule, 5000 poses), K = 10. The fronts are lines through
their points (not staircases); the band in the legend is that of the rule (staircase hypervolume, APD 4.0-8.5 cm).
Stars: the authors' settings run by us (filled) and as published in PoseD-Flow's Tab. 2 (hollow, test). The points
before the t_c study come from config/completion_test_points.yaml at commit 0bd6bec. Run from the root:

    PYTHONPATH=src python explore/evaluation/completion_diagnostics/plot_tc_fronts.py \\
        docs/experiments/figures/2026-11-30_tc_fronts.png
"""
import re, subprocess, sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import optuna, torch, yaml
optuna.logging.set_verbosity(optuna.logging.ERROR)
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from select_test_points import candidates
from tune_completion import STUDY_DIR
from hp.evaluation.completion import PAPER
from hp.evaluation.fronts import front, hypervolume
CACHE = Path("~/data/experiments/completion/cache").expanduser(); OCC = ["left_leg", "legs", "arms", "trunk"]
def row(label):
    d = CACHE / re.sub(r"[ /]", "_", label)
    ms = [torch.load(d / f"{o}_metrics.pt", weights_only=True)["plain"] for o in OCC]
    return dict(mean=sum(m["mpvpe"].mean().item() for m in ms) / 4, apd=sum(m["apd"].mean().item() for m in ms) / 4,
                name=label.split(", ")[-1])
C = candidates(Path(STUDY_DIR).expanduser())
rdw = C["RDW b0", "inpaint"]
new = yaml.safe_load((ROOT / "config" / "completion_test_points.yaml").read_text())
old = yaml.safe_load(subprocess.run(["git", "show", "0bd6bec:config/completion_test_points.yaml"], capture_output=True, text=True, cwd=ROOT).stdout)
STY = {"old": ("RSGM RDW b0 inpaint, old", "tab:cyan", ":", "o"), "new": ("RSGM RDW b0 inpaint, + t_c", "tab:blue", "-", "o"),
       "dp": ("DPoser, its own optimization", "tab:orange", "--", "^"), "pf": ("PoseD-Flow, D-Flow", "tab:red", "--", "s")}
VALID = {"old": [p for p in rdw if not p["study"].endswith("_tc")], "new": rdw, "dp": C["DPoser", "dposer"], "pf": C["PoseD-Flow", "dflow"]}
TEST = {k: [row(p["label"]) for p in src[f]] for k, src, f in
        [("old", old, "RDW b0 inpaint"), ("new", new, "RDW b0 inpaint"), ("dp", new, "DPoser dposer"), ("pf", new, "PoseD-Flow dflow")]}
fig, axes = plt.subplots(1, 2, figsize=(16, 7), sharey=True)
for ax, title, data, split in [(axes[0], "validation (1000 poses, all trials)", VALID, "valid"), (axes[1], "test (5000 poses, points of the rule)", TEST, "test")]:
    for k, rows in data.items():
        lab, c, ls, mk = STY[k]
        own = [p for p in rows if p.get("study", "").endswith("_tc")] if (k == "new" and split == "valid") else rows
        if split == "valid" or k != "old":
            ax.plot([p["apd"] for p in own], [p["mean"] for p in own], mk, color=c, ms=4 if split == "valid" else 7,
                    alpha=0.3 if split == "valid" else 1, mec="none" if split == "valid" else "black", mew=0.5)
        f = sorted(front(rows, ("mean", "min"), ("apd", "max")), key=lambda p: p["apd"])
        band = 115 - hypervolume(rows, "mean") / 4.5
        ax.plot([p["apd"] for p in f], [p["mean"] for p in f], color=c, ls=ls, lw=2, label=f"{lab}: band {band:.2f}")
    if split == "valid":
        for lab, fam, study, c in [("DPoser, its defaults", ("DPoser", "dposer"), "dposer_full_method_mean_apd", "tab:orange"),
                                   ("PoseD-Flow, their protocol", ("PoseD-Flow", "dflow"), "posedflow_dflow_mean_apd", "tab:red")]:
            r = next(p for p in C[fam] if p["study"] == study and p["trial"] == 0)
            ax.plot(r["apd"], r["mean"], "*", ms=20, color=c, mec="black", mew=0.8, zorder=6, label=f"{lab} (ours): {r['mean']:.1f} mm, APD {r['apd']:.2f}")
        tc = [(p["validation"], p["trial"]) for p in new["RDW b0 inpaint"] if p["study"].endswith("_tc")]
    else:
        for lab, label, paper, c in [("DPoser, its defaults", "DPoser: their full, DPoser method", "DPoser", "tab:orange"),
                                     ("PoseD-Flow, their protocol", "PoseD-Flow: their checkpoint", "PoseRFM", "tab:red")]:
            r = row(label)
            ax.plot(r["apd"], r["mean"], "*", ms=20, color=c, mec="black", mew=0.8, zorder=6, label=f"{lab} (ours): {r['mean']:.1f} mm, APD {r['apd']:.2f}")
            m = sum(PAPER[paper][o][0] for o in OCC) / 4; d = sum(PAPER[paper][o][2] for o in OCC) / 4
            ax.plot(d, m, "*", ms=20, mfc="none", mec=c, mew=1.6, zorder=6, label=f"{lab.split(',')[0]}, published: {m:.1f} mm, APD {d:.2f}")
        tc = [(r, int(r["name"].split("t")[-1])) for r in TEST["new"] if "_tc" in r["name"]]
    for v, t in tc:
        ax.plot(v["apd"], v["mean"], "o", color="tab:blue", ms=9, mec="black", mew=0.8, zorder=5)
        ax.annotate(f"t_c t{t}", (v["apd"], v["mean"]), xytext=(6, -13), textcoords="offset points", fontsize=8, color="tab:blue")
    ax.set_title(title, fontsize=11); ax.set_xlim(4.0, 8.6); ax.set_xlabel("APD (cm) → more diverse"); ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="upper left")
axes[0].set_ylabel("mean MPVPE (mm) ↓"); axes[0].set_ylim(77, 112)
fig.suptitle("Completion fronts, K = 10: lines join the front points (lowest mean for higher APD); band = 115 − HV/4.5 over APD 4.0–8.5 (staircase, the rule)", fontsize=11)
fig.tight_layout(); out = Path(sys.argv[1]); fig.savefig(out, dpi=150); print("saved", out)
