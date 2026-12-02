"""Mean MPVPE against APD of RSGM fact_RDW inpainting by the repeats r and the time t_c above which they act: validation (best setting per (r, t_c), r >= 5; t_c > 0 only
within 0.5 mm of the front) and test (the points that ran on the test, r >= 5). Orange: RePaint (t_c = 0); blues: t_c > 0. The r 20 and r 30 at t_c 0 on validation come from the probe
~/data/experiments/rsgm_tcprobe/probe_r_tc0.log (evaluate.py, not trials). Run from the root:

    PYTHONPATH=src python explore/evaluation/completion_diagnostics/plot_r_tc.py \\
        docs/experiments/figures/2026-11-30_r_tc.png
"""
import re, subprocess, sys
from collections import defaultdict
from pathlib import Path
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import numpy as np, optuna, torch, yaml
optuna.logging.set_verbosity(optuna.logging.ERROR)
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from select_test_points import candidates
from tune_completion import STUDY_DIR
rows = candidates(Path(STUDY_DIR).expanduser())["RDW b0", "inpaint"]
def key(prior): return prior.get("resample", 1), prior.get("resample_above", 0.0)
cells = defaultdict(list)
for p in rows:
    if p["spec"]["prior"].get("steps") == 400: cells[key(p["spec"]["prior"])].append(p)
best = {k: min(v, key=lambda p: p["mean"]) for k, v in cells.items()}
best[(20, 0.0)] = dict(mean=81.74, apd=5.16); best[(30, 0.0)] = dict(mean=82.04, apd=4.92)  # probe
allp = list(rows) + [best[(20, 0.0)], best[(30, 0.0)]]
def f(a): return min([p["mean"] for p in allp if p["apd"] >= a], default=np.inf)
valid = {k: p for k, p in best.items() if k[0] >= 5 and (k[1] == 0.0 or p["mean"] - f(p["apd"]) <= 0.5)}
# test: every RDW b0 inpaint point that ran (old and new points files), from the cache
CACHE = Path("~/data/experiments/completion/cache").expanduser(); OCC = ["left_leg", "legs", "arms", "trunk"]
pts = {}
for src in ((ROOT / "config" / "completion_test_points.yaml").read_text(),
            subprocess.run(["git", "show", "0bd6bec:config/completion_test_points.yaml"], capture_output=True, text=True, cwd=ROOT).stdout):
    for p in yaml.safe_load(src)["RDW b0 inpaint"]: pts[p["label"]] = p
test = {}
for label, p in pts.items():
    d = CACHE / re.sub(r"[ /]", "_", label)
    k = key(p["spec"]["prior"])
    if k[0] < 5 or not d.exists(): continue
    ms = [torch.load(d / f"{o}_metrics.pt", weights_only=True)["plain"] for o in OCC]
    test[(*k, p["trial"])] = dict(mean=sum(m["mpvpe"].mean().item() for m in ms) / 4, apd=sum(m["apd"].mean().item() for m in ms) / 4)
TC = [0.005, 0.02, 0.05, 0.1, 0.2]
cmap = plt.get_cmap("Blues")
COL = {0.0: "#E8743B", **{tc: cmap(0.35 + 0.65 * i / 4) for i, tc in enumerate(TC)}}
fig, axes = plt.subplots(1, 2, figsize=(15, 6.5), sharey=True)
for ax, (title, data) in zip(axes, [("validation (1000 poses)", valid), ("test (5000 poses)", test)]):
    rp = sorted([((-k[0], p["apd"]), p) for k, p in data.items() if k[1] == 0.0], key=lambda x: x[0])  # by r
    ax.plot([p["apd"] for _, p in rp], [p["mean"] for _, p in rp], color=COL[0.0], lw=1.8, zorder=2)
    for (r, tc, *_), p in data.items():
        ax.scatter(p["apd"], p["mean"], s=80, color=COL[tc], edgecolor="white", linewidth=1.5, zorder=3)
        ax.annotate(f"r{r}", (p["apd"], p["mean"]), xytext=(7, -3), textcoords="offset points", fontsize=9, color="0.25")
    ax.set_title(title, fontsize=11); ax.set_xlabel("APD (cm) → more diverse"); ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False); ax.set_xlim(4.8, 8.5)
    for k, p in sorted(data.items()): print(title[:5], k, f"{p['mean']:.2f} {p['apd']:.2f}")
axes[0].set_ylabel("mean MPVPE (mm) ↓"); axes[0].set_ylim(80, 101)
for tc in [0.0] + TC:
    axes[0].scatter([], [], s=80, color=COL[tc], edgecolor="white", label="RePaint (t_c = 0)" if tc == 0 else f"t_c = {tc:g}")
axes[0].legend(fontsize=9, loc="upper left", frameon=False)
fig.suptitle("RSGM fact_RDW inpainting, K = 10, r ≥ 5: mean against APD by r (labels) and t_c (colour)", fontsize=11)
fig.tight_layout(); out = Path(sys.argv[1]); fig.savefig(out, dpi=150); print("saved", out)
