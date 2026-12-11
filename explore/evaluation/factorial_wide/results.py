"""The numbers of section 27 of docs/experiments/2026-11-14_score_network_architectures.md: the screening of the wide
cells (validation), stage 2 (fact_b3_RD at t34 on validation and test), and the check of validation against test (3000
validation poses, difficulty bins, a spanning subset by farthest-point sampling, a test-matched reweighting).

    python explore/evaluation/factorial_wide/results.py > docs/experiments/2026-11-14_score_network_architectures_wide.txt
    python explore/evaluation/factorial_wide/results.py --figure docs/experiments/figures/2026-12-03_valid_vs_test.png

Reads ~/data/experiments/factorial/responses.jsonl (fact_RDW, fact_RDW_w2048), ~/data/experiments/factorial_wide/
responses.jsonl and responses_mlp1536.jsonl (screening), the completion caches of the test (5000 poses, completion/cache/)
and of the 3000 validation poses (completion/valid3000/valid/), all at the setting t34 (r 10 above t_c 0.005, guidance
0.0544, EDM 400 steps, K = 10). The poses are hp.evaluation.completion.valid_poses(n=3000) and test_poses().
"""
import argparse
import json
from pathlib import Path

import torch

from hp.evaluation.completion import test_poses, valid_poses

E = Path("~/data/experiments").expanduser()
OCC = ("left_leg", "legs", "arms", "trunk")
TEST = {
    "mlp": E / "completion/cache/RSGM_rsgm_posedflow_s10,_rsgm_inpaint_mean_apd_1536_c10_low_t2",
    "RD": E / "completion/cache/fact_b3_RD_s10",
    "RDW": E / "completion/cache/RDW_b0_factorial_rsgm_posedflow_fact_RDW_s10,_rsgm_inpaint_mean_apd_rdw_b0_tc_t34",
}
VALID = {"mlp": E / "completion/valid3000/valid/mlp1536x6_s10", "RD": E / "completion/valid3000/valid/fact_b3_RD_s10",
         "RDW": E / "completion/valid3000/valid/fact_RDW_s10"}
NAMES = {"mlp": "MLP 1536x6", "RD": "fact_b3_RD (1536x3)", "RDW": "fact_RDW (1024x2)"}
PAIRS = [("width 1536 -> 2048", "fact_b3_RD", "fact_b3_RDW"), ("LayerNorm, no D", "fact_b3_RW", "fact_b3_RNW"),
         ("LayerNorm, with D", "fact_b3_RDW", "fact_b3_RNDW"), ("dropout, no N", "fact_b3_RW", "fact_b3_RDW"),
         ("dropout, with N", "fact_b3_RNW", "fact_b3_RNDW"), ("depth 2 -> 3 at 2048", "fact_RDW_w2048", "fact_b3_RDW")]


def screening():
    rows = {}
    for path, cells in [(E / "factorial/responses.jsonl", {"fact_RDW", "fact_RDW_w2048"}),
                        (E / "factorial_wide/responses.jsonl", None), (E / "factorial_wide/responses_mlp1536.jsonl", None)]:
        for line in open(path):
            r = json.loads(line)
            cell = r.get("cell") or "mlp1536x6"
            if (cells and cell not in cells) or (r.get("seed") or 10) != 10:
                continue
            d, res = rows.setdefault(cell, {}), r["result"]
            if r["part"] == "generation":
                d["heun"] = res["FID_val"]["mean"]
            elif r["part"] == "generation_ode":
                d["ode"] = res["FID_val"]["mean"]
            elif r["part"] == "inpaint":
                d.update(mean=res["mean"], best=res["best"], apd=res["apd"])
    print("## Screening (validation, fixed point INPAINT, seed 10)\n")
    print("| cell | mean (mm) | best of 10 (mm) | APD (cm) | FID_val Heun | FID_val ODE | rule |\n|---|---|---|---|---|---|---|")
    for cell, d in rows.items():
        ok = d["apd"] >= 6.0 and d["heun"] <= 0.038
        print(f"| {cell} | {d['mean']:.2f} | {d['best']:.2f} | {d['apd']:.2f} | {d['heun']:.4f} | {d['ode']:.4f} | "
              f"{'passes' if ok else 'fails'} |")
    print("\n| pair | d mean (mm) | d best of 10 (mm) | APD a -> b (cm) | rule |\n|---|---|---|---|---|")
    for name, a, b in PAIRS:
        dm, db = rows[b]["mean"] - rows[a]["mean"], rows[b]["best"] - rows[a]["best"]
        resolved = abs(dm) > 2 or abs(db) > 0.5
        print(f"| {name} | {dm:+.2f} | {db:+.2f} | {rows[a]['apd']:.2f} -> {rows[b]['apd']:.2f} | "
              f"{'differs' if resolved else 'not resolved'} |")


def load(folder):
    """[poses, occlusions] MPVPE (mm), mean and best over K; APD (cm)."""
    m = [torch.load(folder / f"{o}_metrics.pt", weights_only=True)["plain"] for o in OCC]
    v = torch.stack([x["mpvpe"] for x in m], 1).double()  # [poses, occ, K]
    return v.mean(2), v.min(2).values, torch.stack([x["apd"] for x in m], 1).double()


def row(x, sl=slice(None)):
    mean, best, apd = x
    return f"{mean[sl].mean(1).mean():.2f} / {best[sl].mean(1).mean():.2f} / {apd[sl].mean(1).mean():.2f}"


def fps(x, m):
    idx, d = [0], torch.cdist(x, x[[0]]).squeeze(1)
    for _ in range(m - 1):
        i = int(d.argmax())
        idx.append(i)
        d = torch.minimum(d, torch.cdist(x, x[[i]]).squeeze(1))
    return torch.tensor(idx)


def valid_vs_test(figure=None):
    v = {k: load(p) for k, p in VALID.items()}
    t = {k: load(p) for k, p in TEST.items()}
    print("\n## Stage 2 and the validation of 3000 poses (t34, K = 10; mean / best of 10 MPVPE mm, APD cm)\n")
    print("| model | valid first 1000 | valid new 2000 | valid 3000 | test 5000 |\n|---|---|---|---|---|")
    for k in v:
        print(f"| {NAMES[k]} | {row(v[k], slice(0, 1000))} | {row(v[k], slice(1000, 3000))} | {row(v[k])} | {row(t[k])} |")
    pv = {k: x[0].mean(1) for k, x in v.items()}  # per pose, mean over occlusions
    pt = {k: x[0].mean(1) for k, x in t.items()}
    print("\n| difference of mean (mm) | valid first 1000 | valid new 2000 | test 5000 |\n|---|---|---|---|")
    for k in ("RD", "RDW"):
        cols = []
        for p, sl in [(pv, slice(0, 1000)), (pv, slice(1000, 3000)), (pt, slice(None))]:
            d = (p[k] - p["mlp"])[sl]
            cols.append(f"{d.mean():+.2f} +- {d.std() / len(d) ** 0.5:.2f}")
        print(f"| {NAMES[k]} - MLP | " + " | ".join(cols) + " |")

    print("\n### Per occlusion (mean MPVPE difference to the MLP, mm)\n")
    print("| occlusion | RD valid | RD test | RDW valid | RDW test |\n|---|---|---|---|---|")
    for i, o in enumerate(OCC):
        f = lambda X, k: (X[k][0][:, i] - X["mlp"][0][:, i]).mean()
        print(f"| {o} | {f(v, 'RD'):+.2f} | {f(t, 'RD'):+.2f} | {f(v, 'RDW'):+.2f} | {f(t, 'RDW'):+.2f} |")

    dv, dt = sum(pv.values()) / 3, sum(pt.values()) / 3  # difficulty: the mean error of the three models
    edges = torch.quantile(torch.cat([dv, dt]), torch.linspace(0, 1, 6, dtype=torch.double))
    edges[0], edges[-1] = edges[0] - 1, edges[-1] + 1
    print("\n### By difficulty (quintiles of the mean error of the three models over both splits)\n")
    print("| difficulty (mm) | share valid / test | RD - MLP valid / test | RDW - MLP valid / test |\n|---|---|---|---|")
    bins, weight = [], torch.zeros_like(dv)
    for i in range(5):
        mv, mt = (dv >= edges[i]) & (dv < edges[i + 1]), (dt >= edges[i]) & (dt < edges[i + 1])
        weight[mv] = mt.double().mean() / mv.double().mean()
        b = {(k, s): (P[k][m] - P["mlp"][m]).mean().item() for k in ("RD", "RDW")
             for s, P, m in [("valid", pv, mv), ("test", pt, mt)]}
        bins.append((f"{edges[i].clamp(min=0):.0f}-{edges[i + 1]:.0f}", b))
        print(f"| {bins[-1][0]} | {mv.double().mean():.2f} / {mt.double().mean():.2f} | {b['RD', 'valid']:+.2f} / "
              f"{b['RD', 'test']:+.2f} | {b['RDW', 'valid']:+.2f} / {b['RDW', 'test']:+.2f} |")
    for k in ("RD", "RDW"):
        d = pv[k] - pv["mlp"]
        print(f"\n{NAMES[k]} - MLP: valid {d.mean():+.2f}, valid reweighted to the difficulty of the test "
              f"{(weight * d).sum() / weight.sum():+.2f}, test {(pt[k] - pt['mlp']).mean():+.2f} mm")

    xv = valid_poses(n=3000).reshape(3000, -1).double()
    xt = test_poses().reshape(-1, 189).double()[:5000]
    print("\n### A spanning validation subset (farthest-point sampling, chordal distance over 21 rotations)\n")
    print("| subset | MLP mean (mm) | RD - MLP | RDW - MLP |\n|---|---|---|---|")
    for m in (300, 1000):
        i = fps(xv, m)
        print(f"| FPS {m} | {pv['mlp'][i].mean():.1f} | {(pv['RD'] - pv['mlp'])[i].mean():+.2f} | "
              f"{(pv['RDW'] - pv['mlp'])[i].mean():+.2f} |")
    print(f"| random 3000 | {pv['mlp'].mean():.1f} | {(pv['RD'] - pv['mlp']).mean():+.2f} | "
          f"{(pv['RDW'] - pv['mlp']).mean():+.2f} |")
    print(f"| test 5000 | {pt['mlp'].mean():.1f} | {(pt['RD'] - pt['mlp']).mean():+.2f} | "
          f"{(pt['RDW'] - pt['mlp']).mean():+.2f} |")

    print("\n### Overlap of the splits (k nearest neighbours among the 3000 validation and 5000 test poses)\n")
    print("| k | valid poses without a test neighbour | effective size of the test-matched weights |"
          " RD - MLP reweighted | RDW - MLP reweighted |\n|---|---|---|---|---|")
    labels = torch.cat([torch.zeros(len(xv)), torch.ones(len(xt))]).double()
    dist = torch.cdist(xv, torch.cat([xv, xt]))
    dist[torch.arange(len(xv)), torch.arange(len(xv))] = float("inf")
    for k in (20, 50):
        p = labels[dist.topk(k, largest=False).indices].mean(1)
        w = p / (1 - p).clamp(min=1e-3)
        ess = w.sum() ** 2 / (w ** 2).sum()
        f = lambda m: ((w * (pv[m] - pv["mlp"])).sum() / w.sum()).item()
        print(f"| {k} | {(p == 0).double().mean():.2f} | {ess:.0f} of 3000 | {f('RD'):+.2f} | {f('RDW'):+.2f} |")

    if figure:
        plot(bins, v, t, figure)


def plot(bins, v, t, path):
    import matplotlib.pyplot as plt
    import numpy as np

    fig, ax = plt.subplots(figsize=(5.2, 3.4), dpi=200)
    x = np.arange(len(bins))
    styles = [("RD", "valid", "#B5541F", "-", "o"), ("RD", "test", "#B5541F", "--", "o"),
              ("RDW", "valid", "#3C4043", "-", "s"), ("RDW", "test", "#3C4043", "--", "s")]
    for k, s, c, ls, mk in styles:
        ax.plot(x, [b[k, s] for _, b in bins], color=c, ls=ls, marker=mk, ms=4, lw=1.6,
                label=f"{'1536x3 RD' if k == 'RD' else '1024x2 RDW'} - MLP, {s}")
    ax.axhline(0, color="#999999", lw=0.8)
    ax.set_xticks(x, [b for b, _ in bins])
    ax.set_xlabel("pose difficulty: mean error of the three networks (mm)")
    ax.set_ylabel("difference to MLP 1536x6 (mm)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=2)
    fig.tight_layout()
    fig.savefig(path, transparent=True)
    print(f"\nfigure: {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--figure", default=None, help="write the difficulty plot here (png)")
    args = parser.parse_args()
    screening()
    valid_vs_test(args.figure)


if __name__ == "__main__":
    main()
