"""Energy score of completion from the cached per-pose metrics, and the loss from the AMASS test to 3DPW.

ES = E d(X, y) - 1/2 E d(X, X') with d the mean distance over the hidden joints: MPJPE_mean (mm) - 5 APD (APD in cm,
the unbiased K(K-1) mean of the same distance), lower is better. It is a sum of per-joint energy scores (proper, but
blind to correlations between joints). Paired 95% bootstrap intervals over poses (2000 draws, seed 0) against s10 t14,
for ES and for (d mean + d best of 10) / 2. Read-only. Written with the cross-branch review session (2026-12-12).
Report: docs/experiments/2026-12-02_small_noise_expert.md, section "2026-12-11: check on 3DPW".

    PYTHONPATH=src python explore/noise_expert/energy_score.py
"""
from pathlib import Path

import numpy as np
import torch

C = Path("~/data/experiments/completion").expanduser()
OCC = ["left_leg", "legs", "arms", "trunk"]
SETS = {
    "AMASS test (5000)": ("cache", {
        "s10 t14": "RDW_b0_factorial_rsgm_posedflow_fact_RDW_s10,_rsgm_inpaint_mean_apd_rdw_b0_wide_t14",
        "kx123 t14": "kx123_T_t14",
        "DPoser, authors' settings": "DPoser:_their_full,_DPoser_method",
        "DPoser t3": "DPoser_full_dposer_posedflow_s10,_dposer_full_method_mean_apd_t3",
        "PoseD-Flow, authors'": "PoseD-Flow:_their_checkpoint"}),
    "3DPW test (3500)": ("cache_3dpw", {
        "s10 t14": "s10_T_t14", "kx123 t14": "kx123_T_t14", "g3_1024x2_d01_s11 t14": "g3_1024x2_d01_s11_T_t14",
        "DPoser, authors' settings": "DPoser:_their_full,_DPoser_method", "DPoser t3": "DPoser_t3",
        "PoseD-Flow, authors'": "PoseD-Flow:_their_checkpoint"}),
    "V4 validation (1000)": ("cache/valid", {
        "s10 t14": "s10_V4_t14", "kx123 t14": "kx123_V4_t14", "ft_t0.03 t14": "ft_t0.03_V4_t14",
        "s10 t91r5": "s10_V4_t91r5", "kx123 t91r5": "kx123_V4_t91r5"}),
}


def per_pose(path):
    out = {k: [] for k in ("mean", "best", "mpjpe", "apd")}
    for o in OCC:
        m = torch.load(path / f"{o}_metrics.pt", weights_only=True)["plain"]
        v = torch.as_tensor(np.asarray(m["mpvpe"])).double()
        v = v * 1000 if v.mean() < 10 else v
        j = torch.as_tensor(np.asarray(m["mpjpe"])).double()
        j = j * 1000 if j.mean() < 10 else j
        out["mean"].append(v.mean(1))
        out["best"].append(v.min(1).values)
        out["mpjpe"].append(j.mean(1))
        out["apd"].append(torch.as_tensor(np.asarray(m["apd"])).double())
    out = {k: torch.cat(v).numpy() for k, v in out.items()}  # [4 * poses]
    out["es"] = out["mpjpe"] - 5 * out["apd"]
    return out


def ci(d):
    draws = np.random.default_rng(0).integers(0, len(d), (2000, len(d)))
    lo, hi = np.quantile(d[draws].mean(1), [0.025, 0.975])
    return f"{d.mean():+.2f} [{lo:+.2f}, {hi:+.2f}]"


def main():
    means = {}
    for name, (sub, rows) in SETS.items():
        print(f"\n{name}: mean / best of 10 / MPJPE (mm) / APD (cm) / ES (mm); paired against s10 t14\n")
        print("| row | mean | best of 10 | MPJPE | APD | ES | d ES | (d mean + d best10) / 2 |")
        print("|---|---|---|---|---|---|---|---|")
        base = None
        for label, row in rows.items():
            if not all((C / sub / row / f"{o}_metrics.pt").exists() for o in OCC):
                print(f"| {label} | missing | | | | | | |")
                continue
            p = per_pose(C / sub / row)
            means[name, label] = p["mean"].mean(), p["best"].mean()
            if base is None:
                base, d = p, ("0", "0")
            else:
                d = (ci(p["es"] - base["es"]), ci((p["mean"] + p["best"] - base["mean"] - base["best"]) / 2))
            print(f"| {label} | {p['mean'].mean():.2f} | {p['best'].mean():.2f} | {p['mpjpe'].mean():.2f} | "
                  f"{p['apd'].mean():.2f} | {p['es'].mean():.2f} | {d[0]} | {d[1]} |")
    a, b = "AMASS test (5000)", "3DPW test (3500)"
    print("\nLoss from the AMASS test to 3DPW (mm): d mean / d best of 10")
    for (s, label), (m, k) in means.items():
        if s == a and (b, label) in means:
            m2, k2 = means[b, label]
            print(f"  {label}: {m2 - m:+.1f} / {k2 - k:+.1f}")


if __name__ == "__main__":
    main()
