"""Energy score of pose completion from the cached per-pose metrics, with paired intervals.

With K hypotheses x_k of the hidden joints and the ground truth y, the unbiased energy score is

    ES = 1/K sum_k d(x_k, y) - 1/(2 K (K-1)) sum_{k != l} d(x_k, x_l),        lower is better.

With d the mean over the hidden joints of the Euclidean distance, which is the distance of both MPJPE and APD in
hp.evaluation.completion.metrics, it is exactly ES = MPJPE_mean - 5 * APD (mm, APD in cm), so it needs only the
cached metrics. It is a proper scoring rule (Gneiting and Raftery 2007), so neither narrower nor wider hypotheses can
improve it in expectation. With this per-joint distance it is the sum of the energy scores of the single joints: it
rewards the right distribution of every joint but does not see the correlations between joints. The strictly proper
version, the Euclidean norm over all hidden joints together, needs the cached hypotheses.

Rows: AMASS test (5000 poses), 3DPW test (3500) and V4 validation (1000), each against s10 t14 with paired 95%
bootstrap intervals (2000 resamples of the pose-occlusion pairs, seed 0); then every row per occlusion.

    python explore/evaluation/transfer_3dpw/energy_score.py    # seconds
"""
from pathlib import Path

import numpy as np
import torch

CACHE = Path("~/data/experiments/completion").expanduser()
OCCLUSIONS = ["left_leg", "legs", "arms", "trunk"]
SETS = {
    "AMASS test (5000)": ("cache", {
        "s10 t14": "RDW_b0_factorial_rsgm_posedflow_fact_RDW_s10,_rsgm_inpaint_mean_apd_rdw_b0_wide_t14",
        "kx123 t14": "kx123_T_t14",
        "DPoser, retrained, authors' settings": "DPoser:_their_full,_DPoser_method",
        "DPoser, authors' v1 checkpoint": "DPoser:_authors'_v1_checkpoint,_DPoser_method",
        "DPoser t3 (chosen on our validation)": "DPoser_full_dposer_posedflow_s10,_dposer_full_method_mean_apd_t3",
        "PoseD-Flow, their checkpoint": "PoseD-Flow:_their_checkpoint"}),
    "3DPW test (3500)": ("cache_3dpw", {
        "s10 t14": "s10_T_t14",
        "kx123 t14": "kx123_T_t14",
        "DPoser, retrained, authors' settings": "DPoser:_their_full,_DPoser_method",
        "DPoser t3 (chosen on our validation)": "DPoser_t3",
        "PoseD-Flow, their checkpoint": "PoseD-Flow:_their_checkpoint"}),
    "V4 validation (1000)": ("cache/valid", {
        "s10 t14": "s10_V4_t14",
        "kx123 t14": "kx123_V4_t14",
        "ft_t0.03 t14": "ft_t0.03_V4_t14",
        "s10 t91r5": "s10_V4_t91r5",
        "kx123 t91r5": "kx123_V4_t91r5"}),
}


def load(folder: Path) -> dict:
    """Per occlusion the cached metrics of a row: mpvpe and mpjpe [N, K] (mm), apd [N] (cm)."""
    out = {}
    for o in OCCLUSIONS:
        m = torch.load(folder / f"{o}_metrics.pt", weights_only=True)["plain"]
        out[o] = {k: torch.as_tensor(np.asarray(v)).double() for k, v in m.items()}
    return out


def summary(m: dict) -> dict:
    """Mean MPVPE, best-of-K MPVPE, mean MPJPE, APD and ES per pose [N]."""
    return {"mpvpe": m["mpvpe"].mean(1), "best": m["mpvpe"].min(1).values, "mpjpe": m["mpjpe"].mean(1),
            "apd": m["apd"], "es": m["mpjpe"].mean(1) - 5 * m["apd"]}


def boot(d: torch.Tensor, n: int = 2000) -> str:
    g = torch.Generator().manual_seed(0)
    b = d[torch.randint(len(d), (n, len(d)), generator=g)].mean(1)
    return f"{d.mean():+6.2f} [{b.quantile(0.025):+.2f}, {b.quantile(0.975):+.2f}]"


def main() -> None:
    for name, (sub, rows) in SETS.items():
        found = {}
        for label, row in rows.items():
            try:
                found[label] = load(CACHE / sub / row)
            except FileNotFoundError:
                print(f"  {label}: missing ({CACHE / sub / row})")
        if not found:
            continue
        print(f"\n{name}: mean MPVPE / best MPVPE / MPJPE / APD / ES (mm, APD in cm); "
              "paired dES vs the first row [95%]")
        per_pose = {label: {k: torch.cat([summary(m[o])[k] for o in OCCLUSIONS])
                            for k in ("mpvpe", "best", "mpjpe", "apd", "es")} for label, m in found.items()}
        base = next(iter(per_pose.values()))
        for label, p in per_pose.items():
            d = boot(p["es"] - base["es"]) if p is not base and len(p["es"]) == len(base["es"]) else ""
            print(f"  {label:38s} {p['mpvpe'].mean():7.2f} {p['best'].mean():7.2f} {p['mpjpe'].mean():7.2f} "
                  f"{p['apd'].mean():5.2f} {p['es'].mean():7.2f}  {d}")
        print("  per occlusion, mean / best / APD / ES:")
        for label, m in found.items():
            cells = []
            for o in OCCLUSIONS:
                s = summary(m[o])
                cells.append(f"{o} {s['mpvpe'].mean():6.1f}/{s['best'].mean():5.1f}/{s['apd'].mean():5.2f}/"
                             f"{s['es'].mean():5.1f}")
            print(f"  {label:38s} " + " | ".join(cells))


if __name__ == "__main__":
    main()
