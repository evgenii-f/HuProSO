"""How the noise-expert rows rank on the held-out validation (explore/noise_expert/heldout_valid.py) against
PoseD-Flow's own validation, per dataset; the test is shown for information only (nothing is chosen on it).

Rows at t91r5: s10, ft t0.03, ft_full, kx12, kx123, kx123b, kx1234, kxp. Sets: PoseD-Flow's validation (1000 poses,
SMPL+H fits), the held-out set (1000 poses, SMPL-X fits), its 800 poses of PoseD-Flow's validation datasets (the
control for the SMPL-X fits), WEIZMANN alone (200), and each dataset. Paired differences against s10 on the same poses
(mean over hypotheses and occlusions, best of 10, APD) with 95% bootstrap intervals; Kendall tau of each set's mean
against the test mean.

    PYTHONPATH=src python explore/noise_expert/heldout_rank.py
"""
import sys
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau

sys.path.insert(0, str(Path(__file__).parent))
from front_gap import CACHE, per_pose  # noqa: E402
from heldout_valid import heldout_labels  # noqa: E402

ROWS = ["s10", "ft_t0.03", "ftfull_t0.03", "kx12", "kx123", "kx123b", "kx1234", "kxp"]
TEST = {"ftfull_t0.03": (86.73, 47.02, 6.47)}  # test only on the Mac as aggregates (report of 2026-12-02)


def test_of(row):
    if row in TEST:
        return TEST[row]
    return tuple(x.mean() for x in per_pose(f"{row}_T_t91r5"))


def boot(d, rng, n=2000):
    return np.quantile([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)], [0.025, 0.975])


def main():
    labels = np.array(heldout_labels())
    sets = {"PoseD-Flow valid": ("S1", None), "held-out, all": ("H", None),
            "held-out, 4 valid datasets": ("H", labels != "WEIZMANN"), "WEIZMANN": ("H", labels == "WEIZMANN")}
    sets |= {ds: ("H", labels == ds) for ds in ["HumanEva", "HDM05", "SFU", "MoSh"]}
    rows = [r for r in ROWS if (CACHE / f"valid/{r}_H_t91r5").exists() or r == "ftfull_t0.03"]
    test = {r: test_of(r) for r in rows}
    rng = np.random.default_rng(0)
    taus = {}
    for name, (tag, mask) in sets.items():
        have = [r for r in rows if (CACHE / f"valid/{r}_{tag}_t91r5").exists()]
        if "s10" not in have:
            continue
        base = [x if mask is None else x[mask] for x in per_pose(f"valid/s10_{tag}_t91r5")]
        print(f"\n{name} ({len(base[0])} poses); Δ against s10 on the same poses [95%], mm and cm\n")
        print("| row | mean | Δ mean | Δ best10 | Δ APD | test mean |")
        print("|---|---|---|---|---|---|")
        means = {}
        for r in have:
            v = [x if mask is None else x[mask] for x in per_pose(f"valid/{r}_{tag}_t91r5")]
            d = [a - b for a, b in zip(v, base)]
            lo, hi = boot(d[0], rng)
            means[r] = v[0].mean()
            print(f"| {r} | {v[0].mean():.2f} | {d[0].mean():+.2f} [{lo:+.2f}, {hi:+.2f}] | {d[1].mean():+.2f} | "
                  f"{d[2].mean():+.3f} | {test[r][0]:.2f} |")
        if len(means) > 2:
            ks = list(means)
            taus[name] = (kendalltau([means[k] for k in ks], [test[k][0] for k in ks])[0], len(ks))
    print("\nKendall tau of the set's mean against the test mean (information only):")
    for name, (t, n) in taus.items():
        print(f"  {name}: {t:+.2f} ({n} rows)")


if __name__ == "__main__":
    main()
