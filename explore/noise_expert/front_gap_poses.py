"""How many validation poses does the front-gap metric S need? For N poses (random subsets of the 1000, the same
poses for every row), S of the t91r5 rows is recomputed and compared with S on all 1000 poses and with the test
(the gap to s10's rough test front, docs/noise_expert_plan.md). The fronts stay those of the 1000 poses: S uses
their slope, and the paired differences come from the subset. From the root:

    PYTHONPATH=src python explore/noise_expert/front_gap_poses.py
"""
import sys
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau

sys.path.insert(0, str(Path(__file__).parent))
from front_gap import ANCHOR, ROWS, at, front, per_pose, trials  # noqa: E402

TEST_GAP = {"s10": 0.0, "ft_t0.03": -1.40, "kx12": -3.23, "kx123": -3.94, "kx123b": -3.91, "kx1234": -4.27,
            "kxp": -0.35}  # docs/noise_expert_plan.md, the check
SIZES = [100, 200, 300, 500, 750, 1000]
DRAWS = 500


def main():
    tr = trials()
    F, G = front(tr.values(), 0), front(tr.values(), 2)
    a0 = tr[ANCHOR["t91r5"]][1]
    base = per_pose("valid/s10_S1_t91r5")
    diff = {r: [x - b for x, b in zip(per_pose(f"valid/{r}_S1_t91r5"), base)] for r in ROWS}

    def s_of(r, idx):
        dm, db, da = (x[idx].mean() for x in diff[r])
        return ((dm - (at(F, a0 + da) - at(F, a0))) + (db - (at(G, a0 + da) - at(G, a0)))) / 2

    n = len(base[0])
    full = {r: s_of(r, np.arange(n)) for r in ROWS}
    rng = np.random.default_rng(0)
    print(f"validation t91r5, {DRAWS} random subsets per size; S in mm\n")
    print("| poses | τ with S on 1000 (median, 10%) | τ with test gap (median, 10%) | P(kx123 above ft) | "
          "P(kx123 above s10) | sd of S(kx123) − S(ft) |")
    print("|---|---|---|---|---|---|")
    for size in SIZES:
        t_full, t_test, above_ft, above_s10, d = [], [], [], [], []
        for _ in range(DRAWS if size < n else 1):
            idx = rng.choice(n, size, replace=False)
            s = {r: s_of(r, idx) for r in ROWS}
            t_full.append(kendalltau([s[r] for r in ROWS], [full[r] for r in ROWS])[0])
            t_test.append(kendalltau([s[r] for r in ROWS], [TEST_GAP[r] for r in ROWS])[0])
            above_ft.append(s["kx123"] < s["ft_t0.03"])
            above_s10.append(s["kx123"] < s["s10"])
            d.append(s["kx123"] - s["ft_t0.03"])
        q = lambda x: f"{np.median(x):+.2f}, {np.quantile(x, 0.1):+.2f}"  # noqa: E731
        print(f"| {size} | {q(t_full)} | {q(t_test)} | {np.mean(above_ft):.2f} | {np.mean(above_s10):.2f} | "
              f"{np.std(d):.2f} |")


if __name__ == "__main__":
    main()
