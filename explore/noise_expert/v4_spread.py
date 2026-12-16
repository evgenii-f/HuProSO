"""Is the gap between V4 and the test explained by the spread between datasets? For every pair of the ten rows of
v4_consistency.py: the difference D of their mean MPVPE (mm) on V4 and on the test, the sd of D between V4's four
datasets, and the gap test - V4 in units of the sd expected if the datasets of both sets came from one population,
sd * sqrt(1/4 + 1/2) (V4 has four datasets, the test two: Transitions and SSM, taken as equal shares).

The sd comes from four values and the pairs share rows, so this is an order of magnitude, not a test.

    PYTHONPATH=src python explore/noise_expert/v4_spread.py
"""
import itertools
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import v4_consistency as C  # noqa: E402

labels = np.array(C.v4_labels())
v4 = {r: C.per_pose(C.CACHE / "valid" / f"{r}_V4_t14")[0].mean(1) for r in C.ROWS}
test = {r: C.per_pose(C.CACHE / f"{r}_T_t14")[0].mean(1) for r in C.ROWS}
v4["pc_c18_l0.5"] = C.per_pose(C.POSTHOC / "part1/completion/valid/posthoc_pc_c18_l0.5_t14")[0].mean(1)
test["pc_c18_l0.5"] = C.per_pose(C.POSTHOC / "completion/posthoc_pc_c18_l0.5_t14")[0].mean(1)
print("| a - b | V4 | test | sd between datasets | test - V4 | in expected sd |\n" + "|---" * 6 + "|")
z = []
for a, b in itertools.combinations(v4, 2):
    d = v4[a] - v4[b]
    by = np.array([d[labels == ds].mean() for ds in C.DATASETS])
    gap, sd = (test[a] - test[b]).mean() - by.mean(), by.std(ddof=1)
    z.append(gap / (sd * np.sqrt(1 / 4 + 1 / 2)))
    print(f"| {a} - {b} | {by.mean():+.2f} | {by.mean() + gap:+.2f} | {sd:.2f} | {gap:+.2f} | {z[-1]:+.1f} |")
print(f"\n{len(z)} pairs: root mean square {np.sqrt(np.mean(np.square(z))):.2f} (1 expected), "
      f"{np.mean(np.abs(z) < 1):.0%} within 1, largest {np.abs(z).max():.1f}")
