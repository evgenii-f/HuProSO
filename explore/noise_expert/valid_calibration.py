"""How well candidate validation sets order the rows whose test results we know (a check, not a choice of rows).

Rows: s10, ft t0.03, kx12, kx123, kx123b, kx1234, kxp at t91r5 and s10, ft t0.03, kx123 at t14. Candidate sets, all
with the same rows where they exist:

    S1 raw     PoseD-Flow's validation, 1000 poses as drawn (86% HDM05, explore/noise_expert/valid_labels.py)
    S1 macro   the same poses, equal weight per dataset (HumanEva, HDM05, SFU; MoSh is absent from the file)
    H raw      the held-out set (SMPL-X fits, explore/noise_expert/heldout_valid.py), all 1000 poses
    H macro4   its 800 poses of the four validation datasets, equal weight (200 each)
    V4         HumanEva, HDM05, SFU, MoSh, 250 each, SMPL+H fits (explore/noise_expert/v4_valid.py)

For every pair of rows that both a set and the test have, the test difference (mean over hypotheses and occlusions)
is called significant when its paired 95% bootstrap interval excludes 0; the set "agrees" when its point difference
has the same sign. Printed per set: agreeing / significant pairs, and Kendall tau of the means (information).

    PYTHONPATH=src python explore/noise_expert/valid_calibration.py
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau

sys.path.insert(0, str(Path(__file__).parent))
from front_gap import CACHE, per_pose  # noqa: E402
from heldout_valid import heldout_labels  # noqa: E402
from v4_valid import v4_labels  # noqa: E402

ROWS = [(r, "t91r5") for r in ["s10", "ft_t0.03", "kx12", "kx123", "kx123b", "kx1234", "kxp"]]
ROWS += [(r, "t14") for r in ["s10", "ft_t0.03", "kx123"]]
LABELS = Path("~/data/AMASS_rotations_posedflow_c10/valid_labels.json").expanduser()


def s1_labels(n=1000, seed=0):
    import torch
    labels = json.loads(LABELS.read_text())["labels"]
    pick = torch.randperm(len(labels), generator=torch.Generator().manual_seed(seed))[:n]
    return np.array([labels[i] for i in pick])


def weights(labels, keep):
    """Equal weight per dataset among `keep`, uniform within a dataset; 0 elsewhere."""
    w = np.zeros(len(labels))
    for ds in keep:
        m = labels == ds
        w[m] = 1.0 / (m.sum() * len(keep))
    return w


def means(tag, w):
    out = {}
    for r, s in ROWS:
        if (CACHE / f"valid/{r}_{tag}_{s}").exists():
            out[(r, s)] = float(per_pose(f"valid/{r}_{tag}_{s}")[0] @ w)
    return out


def test_pairs(rng, n_boot=2000):
    m = {k: per_pose(f"{k[0]}_T_{k[1]}")[0] for k in ROWS}
    sig = {}
    for a, b in itertools.combinations(ROWS, 2):
        d = m[a] - m[b]
        boots = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)]
        lo, hi = np.quantile(boots, [0.025, 0.975])
        sig[(a, b)] = (d.mean(), lo > 0 or hi < 0)
    return {k: v.mean() for k, v in m.items()}, sig


def main():
    rng = np.random.default_rng(0)
    test, sig = test_pairs(rng)
    s1, h = s1_labels(), np.array(heldout_labels())
    sets = {"S1 raw": ("S1", np.full(1000, 1e-3)),
            "S1 macro": ("S1", weights(s1, ["HumanEva", "HDM05", "SFU"])),
            "H raw": ("H", np.full(1000, 1e-3)),
            "H macro4": ("H", weights(h, ["HumanEva", "HDM05", "SFU", "MoSh"])),
            "V4": ("V4", np.full(1000, 1e-3))}
    print("| set | rows | agree / significant test pairs | Kendall tau vs test (info) |")
    print("|---|---|---|---|")
    detail = {}
    for name, (tag, w) in sets.items():
        v = means(tag, w)
        if not v:
            continue
        pairs = [(p, d) for p, (d, s) in sig.items() if s and p[0] in v and p[1] in v]
        agree = [np.sign(v[a] - v[b]) == np.sign(d) for (a, b), d in pairs]
        tau = kendalltau([v[k] for k in v], [test[k] for k in v])[0]
        print(f"| {name} | {len(v)} | {sum(agree)} / {len(pairs)} | {tau:+.2f} |")
        detail[name] = v
    print("\nmeans (mm), Δ against s10 at the same setting:\n")
    print("| row | test | " + " | ".join(detail) + " |")
    print("|---|---|" + "---|" * len(detail))
    for k in ROWS:
        base = ("s10", k[1])
        cells = [f"{v[k] - v[base]:+.2f}" if k in v and base in v else "–" for v in detail.values()]
        print(f"| {k[0]} {k[1]} | {test[k] - test[base]:+.2f} | " + " | ".join(cells) + " |")
    print("\nt14 vs t91r5 of the same row (Δ = t14 − t91r5):")
    for r in ["s10", "ft_t0.03", "kx123"]:
        a, b = (r, "t14"), (r, "t91r5")
        cells = [f"{v[a] - v[b]:+.2f}" if a in v and b in v else "–" for v in detail.values()]
        print(f"  {r}: test {test[a] - test[b]:+.2f} | " + " | ".join(f"{n} {c}" for n, c in zip(detail, cells)))
    lab = np.array(v4_labels())
    dss = ["HumanEva", "HDM05", "SFU", "MoSh"]
    print("\nV4 per dataset, Δ mean against s10 at the same setting (mm; 250 poses each):\n")
    print("| row | test | " + " | ".join(dss) + " | V4 |")
    print("|---|---|" + "---|" * (len(dss) + 1))
    for k in ROWS:
        if k[0] == "s10" or not (CACHE / f"valid/{k[0]}_V4_{k[1]}").exists():
            continue
        d = per_pose(f"valid/{k[0]}_V4_{k[1]}")[0] - per_pose(f"valid/s10_V4_{k[1]}")[0]
        cells = [f"{d[lab == ds].mean():+.2f}" for ds in dss]
        print(f"| {k[0]} {k[1]} | {test[k] - test[('s10', k[1])]:+.2f} | " + " | ".join(cells) + f" | {d.mean():+.2f} |")


if __name__ == "__main__":
    main()
