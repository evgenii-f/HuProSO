"""Does the consistency of a gain over V4's datasets or occlusions say whether it holds on the test? A check of rules on
rows whose test results are known; it chooses no row and no setting.

A pair (a, b) is two rows at t14 with per-pose metrics on V4 (1000 poses) and on the test (5000). Its difference D is
the mean MPVPE of a minus that of b, mm, per pose (mean of 10 hypotheses), dataset and occlusion; D < 0: a is better.
The rules, written down before the cells were looked at, all read V4 only and claim "a is better than b" if:

    mean       D over all poses and occlusions is below 0 and its 95% interval excludes 0 (the present way)
    gate       mean, and (D mean + D best of 10) / 2 <= -1 mm (the gate of 2026-12-15, at one seed)
    datasets   mean, and D < 0 in each of the four datasets (over the occlusions)
    occlusions mean, and D < 0 in each of the four occlusions (over the datasets)
    no harm    mean, and no cell of dataset x occlusion has an interval above 0
    new domain the 95% prediction interval of D for one more dataset, from the four datasets' D (t with 3 degrees of
               freedom, sd * sqrt(1 + 1/4)), is below 0

Known before the script was written, so not a blind check: on V4 HumanEva and HDM05 have kx123 worse than s10 at t14
(+0.43, +2.66), and pc_c18_l0.5 gains 0.63 mm on the trunk against kx123, where the test has it 1.96 mm worse.

A claim is right if the test has D < 0 with an interval that excludes 0, wrong if the test has D > 0 with one. The
intervals are 95% bootstrap intervals over the poses; poses of one sequence are not independent, so they are too narrow.

    PYTHONPATH=src python explore/noise_expert/v4_consistency.py [--regularization]

--regularization adds trials 18 and 0 of study cascade at seeds 10 and 11 (V4) and the five test rows, from
~/data/experiments/regularization/cascade/eval_ws1 and eval_ws2.
"""
import argparse
import itertools
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import t as student

sys.path.insert(0, str(Path(__file__).parent))
from v4_valid import v4_labels  # noqa: E402

DATA = Path("~/data/experiments").expanduser()
CACHE = DATA / "completion" / "cache"
POSTHOC = DATA / "noise_expert" / "posthoc" / "eval"
REG = DATA / "regularization" / "cascade"
OCC = ["left_leg", "legs", "arms", "trunk"]
DATASETS = ["HumanEva", "HDM05", "SFU", "MoSh"]
ROWS = ["s10", "ft_t0.03", "kx123", "g3_1024x2_d01_s10", "g3_1024x2_d01_s11", "g3_2048x2_d01_s10",
        "g3_512x2_d01_s10", "g5_512x5_d01_s10", "g7_1024x2_d01_s10"]
RULES = ["mean", "gate", "datasets", "occlusions", "no harm", "new domain"]
DRAWS = 2000


def per_pose(folder: Path) -> tuple:
    """Mean and best of 10, mm, each [pose, occlusion]."""
    m = [torch.load(folder / f"{o}_metrics.pt", weights_only=True)["plain"]["mpvpe"].double() for o in OCC]
    e = torch.stack(m, 1)                                     # [pose, occlusion, hypothesis]
    assert e.shape[2] == 10, (folder, e.shape)
    return e.mean(-1).numpy(), e.min(-1).values.numpy()


def interval(d: np.ndarray, seed: int = 0) -> tuple:
    """Mean of d [poses] and its 95% bootstrap interval."""
    index = np.random.default_rng(seed).integers(len(d), size=(DRAWS, len(d)))
    return d.mean(), *np.quantile(d[index].mean(1), [0.025, 0.975])


def stratified(d: np.ndarray, labels: np.ndarray, seed: int = 0) -> tuple:
    """As interval, with every dataset of equal weight (V4 has 250 poses of each) and resampled within itself."""
    rng = np.random.default_rng(seed)
    parts = [d[labels == ds] for ds in DATASETS]
    draws = np.mean([p[rng.integers(len(p), size=(DRAWS, len(p)))].mean(1) for p in parts], 0)
    return np.mean([p.mean() for p in parts]), *np.quantile(draws, [0.025, 0.975])


def new_domain(by_dataset: np.ndarray) -> tuple:
    """The 95% prediction interval of D on one more dataset, if it came from the same population as the four."""
    k = len(by_dataset)
    half = student.ppf(0.975, k - 1) * by_dataset.std(ddof=1) * np.sqrt(1 + 1 / k)
    return by_dataset.mean() - half, by_dataset.mean() + half


def rules(a: tuple, b: tuple, labels: np.ndarray) -> tuple:
    """(rule -> does it claim that a is better than b, the numbers) on V4."""
    d, best = a[0] - b[0], a[1] - b[1]
    total = stratified(d.mean(1), labels)
    cells = np.array([[d[labels == ds, o].mean() for o in range(4)] for ds in DATASETS])
    harm = any(interval(d[labels == ds, o])[1] > 0 for ds in DATASETS for o in range(4))
    h = (total[0] + stratified(best.mean(1), labels)[0]) / 2
    low, high = new_domain(cells.mean(1))
    ok = total[2] < 0
    claim = {"mean": ok, "gate": ok and h <= -1, "datasets": ok and (cells.mean(1) < 0).all(),
             "occlusions": ok and (cells.mean(0) < 0).all(), "no harm": ok and not harm, "new domain": high < 0}
    return claim, dict(total=total, h=h, cells=cells, domain=(low, high))


def show(name: str, a: tuple, b: tuple, labels: np.ndarray, test: tuple = None) -> None:
    claim, n = rules(a, b, labels)
    d = a[0] - b[0]
    print(f"\n{name}: V4 {n['total'][0]:+.2f} [{n['total'][1]:+.2f}, {n['total'][2]:+.2f}], h {n['h']:+.2f}, "
          f"new dataset [{n['domain'][0]:+.2f}, {n['domain'][1]:+.2f}] mm")
    print("| dataset | " + " | ".join(OCC) + " | all |\n" + "|---" * 6 + "|")
    for i, ds in enumerate(DATASETS):
        cell = [interval(d[labels == ds, o]) for o in range(4)]
        print(f"| {ds} | " + " | ".join(f"{m:+.2f}{'*' if lo > 0 or hi < 0 else ''}" for m, lo, hi in cell)
              + f" | {n['cells'][i].mean():+.2f} |")
    print("| V4 | " + " | ".join(f"{x:+.2f}" for x in n["cells"].mean(0)) + f" | {n['total'][0]:+.2f} |")
    if test is not None:
        t = [interval(test[:, o]) for o in range(4)] + [interval(test.mean(1))]
        print("| test | " + " | ".join(f"{m:+.2f}{'*' if lo > 0 or hi < 0 else ''}" for m, lo, hi in t) + " |")
        print(f"test, all: {t[-1][0]:+.2f} [{t[-1][1]:+.2f}, {t[-1][2]:+.2f}]")
    print("claims 'better': " + ", ".join(f"{r} {'yes' if claim[r] else 'no'}" for r in RULES))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--regularization", action="store_true")
    args = parser.parse_args()
    labels = np.array(v4_labels())
    v4 = {r: per_pose(CACHE / "valid" / f"{r}_V4_t14") for r in ROWS}
    test = {r: per_pose(CACHE / f"{r}_T_t14") for r in ROWS}
    v4["pc_c18_l0.5"] = per_pose(POSTHOC / "part1/completion/valid/posthoc_pc_c18_l0.5_t14")
    test["pc_c18_l0.5"] = per_pose(POSTHOC / "completion/posthoc_pc_c18_l0.5_t14")
    if args.regularization:
        ws1, ws2 = REG / "eval_ws1/completion", REG / "eval_ws2/completion"
        name = "regularization_cascade"
        seeds = {10: [per_pose(ws1 / "valid" / f"{name}_trial_{n}_t14") for n in (18, 0)],
                 11: [per_pose(ws2 / "valid" / f"{name}_seed11_trial_{n}_t14") for n in (18, 0)]}
        for seed, (a, b) in seeds.items():
            show(f"trial 18 - trial 0, seed {seed}", a, b, labels)
        for n in (18, 17, 12, 11, 16):
            v4[f"trial {n}"] = per_pose(ws1 / "valid" / f"{name}_trial_{n}_t14")
            test[f"trial {n}"] = per_pose(ws2 / f"{name}_trial_{n}_t14")
            show(f"trial {n} - kx123", v4[f"trial {n}"], v4["kx123"], labels, test[f"trial {n}"][0] - test["kx123"][0])
    for a, b in (("pc_c18_l0.5", "kx123"), ("kx123", "s10"), ("kx123", "ft_t0.03"), ("g3_1024x2_d01_s11", "kx123")):
        show(f"{a} - {b}", v4[a], v4[b], labels, test[a][0] - test[b][0])

    print(f"\nEvery ordered pair of the {len(v4)} rows: claims 'a better than b' on V4 and the test's verdict")
    count = {g: {r: [0, 0, 0] for r in RULES} for g in ("large", "small")}
    truth = dict(large=0, small=0)
    for a, b in itertools.permutations(v4, 2):
        m, lo, hi = interval((test[a][0] - test[b][0]).mean(1))
        claim, _ = rules(v4[a], v4[b], labels)
        g = "large" if abs(m) >= 1 else "small"
        truth[g] += hi < 0
        for r in RULES:
            if claim[r]:
                count[g][r][0 if hi < 0 else 1 if lo > 0 else 2] += 1
    for g, label in (("large", "|D| on the test >= 1 mm"), ("small", "|D| on the test < 1 mm")):
        print(f"\n{label}: {truth[g]} pairs that the test separates\n| rule | right | wrong | test undecided | missed |")
        print("|---" * 5 + "|")
        for r in RULES:
            right, wrong, open_ = count[g][r]
            print(f"| {r} | {right} | {wrong} | {open_} | {truth[g] - right} |")


if __name__ == "__main__":
    main()
