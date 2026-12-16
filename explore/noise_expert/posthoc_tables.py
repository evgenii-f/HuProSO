"""The tables of the continuum phase in docs/experiments/2026-12-02_small_noise_expert.md that
scripts/posthoc_continuum.py does not print.

1. Validation (V4): the continuum at length 1.0 minus the same cascade with hard switches, per number of J, over the 11
   cascades of study cascade (trial 0 and its 10 best trials).
2. Validation (V4, t14): pc_c18_l0.5 minus kx123 per occlusion and per dataset.
3. Test (5000 poses, t14): mean per occlusion, mean / best of 10 and APD of s10, kx123, its two near copies from the
   expert grid, the test rows of study cascade and pc_c18_l0.5. Rows with a cache are paired against kx123 (95%
   bootstrap intervals over the poses); the others come from the tables of their logs, without an interval.
4. Test: pc_c18_l0.5 minus kx123 per occlusion, paired, with the share of poses where it is worse.
5. Was the evaluation the same? The correlation of the 10 hypotheses' errors within a pose (each pose's mean
   subtracted) between two rows: high if both saw the same poses and noise, about 0 if not. The control shifts the
   hypotheses by one.
6. The training path, validation only: the same mixing (length 1.0) of the experts of cascade trial 0 (kx123's recipe
   in the study) and of kx123 itself, on V4. The two ran with different noise (the old V4 rows without --together), so
   their hypotheses are not paired, only their poses.

    PYTHONPATH=src python explore/noise_expert/posthoc_tables.py
"""
import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).parent))

import posthoc_continuum as P  # noqa: E402
from v4_valid import v4_labels  # noqa: E402

DATA = Path("~/data/experiments").expanduser()
CACHE = DATA / "completion" / "cache"
OCCLUSIONS = ["left_leg", "legs", "arms", "trunk"]
TEST_ROW = P.OUT / "eval" / "completion" / "posthoc_pc_c18_l0.5_t14"
LOGS = [DATA / "regularization" / "cascade_test.log", DATA / "noise_expert" / "posthoc_gate.log"]


def metrics(folder: Path) -> tuple:
    """MPVPE (mm) [occlusion, pose, hypothesis] and APD (cm) [occlusion, pose]."""
    m = [torch.load(folder / f"{o}_metrics.pt", weights_only=True)["plain"] for o in OCCLUSIONS]
    n = len(m[0]["apd"])
    return (torch.stack([x["mpvpe"] if x["mpvpe"].shape[0] == n else x["mpvpe"].T for x in m]),
            torch.stack([x["apd"] for x in m]))


def per_pose(folder: Path) -> tuple:
    """Mean and best of 10 (mm) and APD (cm), each [occlusion, pose]."""
    e, apd = metrics(folder)
    return e.mean(-1), e.min(-1).values, apd


def within(a: torch.Tensor, b: torch.Tensor) -> float:
    """Correlation of the hypotheses' errors [pose, hypothesis] of two rows, each pose's mean subtracted."""
    a, b = a - a.mean(1, keepdim=True), b - b.mean(1, keepdim=True)
    return ((a * b).sum() / (a.pow(2).sum() * b.pow(2).sum()).sqrt()).item()


def interval(d: torch.Tensor, draws: int = 2000) -> str:
    index = torch.randint(len(d), (draws, len(d)), generator=torch.Generator().manual_seed(0))
    b = d[index].mean(1)
    return f"{d.mean():+.2f} [{b.quantile(0.025):+.2f}, {b.quantile(0.975):+.2f}]"


def by_metric():
    pool, rows = P.pool(), [f"pc_c{k}_l1.0" for k in [0] + P.TOP]
    pairs = [(pool[r], pool[f"cascade trial {r[4:].split('_')[0]}"]) for r in rows]
    print("1. Continuum at length 1.0 minus the hard cascade, validation, 11 cascades\n")
    print("| number | mean difference | lower in | share of ΔJ |\n|---|---|---|---|")
    for k in ("mean", "best", "apd", "w", "den100"):
        d = [a[k] - b[k] for a, b in pairs]
        share = "" if k == "apd" else f"{sum(25 * math.log(a[k] / b[k]) for a, b in pairs) / len(pairs):+.2f}"
        print(f"| {k} | {sum(d) / len(d):+.2f} | {sum(x < 0 for x in d)} of {len(d)} | {share} |")


def v4():
    ref = per_pose(CACHE / "valid" / "kx123_V4_t14")
    row = per_pose(next(P.OUT.glob("eval/part*/completion/valid/posthoc_pc_c18_l0.5_t14")))
    print("\n2. pc_c18_l0.5 minus kx123 on V4 (1000 poses), mm\n")
    print("| number | " + " | ".join(OCCLUSIONS) + " | all |\n|---|---|---|---|---|---|")
    for name, a, b in (("mean", row[0], ref[0]), ("best of 10", row[1], ref[1])):
        d = (a - b).mean(1)
        print(f"| {name} | " + " | ".join(f"{x:+.2f}" for x in d) + f" | {d.mean():+.2f} |")
    labels = list(v4_labels())  # in the order of the evaluation, not of labels.json
    print("\n| dataset | Δ mean | Δ best of 10 |\n|---|---|---|")
    for s in ("HumanEva", "HDM05", "SFU", "MoSh"):
        pick = torch.tensor([x == s for x in labels])
        print(f"| {s} | " + " | ".join(interval((row[i] - ref[i]).mean(0)[pick]) for i in (0, 1)) + " |")


def test():
    print("\n3. The test (5000 poses, t14), mm, APD in cm; the differences against kx123\n")
    print("| row | " + " | ".join(OCCLUSIONS) + " | mean | best of 10 | APD | Δ mean | Δ best of 10 |")
    print("|---" * 10 + "|")
    ref = per_pose(CACHE / "kx123_T_t14")
    base = ref[0].mean().item(), ref[1].mean().item()
    for name in ("s10", "kx123", "g3_1024x2_d01_s10", "g3_1024x2_d01_s11"):
        mean, best, apd = per_pose(CACHE / f"{name}_T_t14")
        delta = ["", ""] if name == "kx123" else [interval((mean - ref[0]).mean(0)), interval((best - ref[1]).mean(0))]
        print(f"| {name} | " + " | ".join(f"{x:.2f}" for x in mean.mean(1))
              + f" | {mean.mean():.2f} | {best.mean():.2f} | {apd.mean():.2f} | " + " | ".join(delta) + " |")
    for log in LOGS:
        for text in log.read_text(errors="replace").split("\ntest (5000 poses")[1:]:
            line = next(x for x in text.splitlines() if x.startswith("| ") and " t14 |" in x)
            cells = [c.strip() for c in line.strip("| ").split("|")]
            mean, best = float(cells[5]), float(cells[6])
            print("| " + " | ".join(cells) + f" | {mean - base[0]:+.2f} | {best - base[1]:+.2f} |")


def paired_test():
    row, ref = per_pose(TEST_ROW), per_pose(CACHE / "kx123_T_t14")
    print("\n4. pc_c18_l0.5 minus kx123 on the test, paired, mm [95% over the poses]\n")
    print("| occlusion | Δ mean | Δ best of 10 | worse in mean |\n|---|---|---|---|")
    for i, o in enumerate(OCCLUSIONS):
        d = row[0][i] - ref[0][i]
        print(f"| {o} | {interval(d)} | {interval(row[1][i] - ref[1][i])} | {100 * (d > 0).double().mean():.1f}% |")
    d = (row[0] - ref[0]).mean(0)
    print(f"| all | {interval(d)} | {interval((row[1] - ref[1]).mean(0))} | {100 * (d > 0).double().mean():.1f}% |")


def same_evaluation():
    ref = metrics(CACHE / "kx123_T_t14")[0]
    print("\n5. Correlation of the hypotheses' errors with kx123 within a pose, test\n")
    print("| row | " + " | ".join(OCCLUSIONS) + " | lowest batch of 250 |\n|---|---|---|---|---|---|")
    rows = {"pc_c18_l0.5": metrics(TEST_ROW)[0], "kx123, hypotheses shifted by one": ref.roll(1, -1)}
    rows.update({n: metrics(CACHE / f"{n}_T_t14")[0] for n in ("g3_1024x2_d01_s11", "s10")})
    for name, e in rows.items():
        low = min(within(a, b) for x, y in zip(e, ref) for a, b in zip(x.split(250), y.split(250)))
        print(f"| {name} | " + " | ".join(f"{within(x, y):.3f}" for x, y in zip(e, ref)) + f" | {low:.3f} |")


def training_path():
    new = metrics(next(P.OUT.glob("eval/part*/completion/valid/posthoc_pc_c0_l1.0_t14")))[0]
    old = metrics(CACHE / "valid" / "pc3_l1.0_V4_t14")[0]
    print("\n6. pc_c0_l1.0 (trial 0's experts) minus pc3_l1.0 (kx123's) on V4, mm\n")
    print(f"mean {interval((new - old).mean(-1).mean(0))}; per occlusion "
          + ", ".join(f"{o} {a:.2f} / {b:.2f}" for o, a, b in zip(OCCLUSIONS, new.mean((1, 2)), old.mean((1, 2))))
          + "; within-pose correlation " + ", ".join(f"{within(a, b):.2f}" for a, b in zip(new, old)))


if __name__ == "__main__":
    by_metric()
    v4()
    test()
    paired_test()
    same_evaluation()
    training_path()
