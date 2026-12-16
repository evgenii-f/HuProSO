"""The tables of the continuum phase in docs/experiments/2026-12-02_small_noise_expert.md that
scripts/posthoc_continuum.py does not print.

1. Validation (V4): the continuum at length 1.0 minus the same cascade with hard switches, per number of J, over the 11
   cascades of study cascade (trial 0 and its 10 best trials).
2. Validation (V4, t14): pc_c18_l0.5 minus kx123 per occlusion.
3. Test (5000 poses, t14): mean per occlusion, mean / best of 10 and APD of s10, kx123, its two near copies from the
   expert grid, the test rows of study cascade and pc_c18_l0.5. Rows with a cache are paired against kx123 (95%
   bootstrap intervals over the poses); the others come from the tables of their logs, without an interval.

    PYTHONPATH=src python explore/noise_expert/posthoc_tables.py
"""
import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import posthoc_continuum as P  # noqa: E402

DATA = Path("~/data/experiments").expanduser()
CACHE = DATA / "completion" / "cache"
OCCLUSIONS = ["left_leg", "legs", "arms", "trunk"]
LOGS = [DATA / "regularization" / "cascade_test.log", DATA / "noise_expert" / "posthoc_gate.log"]


def per_pose(folder: Path) -> tuple:
    """Mean and best of 10 (mm) and APD (cm), each [occlusion, pose]."""
    m = [torch.load(folder / f"{o}_metrics.pt", weights_only=True)["plain"] for o in OCCLUSIONS]
    n = len(m[0]["apd"])
    e = torch.stack([x["mpvpe"] if x["mpvpe"].shape[0] == n else x["mpvpe"].T for x in m])
    return e.mean(-1), e.min(-1).values, torch.stack([x["apd"] for x in m])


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


if __name__ == "__main__":
    by_metric()
    v4()
    test()
