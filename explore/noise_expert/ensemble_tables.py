"""Levels 1 and 2 of the ensemble pilot (rules: ensemble_bands.py's docstring), VALIDATION only: all5 against kx123
(and kx123_b1536 for scale). Level 1: completion on V4 at t14 and t91r5, generation with the own sampler and ode_sde.
Level 2: denoising (adaptive SMC (1, 1) at 40 and 100 mm) and mesh recovery on 3DPW validation (seeds 0 and 1).
Reads band_valid.sh's outputs (PART=l1 and l2, copied to the Mac). Run from the root with the paths configured:

    PYTHONPATH=src python explore/noise_expert/ensemble_tables.py [l1] [l1b] [l2]
"""
import json
import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "explore/evaluation/generation_sampler"))
from band_tables import E, OCCLUSIONS, print_completion, print_denoising, print_hmr  # noqa: E402

ROWS = ["kx123", "kx123_b1536", "all5"]


def per_occlusion(row):
    for point in ("t14", "t91r5"):
        print(f"\n  {row} minus kx123 per occlusion, {point}: h, d mean, d best (mm), d APD (cm)")
        for occ in OCCLUSIONS:
            a, b = (torch.load(E / f"completion/cache/valid/{r}_V4_{point}/{occ}_metrics.pt", weights_only=False)["plain"]
                    for r in (row, "kx123"))
            dm = a["mpvpe"].mean(1) - b["mpvpe"].mean(1)
            db = a["mpvpe"].min(1).values - b["mpvpe"].min(1).values
            d = (dm + db) / 2
            print(f"    {occ:9s} h {d.mean():+.2f} ± {1.96 * d.std() / math.sqrt(len(d)):.2f}   "
                  f"mean {dm.mean():+.2f}  best {db.mean():+.2f}  APD {(a['apd'] - b['apd']).mean():+.2f}")


def generation():
    from hp.evaluation import generation as G
    cache = E / "generation_sampler/valid"
    table = []
    for label, folder in (("kx123 own (Mac)", "lam1"), ("kx123 ode_sde (Mac)", "ode_sde"),
                          ("kx123_b1536 own", "kx123_b1536_lam1"), ("kx123_b1536 ode_sde", "kx123_b1536_ode_sde"),
                          ("all5 own", "all5_lam1"), ("all5 ode_sde", "all5_ode_sde")):
        results = {s: json.loads((cache / folder / f"{s}.json").read_text())["result"] for s in ("generation", "harness")}
        table.append({"label": label, **G.numbers(results)})
    print("\ngeneration valid (8601 poses, 100 steps, one seed; kx123 rows on the Mac, the others on workstation1)")
    print(G.table(table, "valid"))
    print("\nworkstation1 control of kx123 own (generation_b1536/valid/results.jsonl):")
    for line in (E / "generation_b1536/valid/results.jsonl").read_text().splitlines():
        r = json.loads(line)
        print(f"  {r['label']:12s} FID_val {r['FID_val']:.4f}  APD {r['APD']:.2f}  W {r['wasserstein']:.2f}")


if __name__ == "__main__":
    parts = sys.argv[1:] or ["l1", "l2"]
    if "l1" in parts:
        print("==== LEVEL 1, VALIDATION, one seed ====")
        print_completion("valid", ROWS)
        per_occlusion("all5")
        generation()
    if "l1b" in parts:  # which members carry the gain (completion only)
        print("\n==== LEVEL 1b, VALIDATION, completion ====")
        print_completion("valid", ["kx123", "scr2k", "bag2k", "all5"])
        per_occlusion("scr2k")
    if "l2" in parts:
        print("\n==== LEVEL 2, VALIDATION ====")
        print_denoising("valid", ROWS[1:])
        print_hmr("valid", ROWS)
