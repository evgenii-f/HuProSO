"""Levels 1 and 2 of the ensemble pilot (rules: ensemble_bands.py's docstring), VALIDATION only: all5 against kx123
(and kx123_b1536 for scale). Level 1: completion on V4 at t14 and t91r5, generation with the own sampler and ode_sde.
Level 2: denoising (adaptive SMC (1, 1) at 40 and 100 mm) and mesh recovery on 3DPW validation (seeds 0 and 1).
Reads band_valid.sh's outputs (PART=l1 and l2, copied to the Mac). Run from the root with the paths configured:

    PYTHONPATH=src python explore/noise_expert/ensemble_tables.py [l1] [l1b] [l2] [l1c] [valid2k] [test2k] [v4ds]

l1c: completion of the rows of Level 1c (scr_s20, scr2, scr2k, scr4k, all5, scr2k_b1536 when there); valid2k:
scr2k's validation on generation, denoising and HMR; test2k: the TEST of scr2k against kx123, once (ensemble_night.sh);
v4ds: h of scr2k, all5, scr4k and kx123_b1536 against kx123 on V4 per dataset and occlusion (where the V4 gain is).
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


def generation(rows=("kx123_b1536", "all5")):
    from hp.evaluation import generation as G
    cache = E / "generation_sampler/valid"
    table = []
    pairs = [("kx123 own (Mac)", "lam1"), ("kx123 ode_sde (Mac)", "ode_sde")]
    for row in rows:
        pairs += [(f"{row} own", f"{row}_lam1"), (f"{row} ode_sde", f"{row}_ode_sde")]
    for label, folder in pairs:
        results = {s: json.loads((cache / folder / f"{s}.json").read_text())["result"] for s in ("generation", "harness")}
        table.append({"label": label, **G.numbers(results)})
    print("\ngeneration valid (8601 poses, 100 steps, one seed; kx123 rows on the Mac, the others on workstation1)")
    print(G.table(table, "valid"))
    print("\nworkstation1 control of kx123 own (generation_b1536/valid/results.jsonl):")
    for line in (E / "generation_b1536/valid/results.jsonl").read_text().splitlines():
        r = json.loads(line)
        print(f"  {r['label']:12s} FID_val {r['FID_val']:.4f}  APD {r['APD']:.2f}  W {r['wasserstein']:.2f}")


def completed(tag):
    return all((E / f"completion/cache/valid/{tag}_V4_{p}/trunk_metrics.pt").is_file() for p in ("t14", "t91r5"))


def generation_test(tag):
    from hp.evaluation import generation as G
    table = []
    for label, folder in ((f"{tag} own", E / f"posedflow_comparison/cache/{tag}"),
                          ("kx123 ode_sde", E / "generation_sampler/test/ode_sde"),
                          (f"{tag} ode_sde", E / f"generation_sampler/test/{tag}_ode_sde")):
        results = {s: json.loads((folder / f"{s}.json").read_text())["result"] for s in ("paper", "harness")}
        table.append({"label": label, **G.numbers(results)})
    print("\ngeneration test (54200 poses; FID against the training poses as in PoseD-Flow's protocol). kx123 own: "
          "noise_expert/generation_test_kx.log (FID 0.0121, APD 14.94, dNN 0.0720, W 16.33, log-lik. 146.75)")
    print(G.table(table, "test"))


def hmr_test(tag):
    from argparse import Namespace
    from anneal_ehf import compare
    name = "kx123_330_14_w50_toes_s{}.pt"
    print(f"\nmesh recovery, EHF test (100 images), anneal kx123_330_14_w50_toes, seeds 0 1 2: {tag}")
    compare(Namespace(first=str(E / "hmr/anneal_ehf" / name), others=[str(E / f"hmr/anneal_ehf_{tag}" / name)],
                      ehf=True, seeds=None, valid=None))


def v4_by_dataset(rows=("scr2k", "all5", "scr4k", "kx123_b1536")):
    from v4_valid import v4_labels
    labels = v4_labels()
    sets = ["HumanEva", "HDM05", "SFU", "MoSh"]
    print("\nV4 per dataset: poses " + ", ".join(f"{d} {labels.count(d)}" for d in sets))
    for point in ("t14", "t91r5"):
        for row in rows:
            print(f"\n  {row} minus kx123, {point}: h (mm), 95% interval, per dataset (rows) and occlusion (columns)")
            print("    " + " " * 9 + "".join(f"{o:>16s}" for o in OCCLUSIONS + ["all"]))
            hs = {}
            for occ in OCCLUSIONS:
                a, b = (torch.load(E / f"completion/cache/valid/{r}_V4_{point}/{occ}_metrics.pt",
                                   weights_only=False)["plain"] for r in (row, "kx123"))
                hs[occ] = ((a["mpvpe"].mean(1) - b["mpvpe"].mean(1)) + (a["mpvpe"].min(1).values - b["mpvpe"].min(1).values)) / 2
            for d in sets:
                pick = torch.tensor([x == d for x in labels])
                cells = [hs[o][pick] for o in OCCLUSIONS] + [torch.cat([hs[o][pick] for o in OCCLUSIONS])]
                print(f"    {d:9s}" + "".join(f"{c.mean():+7.2f} ± {1.96 * c.std() / math.sqrt(len(c)):4.2f}  " for c in cells))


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
    if "l1c" in parts:
        rows = ["kx123"] + [r for r in ("scr_s20", "scr2", "scr2k", "scr4k", "all5", "scr2k_b1536") if completed(r)]
        print("\n==== LEVEL 1c, VALIDATION, completion ====")
        print_completion("valid", rows)
    if "valid2k" in parts:
        print("\n==== scr2k, VALIDATION on the other tasks ====")
        generation(("kx123_b1536", "scr2k"))
        print_denoising("valid", ["scr2k"])
        print_hmr("valid", ["kx123", "scr2k"])
    if "test2k" in parts:
        print("\n==== TEST of scr2k, once ====")
        print_completion("test", ["kx123", "scr2k"])
        generation_test("scr2k")
        print_denoising("test", ["scr2k"])
        hmr_test("scr2k")
    if "v4ds" in parts:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        v4_by_dataset()
    if "l2" in parts:
        print("\n==== LEVEL 2, VALIDATION ====")
        print_denoising("valid", ROWS[1:])
        print_hmr("valid", ROWS)
