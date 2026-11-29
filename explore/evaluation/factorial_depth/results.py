"""The numbers of sections 23, 23.1 and 23.2 of docs/experiments/2026-11-14_score_network_architectures.md: the cells
of the factorial at 2 and 5 blocks (validation, seed 10), the rule of section 23 per hypothesis, the rule of 23.1 for
LayerNorm, and motion denoising of every cell.

    python explore/evaluation/factorial_depth/results.py > docs/experiments/2026-11-14_score_network_architectures_depth.txt

Reads ~/data/experiments/factorial/responses.jsonl (2 blocks), ~/data/experiments/factorial_depth/responses.jsonl and
responses_round2.jsonl (5 blocks), the history.json of every run (validation loss at 30k) and the denoising cache
~/data/experiments/denoising/cache_factorial/RSGM_fact_d{2,5}_<cell>/valid_{40,100}mm.pt.
"""
import itertools
import json
from pathlib import Path

import numpy as np
import torch

E = Path("~/data/experiments").expanduser()
CACHE = E / "denoising/cache_factorial"


def load(path):
    d = {}
    for line in open(path):
        r = json.loads(line)
        if r["seed"] == 10:
            d.setdefault(r["cell"], {})[r["part"]] = r["result"]
    return d


D2 = load(E / "factorial/responses.jsonl")
D5 = load(E / "factorial_depth/responses.jsonl")
D5.update(load(E / "factorial_depth/responses_round2.jsonl"))
KEYS = ["mean", "best", "apd", "fid", "hybrid", "den40", "den100", "loss"]


def denoise(label, sigma):
    path = CACHE / label / f"valid_{sigma}mm.pt"
    return float(np.mean(np.asarray(torch.load(path, weights_only=True)["metrics"]["mpjpe"]))) if path.is_file() else None


def metrics(depth, cell):
    res, root, name = (D2, "factorial", f"fact_{cell}") if depth == 2 else (D5, "factorial_depth", f"fact_d5_{cell}")
    r = res[name]
    i, g, h = r["inpaint"], r["generation_ode"], r["hybrid"]["hybrid"]
    loss = json.load(open(E / root / f"rsgm_posedflow_{name}_s10/run_0001/history.json"))["valid_loss"][-1]
    label = f"RSGM_fact_d{depth}_{cell}"
    return dict(mean=i["mean"], best=i["best"], apd=i["apd"], fid=g["FID_val"]["mean"],
                hybrid=sum(v["mpvpe_mean"] for v in h.values()) / 4, den40=denoise(label, 40),
                den100=denoise(label, 100), loss=loss)


def f(x, spec):
    return "-" if x is None else format(x, spec)


SPEC = dict(mean=".2f", best=".2f", apd=".2f", fid=".4f", hybrid=".1f", den40=".2f", den100=".2f", loss=".3f")
D5_CELLS = ["R", "RN", "RD", "RND", "RA", "RNA", "RAD", "RNAD", "RW", "RNW", "RDW", "RNDW", "RAW", "RNAW", "RADW",
            "RNADW", "DW"]
M2 = {c: metrics(2, c) for c in ["0"] + ["".join(x) for k in range(1, 6) for x in itertools.combinations("RNADW", k)]}
M5 = {c: metrics(5, c) for c in D5_CELLS + ["DW_lr0001"]}

print("# Table 1. Every cell at 2 and 5 blocks (validation, seed 10)")
print("inpainting: 1000 validation poses, 4 occlusions, K = 10, mm / cm; FID_val with Heun (50 network calls);")
print("hybrid: mean MPVPE over 4 occlusions, mm; denoising: MPJPE, 100 validation sequences, mm; loss: validation at 30k")
print()
print("| cell | depth | " + " | ".join(KEYS) + " |")
print("|---" * (len(KEYS) + 2) + "|")
for c in D5_CELLS + ["DW_lr0001"]:
    for depth, m in ((2, M2.get(c.replace("_lr0001", ""))), (5, M5[c])):
        if c == "DW_lr0001" and depth == 2:
            continue
        print(f"| {c} | {depth} | " + " | ".join(f(m[k], SPEC[k]) for k in KEYS) + " |")
print(f"| 0 | 2 | " + " | ".join(f(M2['0'][k], SPEC[k]) for k in KEYS) + " |")

# The rule of section 23: a finding holds if the depth-5 effect has the same sign and at least half the size of the
# depth-2 effect (averaged over its pairs); reversed if the sign differs and the two effects differ by more than the
# threshold; else unresolved.
THRESH = dict(mean=2.0, best=0.5, fid=0.005, hybrid=6.0)


def effect(pairs, depth, key):
    m = M2 if depth == 2 else M5
    return float(np.mean([m[b][key] - m[a][key] for a, b in pairs]))


def verdict(e2, e5, key):
    if np.sign(e2) == np.sign(e5) and abs(e5) >= 0.5 * abs(e2):
        return "holds"
    if np.sign(e2) != np.sign(e5) and abs(e5 - e2) > THRESH[key]:
        return "reversed"
    return "unresolved"


H = {"H1 width (X -> XW)": [(x, x + "W") for x in ["R", "RD", "RN", "RA", "RAD"]],
     "H2 dropout (R -> RD, RW -> RDW)": [("R", "RD"), ("RW", "RDW")],
     "H3 LayerNorm, round 1 (R -> RN, RW -> RNW)": [("R", "RN"), ("RW", "RNW")],
     "H3 LayerNorm, all 8 pairs (23.1)": [(x, x[0] + "N" + x[1:]) for x in
                                          ["R", "RD", "RA", "RAD", "RW", "RDW", "RAW", "RADW"]],
     "H4 per-joint noise": [("R", "RA"), ("RD", "RAD"), ("RW", "RAW"), ("RDW", "RADW")],
     "H6 no residual (RDW -> DW)": [("RDW", "DW")]}
print()
print("# Table 2. The rule of section 23 per hypothesis: mean effect over the pairs at 2 and 5 blocks")
print("thresholds of 'reversed': 2 mm mean, 0.5 mm best of 10, 0.005 FID_val, 6 mm hybrid")
print()
print("| hypothesis | pairs | response | depth 2 | depth 5 | verdict |")
print("|---|---|---|---|---|---|")
for name, pairs in H.items():
    for key in ["mean", "best", "fid", "hybrid"]:
        e2, e5 = effect(pairs, 2, key), effect(pairs, 5, key)
        print(f"| {name} | {len(pairs)} | {key} | {e2:+{SPEC[key]}} | {e5:+{SPEC[key]}} | {verdict(e2, e5, key)} |")

print()
print("# Table 3. H5 depth itself: every cell with residual, 5 blocks minus 2 blocks (mean over 16 cells)")
print()
cells_r = [c for c in D5_CELLS if c.startswith("R")]
for key in KEYS:
    d = [M5[c][key] - M2[c][key] for c in cells_r if M5[c][key] is not None and M2[c][key] is not None]
    print(f"- {key}: mean {np.mean(d):+{SPEC[key]}}, range {min(d):+{SPEC[key]}} to {max(d):+{SPEC[key]}}")

print()
print("# Table 4. The rule of 23.1 for LayerNorm at 5 blocks: X -> XN per pair")
print()
print("| pair | d mean | d best | d APD | d FID |")
print("|---|---|---|---|---|")
ds = []
for a, b in H["H3 LayerNorm, all 8 pairs (23.1)"]:
    d = {k: M5[b][k] - M5[a][k] for k in ["mean", "best", "apd", "fid"]}
    ds.append(d)
    print(f"| {a} -> {b} | {d['mean']:+.2f} | {d['best']:+.2f} | {d['apd']:+.2f} | {d['fid']:+.4f} |")
print(f"| mean of 8 | {np.mean([d['mean'] for d in ds]):+.2f} | {np.mean([d['best'] for d in ds]):+.2f} | "
      f"{np.mean([d['apd'] for d in ds]):+.2f} | {np.mean([d['fid'] for d in ds]):+.4f} |")

print()
print("# Table 5. Motion denoising, MPJPE (mm), 100 validation sequences; cells without per-joint noise, sorted at 40 mm")
print()
print("| cell | depth | 40 mm | 100 mm |")
print("|---|---|---|---|")
rows = [(c, 2, m) for c, m in M2.items()] + [(c, 5, m) for c, m in M5.items()]
rows = [r for r in rows if "A" not in r[0] and r[2]["den40"] is not None]
for c, depth, m in sorted(rows, key=lambda r: r[2]["den40"]):
    print(f"| {c} | {depth} | {m['den40']:.2f} | {m['den100']:.2f} |")
a = [m for c, m in list(M2.items()) + list(M5.items()) if "A" in c and m["den40"] is not None]
print(f"\nCells with per-joint noise ({len(a)}): 40 mm {min(m['den40'] for m in a):.2f}-{max(m['den40'] for m in a):.2f}, "
      f"100 mm {min(m['den100'] for m in a):.2f}-{max(m['den100'] for m in a):.2f}")
