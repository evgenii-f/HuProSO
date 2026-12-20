"""EDM2's training for RSGM (Karras et al. 2024): magnitude-preserving network, Adam (0.9, 0.99) without weight
decay or clipping, inverse square root decay of the lr, post-hoc EMA. VALIDATION only. Phase 1: training and choice.

Runs, under ~/data/experiments/edm2 (configs of scripts/train_rsgm_posedflow.py, 30k steps x 4096, PoseD-Flow's c10):
  fact_RDW_phema s10        fact_RDW as it is (AdamW, step decay, clipping, EMA 0.999) plus post-hoc EMA snapshots:
                            separates what the post-hoc EMA alone gives
  edm2_RDW_lr{3e-3,1e-2,3e-2} s10   the full recipe at three learning rates
After each: scripts/reconstruct_phema.py --stds STDS --valid: the denoising loss of the reconstructed EMAs, of the
run's own EMA and of the raw weights on PoseD-Flow's validation poses, with common random numbers (the same times and
noise for every model, so the losses of different runs are paired too).

Choice, written before the runs: the lr of E is the one whose best reconstructed EMA has the lowest validation loss;
sigma_rel, for E and for B+, is the one with the lowest loss in its run. Phase 2 (after this, a separate command):
the chosen E and B+ again at seed 11, then the fixed points: V4 inpainting t14 and t91r5 (rule B's S) and denoising
on 200 chunks at the tuned settings of s10, against fact_RDW s10 / s11. E is kept if, in both seeds, S at t14 is lower
by more than 0.5 mm and not higher by more than 0.25 mm at t91r5, or denoising MPJPE is lower by more than 0.3 mm or
MPVPE by more than 0.5 mm at a noise level; D-Flow t53 and generation are reported only.

    python explore/evaluation/rsgm_optimizers/edm2.py choose        # after phase 1, on the Mac or the server
"""
import argparse
import json
from pathlib import Path

ROOT = Path("~/data/experiments/edm2").expanduser()
STDS = (0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.1, 0.13, 0.16, 0.2)
RUNS = ["fact_RDW_phema", "edm2_RDW_lr3e-3", "edm2_RDW_lr1e-2", "edm2_RDW_lr3e-2"]


def report(config, seed=10):
    path = ROOT / f"rsgm_posedflow_{config}_s{seed}" / "run_0001" / "phema_valid.json"
    return json.loads(path.read_text()) if path.exists() else None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["choose"])
    parser.add_argument("--seed", type=int, default=10)
    args = parser.parse_args()
    print(f"Validation denoising loss, s{args.seed} (common random numbers; lower is better)\n")
    print("| run | raw weights | own EMA | best post-hoc EMA | its sigma_rel |")
    print("|---|---|---|---|---|")
    best = {}
    for config in RUNS:
        r = report(config, args.seed)
        if r is None:
            print(f"| {config} | not there | | | |")
            continue
        rows = r["rows"]
        b = r["best"]
        best[config] = (rows[b]["loss"], b)
        print(f"| {config} | {rows['raw weights']['loss']:.4f} | {rows['ema (weights_ema)']['loss']:.4f} | "
              f"{rows[b]['loss']:.4f} | {b.split()[-1]} |")
    edm2 = {c: v for c, v in best.items() if c.startswith("edm2")}
    if edm2:
        chosen = min(edm2, key=lambda c: edm2[c][0])
        print(f"\nchosen E: {chosen}, {edm2[chosen][1]}")
    if "fact_RDW_phema" in best:
        print(f"B+: fact_RDW_phema, {best['fact_RDW_phema'][1]}")


if __name__ == "__main__":
    main()
