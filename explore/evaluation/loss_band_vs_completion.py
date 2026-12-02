"""Does the validation loss in some band of noise predict inpainting? The branching test
(docs/experiments/ace/2026-12-01_fisher_start.md, 2026-12-02) found that with resampling the mode of the hidden joints
is chosen at t < 0.05. If so, the models that inpaint best should have the lowest loss at small noise, and the loss
averaged over all noise would hide it.

Models: the 9 isotropic RSGM runs evaluated at the same inpainting points on the same 100 validation poses
(~/data/experiments/completion/inpaint_valid_mac.jsonl): "replace-dps0.2-edm200-r5" (replacement, DPS 0.2, resampling
r 5 at every step), and two points without resampling, "dps0.1-edm200" and "dps0.2-edm200".

Loss: the denoising score matching error of RSGM.loss, std(s)^2 |score - target|^2, in bands of the Brownian time s
(not of t: the runs may have other schedules), s log-uniform inside a band; the same 8192 validation poses and noise
draws for every model (the fixed seed of the loss in eval mode). The band edges are s(t) of fact_RDW at
t = 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.

Prediction, written before the run: with resampling the completion mean correlates with the loss at t < 0.05 more than
with the loss at larger t; without resampling the larger bands matter more. Validation only. From the root:

    python explore/evaluation/loss_band_vs_completion.py --device mps \
        --out ~/data/experiments/completion/loss_bands/loss_bands.json
    python explore/evaluation/loss_band_vs_completion.py --device mps --runs \
        ~/data/experiments/rsgm_posedflow_abl_residual{,_lik,_ln_m3,_ln_m4}_s10/run_0001
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from hp.evaluation.data import load_reference  # noqa: E402
from hp.models.io import load_model  # noqa: E402

JSONL = "~/data/experiments/completion/inpaint_valid_mac.jsonl"
VARIANTS = ["replace-dps0.2-edm200-r5", "dps0.1-edm200", "dps0.2-edm200"]
REFERENCE = "~/data/experiments/factorial/rsgm_posedflow_fact_RDW_s10/run_0001"
T_EDGES = [0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]


def band_losses(model, poses: torch.Tensor, s_edges, device) -> list:
    out = []
    for lo, hi in zip(s_edges[:-1], s_edges[1:]):
        model.loss_times = lambda u, lo=lo, hi=hi: model.t_of_s(lo * (hi / lo) ** u)
        with torch.no_grad():
            vals = [float(model.loss(poses[i:i + 2048].reshape(-1, 19 * 9).to(device)))
                    for i in range(0, len(poses), 2048)]
        out.append(sum(vals) / len(vals))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--poses", type=int, default=8192)
    parser.add_argument("--out", default=None)
    parser.add_argument("--runs", nargs="+", default=None,
                        help="only print the band losses of these runs (e.g. the weighting variants of section 14)")
    args = parser.parse_args()
    if args.runs:
        ref = load_model(Path(REFERENCE).expanduser(), device="cpu")
        s_edges = [float(ref.s(torch.tensor(t, dtype=torch.float64))) for t in T_EDGES]
        valid = load_reference("valid", "~/data/AMASS_rotations_posedflow_c10", "posedflow")
        poses = valid[torch.randperm(len(valid), generator=torch.Generator().manual_seed(0))[:args.poses]].float()
        for run in args.runs:
            model = load_model(Path(run).expanduser(), device=args.device, weights="weights_ema").eval()
            print(f"{Path(run).parent.name:40s} " + " ".join(f"{v:8.3f}" for v in band_losses(model, poses, s_edges,
                                                                                               args.device)), flush=True)
        return
    rows = {}
    for line in open(Path(JSONL).expanduser()):
        r = json.loads(line)
        if r["variant"] in VARIANTS and "rsgm" in r["spec"].get("run", ""):
            entry = rows.setdefault(r["spec"]["run"], {"model": r["model"]})
            entry[r["variant"]] = {"mean": r["mean"], "best": r["best"],
                                   "apd": float(np.mean([o["apd"] for o in r["occlusions"].values()]))}
    ref = load_model(Path(REFERENCE).expanduser(), device="cpu")
    s_edges = [float(ref.s(torch.tensor(t, dtype=torch.float64))) for t in T_EDGES]
    print("s edges:", " ".join(f"{s:.3g}" for s in s_edges), flush=True)
    valid = load_reference("valid", "~/data/AMASS_rotations_posedflow_c10", "posedflow")
    poses = valid[torch.randperm(len(valid), generator=torch.Generator().manual_seed(0))[:args.poses]].float()
    for run, entry in rows.items():
        model = load_model(Path(run).expanduser(), device=args.device, weights="weights_ema").eval()
        if model.joint_scale is not None or model.joint_axes is not None:
            print("skipped (per-joint noise):", entry["model"])
            continue
        entry["loss"] = band_losses(model, poses, s_edges, args.device)
        print(f"{entry['model']:20s} " + " ".join(f"{v:8.3f}" for v in entry["loss"]), flush=True)
    names = [f"t {a:g}-{b:g}" for a, b in zip(T_EDGES[:-1], T_EDGES[1:])]
    done = [e for e in rows.values() if "loss" in e]
    print(f"\nSpearman rho over {len(done)} models: loss in a band against the inpainting mean (and best of 10)\n")
    print("| band | " + " | ".join(f"{v} mean | best" for v in VARIANTS) + " |")
    print("|---" * (1 + 2 * len(VARIANTS)) + "|")
    for b, name in enumerate(names + ["all bands, std weighting"]):
        loss = [e["loss"][b] if b < len(names) else
                float(np.sum(np.array(e["loss"]) * np.diff(T_EDGES))) for e in done]
        cells = []
        for v in VARIANTS:
            for key in ("mean", "best"):
                rho = spearmanr(loss, [e[v][key] for e in done]).statistic
                cells.append(f"{rho:+.2f}")
        print(f"| {name} | " + " | ".join(cells) + " |")
    if args.out:
        out = Path(args.out).expanduser()
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"t_edges": T_EDGES, "s_edges": s_edges, "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
