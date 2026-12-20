"""Does a circulation between the hidden joints let inpainting keep its centre with fewer resampling repeats?

circulation_invariance.py: with our network and integrator the term alpha * A score (A skew-symmetric between the
joints) leaves the unconditional samples unchanged up to alpha = 2 at 400 steps. Here it is used in rsgm_inpaint
(option `circulation`), between the hidden joints of the occlusion only: A = alpha * B, B a random dense
skew-symmetric matrix on the hidden joints of spectral norm 1 (fixed seed), zero elsewhere.

The centre of the K hypotheses is flat from r = 5 to 15 repeats and worse at r <= 2 (center_error.py, test). The
question: at r = 2, does alpha > 0 bring the centre and the energy score to those of r = 5? Compared on the validation
poses (1000, K = 10, the four occlusions) with the cached row of r = 5 (cache/valid/fact_RDW_s10: 400 steps, edm,
guidance 0.0493, no replacement), the other settings the same.

Per setting, over the poses and occlusions: the table of the protocol (MPVPE mean and best of K over the hidden part,
APD on the hidden joints) and, on the hidden joints, the MPJPE of the mean of the K hypotheses (centre K), the
energy score (MPJPE mean - APD / 2) and the split of center_error.py (rms centre, rms spread). Differences are paired
over the poses with 95% bootstrap intervals. The completions are kept under --out (not in the cache of the protocol).

    PYTHONPATH=src python explore/evaluation/completion_diagnostics/circulation_inpaint.py
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from center_error import forward_kinematics, joint_values
from hp.evaluation.completion import KEEP, OCCLUSIONS, Body, run, valid_poses
from hp.models.io import load_model
from spread_dial import clean, hidden_positions, scores

RUN = "~/data/experiments/factorial/rsgm_posedflow_fact_RDW_s10/run_0001"
CACHED = Path("~/data/experiments/completion/cache/valid/fact_RDW_s10").expanduser()
OCC = list(OCCLUSIONS)


def coupling(occlusion: str, seed: int = 0) -> torch.Tensor:
    """B [19, 19]: a random dense skew-symmetric matrix on the hidden joints of the model, of spectral norm 1."""
    hidden = [i for i, j in enumerate(KEEP) if j in OCCLUSIONS[occlusion]]
    m = torch.randn(len(hidden), len(hidden), generator=torch.Generator().manual_seed(seed), dtype=torch.float64)
    block = m - m.T
    b = torch.zeros(len(KEEP), len(KEEP), dtype=torch.float64)
    b[np.ix_(hidden, hidden)] = block / torch.linalg.matrix_norm(block, ord=2)
    return b


def values(pred: torch.Tensor, gt: torch.Tensor, occlusion: str, body: Body, rest, parents, chunk: int = 250) -> dict:
    """Per pose [N]: the metrics of the module doc for the completions pred [N, K, 21, 3, 3]."""
    out = joint_values(pred, gt, occlusion, rest, parents)
    parts = []
    for i in range(0, len(gt), chunk):
        v_gt, j_gt = hidden_positions(gt[i:i + chunk], occlusion, body)
        parts.append(scores(*hidden_positions(clean(pred[i:i + chunk]), occlusion, body), v_gt, j_gt))
    out["mpvpe"], out["mpvpe_best"] = (torch.cat([p[k] for p in parts]) for k in ("mpvpe", "best"))
    out["es"] = out["mean"] - 5 * out["apd"]
    return out


def interval(d: np.ndarray) -> str:
    draws = np.random.default_rng(0).integers(0, len(d), (2000, len(d)))
    lo, hi = np.quantile(d[draws].mean(1), [0.025, 0.975])
    return f"{d.mean():+.2f} [{lo:+.2f}, {hi:+.2f}]"


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--alphas", default="0,0.5,1,2")
    parser.add_argument("--resample", type=int, default=2)
    parser.add_argument("--guidance", type=float, default=0.04934967328387599, help="that of the cached row")
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--poses", type=int, default=1000)
    parser.add_argument("--batch", type=int, default=500)
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    parser.add_argument("--out", default="~/data/experiments/completion/circulation_probe")
    args = parser.parse_args()

    out = Path(args.out).expanduser()
    gt = valid_poses()[: args.poses]
    model = load_model(Path(RUN).expanduser(), device=args.device, weights="weights_ema").eval()
    body = Body()
    rest = body(torch.eye(3).expand(1, 21, 3, 3))[1][0]
    parents = [int(p) for p in body.model.kintree_table[0][:22]]
    check = torch.linalg.qr(torch.randn(8, 21, 3, 3, generator=torch.Generator().manual_seed(0)))[0]
    check = check * torch.linalg.det(check)[..., None, None]
    assert (forward_kinematics(check.double(), rest, parents) - body(check)[1]).abs().max() < 1e-5

    rows = {}
    for alpha in [float(a) for a in args.alphas.split(",")]:
        name = f"r{args.resample}_alpha{alpha:g}"
        per_occlusion = []
        for occlusion in OCC:
            path = out / name / f"{occlusion}.pt"
            options = dict(steps=args.steps, schedule="edm", replace=False, guidance=args.guidance,
                           resample=args.resample)
            if path.is_file() and len(torch.load(path, weights_only=True)["pred"]) == len(gt):
                pred = torch.load(path, weights_only=True)["pred"].float()
            else:
                start = time.time()
                if alpha:
                    options["circulation"] = alpha * coupling(occlusion)
                pred = run(model, gt, occlusion, 10, batch=args.batch, together=True, progress=False, prior=options,
                           method="inpaint")
                path.parent.mkdir(parents=True, exist_ok=True)
                settings = {k: v for k, v in options.items() if k != "circulation"} | {"alpha": alpha, "poses": len(gt)}
                torch.save({"pred": pred.half(), "settings": json.dumps(settings)}, path)
                print(f"{name} / {occlusion}: {time.time() - start:.0f} s", flush=True)
            per_occlusion.append(values(pred.half(), gt, occlusion, body, rest, parents))
        rows[name] = {k: torch.cat([v[k] for v in per_occlusion]).numpy() for k in per_occlusion[0]}
    if all((CACHED / f"{o}.pt").is_file() for o in OCC):
        cached = [values(torch.load(CACHED / f"{o}.pt", weights_only=True)["pred"][: len(gt)], gt, o, body, rest, parents)
                  for o in OCC]
        rows["r5 (cached row)"] = {k: torch.cat([v[k] for v in cached]).numpy() for k in cached[0]}

    print(f"\nvalidation, {len(gt)} poses x {len(OCC)} occlusions, K = 10, {args.steps} steps, guidance {args.guidance:.4f}")
    print("\n| setting | MPVPE mean | best of 10 | APD | centre K | ES | rms centre | rms spread |\n|---|---|---|---|---|---|---|---|")
    for name, v in rows.items():
        print(f"| {name} | {v['mpvpe'].mean():.2f} | {v['mpvpe_best'].mean():.2f} | {v['apd'].mean():.2f} | "
              f"{v['centre'].mean():.2f} | {v['es'].mean():.2f} | {max(v['centre2'].mean(), 0) ** 0.5:.1f} | "
              f"{v['spread2'].mean() ** 0.5:.1f} |")
    base = f"r{args.resample}_alpha0"
    if base in rows:
        print(f"\nPaired against {base} (mm, 95% bootstrap over the poses and occlusions)\n")
        print("| setting | centre K | ES | best of 10 (MPVPE) | centre^2 (mm^2) |\n|---|---|---|---|---|")
        for name, v in rows.items():
            if name != base:
                print(f"| {name} | " + " | ".join(interval(v[k] - rows[base][k]) for k in ("centre", "es", "mpvpe_best",
                                                                                           "centre2")) + " |")
        n = len(gt)
        print(f"\ncentre K per occlusion, paired against {base} (mm; its level in the first row)\n")
        print("| setting | " + " | ".join(OCC) + " |\n|---|" + "---|" * len(OCC))
        print(f"| {base} | " + " | ".join(f"{rows[base]['centre'][i * n:(i + 1) * n].mean():.2f}"
                                          for i in range(len(OCC))) + " |")
        for name, v in rows.items():
            if name != base:
                print(f"| {name} | " + " | ".join(interval((v["centre"] - rows[base]["centre"])[i * n:(i + 1) * n])
                                                  for i in range(len(OCC))) + " |")
    out.mkdir(parents=True, exist_ok=True)
    summary = {name: {k: float(v[k].mean()) for k in v} for name, v in rows.items()}
    (out / f"summary_r{args.resample}_{len(gt)}.json").write_text(json.dumps(summary, indent=1))
    print(f"\nwritten {out / f'summary_r{args.resample}_{len(gt)}.json'}")


if __name__ == "__main__":
    main()
