"""Per-pose log-likelihood of real poses for s10 and the noise-expert composites, paired on the same poses, to see
whether the validation likelihood ranks the composites as the completion test does. The same poses (a fixed
random subset of the split) for every model; differences against s10 with 95% bootstrap intervals over poses.
From the root:

    PYTHONPATH=src python explore/noise_expert/loglik_paired.py --split valid --poses 3000 --device mps
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from hp.evaluation.data import load_reference
from hp.evaluation import pareto as P
from hp.models.io import load_model

N = Path("~/data/experiments/noise_expert/band").expanduser()
MODELS = {"s10": Path("~/data/experiments/factorial/rsgm_posedflow_fact_RDW_s10/run_0001").expanduser(),
          "ft_t0.03": N / "expert_ft_t0.03", "kx12": N / "kx12", "kx123": N / "kx123", "kx123b": N / "kx123b",
          "kx1234": N / "kx1234", "kxp": N / "kxp"}
TEST_MEAN = {"s10": 87.76, "ft_t0.03": 84.10, "kx12": 83.11, "kx123": 82.06, "kx123b": 82.09, "kx1234": 82.15,
             "kxp": 87.16}  # completion test t91r5, docs/noise_expert_plan.md


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="valid")
    p.add_argument("--poses", type=int, default=3000)
    p.add_argument("--device", default="mps")
    p.add_argument("--batch", type=int, default=250)
    p.add_argument("--out", default="~/data/experiments/noise_expert",
                   help="the folder of loglik_<split>_<poses>.pt (written and read again)")
    args = p.parse_args()
    poses = torch.as_tensor(load_reference(args.split, P.ROTATIONS, "posedflow")).float()
    idx = np.random.default_rng(0).choice(len(poses), min(args.poses, len(poses)), replace=False)
    poses = poses[idx]
    out = Path(args.out).expanduser() / f"loglik_{args.split}_{len(poses)}.pt"
    values = torch.load(out, weights_only=True) if out.exists() else {}
    for name, path in MODELS.items():
        if name in values or not path.exists():
            continue
        model = load_model(path, device=args.device, weights="weights")
        with torch.no_grad():
            values[name] = torch.cat([model.log_prob(poses[i: i + args.batch].to(args.device)).float().cpu()
                                      for i in range(0, len(poses), args.batch)])
        torch.save(values, out)
        print(f"{name}: {values[name].mean():.2f}", flush=True)
    base = values["s10"].double().numpy()
    rng = np.random.default_rng(0)
    print(f"\n{args.split}, {len(poses)} poses; log-likelihood (higher is better), Δ against s10 [95%]\n")
    print("| model | log-lik. | Δ s10 [95%] | test completion mean (t91r5) |")
    print("|---|---|---|---|")
    for name in [m for m in MODELS if m in values]:
        v = values[name].double().numpy()
        d = v - base
        boot = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
        print(f"| {name} | {v.mean():.2f} | {d.mean():+.2f} [{np.quantile(boot, .025):+.2f}, "
              f"{np.quantile(boot, .975):+.2f}] | {TEST_MEAN[name]:.2f} |")
    names = [m for m in MODELS if m in values]
    if len(names) > 2:
        from scipy.stats import kendalltau
        tau = kendalltau([-values[m].mean() for m in names], [TEST_MEAN[m] for m in names])[0]
        print(f"\nKendall tau of −log-lik and the test completion mean over {len(names)} models: {tau:+.2f}")


if __name__ == "__main__":
    main()
