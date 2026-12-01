"""Can a Fisher energy tell the network's bad unconditional samples from the good ones? A pool of the network's
samples (generate.py --out), the Fisher energy E of each; then (1) how E relates to the distance of a sample to the
nearest validation pose, (2) 5000 of the pool drawn without replacement with weights exp(-beta E) (Gumbel top-k),
beta = k / std(E) for a few k, k = 0 the uniform draw, and the metrics of generate.py on each draw (harness against
the validation poses, FID_val, APD, dNN). An upper bound for fine-tuning the network on samples weighted by the
Fisher energy: if reweighting does not improve the generation, such a fine-tuning would not either. From the root:

    python explore/ace_energy/fisher_resample.py ~/data/experiments/ace/head/pool_network/network.pt \
        --fit ~/data/experiments/ace/pl/energy_bm_w123.pt --k 0 0.5 1 2 4 --trim 0.05 0.1 0.2
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fit import REFERENCE, ROTATIONS, SPLIT  # noqa: E402
from generate import joint_metrics  # noqa: E402
from gibbs import load  # noqa: E402
from hp.evaluation.completion import build  # noqa: E402
from hp.evaluation.data import load_reference  # noqa: E402
from hp.evaluation.evaluate import EvalConfig, evaluate  # noqa: E402
from hp.evaluation.posedflow_protocol import SmplSkeleton, nearest_neighbour_distance  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pool", help="samples [N, 19, 3, 3] of generate.py --out")
    parser.add_argument("--fit", default="~/data/experiments/ace/pl/energy_bm_w123.pt")
    parser.add_argument("--k", type=float, nargs="+", default=[0, 0.5, 1, 2, 4], help="beta * std(E)")
    parser.add_argument("--trim", type=float, nargs="*", default=[],
                        help="also: the share of the pool of highest E removed, then a uniform draw of the rest")
    parser.add_argument("--samples", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=0, help="of the draws and of the harness")
    args = parser.parse_args()
    pool = torch.load(Path(args.pool).expanduser(), weights_only=True).float()
    model = load(args.fit)
    e = torch.cat([model.energy(p.double()) for p in pool.split(2000)])
    valid, train = load_reference("valid", ROTATIONS, SPLIT), load_reference("train", ROTATIONS, SPLIT)
    e_valid = torch.cat([model.energy(p.double()) for p in valid[:5000].split(2000)])
    std = float(e.std())
    print(f"pool {len(pool)}: E mean {float(e.mean()):.1f}, std {std:.1f} nats; 5000 validation poses: mean "
          f"{float(e_valid.mean()):.1f}, std {float(e_valid.std()):.1f}", flush=True)

    # (1) E against the distance to the nearest validation pose, on 2000 samples
    idx = torch.randperm(len(pool), generator=torch.Generator().manual_seed(args.seed))[:2000]
    d = nearest_neighbour_distance(pool[idx], valid).numpy()
    ee = e[idx].numpy()
    rank = lambda v: np.argsort(np.argsort(v))  # noqa: E731
    print(f"Spearman correlation of E and the distance to the nearest validation pose (2000 samples): "
          f"{np.corrcoef(rank(ee), rank(d))[0, 1]:+.3f}")
    q = np.quantile(ee, [0.1, 0.5, 0.9])
    print("distance by decile of E: lowest 10% {:.4f}, middle {:.4f}, highest 10% {:.4f}".format(
        d[ee <= q[0]].mean(), d[(ee > q[0]) & (ee < q[2])].mean(), d[ee >= q[2]].mean()), flush=True)

    # (2) reweighted draws
    skeleton = SmplSkeleton()
    joints = skeleton.joints(valid).reshape(len(valid), -1).numpy()
    reference = joints.mean(0), np.cov(joints, rowvar=False)
    net = build(dict(run=REFERENCE), "cpu")
    net.has_log_prob = False
    cfg = EvalConfig(n_generated=args.samples, n_wasserstein=2000, n_queries=2000, n_likelihood=0, repeats=1,
                     sample_batch=1000, seed=args.seed)
    print("| k = beta std(E) | E mean of the draw | Wasserstein | recall | precision | FID_val | APD (cm) | dNN |\n"
          "|---|---|---|---|---|---|---|---|", flush=True)
    g = torch.Generator().manual_seed(args.seed + 1)
    gumbel = -torch.log(-torch.log(torch.rand(len(pool), generator=g, dtype=torch.float64)))
    draws = [(f"{k:g}", -(k / std) * e + gumbel) for k in args.k]  # the same Gumbel noise: only the weights differ
    cut = lambda q: torch.where(e <= e.quantile(1 - q), gumbel, torch.tensor(-float("inf")).double())  # noqa: E731
    draws += [(f"trim {100 * q:g}% of highest E", cut(q)) for q in args.trim]
    for k, logits in draws:
        pick = logits.topk(args.samples).indices
        poses = pool[pick]
        pieces = iter(poses.split(cfg.sample_batch))
        net.sample = lambda n, cond=None: next(pieces)
        r = evaluate(net, valid, cfg)
        m = joint_metrics(poses, skeleton, reference, train)
        print(f"| {k} | {float(e[pick].mean()):.1f} | {r['wasserstein']['generated']['joint_mean_deg']['mean']:.2f} | "
              f"{r['recall']['mean_deg']['mean']:.2f} | {r['precision']['mean_deg']['mean']:.2f} | {m['fid']:.4f} | "
              f"{m['apd']:.2f} | {m['dnn']:.4f} |", flush=True)


if __name__ == "__main__":
    main()
