"""The two Metropolis proposals of gibbs.gibbs on a model with one-body and pair terms (boltzmann.py --pairs), against
an exact reference. For a validation pose and a joint j, the conditional p(x_j | x_-j) is exp(<F_j, x_j> + g_j(x_j));
its means of x_j and of D^2(x_j) are computed by self-normalized importance sampling (400,000 draws of the matrix
Fisher exp <F_j, x_j>, weights exp g_j). 20,000 chains of joint j alone start at the truth and take --steps Metropolis
steps with each proposal: "fisher" (independent, the D^1 part) and "linear" (linearized at the state). Then the mean
energy of 1000 chains of whole poses from uniform rotations, every 50 sweeps, and the time per sweep of 2000 chains.
From the root:

    python explore/ace_energy/proposal_check.py --fit ~/data/experiments/ace/pl/energy_bm_pairs.pt
"""
import argparse
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from gibbs import gibbs, load, local, sample_fisher, uniform  # noqa: E402
from hp.evaluation.completion import KEEP, valid_poses  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fit", required=True)
    parser.add_argument("--steps", type=int, nargs="+", default=[60, 400])
    args = parser.parse_args()
    model = load(args.fit)
    gt = valid_poses(n=1000)[:3][:, KEEP].double()
    w, a = model.coupling(), model.a
    print("| pose, joint | proposal | accepted | steps | max abs error of the mean of x | of D^2 |\n|---|---|---|---|---|---|")
    for pose, j in ((0, 4), (1, 13)):
        x = gt[pose:pose + 1]
        f, coef = local(model, x, model.features(x)[..., model.d2], w, a, j)
        r = sample_fisher(f.expand(400_000, 3, 3).contiguous(), torch.Generator().manual_seed(5))
        feat = model.features(r)
        wt = torch.softmax((feat * coef).sum(-1), 0)
        ref_x, ref_d2 = (wt[:, None] * r.reshape(-1, 9)).sum(0), (wt[:, None] * feat[:, :25]).sum(0)
        for prop in ("fisher", "linear"):
            for steps in args.steps:
                st = []
                y = gibbs(model, x.repeat(20_000, 1, 1, 1), [j], steps, torch.Generator().manual_seed(1), mh=1,
                          stats=st, proposal=prop)
                ex = float((y[:, j].reshape(-1, 9).mean(0) - ref_x).abs().max())
                e2 = float((model.features(y[:, j])[:, :25].mean(0) - ref_d2).abs().max())
                print(f"| {pose}, {j} | {prop} | {sum(st) / len(st):.2f} | {steps} | {ex:.4f} | {e2:.4f} |", flush=True)
        print(f"  importance sampling: effective sample size {float(1 / (wt ** 2).sum()):,.0f}", flush=True)
    print("\n| proposal | accepted | mean energy after 50, 100, ..., 300 sweeps (1000 chains from uniform) "
          "| ms per sweep (2000 chains) |\n|---|---|---|---|")
    for prop in ("fisher", "linear"):
        gen = torch.Generator().manual_seed(0)
        x = uniform(1000 * 19, gen).reshape(1000, 19, 3, 3)
        st, trace = [], []
        for _ in range(6):
            x = gibbs(model, x, range(19), 50, gen, mh=1, stats=st, proposal=prop)
            trace.append(f"{float(model.energy(x).mean()):.1f}")
        big = uniform(2000 * 19, gen).reshape(2000, 19, 3, 3)
        t0 = time.perf_counter()
        gibbs(model, big, range(19), 5, gen, mh=1, proposal=prop)
        print(f"| {prop} | {sum(st) / len(st):.2f} | {', '.join(trace)} | {(time.perf_counter() - t0) / 5 * 1000:.0f} |",
              flush=True)


if __name__ == "__main__":
    main()
