"""Where does kx123's sampler lose the spread? A diagnostic on the VALIDATION (chooses nothing; agreed 2026-12-25).

With an exact score the reverse SDE (lam = 1) and the probability flow ODE (lam = 0) have the same marginals; for kx123
at 100 steps they end 0.9 cm apart in APD (lambda_sampler.py), and ODE above sqrt(s) = 0.5 rad with SDE below gains
0.4 cm. Two questions:

  A. At a time t_k, which of the two states is closer to the true marginal, the training poses noised to t_k by the
     forward process (IGSO(3) of time s(t_k) per joint)? Fréchet distance on the 22 SMPL joints (as FID, N = 10000
     each) and APD of the noisy states; real against real (two disjoint draws) is the floor.
  B. Start the own sampler (lam = 1) at t_k from noised training poses instead of from its own state: if the end has
     the spread of the data, what is lost is lost above t_k; if not, below. Ends scored as the validation stage of
     generation (FID_val, FID own, APD, dNN over 20 sets of 500). The starts are training poses, so FID own and dNN
     of those rows are biased low near t_k -> 0 (the start remembers its pose); FID_val and APD are not.

Times t_k on the 100-step grid nearest to 0.6, 0.258 (sqrt(s) = 0.5 rad) and 0.06 (the top expert edge); 0.02 for B.

    python explore/evaluation/generation_sampler/noise_check.py --device mps
Output: ~/data/experiments/generation_sampler/noise_check.json and .log (new).

Follow-up (2026-12-25, agreed with the user): does an expert in the band fix it? kx1234 has E4 (1024x2, fine-tuned
from s10, trained on [0.04, 0.3]) on [0.06, 0.2). Part B only, starts at 0.258, 0.2 and 0.06 from the same noised
training poses (same draws and seeds as above), for kx1234 and for kx123 as the control (its 0.2 row is new):

    python explore/evaluation/generation_sampler/noise_check.py --starts-only --model kx1234
    python explore/evaluation/generation_sampler/noise_check.py --starts-only --model kx123
Output: noise_check_starts_<model>.json. Reading: kx1234 from 0.2 near 15.5 cm APD -> the expert fixes its part of
the band; near kx123's -> an expert of this size and recipe does not.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import roma
import torch

from hp.evaluation import generation as G
from hp.evaluation import pareto as P
from hp.evaluation.posedflow_protocol import SmplSkeleton, apd, frechet_distance
from hp.models.rsgm import exp_frame

OUT = Path("~/data/experiments/generation_sampler").expanduser()
MODELS = {"kx123": "~/data/experiments/noise_expert/band/kx123", "kx1234": "~/data/experiments/noise_expert/band/kx1234"}
N = 10000
T_STATE = (0.6, 0.258, 0.06)
T_START = (0.6, 0.258, 0.06, 0.02)
T_START_ONLY = (0.258, 0.2, 0.06)


@torch.no_grad()
def run(model, x, times, lam: float, gen: torch.Generator):
    """lam-family steps along `times` (decreasing) from the state x; batches of 2000."""
    out = []
    for xb in x.split(2000):
        n = len(xb)
        for t, t_next in zip(times[:-1], times[1:]):
            dt, beta = t - t_next, model.joint_beta(t.expand(n))[..., None]
            noise = torch.randn(n, model.num_joints, 3, generator=gen, dtype=xb.dtype).to(model.device)
            drift = (1 + lam * lam) / 2 * beta * model.score(xb, t.expand(n), None) * dt
            xb = exp_frame(xb, drift + lam * torch.sqrt(beta * dt) * noise)
        out.append(xb)
    return torch.cat(out)


def noised(model, poses, t: float, gen: torch.Generator):
    s = model.s(torch.tensor([t], dtype=torch.float64)).expand(len(poses), model.num_joints).clone()
    eps = model.tangent_noise(s, gen)
    return exp_frame(poses.cpu().double(), eps.cpu()).to(model.device, model.dtype)  # float64 on the CPU (mps)


def stats(skeleton, poses):
    joints = skeleton.joints(poses.float().cpu()).reshape(len(poses), -1).numpy().astype(np.float64)
    return joints.mean(0), np.cov(joints, rowvar=False), poses


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--model", default="kx123", choices=list(MODELS))
    parser.add_argument("--starts-only", action="store_true", help="part B from noised training poses only")
    args = parser.parse_args()
    path = OUT / (f"noise_check_starts_{args.model}.json" if args.starts_only else "noise_check.json")
    if path.exists():
        sys.exit(f"{path} exists; not replaced")
    arena = G.Arena("valid", args.device)
    skeleton = SmplSkeleton(P.SKELETON)
    model = P.load_model(P.run_folder(MODELS[args.model]), device=args.device, weights="weights_ema").eval()
    times = model.sample_times(model.sample_steps).to(model.device, model.dtype)
    index = {t: int((times - t).abs().argmin()) for t in sorted(set(T_STATE + T_START + T_START_ONLY))}
    gen = torch.Generator().manual_seed(0)
    pick = torch.randperm(len(arena.train), generator=gen)[:3 * N]
    train_a, train_b, train_c = (arena.train[pick[i * N:(i + 1) * N]].to(model.device, model.dtype) for i in range(3))
    x1 = roma.random_rotmat(N * model.num_joints, device=model.device, dtype=model.dtype).reshape(N, -1, 3, 3)
    result = {"model": args.model, "times": {str(t): float(times[i]) for t, i in index.items()}, "A": {}, "B": {}}

    def score(label, x):
        it = iter(x.float().cpu().split(P.SET_SIZE))
        res = arena.protocol(lambda k: next(it))
        result["B"][label] = {k: v["mean"] for k, v in res.items()} | {k + "_ci": v["ci95"] for k, v in res.items()}
        print(f"B {args.model} {label}: " + ", ".join(f"{k} {v['mean']:.4f}" for k, v in res.items()), flush=True)

    if args.starts_only:
        for t in T_START_ONLY:
            start = noised(model, train_c, float(times[index[t]]), torch.Generator().manual_seed(5))
            score(f"noised training poses at {t}, then SDE", run(model, start, times[index[t]:], 1.0,
                                                                 torch.Generator().manual_seed(4)))
        path.write_text(json.dumps(result, indent=1))
        print(f"-> {path}")
        return

    # A: the states at t_k, from t = 1 (the same uniform start and noise stream for both lam)
    states = {}
    for lam in (1.0, 0.0):
        x, last = x1, 0
        for t in sorted(T_STATE, reverse=True):
            x = run(model, x, times[last:index[t] + 1], lam, torch.Generator().manual_seed(1 + last))
            last = index[t]
            states[(lam, t)] = x
    for t in T_STATE:
        tk = float(times[index[t]])
        ref_m, ref_c, _ = stats(skeleton, noised(model, train_a, tk, torch.Generator().manual_seed(2)))
        row = {"sqrt_s_rad": float(model.s(times[index[t]]).sqrt())}
        floor_m, floor_c, floor_x = stats(skeleton, noised(model, train_b, tk, torch.Generator().manual_seed(3)))
        row["real (floor)"] = {"FD": frechet_distance(floor_m, floor_c, ref_m, ref_c),
                               "APD": apd(skeleton.joints(floor_x[:2000].float().cpu()))}
        for lam, name in ((1.0, "SDE"), (0.0, "ODE")):
            m, c, x = stats(skeleton, states[(lam, t)])
            row[name] = {"FD": frechet_distance(m, c, ref_m, ref_c), "APD": apd(skeleton.joints(x[:2000].float().cpu()))}
        result["A"][str(t)] = row
        print(f"A t {tk:.3f} (sqrt s {row['sqrt_s_rad']:.2f} rad): " + "; ".join(
            f"{k} FD {v['FD']:.4f} APD {v['APD']:.2f}" for k, v in row.items() if isinstance(v, dict)), flush=True)

    # B: the own sampler from t_k to the end, from noised training poses (and the controls from the own / ODE states)
    end = run(model, states[(1.0, 0.06)], times[index[0.06]:], 1.0, torch.Generator().manual_seed(4))
    score("own sampler (lam 1 throughout)", end)
    for t in (0.6, 0.258):
        score(f"ODE to {t}, then SDE", run(model, states[(0.0, t)], times[index[t]:], 1.0,
                                             torch.Generator().manual_seed(4)))
    for t in T_START:
        start = noised(model, train_c, float(times[index[t]]), torch.Generator().manual_seed(5))
        score(f"noised training poses at {t}, then SDE", run(model, start, times[index[t]:], 1.0,
                                                             torch.Generator().manual_seed(4)))
    path.write_text(json.dumps(result, indent=1))
    print(f"-> {path}")


if __name__ == "__main__":
    main()
