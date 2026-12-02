"""When does RSGM inpainting choose the mode of the hidden joints? One trajectory of the sampler per pose is run from
t = 1 and its state x_tau kept at several branch times tau; from each x_tau, K = 10 continuations with fresh noise
finish the completion (rsgm_inpaint with start=tau, renoise=False). If the continuations from x_tau are as diverse as
K independent runs from t = 1, the mode is still open at tau; if they collapse to one pose, it was chosen above tau.

The measure is the APD of the K continuations against the APD of K runs from t = 1 (same poses, same sampler), per
occlusion (left leg, legs, arms, trunk). Mixed over the parents the continuations are draws of the same sampler, so
their mean MPVPE should match the baseline's; their best of 10 rises as the APD falls.

Settings: the test point rsgm_inpaint_mean_apd_rdw_b0_tc t34 (fact_RDW s10, 400 EDM steps, r 10 above t_c 0.005,
guidance 0.0544, no replacement), the first 200 poses of the 1000-pose validation draw (those of the Fisher-start
probe). A diagnostic, not a choice of settings: validation only. From the root:

    python explore/evaluation/completion_branching.py --device mps \
        --out ~/data/experiments/completion/branching/results.pt
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "explore" / "ace_energy"))

from diagnose import bootstrap  # noqa: E402
from hp.evaluation.completion import (KEEP, OCCLUSIONS, TOES, Body, at_rest, build, metrics,  # noqa: E402
                                      summary, valid_poses)
from hp.models.inpainting import resample_calls, rsgm_inpaint  # noqa: E402

RUN = "~/data/experiments/factorial/rsgm_posedflow_fact_RDW_s10/run_0001"
T34 = dict(steps=400, schedule="edm", replace=False, resample=10, resample_above=0.005, guidance=0.05439383116478818)


def finish(gt: torch.Tensor, filled: torch.Tensor, occlusion: str, k: int) -> torch.Tensor:
    """Completions [N, K, 21, 3, 3] from the 19 sampled joints [K * N, 19, 3, 3] (hypothesis-major)."""
    n = len(gt)
    out = gt[:, None].repeat(1, k, 1, 1, 1)
    out[:, :, KEEP] = filled.view(k, n, 19, 3, 3).transpose(0, 1).float().cpu()
    hidden_toes = [t for t in TOES if t in OCCLUSIONS[occlusion]]
    return at_rest(out, hidden_toes) if hidden_toes else out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--taus", type=float, nargs="+", default=[0.8, 0.4, 0.2, 0.1, 0.05, 0.02])
    parser.add_argument("--poses", type=int, default=200)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--occlusions", nargs="+", default=list(OCCLUSIONS))
    parser.add_argument("--device", default="mps")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=None, help="a .pt file for the metrics per pose")
    args = parser.parse_args()
    taus = sorted(args.taus, reverse=True)
    gt = valid_poses(n=1000)[:args.poses]
    n, k = len(gt), args.k
    model = build(dict(run=RUN), args.device)
    body = Body()
    times = model.sample_times(T34["steps"], T34["schedule"])
    grid = {tau: float(times[int((times[:-1] > tau).sum())]) for tau in taus}
    print(f"{n} validation poses, K = {k}, fact_RDW s10 with the settings of t34; MPVPE in mm, APD in cm")
    for tau in taus:
        s = float(model.s(torch.tensor(grid[tau], dtype=torch.float64)))
        calls = resample_calls(model, T34["steps"], T34["schedule"], T34["resample"], T34["resample_above"], tau)
        print(f"  tau {tau:g}: grid time {grid[tau]:.4g}, s = {s:.4g} rad, {calls} calls per continuation")
    results = {}
    for name in args.occlusions:
        t_start = time.perf_counter()
        visible = torch.ones(21, dtype=torch.bool)
        visible[list(OCCLUSIONS[name])] = False
        vis = visible[KEEP]
        one = gt[:, KEEP]
        many = one.repeat(k, 1, 1, 1)
        r = results[name] = {}
        torch.manual_seed(args.seed)
        r["baseline"] = metrics(finish(gt, rsgm_inpaint(model, many, vis, **T34), name, k), gt, name, body)
        torch.manual_seed(args.seed + 1)
        state, before = None, None  # the parent trajectory, one per pose
        for i, tau in enumerate(taus):
            state = rsgm_inpaint(model, one, vis, init=state, start=before, renoise=False, stop=tau, **T34)
            before = tau
            torch.manual_seed(args.seed + 2 + i)
            children = rsgm_inpaint(model, many, vis, init=state.repeat(k, 1, 1, 1), start=tau, renoise=False, **T34)
            r[tau] = metrics(finish(gt, children, name, k), gt, name, body)
        parent = rsgm_inpaint(model, one, vis, init=state, start=before, renoise=False, **T34)
        r["parent"] = metrics(finish(gt, parent, name, 1), gt, name, body)
        b = summary(r["baseline"])
        print(f"\n{name} ({(time.perf_counter() - t_start) / 60:.1f} min): baseline mean {b['mpvpe_mean']:.2f}, "
              f"best of {k} {b['mpvpe_min']:.2f}, APD {b['apd']:.2f}; parent mean "
              f"{float(r['parent']['mpvpe'].mean()):.2f}", flush=True)
        for tau in taus:
            sm = summary(r[tau])
            print(f"  tau {tau:g}: mean {sm['mpvpe_mean']:.2f}, best of {k} {sm['mpvpe_min']:.2f}, "
                  f"APD {sm['apd']:.2f} ({sm['apd'] / b['apd']:.2f} of the baseline)", flush=True)
    names = list(results)
    print(f"\nAPD of the {k} continuations from x_tau as a fraction of the APD from t = 1, per occlusion, and the "
          "means over the occlusions\n")
    print("| tau | grid t | " + " | ".join(names) + " | APD | ratio | APD against baseline (cm) | mean | best of 10 |")
    print("|---" * (len(names) + 7) + "|")

    def avg(key, fn):
        return np.mean([fn(results[o][key]) for o in names])

    rows = [("baseline", "1")] + [(tau, f"{grid[tau]:.4g}") for tau in taus]
    for key, t in rows:
        ratios = " | ".join(f"{results[o][key]['apd'].mean() / results[o]['baseline']['apd'].mean():.2f}"
                            for o in names)
        apd = avg(key, lambda m: m["apd"].mean())
        base_apd = avg("baseline", lambda m: m["apd"].mean())
        diff = np.concatenate([results[o][key]["apd"] - results[o]["baseline"]["apd"] for o in names])
        print(f"| {key} | {t} | {ratios} | {apd:.2f} | {apd / base_apd:.2f} | "
              f"{bootstrap(diff) if key != 'baseline' else ''} | {avg(key, lambda m: m['mpvpe'].mean()):.2f} | "
              f"{avg(key, lambda m: m['mpvpe'].min(1).mean()):.2f} |")
    print(f"| parent (one run per pose) | | | | | | | {avg('parent', lambda m: m['mpvpe'].mean()):.2f} | |")
    if args.out:
        out = Path(args.out).expanduser()
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"settings": dict(T34, run=RUN, taus=taus, grid=grid, seed=args.seed, poses=n, k=k),
                    "results": {o: {str(key): {m: torch.from_numpy(v) for m, v in r.items()}
                                    for key, r in results[o].items()} for o in names}}, out)


if __name__ == "__main__":
    main()
