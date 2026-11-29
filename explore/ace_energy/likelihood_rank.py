"""Does the network know which of its completions are good? The 10 inpainting hypotheses of the network per pose
(diag2/inpaint_network_rank.pt, 200 validation poses, 4 occlusions) ranked by the network's own log-likelihood (the
probability-flow ODE, RSGM.log_prob) and by a Fisher energy (gibbs.load); the MPVPE of the chosen hypothesis (mm),
paired against the network's mean of K and against each other, their agreement, and two fixed combinations with no
setting chosen: the mean of the two ranks, and the oracle of the two choices (a bound, not a method). From the root:

    python explore/ace_energy/likelihood_rank.py --out ~/data/experiments/ace/head/likelihood_rank.pt

--out keeps log p per occlusion, so a run continues where it stopped.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from diagnose import bootstrap  # noqa: E402
from fit import REFERENCE  # noqa: E402
from gibbs import load  # noqa: E402
from inspect_energy import load_energy  # noqa: E402
from hp.evaluation.completion import build  # noqa: E402


def ranks(v: np.ndarray) -> np.ndarray:
    """Ranks along the last axis (0 = smallest)."""
    return np.argsort(np.argsort(v, -1), -1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hypotheses", default="~/data/experiments/ace/diag2/inpaint_network_rank.pt")
    parser.add_argument("--fit", default="~/data/experiments/ace/pl/energy_bm_w123.pt")
    parser.add_argument("--heads", nargs="*", default=[], help="energies of embedding.py: also the hypothesis of "
                        "lowest energy at each of --levels")
    parser.add_argument("--levels", type=float, nargs="+", default=[0.002, 0.02])
    parser.add_argument("--batch", type=int, default=500)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--time-only", action="store_true", help="time one batch of log p and stop")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    occ = torch.load(Path(args.hypotheses).expanduser(), weights_only=True)["occlusions"]
    net = build(dict(run=REFERENCE), args.device)
    if args.time_only:
        x = next(iter(occ.values()))["poses"].flatten(0, 1)[:args.batch]
        t0 = time.perf_counter()
        net.log_prob(x.to(args.device))
        dt = time.perf_counter() - t0
        n = sum(r["poses"].shape[0] * r["poses"].shape[1] for r in occ.values())
        print(f"log p of {args.batch} poses: {dt:.1f} s; all {n}: about {dt * n / args.batch / 60:.0f} min")
        return
    fisher = load(args.fit)
    out = Path(args.out).expanduser() if args.out else None
    saved = torch.load(out, weights_only=True) if out is not None and out.is_file() else {}
    print("| occlusion | mean of K | by log p | by Fisher E | mean of the two ranks | oracle of the two | same choice |\n"
          "|---|---|---|---|---|---|---|", flush=True)
    rows = {k: [] for k in ("mean", "lp", "fe", "both", "oracle")}
    for name, r in occ.items():
        poses, err = r["poses"], r["mpvpe"].double().numpy()
        n, k = err.shape
        if name not in saved:
            t0 = time.perf_counter()
            flat = poses.flatten(0, 1)
            lp = torch.cat([net.log_prob(p.to(args.device)).double().cpu() for p in flat.split(args.batch)])
            saved[name] = lp.view(n, k)
            if out is not None:
                torch.save(saved, out)
            print(f"  {name}: log p in {(time.perf_counter() - t0) / 60:.1f} min", flush=True)
        lp = saved[name].numpy()
        fe = fisher.energy(poses.flatten(0, 1).double()).view(n, k).numpy()
        i = np.arange(n)
        c_lp, c_fe = lp.argmax(1), fe.argmin(1)
        c_both = (ranks(-lp) + ranks(fe)).argmin(1)  # ties: the first; no weight chosen
        e = dict(mean=err.mean(1), lp=err[i, c_lp], fe=err[i, c_fe], both=err[i, c_both],
                 oracle=np.minimum(err[i, c_lp], err[i, c_fe]))
        for key, v in e.items():
            rows[key].append(v)
        print(f"| {name} | {e['mean'].mean():.2f} | {e['lp'].mean():.2f} | {e['fe'].mean():.2f} | "
              f"{e['both'].mean():.2f} | {e['oracle'].mean():.2f} | {(c_lp == c_fe).mean():.2f} |", flush=True)
    for fit in args.heads:  # the network's hypotheses ranked by the energy of a head, per noise level
        energy, ref, _, _ = load_energy(fit, args.device)
        energy.eval()
        for s in args.levels:
            t = ref.t_of_s(torch.tensor(s, dtype=torch.float64)).float()
            picks = []
            for name, r in occ.items():
                x = r["poses"].flatten(0, 1).float()
                with torch.no_grad():
                    e = torch.cat([energy(p.to(args.device), t.expand(len(p)).to(args.device)).double().cpu()
                                   for p in x.split(args.batch)]).view(r["mpvpe"].shape)
                err = r["mpvpe"].double()
                picks.append(err.gather(1, e.argmin(1)[:, None])[:, 0].numpy())
            pick = np.mean(picks, 0)
            print(f"{Path(fit).name}, lowest energy at s {s:g}: {pick.mean():.2f} mm; - mean of K "
                  f"{bootstrap(pick - np.mean(rows['mean'], 0))}", flush=True)
    m = {key: np.mean(v, 0) for key, v in rows.items()}
    print(f"| **mean** | {m['mean'].mean():.2f} | {m['lp'].mean():.2f} | {m['fe'].mean():.2f} | "
          f"{m['both'].mean():.2f} | {m['oracle'].mean():.2f} | |")
    print("paired over poses (mm): log p - mean of K", bootstrap(m["lp"] - m["mean"]), "; Fisher - mean of K",
          bootstrap(m["fe"] - m["mean"]), "; log p - Fisher", bootstrap(m["lp"] - m["fe"]),
          "; mean of the two ranks - Fisher", bootstrap(m["both"] - m["fe"]))


if __name__ == "__main__":
    main()
