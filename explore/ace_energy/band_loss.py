"""The DSM loss of energy heads against the reference network by noise band, paired on the same draws: validation
poses, t uniform as in training, the same (x0, t, noise) for every model; per draw the loss of each model minus the
network's, mean and 95% interval (bootstrap over draws) per band of s. The noise of the target cancels in the paired
difference, so the difference is that of the squared errors to the true scaled score. From the root:

    python explore/ace_energy/band_loss.py ~/data/experiments/ace/head/energy_head_r.pt \
        ~/data/experiments/ace/head/energy_two_head.pt --draws 60000
"""
import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from diagnose import bootstrap  # noqa: E402
from fit import ROTATIONS, SPLIT, draw  # noqa: E402
from hp.evaluation.data import load_reference  # noqa: E402
from inspect_energy import load_energy  # noqa: E402

BANDS = ((0, 1e-3), (1e-3, 4e-3), (4e-3, 1e-2), (1e-2, 4e-2), (4e-2, 0.4), (0.4, float("inf")))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("fits", nargs="+")
    parser.add_argument("--draws", type=int, default=60000)
    parser.add_argument("--batch", type=int, default=2000)
    parser.add_argument("--split", default="valid", choices=("valid", "train"))
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    models = []
    for fit in args.fits:
        energy, ref, _, _ = load_energy(Path(fit).expanduser())
        energy.eval()
        heads = ("energy", "score") if getattr(energy, "two_head", False) else (None,)
        models += [(Path(fit).stem + (f", {h}" if h else ""), energy, h) for h in heads]
    poses = load_reference(args.split, ROTATIONS, SPLIT)
    g = torch.Generator().manual_seed(args.seed)
    loss = {name: [] for name, _, _ in models}
    loss["network"], s_all = [], []
    for _ in range(0, args.draws, args.batch):
        x0 = poses[torch.randint(len(poses), (args.batch,), generator=g)]
        t = ref.loss_t_min + (1 - ref.loss_t_min) * torch.rand(args.batch, dtype=torch.float64, generator=g)
        xt, y, std = draw(ref, x0, t, g)
        with torch.no_grad():
            pn = ref.score(xt.float(), t.float()).double() * std[..., None]
        loss["network"].append(((pn - y) ** 2).sum((1, 2)))
        for name, energy, head in models:
            if head is not None:
                energy.head = head
            p = energy.scaled_score(xt.float(), t.float()).double()
            loss[name].append(((p - y) ** 2).sum((1, 2)))
        s_all.append(ref.s(t))
    loss = {k: torch.cat(v).numpy() for k, v in loss.items()}
    s = torch.cat(s_all).numpy()
    print(f"{args.draws} draws of {len(poses)} {args.split} poses; mean loss: "
          + ", ".join(f"{k} {v.mean():.3f}" for k, v in loss.items()))
    names = [name for name, _, _ in models]
    print("| s band | draws | network loss | " + " | ".join(f"{n} - network" for n in names) + " |")
    print("|---|---|---|" + "---|" * len(names))
    for lo, hi in BANDS:
        m = (s >= lo) & (s < hi)
        print(f"| [{lo:g}, {hi:g}) | {m.sum()} | {loss['network'][m].mean():.2f} | "
              + " | ".join(bootstrap(loss[n][m] - loss["network"][m]) for n in names) + " |", flush=True)


if __name__ == "__main__":
    main()
