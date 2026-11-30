"""How much of the denoising score does the score of a Fisher energy explain, by noise band? Before training a network
on a correction to it (s = a(t) (-grad E_F) + r): validation poses, t uniform as in training, the scaled score
b = std(t) (-grad E_F(x_t)) of the clean energy at the noisy pose, and per band of s the best scale a (least squares,
a = <b, y> / <b, b>) against the DSM target y. Printed per band: the loss of the zero score (|y|^2), of the base at
a = 1 and at the best a, of the reference network, and the best a itself, which sets the start of a(t). The noise of the
target is in every loss alike, so only the differences between the columns matter. From the root:

    python explore/ace_energy/fisher_base_check.py --fit ~/data/experiments/ace/pl/energy_bm_w123.pt --draws 60000
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from band_loss import BANDS  # noqa: E402
from fit import REFERENCE, ROTATIONS, SPLIT, draw  # noqa: E402
from gibbs import load  # noqa: E402
from hp.evaluation.completion import build  # noqa: E402
from hp.evaluation.data import load_reference  # noqa: E402
from hp.models.rsgm import exp_frame  # noqa: E402


def fisher_score(model, x: torch.Tensor) -> torch.Tensor:
    """-grad E_F [B, J, 3] at poses x [B, J, 3, 3], in the frame of exp_frame (x exp(hat(delta)))."""
    with torch.enable_grad():
        delta = torch.zeros(x.shape[0], x.shape[1], 3, dtype=torch.float64, requires_grad=True)
        (g,) = torch.autograd.grad(model.energy(exp_frame(x.double(), delta)).sum(), delta)
    return -g


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fit", default="~/data/experiments/ace/pl/energy_bm_w123.pt")
    parser.add_argument("--draws", type=int, default=60000)
    parser.add_argument("--batch", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    fisher = load(args.fit)
    ref = build(dict(run=REFERENCE), "cpu")
    ref.eval()
    poses = load_reference("valid", ROTATIONS, SPLIT)
    g = torch.Generator().manual_seed(args.seed)
    ys, bs, ns, ss = [], [], [], []
    for _ in range(0, args.draws, args.batch):
        x0 = poses[torch.randint(len(poses), (args.batch,), generator=g)]
        t = ref.loss_t_min + (1 - ref.loss_t_min) * torch.rand(args.batch, dtype=torch.float64, generator=g)
        xt, y, std = draw(ref, x0, t, g)
        with torch.no_grad():
            ns.append(ref.score(xt.float(), t.float()).double() * std[..., None])
        bs.append(fisher_score(fisher, xt) * std[..., None])
        ys.append(y)
        ss.append(ref.s(t))
    y, b, n, s = (torch.cat(v).flatten(1).numpy() if v is not ss else torch.cat(v).numpy() for v in (ys, bs, ns, ss))
    print(f"{args.draws} draws of {len(poses)} validation poses; {args.fit}")
    print("| s band | draws | zero score | base, a = 1 | base, best a | network | best a | share of the "
          "network's gain explained by the base |\n|---|---|---|---|---|---|---|---|")
    for lo, hi in BANDS:
        m = (s >= lo) & (s < hi)
        yy, bb, nn = y[m], b[m], n[m]
        a = float((bb * yy).sum() / (bb * bb).sum())
        zero, one = (yy ** 2).sum(1).mean(), ((bb - yy) ** 2).sum(1).mean()
        best, net = ((a * bb - yy) ** 2).sum(1).mean(), ((nn - yy) ** 2).sum(1).mean()
        share = (zero - best) / (zero - net) if zero > net else np.nan
        print(f"| [{lo:g}, {hi:g}) | {m.sum()} | {zero:.2f} | {one:.2f} | {best:.2f} | {net:.2f} | {a:.3f} | "
              f"{share:.2f} |", flush=True)


if __name__ == "__main__":
    main()
