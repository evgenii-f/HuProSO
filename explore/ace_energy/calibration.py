"""Does a judge see the true pose as one of the hypotheses, or as better or worse than them? For the 10 inpainting
hypotheses of the network per pose (diag2/inpaint_network_rank.pt: the first 200 poses of the 1000-pose validation
draw, 4 occlusions) and the true pose, the rank of the truth among the 11 by a score: the network's own log-likelihood
(probability-flow ODE, RSGM.log_prob; the hypotheses' values cached by likelihood_rank.py --out) and the Fisher energy
(gibbs.load). Rank 0: the truth scores best, 10: worst. If the hypotheses were draws of the same conditional as the
truth and the score did not prefer either, the rank would be uniform on 0..10 (mean 5, P(0) = P(10) = 1/11).

The visible joints of the hypotheses equal the truth (checked and printed), so only the hidden joints differ. A
control: the Fisher energy ranks the truth also among the Fisher model's own completions (--gibbs: exact Gibbs draws of
its conditional, gibbs.py --inpaint, the same poses), where a mis-specified judge alone would put the truth low. Also
printed: the score of the truth minus the median of its hypotheses (nats; positive: the truth is more likely).
Validation only. From the root:

    python explore/ace_energy/calibration.py --out ~/data/experiments/ace/fisher_residual/calibration_truth_logp.pt
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import roma
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from diagnose import bootstrap  # noqa: E402
from fit import REFERENCE  # noqa: E402
from gibbs import load  # noqa: E402
from hp.evaluation.completion import KEEP, OCCLUSIONS, build, valid_poses  # noqa: E402


def truth_rank(truth: np.ndarray, hyp: np.ndarray) -> np.ndarray:
    """Rank [N] of the truth [N] among itself and the hypotheses [N, K], higher score better: the number of hypotheses
    scoring above it (ties count half)."""
    return (hyp > truth[:, None]).sum(1) + 0.5 * (hyp == truth[:, None]).sum(1)


def describe(name: str, truth: np.ndarray, hyp: np.ndarray) -> str:
    r = truth_rank(truth, hyp)
    k = hyp.shape[1]
    gap = truth - np.median(hyp, 1)
    return (f"| {name} | {bootstrap(r)} | {(r == 0).mean():.2f} | {(r == k).mean():.2f} | "
            f"{np.histogram(r, bins=[0, 2, 4, 7, 9, k + 1])[0].tolist()} | {bootstrap(gap)} |")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hypotheses", default="~/data/experiments/ace/diag2/inpaint_network_rank.pt")
    parser.add_argument("--logp", default="~/data/experiments/ace/head/likelihood_rank.pt",
                        help="log p of the hypotheses (likelihood_rank.py --out)")
    parser.add_argument("--fit", default="~/data/experiments/ace/pl/energy_bm_w123.pt")
    parser.add_argument("--gibbs", default="~/data/experiments/ace/pl/inpaint_bm_w123_long_3000.pt",
                        help="completions of the Fisher model itself (gibbs.py --inpaint --out), the control")
    parser.add_argument("--out", default=None, help="a .pt file for the log p of the true poses (computed once)")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    occ = torch.load(Path(args.hypotheses).expanduser(), weights_only=True)["occlusions"]
    lp_hyp = torch.load(Path(args.logp).expanduser(), weights_only=True)
    n, k = next(iter(occ.values()))["mpvpe"].shape
    truth = valid_poses(n=1000)[:n][:, KEEP]  # [N, 19, 3, 3]
    out = Path(args.out).expanduser() if args.out else None
    if out is not None and out.is_file():
        lp_truth = torch.load(out, weights_only=True)
    else:
        net = build(dict(run=REFERENCE), args.device)
        lp_truth = net.log_prob(truth.to(args.device)).double().cpu()
        if out is not None:
            out.parent.mkdir(parents=True, exist_ok=True)
            torch.save(lp_truth, out)
    fisher = load(args.fit)
    e_truth = -fisher.energy(truth.double()).numpy()  # scores: higher is better
    joints21 = torch.tensor(KEEP)
    print(f"{n} validation poses, K = {k}; rank of the truth among the {k + 1} (0: best); uniform: mean 5, "
          f"P(0) = P({k}) = {1 / (k + 1):.2f}; histogram over ranks [0,2) [2,4) [4,7) [7,9) [9,{k}]")
    print("| occlusion / score | mean rank of the truth | P(best) | P(worst) | histogram | truth - median of the "
          "hypotheses (nats) |\n|---|---|---|---|---|---|")
    gibbs = torch.load(Path(args.gibbs).expanduser(), weights_only=True)["occlusions"]
    keys = ("log p, network completions", "Fisher, network completions", "Fisher, Fisher's own completions (control)")
    pooled = {key: ([], []) for key in keys}
    for name, r in occ.items():
        hyp = r["poses"].double()  # [N, K, 19, 3, 3]
        hidden = torch.tensor([i for i, j in enumerate(joints21.tolist()) if j in OCCLUSIONS[name]])
        visible = torch.tensor([i for i in range(len(KEEP)) if i not in hidden.tolist()])
        dev = roma.rotmat_geodesic_distance(hyp[:, :, visible], truth[:, None, visible].double().expand(-1, k, -1, -1,
                                                                                                         -1))
        own = gibbs[name]["poses"].double()
        scores = dict(zip(keys, ((lp_truth.numpy(), lp_hyp[name].numpy()),
                                 (e_truth, -fisher.energy(hyp.flatten(0, 1)).view(n, k).numpy()),
                                 (e_truth, -fisher.energy(own.flatten(0, 1)).view(n, k).numpy()))))
        print(f"| **{name}** (visible joints of the hypotheses off the truth by {np.degrees(float(dev.mean())):.2f} "
              f"deg on average, hidden {len(hidden)}) | | | | | |")
        for key, (t, h) in scores.items():
            print(describe(key, t, h))
            pooled[key][0].append(t)
            pooled[key][1].append(h)
    print("| **all four occlusions** | | | | | |")
    for key, (t, h) in pooled.items():
        print(describe(key, np.concatenate(t), np.concatenate(h)), flush=True)


if __name__ == "__main__":
    main()
