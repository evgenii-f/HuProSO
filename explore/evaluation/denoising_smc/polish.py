"""The polish after the anneal (Gauss-Newton on its own objective S, as explore/hmr/anneal_polish.py does for HMR),
VALIDATION, 200 chunks, 40 and 100 mm, SMC on kx123 with (E, K) = (1, 1): polished against unpolished, paired.

Why (2026-12-23): on the HumanEva test the SMC row (1, 1) has the lowest MPJPE but at 100 mm about 1 mm more MPVPE
than DPoser and "ours"; with one particle the end bones (hands, feet, head, twists) stay where the anneal left them.
The polish moves the pose toward a stationary point of
    S = sum_f |J_f - y_f|^2 / (2 sigma^2) + acceleration term - sum_f log p(theta_f),
-log p by its quadratic model from the score and its Jacobian at sqrt(s) = 0.1 rad.

Setting: taken unchanged from the HMR polish (chosen there on 3DPW validation): level 0.1 rad, 8 iterations, at most
0.1 rad per joint per step; the floor of the prior curvature 1 rad^-2 (the unit damping HMR puts on its root).
Smoke tests on 2 chunks (debugging, chose nothing): the Tweedie step at the last time moves 0.007 deg per iteration;
Newton at the last time (sqrt(s) = 0.0007 rad, curvature eigenvalues down to -4000) blows up; at 0.1 rad it converges
in 1 (100 mm) to 5 (40 mm) iterations.

Rule (written 2026-12-23 before the 200-chunk run; the acceptance part was written before the smoke tests, the setting
changed in them as above): the polish is taken if its paired MPVPE - unpolished is below 0 with the 95% interval below
0 at both levels and its MPJPE is at most 0.1 mm worse (mean) at both levels; otherwise reported as measured. If taken,
it gets its test, once.

Outcome (200 chunks): fails. MPJPE / MPVPE polished - unpolished: 40 mm +0.73 [+0.46, +1.02] / +0.83 [+0.10, +1.61],
100 mm +1.29 [+0.78, +1.84] / +2.23 [+1.29, +3.23]. The median chunk gains (-0.2 to -0.8 mm), a quarter loses up to
+10 (40 mm) and +21 mm (100 mm); there the fit residual rises from about 0.95 to 1.1 sigma^2.

Gate (2026-12-23, made AFTER seeing those 200 chunks, so validation cannot confirm it; only its test is clean): per
chunk, the polished answer if its fit residual (mean squared J - y per coordinate of joints 4-21 over sigma^2, as
adaptive.py) is at most 1.0, else the unpolished one. Rule, written before computing it: the same acceptance as
above (MPVPE interval below 0 and MPJPE at most 0.1 mm worse, both levels); if it passes, one test row.
Outcome (200 chunks): passes. Polish kept in 107 (40 mm) and 97 (100 mm) chunks; gated - unpolished MPJPE / MPVPE:
40 mm -0.09 [-0.17, -0.01] / -0.63 [-0.92, -0.35], 100 mm -0.19 [-0.26, -0.12] / -0.33 [-0.57, -0.06].

Runs: smc_kx123_p1_e1 (unpolished) and smc_kx123_p1_e1_polish (anneal_denoise.py --start smc_kx123_p1_e1 --polish 8).

Run from the root (Mac):
    PYTHONPATH=src python explore/evaluation/denoising_smc/polish.py
    PYTHONPATH=src python explore/evaluation/denoising_smc/polish.py --split test   # the test, once
"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from anneal_denoise import to_body  # noqa: E402

from hp.evaluation.denoising import Body, gt_joints, metrics, noisy_joints, sequences  # noqa: E402
from hp.evaluation.denoising_results import paired  # noqa: E402
from hp.hmr.priors import joints_of  # noqa: E402
from hp.models.io import load_model  # noqa: E402

DATA = Path("~/data/experiments/denoising").expanduser()
KX123 = Path("~/data/experiments/noise_expert/band/kx123").expanduser()
LIMIT = 1.0  # sigma^2 per coordinate, the gate
RUNS = {"unpolished": "smc_kx123_p1_e1", "polished": "smc_kx123_p1_e1_polish"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=["valid", "test"], default="valid")
    parser.add_argument("--levels", type=int, nargs="+", default=[40, 100])
    parser.add_argument("--chunks", type=int, default=None, help="the first n only (a smoke run)")
    args = parser.parse_args()
    own = joints_of(load_model(KX123))
    gt, _ = sequences(args.split, n_valid=200)
    gt = gt[:args.chunks]
    body = Body(device="cpu")
    suffix = "" if args.split == "valid" else "_test"
    for mm in args.levels:
        noisy = noisy_joints(gt_joints(gt, body), mm / 1000)
        errors, preds = {}, {}
        print(f"== {args.split}, {len(gt)} chunks, {mm} mm, no filter; MPJPE / MPVPE (mm) ==")
        for label, folder in RUNS.items():
            particles = torch.load(DATA / f"{folder}{suffix}" / f"{args.split}_{mm}mm.pt", weights_only=True)["particles"]
            preds[label] = to_body(particles[0, :gt.shape[0] * gt.shape[1]].double(), own).view(*gt.shape[:2], 21, 3, 3)
        residual = ((gt_joints(preds["polished"].float(), body) - noisy) ** 2)[:, :, 4:].mean((1, 2, 3)) / (mm / 1000) ** 2
        keep = residual <= LIMIT
        preds["gated"] = torch.where(keep[:, None, None, None, None], preds["polished"], preds["unpolished"])
        print(f"  gate keeps the polish in {int(keep.sum())} of {len(gt)} chunks")
        for label, pred in preds.items():
            m = metrics(pred.float(), gt, noisy, body)
            errors[label] = {key: m[key].mean(1) for key in ("mpjpe", "mpvpe")}
            print(f"  {label:12s} {errors[label]['mpjpe'].mean():6.2f} / {errors[label]['mpvpe'].mean():6.2f}")
        for label in ("polished", "gated"):
            text = "  ".join(f"{key} {p['mean']:+.2f} [{p['lo']:+.2f}, {p['hi']:+.2f}] {p['a_better']:.0%}"
                             for key in ("mpjpe", "mpvpe")
                             for p in [paired(errors[label][key], errors["unpolished"][key])])
            print(f"  {label} - unpolished: {text}")


if __name__ == "__main__":
    main()
