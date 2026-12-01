"""Do RePaint repeats at low noise contract the hypotheses, and is it the guidance (DPS) or the network (denoiser bias,
discretization)? A cloning control on validation poses, for the t_c line of inpainting (resample only above t_c).

For each pose one reverse pass of rsgm_inpaint runs from t = 1 down to the first grid time <= t_c (r_high repeats above
it, as in the method) and stops there; its state is copied K times and each copy finishes the pass below t_c with
r_low = 1 (a single pass, the method) or r_low = r (repeats below t_c too, as plain RePaint). NOTE (2026-12-01, after
the first run): this does not measure contraction. A repeat is a step of MCMC that keeps the marginal p_t, not the
law given the state at t_c, so with repeats the copies move away from their shared state (mixing): their spread grows
even with an exact score. What it measures is how far the repeats below t_c still move a pose from the state at t_c
(and what that does to the error). Contraction needs independent hypotheses (the spread of whole passes) against a
reference spread. Two conditions:

    conditional:   the visible joints of an occlusion, DPS guidance (no replacement), as the inpainting of the study;
                   APD and MPVPE of the hidden part (hp.evaluation.completion.metrics)
    unconditional: no visible joints, no guidance (plain sampling of the prior); APD of all 21 joints

Contraction in both: the network or the sampler at low noise (denoiser bias); only in the conditional: the guidance.
The pairs r_low = 1 / r share the states at t_c, so the differences are paired per pose (95% CI by bootstrap).
Run from the root (Mac, MPS, about 10-20 minutes):

    PYTHONPATH=src python explore/evaluation/completion_diagnostics/late_repeats_control.py \\
        --out ~/data/experiments/rsgm_late_repeats/control.json
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from hp.evaluation.completion import KEEP, OCCLUSIONS, TOES, Body, at_rest, build, metrics, valid_poses
from hp.models.inpainting import rsgm_inpaint

RUN = "~/data/experiments/factorial/rsgm_posedflow_fact_RDW_s10/run_0001"


def apd_all(body: Body, pred: torch.Tensor) -> np.ndarray:
    """APD (cm) per pose of all 21 joints of the K hypotheses pred [N, K, 21, 3, 3]."""
    n, k = pred.shape[:2]
    _, j = body(pred.reshape(n * k, 21, 3, 3))
    j = j.view(n, k, 22, 3)[:, :, 1:]
    pairs = (j[:, :, None] - j[:, None]).norm(dim=-1).mean(-1)
    return (pairs.sum((1, 2)) / (k * (k - 1)) * 100).numpy()


def paired(a: np.ndarray, b: np.ndarray, rng) -> dict:
    d = a - b
    boot = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
    return dict(diff=float(d.mean()), low=float(np.percentile(boot, 2.5)), high=float(np.percentile(boot, 97.5)))


def clones(model, gt, visible, k, tc, r_high, r_low, prior, seed, batch):
    """Completions [N, K, 21, 3, 3]: a shared pass down to tc per pose, then K finishes with r_low repeats below tc.
    As run(method="inpaint"): a model of 19 joints works on KEEP, the hidden toes at rest, the visible ones observed."""
    joints = list(range(21)) if model.num_joints == 21 else KEEP
    vis_m, out = visible[joints], []
    for i in range(0, len(gt), batch):
        y = gt[i:i + batch][:, joints]
        torch.manual_seed(seed + i)
        state = rsgm_inpaint(model, y, vis_m, resample=r_high, resample_above=tc, stop=tc, **prior)
        n = len(y)
        j = len(joints)
        y_k = y[:, None].expand(n, k, j, 3, 3).reshape(n * k, j, 3, 3)
        state_k = state[:, None].expand(n, k, j, 3, 3).reshape(n * k, j, 3, 3)
        finishes = {}
        for r in r_low:
            torch.manual_seed(seed + 10_000 + i)  # the same noise below tc for both r_low (paired)
            full = gt[i:i + batch][:, None].repeat(1, k, 1, 1, 1)
            full[:, :, joints] = rsgm_inpaint(model, y_k, vis_m, resample=r, resample_below=tc, resume=tc,
                                              init=state_k, **prior).view(n, k, j, 3, 3).float().cpu()
            if len(joints) != 21:
                hidden_toes = [t for t in TOES if not visible[t]]
                full = at_rest(full, hidden_toes) if hidden_toes else full
            finishes[r] = full
        out.append(finishes)
    return {r: torch.cat([o[r] for o in out]) for r in r_low}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", default=RUN)
    parser.add_argument("--poses", type=int, default=200)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--tc", type=float, nargs="+", default=[0.02, 0.1])
    parser.add_argument("--r", type=int, default=10, help="r_high, and r_low of the repeats below t_c")
    parser.add_argument("--guidance", type=float, default=0.054, help="of t_c t34")
    parser.add_argument("--batch", type=int, default=200)
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    model = build({"run": args.run}, args.device)
    gt = valid_poses(n=args.poses)
    body, rng = Body(), np.random.default_rng(0)
    rows = []
    conditions = [(occ, dict(guidance=args.guidance, replace=False)) for occ in OCCLUSIONS] + \
                 [("unconditional", dict(guidance=0.0, replace=True))]
    for tc in args.tc:
        for name, guidance in conditions:
            visible = torch.ones(21, dtype=torch.bool)
            if name == "unconditional":
                visible[:] = False
            else:
                visible[list(OCCLUSIONS[name])] = False
            start = time.time()
            prior = dict(steps=400, schedule="edm", **guidance)
            pred = clones(model, gt, visible, args.k, tc, args.r, (1, args.r), prior, seed=0, batch=args.batch)
            row = dict(condition=name, tc=tc, minutes=(time.time() - start) / 60)
            if name == "unconditional":
                apd = {r: apd_all(body, p) for r, p in pred.items()}
            else:
                m = {r: metrics(p, gt, name, body) for r, p in pred.items()}
                apd = {r: m[r]["apd"] for r in m}
                for r in m:
                    row[f"mean_r{r}"] = float(m[r]["mpvpe"].mean())
                    row[f"best_r{r}"] = float(m[r]["mpvpe"].min(1).mean())
                row["mean_diff"] = paired(m[args.r]["mpvpe"].mean(1), m[1]["mpvpe"].mean(1), rng)
            for r in apd:
                row[f"apd_r{r}"] = float(apd[r].mean())
            row["apd_diff"] = paired(apd[args.r], apd[1], rng)
            rows.append(row)
            print(json.dumps(row), flush=True)
    out = Path(args.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(args=vars(args), rows=rows), indent=1))
    print("written", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
