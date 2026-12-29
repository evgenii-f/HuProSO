"""Paired endpoint calibration on c10 validation, uniform flow time, one draw per pose.

PYTHONPATH=src python -m explore.evaluation.joint_fm_uncertainty
"""

import argparse
import json
import math
from pathlib import Path

import torch
from torch.func import jacfwd, vmap

from explore.evaluation.joint_fm_motion import joint_times
from explore.training.joint_fm_score import sigma
from explore.training.joint_fm_uncertainty import (
    DEFAULT_ROOT,
    covariance,
    draw,
    frozen_joint,
    load_head,
    predict,
)
from hp.evaluation.data import load_reference
from hp.evaluation.pareto import ROTATIONS
from hp.models.rsgm import RSGM, exp_frame


def level(t):
    """Inverse of joint_times via the first SO(3) moment."""
    a = 1 - t
    c = torch.sinc(a) - (torch.sinc(a - 1) + torch.sinc(a + 1)) / 2
    return sigma(t).square() - ((1 + 2 * c) / 3).log()


def jacobian_covariance(model, x, t):
    def endpoint(delta, pose, time):
        return (1 - time) * model.velocity(exp_frame(pose, delta)[None], time[None])[0]

    zeros = x.new_zeros(*x.shape[:2], 3)
    jac = vmap(jacfwd(endpoint))(zeros, x, t.float()).reshape(len(t), zeros[0].numel(), -1).double()
    values, vectors = torch.linalg.eigh(torch.eye(jac.size(-1), dtype=jac.dtype) + (jac + jac.mT) / 2)
    return (vectors * (level(t)[:, None] * values.clamp(0.001, 1))[:, None, :]) @ vectors.mT


def gaussian_metrics(residual, cov):
    """Per-pose NLL in nats per axis, whitened MSE and marginal coverage."""
    chol = torch.linalg.cholesky(cov)
    white = torch.linalg.solve_triangular(chol, residual[..., None], upper=False)
    z2 = white.square().mean((1, 2))
    std = chol.diagonal(dim1=-2, dim2=-1)
    marginal = residual.abs() / cov.diagonal(dim1=-2, dim2=-1).sqrt()
    return dict(
        nll=std.log().mean(1) + 0.5 * (z2 + math.log(2 * math.pi)),
        z2=z2,
        marginal_z2=marginal.square().mean(1),
        cover68=(marginal <= 1).double().mean(1),
        cover95=(marginal <= 1.959964).double().mean(1),
    )


@torch.no_grad()
def evaluate(model, head, x, t, displacement, *, rotate=False):
    v, logvar, factor = predict(model, head, x.float(), t.float())
    residual = (displacement - (1 - t[:, None, None]) * v.double()).flatten(1)
    full = jacobian_covariance(model, x.float(), t)
    pooled = full.diagonal(dim1=1, dim2=2).reshape(len(t), -1, 3).mean(2)
    learned = covariance(logvar.double(), None if factor is None else factor.double(), t)
    result = {"jacobian": gaussian_metrics(residual, full)}
    result["pooled"] = gaussian_metrics(residual, torch.diag_embed(pooled.repeat_interleave(3, 1)))
    result["learned"] = gaussian_metrics(residual, learned)
    if factor is not None:
        # Keep each 3x3 marginal intact, removing only cross-joint terms.
        joint = torch.arange(residual.size(1)) // 3
        result["within_joint"] = gaussian_metrics(residual, learned * (joint[:, None] == joint[None, :]))
    if rotate:
        if not (t == t[0]).all() or len(t) < 2:
            raise ValueError("Rotation requires multiple poses at a common time")
        # Equal-time negative control. Give each pose the next pose's prediction.
        result["rotated"] = gaussian_metrics(residual, learned.roll(-1, 0))
    return result


def summarize(batches, times):
    bands = {
        "all": torch.ones_like(times, dtype=torch.bool),
        "early": times < 0.5,
        "middle": (times >= 0.5) & (times < 0.9),
        "late": times >= 0.9,
    }
    if times.max() > 0.998:
        bands["extrapolated"] = times > 0.998
    report = {}
    for name, mask in bands.items():
        rows = {}
        for method, metrics in batches[0].items():
            rows[method] = {k: torch.cat([b[method][k] for b in batches])[mask].mean().item() for k in metrics}
        report[name] = dict(n=int(mask.sum()), **rows)
    base, new = report["all"]["jacobian"], report["all"]["learned"]
    report["advance"] = new["nll"] < base["nll"] and abs(new["z2"] - 1) < abs(base["z2"] - 1)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--folder", type=Path)
    parser.add_argument("--seed", type=int, default=477)
    args = parser.parse_args()
    torch.set_num_threads(5)
    folder = args.folder or args.root / "uncertainty_5000"
    model = frozen_joint(args.root, "cpu")
    head = load_head(folder, model)
    noise = RSGM(19, hidden=(8,), beta_f=7.5, loss_t_min=0.002)
    valid = load_reference("valid", ROTATIONS, "posedflow")
    x, t, d = draw(valid, noise, torch.Generator().manual_seed(args.seed))
    batches = [evaluate(model, head, *batch) for batch in zip(x.split(128), t.split(128), d.split(128))]
    report = dict(seed=args.seed, **summarize(batches, t))
    # Separate diagnostic for the solver's query times, without using the
    # solver's observations or selecting settings on the held-out poses.
    rng = torch.Generator().manual_seed(args.seed + 1)
    grid = joint_times(noise.s(noise.sample_times(100, "edm")[:-1]))
    count = len(valid) // len(grid)
    times = grid.repeat_interleave(count)
    poses = valid[torch.randperm(len(valid), generator=rng)[: len(times)]]
    # The path heat at the final query falls below the clock's IGSO table.
    # Extend only the sampler's range, leaving all query times unchanged.
    grid_noise = RSGM(19, hidden=(8,), beta_f=7.5, loss_t_min=0.002, eps=1e-4)
    x, t, d = draw(poses, grid_noise, rng, times)
    batches = [
        evaluate(model, head, *batch, rotate=True) for batch in zip(x.split(count), t.split(count), d.split(count))
    ]
    edm = summarize(batches, t)
    edm.pop("advance")
    report["edm"] = dict(seed=args.seed + 1, **edm)
    output = json.dumps(report, indent=2, allow_nan=False)
    with (folder / "calibration.json").open("x") as f:
        print(output, file=f)
    print(output)


if __name__ == "__main__":
    main()
