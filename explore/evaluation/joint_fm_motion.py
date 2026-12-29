"""Paired Joint endpoint ablation in the single-particle motion annealer.

Use the solver sources at 249b437310a6b53d873da097d6a304920fb337b7 on PYTHONPATH
as described in docs/experiments/2026-12-26_joint_fm_score.md. From this checkout:

    python -m explore.evaluation.joint_fm_motion --device mps --chunks 30

The RSGM reference is the original smc_p1_e1 validation cache. No post-filter.
"""

import argparse
import dataclasses
import json
import time
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from explore.evaluation.joint_fm_completion import DEFAULT_ROOT
from explore.training.joint_fm_full import STEPS, pair
from explore.training.joint_fm_score import sigma
from explore.training.joint_fm_uncertainty import FactorHead, load_head, predict, variance
from hp.evaluation import denoising as den
from hp.evaluation.denoising_results import paired
from hp.models.io import load_model

CACHE = Path("~/data/experiments/denoising/smc_p1_e1").expanduser()
SOLVER = "249b437310a6b53d873da097d6a304920fb337b7"


def joint_times(levels):
    """Match the expected rotation matrix given a clean endpoint, not the entire noise law.

    A Haar angle has density (1-cos(theta))/pi on [0,pi]. For a=1-t, the
    mean of cos(a theta) is sinc(a) - (sinc(a-1)+sinc(a+1))/2.
    Independent heat multiplies the first moment by exp(-sigma(t)^2).
    """
    lo = torch.zeros_like(levels)
    hi = torch.ones_like(levels)
    for _ in range(52):
        t = (lo + hi) / 2
        a = 1 - t
        c = torch.sinc(a) - (torch.sinc(a - 1) + torch.sinc(a + 1)) / 2
        below = (1 + 2 * c) / 3 * torch.exp(-(sigma(t) ** 2)) < torch.exp(-levels)
        lo, hi = torch.where(below, t, lo), torch.where(below, hi, t)
    return (lo + hi) / 2


class Endpoint:
    """Adapt a local clean displacement to the solver interface u = s * field.

    In the flat interpolant X = (1-t) X0 + t X1 + sigma * noise, the
    endpoint displacement is (1-t) v + (sigma + (1-t) sigma') q with
    q = -noise. This gives 1.2 (1-t)^2 for the coefficient of q. We
    approximate this displacement in each local rotation frame and use
    only its velocity term for the precision Jacobian.
    """

    def __init__(self, model, clock, settings, use_score):
        self.model, self.use_score = model, use_score
        self.num_joints, self.device, self.dtype = model.num_joints, model.device, model.dtype
        self.angles, self.noise_on_cpu = clock.angles, clock.noise_on_cpu
        self.grid = settings.steps, settings.schedule
        self.levels = clock.s(clock.sample_times(*self.grid))
        self.table = torch.stack([joint_times(self.levels), self.levels], 1).to(self.dtype).to(self.device)

    def sample_times(self, steps, schedule):
        if (steps, schedule) != self.grid:
            raise ValueError("Noise grid changed")
        # The solver uses these indices only to look up s and to query score.
        return torch.arange(steps + 1, dtype=torch.float64)

    def s(self, index):
        return self.levels[index.long()]

    def score(self, x, index):
        t, level = self.table.index_select(0, index.long()).unbind(1)
        v, q = self.model(x, t)
        a = (1 - t)[:, None, None]
        u = a * v
        if self.use_score:
            u = u + 1.2 * a.square() * q.detach()
        return u / level[:, None, None]


def check_protocol(folder, settings):
    cached = json.loads((folder / "settings.json").read_text())
    current = json.loads(json.dumps(settings))
    changes = [key for key in current if current[key] != cached.get(key)]
    if changes:
        raise ValueError(f"Velocity cache differs in {changes}")


@contextmanager
def uncertainty_solver(solver, head, *, explore_until=None):
    """Swap the two paired operations in the pinned single-process annealer.

    Carry variances or packed [batch, axes, 1 + rank] data through the
    solver's device transfer and finite check. In hybrid HMR the original
    field and precision take over at the first refinement step.
    """
    if head is None:
        yield
        return

    original_field = solver.score_jacobian
    original_precision = solver.tweedie_precision

    @torch.no_grad()
    def predict_both(adapter, x, index):
        if adapter.use_score:
            raise ValueError("The variance head requires the velocity-only endpoint")
        if explore_until is not None:
            if not (index == index[0]).all():
                raise ValueError("Hybrid batches must share a single noise level")
            if float(adapter.levels[int(index[0])]) ** 0.5 <= explore_until:
                return original_field(adapter, x, index)
        t, s = adapter.table.index_select(0, index.long()).unbind(1)
        v, logvar, factor = predict(adapter.model, head, x, t)
        field = (1 - t)[:, None, None] * v / s[:, None, None]
        diag = variance(logvar, t)[..., None].expand_as(v)
        if factor is not None:
            return field, torch.cat((diag.reshape(len(v), -1, 1), factor), dim=-1)
        return field, diag

    def precision(var, s, floor):
        if explore_until is not None and s**0.5 <= explore_until:
            return original_precision(var, s, floor)
        if isinstance(head, FactorHead):
            diag, factor = var.double().split((1, head.rank), dim=2)
            if not torch.isfinite(var).all() or not (diag > 0).all():
                raise FloatingPointError("Invalid predicted covariance")
            gram = factor.mT @ factor + torch.eye(head.rank, dtype=diag.dtype, device=diag.device)
            scaled = factor * diag.rsqrt()
            correction = scaled @ torch.linalg.solve(gram, scaled.mT)
            inverse = torch.diag_embed(diag.squeeze(-1).reciprocal()) - correction
            # The optional eigenvalue trace is unused for the factor head.
            return inverse, None
        var = var.flatten(1).double()
        if not (torch.isfinite(var) & (var > 0)).all():
            raise FloatingPointError("Invalid predicted variance")
        return torch.diag_embed(var.reciprocal()), var / s

    with patch.object(solver, "score_jacobian", predict_both), patch.object(solver, "tweedie_precision", precision):
        yield


def compare(rows):
    arm = "learned" if "learned" in rows else "both"
    contrasts = ((arm, "velocity"), ("velocity", "rsgm"), (arm, "rsgm"))
    return {
        f"{a}_minus_{b}": {key: paired(rows[a][key], rows[b][key]) for key in ("mpjpe", "mpvpe")} for a, b in contrasts
    }


@torch.no_grad()
def main():
    from explore.evaluation.denoising_smc import anneal_denoise as solver

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--chunks", type=int, default=30)
    parser.add_argument("--batch", type=int, default=5)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--uncertainty", type=Path, help="Folder with head.pt. Pair against cached velocity results.")
    parser.add_argument("--cache", type=Path, default=CACHE)
    args = parser.parse_args()
    if not 1 <= args.chunks <= 200 or args.batch < 1:
        parser.error("Expected 1..200 validation chunks and a positive batch size")
    torch.set_num_threads(4)
    cfg = dataclasses.replace(solver.CHOSEN, particles=1, explore_particles=1)
    checkpoint = args.root / f"ema_{STEPS}.pt"
    nets = pair("cpu").requires_grad_(False).eval()
    nets.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model = nets["joint"].to(args.device)
    clock = load_model(solver.PRIOR, device="cpu", weights="weights")
    gt, names = den.sequences("valid", n_valid=200)
    body = den.Body()
    joints = den.gt_joints(gt, body)
    weights = solver.velocity_precision(joints, order=2)
    gt, joints = gt[: args.chunks], joints[: args.chunks]
    skeleton = body.skeleton.to(args.device)
    baseline = args.root / f"motion_anneal_valid{args.chunks}"
    head = load_head(args.uncertainty, model) if args.uncertainty else None
    out = args.out or (args.uncertainty / baseline.name if head is not None else baseline)
    out.mkdir(parents=True, exist_ok=False)
    settings = dict(
        solver=SOLVER,
        config=dataclasses.asdict(cfg),
        split="valid",
        names=names[: len(gt)],
        checkpoint=str(checkpoint),
        identity=den.file_identity(checkpoint),
        device=args.device,
        batch=args.batch,
        cache=str(args.cache),
        acceleration_precision=weights.tolist(),
        seed=0,
    )
    if head is not None:
        check_protocol(baseline, settings)
        settings["head"] = str(args.uncertainty / "head.pt")
    (out / "settings.json").write_text(json.dumps(settings, indent=2))
    report = {}
    for mm in (100, 40):
        observed = den.noisy_joints(joints, mm / 1000)
        ref = torch.load(args.cache / f"valid_{mm}mm.pt", map_location="cpu", weights_only=True)
        expected = dict(names=names, temporal="acceleration", no_prior=False, n_particles=1, n_explore=1)
        if (
            any(ref.get(key) != val for key, val in expected.items())
            or ref.get("scale", 1) != 1
            or ref.get("polish", 0) != 0
            or "model" in ref
            or "weights" in ref
            or ref["particles"].shape != (1, len(names) * gt.size(1), model.num_joints, 3, 3)
        ):
            raise ValueError("Unexpected RSGM reference protocol")
        rows = {}
        labels = ("rsgm", "velocity", "both")
        if head is not None:
            labels = ("rsgm", "learned")
            with np.load(baseline / f"{mm}_velocity.npz") as cached:
                rows["velocity"] = {key: cached[key].mean(1).tolist() for key in cached}
                inputs = cached["input_mpjpe"]
        for label in labels:
            start = time.monotonic()
            stats = {}
            if label == "rsgm":
                x = ref["particles"][0, : len(gt) * gt.size(1)]
            else:
                adapter = Endpoint(model, clock, cfg, label == "both")
                parts = []
                for i in range(0, len(gt), args.batch):
                    torch.manual_seed(i)
                    with uncertainty_solver(solver, head):
                        result = solver.anneal_chunks(
                            adapter,
                            skeleton,
                            observed[i : i + args.batch],
                            mm / 1000,
                            weights,
                            s=cfg,
                            stats=stats,
                            order=2,
                        )
                    parts.append(result[0].cpu())
                    if stats.get("nonfinite_rows", 0) or not parts[-1].isfinite().all():
                        raise ValueError("Non-finite field or prediction")
                    torch.save(parts[-1], out / f"{mm}_{label}_{i}.pt")
                    print(mm, label, min(i + args.batch, len(gt)), round(time.monotonic() - start, 1), flush=True)
                x = torch.cat(parts)
            pred = solver.to_body(x.double(), list(den.KEEP)).view_as(gt)
            metrics = den.metrics(pred, gt, observed, body)
            if not all(np.isfinite(m).all() for m in metrics.values()):
                raise ValueError("Non-finite metric")
            if head is not None:
                np.testing.assert_allclose(metrics["input_mpjpe"], inputs)
            np.savez(out / f"{mm}_{label}.npz", **metrics)
            rows[label] = {k: m.mean(1).tolist() for k, m in metrics.items()}
            print(mm, label, den.summary(metrics), flush=True)
        report[mm] = dict(per_chunk=rows, paired=compare(rows))
        (out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False))
        print(mm, report[mm]["paired"], flush=True)


if __name__ == "__main__":
    main()
