"""Fixed validation pilot for the paired EMA. Run from the checkout root.

    PYTHONPATH=src python -m explore.evaluation.joint_fm_completion --device mps

Primary comparison: three score steps vs the very same Joint D-Flow completions.
Compare pose-paired mean and best-of-K MPVPE alongside APD, averaged over masks.
The SMC row targets noisy visible rotations under a discretized Joint SDE.
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import roma
import torch

from explore.evaluation.joint_fm_score import FlowClock
from explore.training.joint_fm_full import ROOT, STEPS, pair
from explore.training.joint_fm_score import sigma
from hp.evaluation import completion as comp
from hp.models.dflow import complete
from hp.models.rsgm import exp_frame

DEFAULT_ROOT = ROOT / "ws2_s10_lr001/full_s10"
SEED = 2712
ODE_STEPS, ADAM_STEPS = 10, 50
CORRECTIONS, TIME, ETA = 3, 0.95, 0.001
SDE_STEPS, TEMPS, TAU, REFRESH = 20, 24, 0.20, 0.15


@torch.no_grad()
def refine(model, x, visible, stochastic, generator, context=None):
    """Local ascent or unadjusted Langevin at fixed t. Preserve visible rotations exactly."""
    t = x.new_full((len(x),), TIME)
    for _ in range(CORRECTIONS):
        inputs = x if context is None else torch.where(visible[None, :, None, None], context, x)
        delta = ETA * model.score(inputs, t)
        if stochastic:
            noise = torch.randn(delta.shape, generator=generator).to(x)
            delta = delta + math.sqrt(2 * ETA) * noise
        x = torch.where(visible[None, :, None, None], x, exp_frame(x, delta))
    return x


def simulate(model, z):
    """Joint SDE as a deterministic map of independent standard normal innovations."""
    x = roma.unitquat_to_rotmat(torch.nn.functional.normalize(z[..., :4], dim=-1))
    h = 1 / SDE_STEPS
    for i in range(SDE_STEPS):
        t = i * h
        v, q = model(x, x.new_full((len(x),), t))
        delta = h * v
        if i:
            noise = z[..., 4 + 3 * (i - 1):4 + 3 * i]
            delta = delta + h * q + math.sqrt(2 * h * sigma(t)) * noise
        x = exp_frame(x, delta)
    return x


def systematic(weights, generator):
    """Independently resample K particles per observation, on CPU."""
    n, k = weights.shape
    offsets = torch.rand(n, 1, generator=generator, dtype=torch.double)
    points = (torch.arange(k) + offsets) / k
    return torch.searchsorted(weights.double().cumsum(1), points, right=True).clamp_max(k - 1)


@torch.no_grad()
def smc(model, observed, visible, k, generator):
    """Resample-move for pi_b(z) proportional to N(z;0,I) * L(simulate(z))**b.

    The pCN move is reversible under the Gaussian base. Only the tempered
    likelihood ratio enters MH. The final visible overwrite is for evaluation.
    """
    n, joints = observed.shape[:2]
    shape = (n, k, joints, 4 + 3 * (SDE_STEPS - 1))

    def evaluate(z):
        x = simulate(model, z.flatten(0, 1)).view(n, k, joints, 3, 3)
        # Matrix Fisher observation model, locally Gaussian with angular std TAU.
        err = (x - observed[:, None]).square().sum((-1, -2))
        loglike = -(err * visible).sum(-1) / (4 * TAU**2)
        return x, loglike.cpu().double()

    z = torch.randn(shape, generator=generator).to(observed)
    x, ll = evaluate(z)
    beta, stats = 0.0, []
    for i in range(1, TEMPS + 1):
        prev, beta = beta, (i / TEMPS) ** 3
        weights = torch.softmax((beta - prev) * ll, dim=1)
        ancestors = systematic(weights, generator)
        indices = (ancestors + k * torch.arange(n)[:, None]).flatten().to(z.device)
        z = z.flatten(0, 1).index_select(0, indices).view_as(z)
        x = x.flatten(0, 1).index_select(0, indices).view_as(x)
        ll = ll.gather(1, ancestors)
        proposal = math.sqrt(1 - REFRESH**2) * z + REFRESH * torch.randn(shape, generator=generator).to(z)
        candidate, new_ll = evaluate(proposal)
        accept = torch.rand(ll.shape, generator=generator).log() < beta * (new_ll - ll)
        keep = accept.to(x.device)
        z = torch.where(keep[..., None, None], proposal, z)
        x = torch.where(keep[..., None, None, None], candidate, x)
        ll = torch.where(accept, new_ll, ll)
        stats.append(dict(beta=beta, ess=weights.square().sum(1).reciprocal().mean().item(),
                          acceptance=accept.float().mean().item()))
    return torch.where(visible[:, None, None], observed[:, None], x), stats


def observations(gt, mask, k, device):
    """No hidden ground truth crosses the observation boundary, including toes."""
    visible = torch.ones(21, dtype=torch.bool)
    visible[list(comp.OCCLUSIONS[mask])] = False
    obs = torch.where(visible[:, None, None], gt, torch.eye(3))
    keep = visible[comp.KEEP]
    y = obs[:, comp.KEEP].to(device)
    repeated = y.repeat_interleave(k, dim=0)

    def restore(x):
        out = obs[:, None].repeat(1, k, 1, 1, 1)
        out[:, :, comp.KEEP] = x.cpu().reshape(len(gt), k, len(comp.KEEP), 3, 3)
        expected = gt[:, None, visible].expand_as(out[:, :, visible])
        if not out.isfinite().all() or not torch.equal(out[:, :, visible], expected):
            raise ValueError("Invalid completion or changed visible rotation")
        return out

    return y, repeated, keep, restore


def predictions(nets, gt, mask, k, device, seed):
    y, repeated, keep, restore = observations(gt, mask, k, device)
    calls = (ADAM_STEPS + 1) * ODE_STEPS
    for label in ("sfm", "joint"):
        torch.manual_seed(seed)
        prior = FlowClock(nets[label], ode_steps=ODE_STEPS, invert=True)
        x = complete(prior, repeated, keep, steps=ADAM_STEPS)
        yield label, restore(x), calls, None
    for label in ("score", "shuffled", "langevin"):
        # Swap the visible context across poses only for the score queries.
        context = repeated.roll(k, dims=0) if label == "shuffled" else None
        refined = refine(nets["joint"], x, keep.to(device), label == "langevin",
                         torch.Generator().manual_seed(seed + 1), context)
        yield label, restore(refined), calls + CORRECTIONS, None
    samples, stats = smc(nets["joint"], y, keep.to(device), k, torch.Generator().manual_seed(seed + 2))
    yield "smc", restore(samples), (TEMPS + 1) * SDE_STEPS, stats


def contraction(folder):
    """Post-hoc control. Match the relative APD change per mask by a single
    contraction of the hidden rotations towards their chordal mean. No GT fit.
    """
    from hp.models.poserfm import log_frame

    settings = json.loads((folder / "settings.json").read_text())
    path = Path(settings["weights"])
    if comp.file_identity(path) != settings["identity"]:
        raise ValueError("Checkpoint changed")
    nets = pair("cpu").requires_grad_(False).eval()
    nets.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    device, k = settings["device"], settings["k"]
    nets.to(device)
    body = comp.Body()
    gt = comp.valid_poses(n=settings["poses"], seed=settings["pose_seed"])
    out = folder / "chordal_contraction"
    out.mkdir(exist_ok=False)
    for i, mask in enumerate(comp.OCCLUSIONS):
        # Replay the Joint row with the original RNG seed and batch layout.
        hidden = list(comp.OCCLUSIONS[mask])
        _, repeated, keep, restore = observations(gt, mask, k, device)
        torch.manual_seed(settings["seed"] + 10 * i)
        prior = FlowClock(nets["joint"], ode_steps=settings["ode_steps"], invert=True)
        pred = restore(complete(prior, repeated, keep, steps=settings["adam_steps"]))
        with np.load(folder / f"{mask}_joint.npz") as before, np.load(folder / f"{mask}_score.npz") as after:
            for key, arr in comp.metrics(pred, gt, mask, body).items():
                np.testing.assert_allclose(arr, before[key], atol=1e-4, rtol=1e-5)
            ratio = after["apd"].mean() / before["apd"].mean()
        h = pred[:, :, hidden].double()
        mean = roma.special_procrustes(h.mean(1))[:, None]
        pred[:, :, hidden] = exp_frame(mean, ratio * log_frame(mean, h)).float()
        m = comp.metrics(pred, gt, mask, body)
        np.savez(out / f"{mask}_shrink.npz", **m)
        print(mask, ratio, comp.summary(m), flush=True)


def summarize(folder):
    """Bootstrap poses as paired units across all masks, methods and hypotheses."""
    settings = json.loads((folder / "settings.json").read_text())
    n, k = settings["poses"], settings["k"]
    records = [json.loads(line) for line in (folder / "results.jsonl").read_text().splitlines()]
    rows = {(r["mask"], r["method"]): r for r in records}
    names = ("sfm", "joint", "score", "shuffled", "langevin", "smc")
    masks = tuple(comp.OCCLUSIONS)
    if len(rows) != len(records) or set(rows) != {(m, name) for m in masks for name in names}:
        raise ValueError("Incomplete or duplicate rows")
    shrink = folder / "chordal_contraction"
    if shrink.exists():
        names += ("shrink",)
    draws = np.random.default_rng(2712).integers(n, size=(10000, n))
    values = {}
    result = {"methods": {}, "paired": {}}
    for name in names:
        arrays = []
        source = shrink if name == "shrink" else folder
        for mask in masks:
            with np.load(source / f"{mask}_{name}.npz") as m:
                if m["mpvpe"].shape != (n, k) or m["apd"].shape != (n,):
                    raise ValueError("Unexpected pose or hypothesis count")
                arrays.append(np.stack([m["mpvpe"].mean(1), m["mpvpe"].min(1), m["apd"]], axis=1))
        values[name] = np.mean(arrays, axis=0, dtype=np.float64)
        result["methods"][name] = dict(
            calls=rows[masks[0], "joint" if name == "shrink" else name]["calls"],
            mean_best_mm_apd_cm=values[name].mean(0).tolist(),
            mask_means_mm={mask: a[:, 0].mean() for mask, a in zip(masks, arrays)},
        )
    contrasts = [("joint", "sfm"), ("score", "joint"), ("score", "shuffled"), ("langevin", "joint"),
                 ("smc", "joint")]
    if shrink.exists():
        contrasts.append(("score", "shrink"))
    for a, b in contrasts:
        delta = values[a] - values[b]
        ci = np.quantile(delta[draws].mean(axis=1), [0.025, 0.975], axis=0)
        result["paired"][f"{a}_minus_{b}"] = dict(delta=delta.mean(0).tolist(), ci95=ci.tolist())
    stats = [rows[m, "smc"]["smc"] for m in masks]
    result["smc_last_stage"] = {key: np.mean([s[-1][key] for s in stats]) for key in ("ess", "acceptance")}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--poses", type=int, default=200)
    parser.add_argument("--k", type=int, default=10)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--contraction", type=Path, help="Run a post-hoc spread control on a completed folder")
    mode.add_argument("--summarize", type=Path, help="Read a completed results folder without running models")
    args = parser.parse_args()
    if args.contraction:
        contraction(args.contraction)
        return
    if args.summarize:
        print(json.dumps(summarize(args.summarize), indent=2, allow_nan=False))
        return
    if not 2 <= args.poses <= 1000 or args.k < 2:
        parser.error("Expected 2..1000 validation poses and at least 2 hypotheses")
    folder = args.out or args.root / f"completion_valid{args.poses}_k{args.k}"
    weights = args.root / f"ema_{STEPS}.pt"
    nets = pair("cpu").requires_grad_(False).eval()
    nets.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    nets.to(args.device)
    gt = comp.valid_poses(n=args.poses, seed=0)
    body = comp.Body()
    folder.mkdir(parents=True, exist_ok=False)
    settings = dict(weights=str(weights), identity=comp.file_identity(weights), poses=len(gt), k=args.k,
                    device=args.device, split="valid", pose_seed=0, seed=SEED, ode_steps=ODE_STEPS,
                    adam_steps=ADAM_STEPS, corrections=CORRECTIONS, t=TIME, eta=ETA, sde_steps=SDE_STEPS,
                    temperatures=TEMPS, tau=TAU, refresh=REFRESH)
    (folder / "settings.json").write_text(json.dumps(settings, indent=2))
    for i, mask in enumerate(comp.OCCLUSIONS):
        start = time.monotonic()
        for name, pred, calls, stats in predictions(nets, gt, mask, args.k, args.device, SEED + 10 * i):
            elapsed = time.monotonic() - start
            metrics = comp.metrics(pred, gt, mask, body)
            if not all(np.isfinite(a).all() for a in metrics.values()):
                raise ValueError("Non-finite metric")
            np.savez(folder / f"{mask}_{name}.npz", **metrics)
            row = dict(mask=mask, method=name, calls=calls, seconds=elapsed, **comp.summary(metrics), smc=stats)
            with (folder / "results.jsonl").open("a") as f:
                print(json.dumps(row, allow_nan=False), file=f)
            print(mask, name, "mean/min/APD", *(round(row[m], 3) for m in ("mpvpe_mean", "mpvpe_min", "apd")),
                  "seconds", round(elapsed, 2), flush=True)
            start = time.monotonic()


if __name__ == "__main__":
    main()
