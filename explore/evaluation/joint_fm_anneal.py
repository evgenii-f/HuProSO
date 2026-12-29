"""Pose-space annealing with the Joint EMA, validation only.

    PYTHONPATH=src python -m explore.evaluation.joint_fm_anneal --device mps
    PYTHONPATH=src python -m explore.evaluation.joint_fm_anneal --device mps --schedule linear --out anneal_linear

One fixed protocol, no fitting. Compare score minus velocity and SMC minus score
on paired poses. The SMC potential is a steering heuristic, not an exact posterior.
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from explore.evaluation.joint_fm_completion import DEFAULT_ROOT, SEED, observations, systematic
from explore.training.joint_fm_full import STEPS, pair
from explore.training.joint_fm_score import sigma
from hp.evaluation import completion as comp
from hp.models.igso3 import AngleSampler, random_axes
from hp.models.poserfm import log_frame, random_rotations
from hp.models.rsgm import exp_frame

METHODS = ("velocity", "score", "smc")
SCHEDULES = ("constant", "linear", "power")


def context(y, t, angles, rng):
    """Fresh visible draw from the training interpolant given the clean target.

    The relative source rotation is Haar. Follow the shortest geodesic from
    the target back towards that source for fraction 1-t, then add heat noise.
    """
    shape = y.shape[:2]
    source = random_rotations(shape, rng)
    u = log_frame(torch.eye(3).expand_as(source), source)
    center = exp_frame(y, (1 - t) * u.to(y))
    if t == 0:
        return center
    theta = angles.sample_at(sigma(t) ** 2, shape, generator=rng, dtype=torch.float32)
    noise = theta[..., None] * random_axes(shape, generator=rng, dtype=torch.float32)
    return exp_frame(center, noise.to(y))


def potential(mid, v, q, y, visible, t):
    """Proxy for visible endpoint agreement in the local tangent approximation.

    The transported center velocity is v + sigma' q. Undoing the heat noise
    contributes another sigma q, so the combined coefficient is 1.2 (1-t)^2.
    Use the per-axis second moment of the Haar logarithm and heat variance.
    """
    estimate = exp_frame(mid, (1 - t) * v + 1.2 * (1 - t) ** 2 * q)
    var = (1 - t) ** 2 * (math.pi**2 / 3 + 2) / 3 + sigma(t) ** 2
    error = (estimate - y).square().sum((-1, -2))
    return -(error * visible).sum(1) / (4 * var)


def select(logw, rng, last):
    """Systematic resampling within each pose. Carry weights where ESS is high."""
    weights = logw.softmax(1)
    ess = weights.square().sum(1).reciprocal()
    active = (ess < weights.shape[1] / 2) | last
    ids = systematic(weights, rng)
    ids[~active] = torch.arange(weights.shape[1])
    return ids, logw.masked_fill(active[:, None], 0), ess, active


@torch.no_grad()
def anneal(model, y, visible, k, angles, seed, method, steps=32, strength=1.0, schedule="constant", power=2.0):
    """K particles per pose. Context draws and resampling have independent streams."""
    if schedule not in SCHEDULES:
        raise ValueError(f"Unknown score schedule {schedule}")
    if schedule == "power" and (not math.isfinite(power) or power <= 0):
        raise ValueError("Expected a finite positive exponent")
    if steps < 4 or steps % 4 or method not in METHODS:
        raise ValueError("Expected a positive multiple of four steps and a known method")
    n, joints = y.shape[:2]
    rng = torch.Generator().manual_seed(seed)
    score_rng = torch.Generator().manual_seed(seed + 1)
    resample_rng = torch.Generator().manual_seed(seed + 2)
    x = random_rotations((n * k, joints), rng).to(y)
    y = y.repeat_interleave(k, dim=0)
    mask = visible[None, :, None, None].to(y.device)
    visible = visible.to(y.device)
    h = 1 / steps
    block = steps // 4
    logw = torch.zeros(n, k, dtype=torch.double)
    origin = torch.arange(k).expand(n, k)
    trace = []
    for i in range(steps):
        t, tm = i * h, (i + 0.5) * h
        x = torch.where(mask, context(y, t, angles, rng), x)
        v = model.velocity(x, x.new_full((n * k,), t))
        delta = h * v
        if method != "velocity":
            mid = exp_frame(x, 0.5 * delta)
            mid = torch.where(mask, context(y, tm, angles, score_rng), mid)
            vm, q = model(mid, x.new_full((n * k,), tm))
            # Scale only the correction at the score query time. The endpoint proxy uses the original q.
            gain = strength
            if schedule == "linear":
                gain *= tm
            elif schedule == "power":
                gain *= tm**power
            delta = delta + gain * h * q
        x = exp_frame(x, delta)
        if method == "smc" and i < 3 * block:
            weight = potential(mid, vm, q, y, visible, tm)
            logw += weight.view(n, k).cpu().double() / block
            if (i + 1) % block == 0:
                ids, logw, ess, active = select(logw, resample_rng, i + 1 == 3 * block)
                idx = (ids + k * torch.arange(n)[:, None]).flatten().to(x.device)
                x = x.index_select(0, idx)
                origin = origin.gather(1, ids)
                unique = 1 + (origin[:, 1:] != origin[:, :-1]).sum(1)  # systematic preserves order
                trace.append(
                    dict(
                        t=(i + 1) * h,
                        ess=ess.mean().item(),
                        resampled=int(active.sum()),
                        ancestors=unique.float().mean().item(),
                    )
                )
    return torch.where(mask, y, x), trace


def summarize(folder, baseline):
    """Compute paired differences after averaging the four masks for each pose."""
    settings = json.loads((folder / "settings.json").read_text())
    names = list(METHODS)
    if baseline is not None:
        old = json.loads((baseline / "settings.json").read_text())
        for key in ("identity", "poses", "k", "pose_seed", "split", "device"):
            if old[key] != settings[key]:
                raise ValueError(f"D-Flow mismatch in {key}")
        names.insert(0, "joint")
    values, summary = {}, {}
    for name in names:
        src = baseline if name == "joint" else folder
        rows = [json.loads(line) for line in (src / "results.jsonl").read_text().splitlines()]
        rows = [r for r in rows if r["method"] == name]
        if [r["mask"] for r in rows] != list(comp.OCCLUSIONS):
            raise ValueError(f"Incomplete or repeated rows for {name}")
        masks = []
        for mask in comp.OCCLUSIONS:
            with np.load(src / f"{mask}_{name}.npz") as m:
                err = m["mpvpe"]
                if err.shape != (settings["poses"], settings["k"]):
                    raise ValueError("Mismatched shape")
                masks.append(np.stack([err.mean(1), err.min(1), m["apd"]], 1))
        values[name] = np.mean(masks, axis=0)
        summary[name] = dict(
            calls=rows[0]["calls"],
            seconds=sum(r["seconds"] for r in rows),
            mean_best_mm_apd_cm=values[name].mean(0).tolist(),
            by_mask={r["mask"]: r["mpvpe_mean"] for r in rows},
        )
    contrasts = [("score", "velocity"), ("smc", "score")]
    if baseline is not None:
        contrasts += [(method, "joint") for method in METHODS]
    n = settings["poses"]
    idx = np.random.default_rng(SEED).integers(n, size=(10000, n))
    paired = {}
    for a, b in contrasts:
        diff = values[a] - values[b]
        ci = np.quantile(diff[idx].mean(1), [0.025, 0.975], axis=0)
        paired[f"{a}_minus_{b}"] = dict(delta=diff.mean(0).tolist(), ci95=ci.tolist())
    return dict(methods=summary, paired=paired)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--poses", type=int, default=200)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--strength", type=float, default=1.0)
    parser.add_argument(
        "--schedule",
        choices=SCHEDULES,
        default="constant",
        help="Multiply --strength by 1 (constant), t (linear) or t raised to --power, at the score midpoint.",
    )
    parser.add_argument("--power", type=float, help="Positive exponent for --schedule power (default 2).")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    if not 1 <= args.poses <= 1000 or args.k < 2 or args.steps < 4 or args.steps % 4:
        parser.error("Use 1..1000 validation poses, K >= 2 and a positive multiple of four steps")
    if not math.isfinite(args.strength) or args.strength < 0:
        parser.error("Score strength must be finite and nonnegative")
    if args.power is not None and args.schedule != "power":
        parser.error("--power requires --schedule power")
    power = 2.0 if args.power is None else args.power
    if not math.isfinite(power) or power <= 0:
        parser.error("Expected a finite positive exponent")
    folder = args.out or args.root / f"anneal_valid{args.poses}_k{args.k}"
    path = args.root / f"ema_{STEPS}.pt"
    nets = pair("cpu").requires_grad_(False).eval()
    nets.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    model = nets["joint"].to(args.device)
    gt = comp.valid_poses(n=args.poses, seed=0)
    body = comp.Body()
    angles = AngleSampler(sigma(0.5 / args.steps) ** 2, 0.09)
    settings = dict(
        weights=str(path),
        identity=comp.file_identity(path),
        poses=len(gt),
        k=args.k,
        split="valid",
        pose_seed=0,
        seed=args.seed,
        device=args.device,
        steps=args.steps,
        strength=args.strength,
        schedule=args.schedule,
    )
    if args.schedule == "power":
        settings["power"] = power
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "settings.json").write_text(json.dumps(settings, indent=2))
    for i, mask in enumerate(comp.OCCLUSIONS):
        y, _, visible, restore = observations(gt, mask, args.k, args.device)
        for method in METHODS:
            start = time.monotonic()
            x, trace = anneal(
                model,
                y,
                visible,
                args.k,
                angles,
                args.seed + 10 * i,
                method,
                args.steps,
                args.strength,
                args.schedule,
                power,
            )
            pred = restore(x)
            elapsed = time.monotonic() - start
            metrics = comp.metrics(pred, gt, mask, body)
            metric_time = time.monotonic() - start - elapsed
            if not all(np.isfinite(a).all() for a in metrics.values()):
                raise ValueError("Non-finite metric")
            np.savez(folder / f"{mask}_{method}.npz", **metrics)
            calls = args.steps * (1 if method == "velocity" else 2)
            row = dict(
                mask=mask,
                method=method,
                seconds=elapsed,
                metric_seconds=metric_time,
                calls=calls,
                trace=trace,
                **comp.summary(metrics),
            )
            with (folder / "results.jsonl").open("a") as f:
                print(json.dumps(row, allow_nan=False), file=f)
            print(
                mask,
                method,
                *(round(row[m], 3) for m in ("mpvpe_mean", "mpvpe_min", "apd")),
                "seconds",
                round(elapsed, 2),
                round(metric_time, 2),
                flush=True,
            )
    summary = summarize(folder, args.baseline)
    (folder / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(summary["methods"])


if __name__ == "__main__":
    main()
