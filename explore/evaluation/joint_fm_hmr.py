"""Joint endpoint ablation on the 66-image 3DPW validation subset.

Use the pinned solver sources as in docs/experiments/2026-12-26_joint_fm_score.md.

    python -u -m explore.evaluation.joint_fm_hmr --device cpu --seed 0
    python -u -m explore.evaluation.joint_fm_hmr --uncertainty "$lower/uncertainty_5000" --hybrid
"""

import argparse
import dataclasses
import json
import time
from pathlib import Path

import numpy as np
import torch

from explore.evaluation.joint_fm_motion import (
    DEFAULT_ROOT,
    SOLVER,
    STEPS,
    Endpoint,
    check_protocol,
    pair,
    uncertainty_solver,
)
from explore.training.joint_fm_uncertainty import load_head
from hp.evaluation.denoising_results import paired

CONTROL = Path("~/data/experiments/hmr/optuna/anneal_kx123_control_s10.json").expanduser()
METRICS = ("one", "karcher", "mpjpe")


class HMREndpoint(Endpoint):
    joint_scale = joint_axes = None

    def log_prob(self, x):
        # AnnealFitter requests this after fitting. No row uses likelihood or
        # posterior ranking. Make accidental use of the missing density visible.
        return x.new_full((len(x),), float("nan"))


def reference(path, images, seed):
    saved = json.loads(path.read_text())
    if saved["images"] != images or seed not in saved["seeds"]:
        raise ValueError("RSGM control uses different images or seeds")
    row = {key: np.asarray(saved[key][saved["seeds"].index(seed)]) for key in METRICS}
    if any(v.shape != (len(images),) or not np.isfinite(v).all() for v in row.values()):
        raise ValueError("Invalid control row")
    return row


def summarize(rows):
    arm = next(k for k in ("hybrid", "learned", "both") if k in rows)
    contrasts = ((arm, "velocity"), ("velocity", "rsgm"), (arm, "rsgm"))
    if arm == "hybrid":
        contrasts += (("hybrid", "learned"),)
    return dict(
        means={label: {key: float(row[key].mean()) for key in METRICS} for label, row in rows.items()},
        paired={f"{a}_minus_{b}": {key: paired(rows[a][key], rows[b][key]) for key in METRICS} for a, b in contrasts},
        per_image={label: {key: row[key].tolist() for key in METRICS} for label, row in rows.items()},
    )


def measure(h, body, data, cols, fits):
    k, n = fits["root"].shape[:2]
    flat = {key: val.flatten(0, 1) for key, val in fits.items()}
    scores = h.score(body, flat, h.take(data, cols * k))
    mean = h.score(body, h.mean_fit(fits), h.take(data, cols))
    per_fit = {key: scores[key].double().reshape(k, n) for key in ("pa_mpjpe", "mpjpe")}
    return dict(
        one=per_fit["pa_mpjpe"].mean(0), mpjpe=per_fit["mpjpe"].mean(0), karcher=mean["pa_mpjpe"].double()
    ), per_fit


def main():
    # Only the fitting helpers are used. No search or parameter selection.
    import hp.hmr.anneal as solver
    from explore.hmr import anneal_study as h

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda", "cuda:0"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--uncertainty", type=Path, help="Folder with head.pt. Pair against cached velocity results.")
    parser.add_argument("--hybrid", action="store_true", help="Use the head only during SMC exploration")
    args = parser.parse_args()
    if args.hybrid and args.uncertainty is None:
        parser.error("--hybrid requires --uncertainty")
    torch.set_num_threads(5)
    data = h.load_valid(h.VALID)
    images = list(range(0, len(data), 5))
    if len(data) != 330 or data.joints is None or data.boxes is None:
        raise ValueError("Expected 330 3DPW validation images with joints and boxes")
    rows = {"rsgm": reference(CONTROL, images, args.seed)}
    settings = h.settings_of(h.CURRENT)
    k = settings.particles
    size = h.ROWS // settings.explore_particles
    body = h.SMPLX(device=args.device)
    checkpoint = args.root / f"ema_{STEPS}.pt"
    nets = pair("cpu").requires_grad_(False).eval()
    nets.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model = nets["joint"].to(args.device)
    clock = h.load_model(Path(h.MODEL).expanduser(), device="cpu", weights="weights_ema")
    fit = h.FitSettings(camera_lr=0.1)
    baseline = args.root / f"hmr_valid66_s{args.seed}"
    head = load_head(args.uncertainty, model) if args.uncertainty else None
    name = baseline.name + ("_hybrid" if args.hybrid else "")
    out = args.out or (args.uncertainty / name if head is not None else baseline)
    config = dict(
        solver=SOLVER,
        split="3DPW validation",
        settings=dataclasses.asdict(settings),
        fit=dataclasses.asdict(fit),
        images=images,
        names=[data.names[i] for i in images],
        batch=size,
        device=args.device,
        seed=args.seed,
        checkpoint=str(checkpoint),
        control=str(CONTROL),
    )
    until = None
    if args.hybrid:
        until = settings.explore_until if settings.explore_until is not None else settings.sigma_data
    labels = ("velocity", "both")
    if head is not None:
        check_protocol(baseline, config)
        config["head"] = str(args.uncertainty / "head.pt")
        cached = json.loads((baseline / "summary.json").read_text())["per_image"]
        rows["velocity"] = {key: np.asarray(cached["velocity"][key]) for key in METRICS}
        labels = ("learned",)
        if args.hybrid:
            learned = args.uncertainty / baseline.name
            check_protocol(learned, config)
            cached = json.loads((learned / "summary.json").read_text())["per_image"]
            rows["learned"] = {key: np.asarray(cached["learned"][key]) for key in METRICS}
            levels = clock.s(clock.sample_times(settings.steps, settings.schedule))[:-1]
            config["learned_steps"] = int((levels.sqrt() > until).sum())
            labels = ("hybrid",)
    out.mkdir(parents=True, exist_ok=False)
    (out / "settings.json").write_text(json.dumps(config, indent=2))
    print(out, "RSGM", {key: float(v.mean()) for key, v in rows["rsgm"].items()}, flush=True)
    for label in labels:
        adapter = HMREndpoint(model, clock, settings, label == "both")
        fitter = h.AnnealFitter(body, fit, adapter, settings)
        torch.manual_seed(args.seed)
        start = time.monotonic()
        parts = []
        for lo in range(0, len(images), size):
            cols = images[lo : lo + size]
            batch = h.take(data, cols * k)
            init = h.initial(batch, body, "theirs", h.MEAN_PARAMS, None)
            with uncertainty_solver(solver, head, explore_until=until):
                found = fitter.fit(batch.keypoints.to(args.device), *(init[key] for key in h.KEYS))
            fits = {key: found[key].detach().cpu().unflatten(0, (k, len(cols))) for key in h.FIT}
            if not all(v.isfinite().all() for v in fits.values()):
                raise ValueError("Non-finite fit")
            metrics, per_fit = measure(h, body, data, cols, fits)
            if not all(v.isfinite().all() for v in metrics.values()):
                raise ValueError("Non-finite metric")
            parts.append(metrics)
            torch.save(dict(images=cols, fits=fits, metrics=metrics, per_fit=per_fit), out / f"{label}_{lo}.pt")
            print(label, lo + len(cols), "images", round(time.monotonic() - start, 1), "s", flush=True)
        rows[label] = {key: torch.cat([part[key] for part in parts]).numpy() for key in METRICS}
        print(label, {key: float(v.mean()) for key, v in rows[label].items()}, flush=True)
    report = summarize(rows)
    (out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(report["paired"], flush=True)


if __name__ == "__main__":
    main()
