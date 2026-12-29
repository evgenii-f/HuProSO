"""Evaluate the paired pilot on validation, after explore.training.joint_fm_score.

    PYTHONPATH=src python -m explore.evaluation.joint_fm_score --device mps --task generation
    HUPROSO_BODY_MODELS=~/data/body_models PYTHONPATH=src python -m explore.evaluation.joint_fm_score --device cpu --task motion

Add --full to evaluate the final 1536 x 6 EMA pair and the historical RSGM.

Primary: Joint ODE vs stochastic FM ODE at 20 calls, mean over three seeds.
Advance if FID falls by >0.0025 and W increases by at most 0.10 degrees.
Other call budgets and SDEs diagnose the effect of the sampler.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from explore.training.joint_fm_full import FULL, STEPS, pair
from explore.training.joint_fm_score import ROOT, SEEDS, models, sigma
from hp.evaluation import denoising as den
from hp.evaluation.data import load_reference
from hp.evaluation.geodesic import flatten_joints, pose_distances
from hp.evaluation.pareto import ROTATIONS, SKELETON
from hp.evaluation.posedflow_protocol import SmplSkeleton, apd, fid
from hp.models.dflow import ScorePrior
from hp.models.io import load_model
from hp.models.motion_denoising import Skeleton, dflow_denoise
from hp.models.poserfm import random_rotations
from hp.models.rsgm import RSGM, exp_frame
from hp.utils.paths import get_path

CONTROL = Path("~/data/experiments/rsgm_posedflow_s10/run_0001").expanduser()
ROWS = ("sfm", "joint", "joint_sde", "rfm", "rsgm", "rsgm_sde")
BUDGETS = (20, 10, 50, 100)


def restore(root, seed, device):
    weights = torch.load(root / f"{seed}.pt", weights_only=True, map_location="cpu")
    nets = models(seed, device)
    for key, model in nets.items():
        model.load_state_dict(weights[key])
        model.requires_grad_(False).eval()
    return nets


def restore_full(root, device, control=CONTROL):
    nets = pair("cpu")
    nets.load_state_dict(torch.load(root / f"ema_{STEPS}.pt", weights_only=True, map_location="cpu"))
    status = json.loads((control / "status.json").read_text())
    if not status["finished"] or status["step"] != STEPS:
        raise ValueError("Expected the 30k RSGM control")
    nets["rsgm"] = load_model(control, weights="weights_ema")
    return nets.requires_grad_(False).to(device).eval()


@torch.no_grad()
def sample(model, x, steps, stochastic):
    """Euler in the body frame. RSGM runs backwards in diffusion time."""
    diffusion = isinstance(model, RSGM)
    ends = (1.0, model.eps) if diffusion else (0.0, 1.0)
    times = torch.linspace(*ends, steps + 1, device=x.device, dtype=x.dtype)
    for i, (a, b) in enumerate(zip(times, times[1:])):
        t = a.expand(len(x))
        h = b - a
        if not stochastic:
            delta = h * model.velocity(x, t)
        elif diffusion:
            dt = -h * model.beta(a)
            delta = dt * model.score(x, t) + dt.sqrt() * torch.randn_like(x[..., 0])
        else:
            # Forward SDE has drift v + g^2 score / 2. For g^2 = 2 sigma
            # this is v + q in the interior. At Haar both q and g vanish.
            v, q = model(x, t)
            delta = h * v if i == 0 else h * (v + q) + (2 * h * sigma(a)).sqrt() * torch.randn_like(q)
        x = exp_frame(x, delta)
    return x.cpu()


def wasserstein(x, y):
    cost = pose_distances(flatten_joints(x.double()), flatten_joints(y.double())).numpy()
    return float(np.rad2deg(cost[linear_sum_assignment(cost)].mean()))


def generation(nets, seed, valid, skeleton=SKELETON, *, budgets=BUDGETS, rows=ROWS):
    sk = SmplSkeleton(skeleton)
    ref = sk.joints(valid).flatten(1).numpy()
    stats = ref.mean(0), np.cov(ref, rowvar=False)
    rng = np.random.default_rng(10000 + seed)
    refs = [valid[rng.choice(len(valid), 2000, replace=False)] for _ in range(2)]
    start = random_rotations((5000, 19), torch.Generator().manual_seed(20000 + seed))
    start = start.to(nets["joint"].device)
    result = {}
    for nfe in budgets:
        result[nfe] = {}
        for label in rows:
            key = label.split("_")[0]
            if key == "rfm" and key not in nets:
                continue  # no full-budget geodesic run
            torch.manual_seed(30000 + seed)
            model = nets[key]
            poses = sample(model, start, nfe, label.endswith("_sde"))
            if not torch.isfinite(poses).all() or (poses.mT @ poses - torch.eye(3)).abs().max() > 1e-4:
                raise ValueError("Invalid rotation")
            groups = sk.joints(poses).split(500)
            values = dict(
                fid=[fid(j, *stats) for j in groups],
                apd_cm=[apd(j) for j in groups],
                w_deg=[wasserstein(x, y) for x, y in zip(poses[:4000].split(2000), refs)],
            )
            result[nfe][label] = values
            print(seed, nfe, label, {k: round(float(np.mean(v)), 6) for k, v in values.items()}, flush=True)
    return result


class FlowClock(ScorePrior):
    """Use the same D-Flow optimizer with a Haar-to-data velocity."""

    def _times(self, backwards=True):
        t = torch.linspace(0, 1, self.ode_steps + 1, device=self.model.device, dtype=self.dtype)
        return t if backwards else t.flip(0)


def motion(nets, seed):
    skeleton = Skeleton.from_file(Path(get_path("body_models")).expanduser() / "smplx/SMPLX_NEUTRAL.npz")
    gt, names = den.sequences("valid", n_valid=20)
    target = skeleton(gt.flatten(0, 1)).view(len(gt), 60, 22, 3)
    noisy = den.noisy_joints(target, 0.1)
    settings = dict(den.POSEDFLOW_SETTINGS[0.1], steps=100)
    results = {}
    for label, model in nets.items():
        torch.manual_seed(40000 + seed)
        prior = (ScorePrior if isinstance(model, RSGM) else FlowClock)(model, ode_steps=10, invert=True)
        pred = dflow_denoise(prior, skeleton, noisy, den.KEEP, **settings)
        j = skeleton(pred.flatten(0, 1)).cpu().reshape_as(target)
        results[label] = (1000 * (j - target).norm(dim=-1).mean((1, 2))).tolist()
        print(seed, label, "MPJPE mm", float(np.mean(results[label])), flush=True)
    return dict(sequences=names, mpjpe_mm=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--root", type=Path)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--control", type=Path, default=CONTROL)
    parser.add_argument("--skeleton", type=Path, default=SKELETON)
    parser.add_argument("--task", choices=["generation", "motion", "both"], default="both")
    args = parser.parse_args()
    torch.set_num_threads(5)
    valid = load_reference("valid", ROTATIONS, "posedflow")
    root = args.root or (FULL if args.full else ROOT)
    for seed in SEEDS:
        nets = restore_full(root, args.device, args.control) if args.full else restore(root, seed, args.device)
        for task in ("generation", "motion"):
            if args.task not in (task, "both"):
                continue
            path = root / f"{task}_{seed}.json"
            if path.exists():
                raise FileExistsError(path)
            result = generation(nets, seed, valid, args.skeleton) if task == "generation" else motion(nets, seed)
            with path.open("x") as f:
                json.dump(result, f, allow_nan=False, indent=2)


if __name__ == "__main__":
    main()
