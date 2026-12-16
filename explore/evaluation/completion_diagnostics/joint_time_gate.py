"""The gate of the joint-time trainings: the likelihood bound of the hidden joints given the visible ones, per model.

Recipes and checkpoints of the models with a time per joint (RSGM's time_per_joint) are chosen by this number, without
running a sampler (docs/attention_joint_time_plan.md). It is path_gain of joint_time_check.py: the gain in nats over a
zero score of the bound on log p(hidden | visible), along the reverse path of the hidden joints (400 steps of the EDM
grid, all hidden joints together) with the visible joints clean. Larger is better.

Poses: 1000 validation poses, valid_poses(n=2000)[1000:], disjoint from the 1000 poses on which completions are made.
All models see the same poses and the same noise, so the differences are paired.
Masks: the four occlusions of the protocol (the mean over them chooses), and four masks outside it, which are only
reported: they show whether a recipe fits the masks of the protocol only.

--runs takes run folders (the final EMA weights) or, with --checkpoints, all checkpoints of each run. The per-pose
values go to --out/<config>_<run>_<checkpoint>.pt and are read again if they are there.

    PYTHONPATH=src python explore/evaluation/completion_diagnostics/joint_time_gate.py --checkpoints \\
        --runs ~/data/experiments/attn_joint_time/rsgm_posedflow_fact_RDW_jtl_s1?/run_0001
"""
import argparse
import re
import time
from pathlib import Path

import numpy as np
import torch

from joint_time_check import NEW, path_gain
from hp.evaluation.completion import KEEP, OCCLUSIONS, valid_poses
from hp.models.inpainting import staggered_times
from hp.models.io import load_model

STEPS = 400
CONTROL = {  # hidden SMPL joints 1 ... 21, 0-based, as OCCLUSIONS
    "right_arm": (13, 16, 18, 20),
    "left_arm_right_leg": (12, 15, 17, 19, 1, 4, 7),
    "head_neck_spine": (2, 5, 8, 11, 14),
    "scattered": tuple(KEEP[j] for j in torch.randperm(len(KEEP), generator=torch.Generator().manual_seed(0))[:8].tolist()),
}
MASKS = {**OCCLUSIONS, **CONTROL}


def gate_poses(n: int = 1000) -> torch.Tensor:
    """The poses [n, 19, 3, 3] of the gate: the validation draw after the 1000 poses of the completions."""
    return valid_poses(n=1000 + n)[1000:][:, KEEP]


def bound(folder: Path, x0: torch.Tensor, device: str) -> torch.Tensor:
    """The gain [masks, poses] in nats (float64) of the EMA weights in `folder`."""
    model = load_model(folder, device=device, weights="weights_ema").eval()
    assert model.time_per_joint, f"{folder} has no time per joint"
    out = []
    for hidden in MASKS.values():
        visible = torch.tensor([j not in hidden for j in KEEP])
        out.append(path_gain(model, x0, visible, staggered_times(model, STEPS, "edm", visible, "near", 0)))
    return torch.stack(out)


def paired(d: np.ndarray) -> str:
    """Mean and 95% bootstrap interval over the poses of the differences d [masks, poses], the masks kept together."""
    d = d.mean(0)
    draws = np.random.default_rng(0).integers(0, len(d), (2000, len(d)))
    lo, hi = np.quantile(d[draws].mean(1), [0.025, 0.975])
    return f"{d.mean():+.2f} [{lo:+.2f}, {hi:+.2f}]"


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--runs", nargs="+", default=[NEW], help="run folders; the first row is the reference")
    parser.add_argument("--checkpoints", action="store_true", help="all checkpoints of each run, not the final weights")
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    parser.add_argument("--out", default="~/data/experiments/attn_joint_time/gate")
    args = parser.parse_args()

    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    x0, rows = gate_poses(), {}
    for run in (Path(r).expanduser() for r in args.runs):
        folders = sorted(f for f in run.glob("checkpoint_*") if re.fullmatch(r"checkpoint_\d{6}", f.name)) \
            if args.checkpoints else [run]
        assert folders, f"no checkpoints in {run}"
        for folder in folders:
            step = folder.name.removeprefix("checkpoint_") if args.checkpoints else "final"
            name = f"{run.parent.name.removeprefix('rsgm_posedflow_')}_{run.name.removeprefix('run_')}_{step}"
            path = out / f"{name}.pt"
            if not path.is_file():
                start = time.time()
                torch.save({"gain": bound(folder, x0, args.device), "masks": list(MASKS), "folder": str(folder)}, path)
                print(f"{name}: {time.time() - start:.0f} s", flush=True)
            rows[name] = torch.load(path, weights_only=True)["gain"].numpy()

    k = len(OCCLUSIONS)
    print(f"\nGain of the likelihood bound (nats, larger is better): {len(x0)} validation poses\n")
    print("| model | " + " | ".join(OCCLUSIONS) + " | **protocol** | " + " | ".join(CONTROL) + " | control |")
    print("|---|" + "---|" * (len(MASKS) + 2))
    for name, g in rows.items():
        print(f"| {name} | " + " | ".join(f"{v:.2f}" for v in g[:k].mean(1)) + f" | **{g[:k].mean():.2f}** | "
              + " | ".join(f"{v:.2f}" for v in g[k:].mean(1)) + f" | {g[k:].mean():.2f} |")
    first = next(iter(rows))
    if len(rows) > 1:
        print(f"\nPaired against {first} (nats, 95% bootstrap over the poses)\n")
        print("| model | protocol | control |\n|---|---|---|")
        for name, g in list(rows.items())[1:]:
            print(f"| {name} | {paired(g[:k] - rows[first][:k])} | {paired(g[k:] - rows[first][k:])} |")


if __name__ == "__main__":
    main()
