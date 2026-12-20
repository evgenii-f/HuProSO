"""Post-hoc EMA (hp.training.phema): reconstruct the EMA of given widths from a run's snapshots and rank them by the
validation loss.

For every std of --stds the weights go to <run>/phema_<std>/ (a model folder like a run: model.json, weights.pt,
weights_ema.pt). With --valid the denoising score-matching loss of each, and of the run's own EMA (weights_ema.pt) and
raw weights, is computed on the validation poses of the run's data with the same random times and noise for all of
them (common random numbers, --passes passes over the poses), so their differences are paired; the lowest is the
choice by the rule of the EDM2 study (validation loss, written before the runs).

    python scripts/reconstruct_phema.py --run ~/data/experiments/edm2/rsgm_posedflow_edm2_RDW_lr1e-2_s10/run_0001 \\
        --stds 0.02 0.03 0.05 0.08 0.1 0.13 0.16 0.2 --valid --device cuda:0
"""
import argparse
import json
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hp.models.io import load_model  # noqa: E402
from hp.training.phema import write_model  # noqa: E402


def valid_poses(run: Path):
    from omegaconf import OmegaConf

    from hp.data.amass import AMASS
    from hp.data.amass_cfg import AmassJoints4Learning

    cfg = OmegaConf.load(run / "config.yaml")
    os.environ["HUPROSO_AMASS_SPLIT"] = cfg.data.split
    data = AMASS(mode="valid", path_to_dataset=cfg.data.rotations, rotation_representation="matrix",
                 selected_joints=AmassJoints4Learning, load_dtype="float32")
    return data.data.reshape(len(data), len(AmassJoints4Learning), 3, 3)


@torch.no_grad()
def losses(model, poses: torch.Tensor, passes: int, batch: int, device: str) -> torch.Tensor:
    """The loss per batch [passes * batches], the random numbers seeded the same for every model."""
    model = model.to(device).eval()
    out = []
    for p in range(passes):
        for i in range(0, len(poses), batch):
            torch.manual_seed(1000 * p + i // batch)
            out.append(model.loss(poses[i:i + batch].to(device)).item())
    return torch.tensor(out, dtype=torch.float64)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True)
    parser.add_argument("--stds", type=float, nargs="+", required=True)
    parser.add_argument("--valid", action="store_true")
    parser.add_argument("--passes", type=int, default=4)
    parser.add_argument("--batch", type=int, default=4096)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    run = Path(args.run).expanduser()
    folders = {f"phema {s:.3f}": write_model(run, s) for s in args.stds}
    for name, folder in folders.items():
        print(f"{name}: {folder}")
    if not args.valid:
        return
    poses = valid_poses(run)
    rows = {"raw weights": load_model(run, weights="weights"), "ema (weights_ema)": load_model(run, weights="weights_ema")}
    rows.update({name: load_model(folder, weights="weights_ema") for name, folder in folders.items()})
    values = {name: losses(m, poses, args.passes, args.batch, args.device) for name, m in rows.items()}
    base = values["ema (weights_ema)"]
    print(f"\nvalidation loss, {len(poses)} poses x {args.passes} passes (common random numbers); "
          "difference to the run's EMA paired over batches (mean +- 2 s.e.)\n")
    print("| weights | loss | - ema |")
    print("|---|---|---|")
    report = {}
    for name, v in values.items():
        d = v - base
        se = d.std(unbiased=True).item() / len(d) ** 0.5 if len(d) > 1 else 0.0
        print(f"| {name} | {v.mean():.4f} | {d.mean():+.4f} +- {2 * se:.4f} |")
        report[name] = {"loss": v.mean().item(), "minus_ema": d.mean().item(), "se": se}
    best = min((n for n in values if n.startswith("phema")), key=lambda n: values[n].mean())
    print(f"\nlowest post-hoc EMA: {best}")
    (run / "phema_valid.json").write_text(json.dumps({"rows": report, "best": best}, indent=1))


if __name__ == "__main__":
    main()
