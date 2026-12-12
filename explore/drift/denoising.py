"""Drift diagnostic of motion denoising (PoseD-Flow's Tab. 3 protocol, hp.evaluation.denoising): the optimization of
DPoser with the fact_RDW prior at the settings of "ours" (config/denoising_test_points.yaml, the row that `evaluate.py
all` gives every RSGM), or without a prior, with the body pose recorded against the truth, on the 100 validation chunks
(HDM05, SFU, MoSh: PoseD-Flow's validation split, not seen in training). Validation only.

    PYTHONPATH=src python explore/drift/denoising.py --sigma 0.04 --procedure sds --start usual --device cuda:0 \
        --out ~/data/experiments/drift/denoising_40_sds_usual.pt
    PYTHONPATH=src python explore/drift/common.py ~/data/experiments/drift        # tables

The loop is dposer_denoise itself; the body model it is given keeps the pose of every n-th call (one call per step),
so the run is that of the test (the same seeds: the usual start reproduces the validation row of fact_RDW, 18.66 /
30.84 mm MPJPE at 40 / 100 mm). Start: "usual" (the SMPL mean pose plus 0.01 N(0, I), as the test) or "truth" (the
true poses: does the optimization keep them, or does the prior pull them away). sqrt(s) of a step: the noise level
of its SDS term (t from t_max down to t_min over the run). metrics: MPJPE and MPVPE (mm) of the test.
"""
import argparse
import time

import roma
import torch
import yaml

from common import KEEP, ROOT, load, save, sqrt_s, target
from hp.evaluation.denoising import (DPOSER_SETTINGS, Body, gt_joints, metrics, noisy_joints, split_sequences,
                                     summary)
from hp.models.motion_denoising import dposer_denoise, mean_pose


class RecordingBody(torch.nn.Module):
    """A body model that keeps pose_body of every `every`-th call (the steps of dposer_denoise)."""

    def __init__(self, model, every: int):
        super().__init__()
        self.model, self.every, self.calls, self.record = model, every, 0, []

    def forward(self, pose_body):
        if self.calls % self.every == 0:
            self.record.append((self.calls, pose_body.detach().cpu().clone()))
        self.calls += 1
        return self.model(pose_body=pose_body)


def ours(sigma: float) -> dict:
    rows = yaml.safe_load((ROOT / "config" / "denoising_test_points.yaml").read_text())["RSGM sds"]
    row = next(r for r in rows if r["role"].startswith("ours"))
    return dict(row["spec"]["settings"][sigma])


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--sigma", type=float, choices=[0.04, 0.1], required=True, help="noise of the joints (m)")
    parser.add_argument("--procedure", choices=["sds", "none"], required=True, help="none: no prior term")
    parser.add_argument("--start", choices=["usual", "truth"], required=True)
    parser.add_argument("--sequences", type=int, default=100, help="the first n of the 100 validation chunks")
    parser.add_argument("--record", type=int, default=10, help="keep the pose every n steps")
    parser.add_argument("--steps-per-iter", type=int, help="smoke tests only")
    parser.add_argument("--batch", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = target(args.out)
    conf = {**DPOSER_SETTINGS[args.sigma], **(ours(args.sigma) if args.procedure == "sds" else {})}
    if args.steps_per_iter:
        conf["steps_per_iter"] = args.steps_per_iter
    model = load(args.device) if args.procedure == "sds" else None
    device = args.device
    gt, names = split_sequences("valid", first=args.sequences)  # [N, 60, 21, 3, 3]
    body = Body(device=device)
    noisy = noisy_joints(gt_joints(gt, body), args.sigma)
    start = mean_pose(conf.pop("mean_pose", "~/data/experiments/denoising/smpl_mean_params.npz"))
    print(f"denoising {1000 * args.sigma:.0f} mm, {args.procedure} from the {args.start}: {conf}; "
          f"{len(gt)} chunks", flush=True)
    pred = torch.empty(*gt.shape)
    records = []
    tic = time.time()
    for first in range(0, len(gt), args.batch):
        y = noisy[first:first + args.batch]
        torch.manual_seed(args.seed + first)
        init = start.expand(*y.shape[:2], 63) + 0.01 * torch.randn(*y.shape[:2], 63)  # as the test (same draws)
        if args.start == "truth":
            init = roma.rotmat_to_rotvec(gt[first:first + args.batch].double()).reshape(*y.shape[:2], 63).float()
        bm = RecordingBody(body.model.to(device), args.record)
        x = dposer_denoise(bm, y.to(device), init, model, None if model is None else KEEP, **conf)
        pred[first:first + len(y)] = x.detach().float().cpu()
        records.append(bm.record)
        print(f"\r  chunks {first + len(y)} / {len(gt)}, {(time.time() - tic) / 60:.1f} min", end="", flush=True)
    minutes = (time.time() - tic) / 60
    numbers = summary(metrics(pred, gt, noisy, body))
    print(f"\n{minutes:.1f} min; MPJPE {numbers['mpjpe']:.2f} mm, MPVPE {numbers['mpvpe']:.2f} mm (input "
          f"{numbers['input_mpjpe']:.2f})", flush=True)
    steps = [s for s, _ in records[0]]
    poses = torch.stack([torch.cat([r[i][1] for r in records]) for i in range(len(steps))])  # [T, N * 60, 63]
    poses = poses.view(len(steps), -1, 21, 3)[:, :, KEEP]
    total = conf["iterations"] * conf["steps_per_iter"]
    levels = [sqrt_s(model, conf["t_min"] + (total - s - 1) / total * (conf["t_max"] - conf["t_min"]))
              if model is not None else float("nan") for s in steps]
    truth = gt.flatten(0, 1)[:, KEEP]
    save(out, test=f"denoising {1000 * args.sigma:.0f} mm", procedure=args.procedure, start=args.start,
         settings=conf, minutes=minutes, metrics=numbers, steps=steps, sqrt_s=levels, poses=poses,
         final=pred.flatten(0, 1)[:, KEEP], truth=truth, mask=torch.ones(19, dtype=torch.bool), names=names)


if __name__ == "__main__":
    main()
