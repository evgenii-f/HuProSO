"""What the fact_RDW prior says at held-out AMASS poses, by noise band and joint group: the part of the drift
diagnostics that all four tests share (generation, completion, denoising, mesh recovery). Validation only.

    PYTHONPATH=src python explore/drift/prior.py            # on the Mac, a few minutes

Poses: n of PoseD-Flow's validation split (hp.evaluation.completion.valid_poses, the draw of the completion
validation; not seen in training), against n of its training split (seen) and, if the file exists, the ground truth of
the 3DPW validation set (explore/hmr/gt_3dpw.py; another capture).
(a) log p (nats) under the model;
(b) one-step Tweedie denoising of the truth plus IGSO(3) noise of Brownian time s, per band of sqrt(s): the error (deg)
    of x0_hat = x_t exp(s score) against the truth, beside the error of the noisy input. Below the input, the
    denoiser helps; above it, it pulls the pose away from the truth;
(c) the reverse process (the SDE of RSGM.sample, EDM grid of 400 steps, as inpainting) started at the noised truth at
    sqrt(s) and run to the end: how far from the truth it ends, per band. A sample of the posterior is not its mean:
    even an exact model ends about sqrt(2) times the posterior spread from the truth, so read (c) by comparing the
    sets (held out against seen), not against the input noise.
"""
import argparse
from pathlib import Path

import numpy as np
import roma
import torch

from common import BANDS, KEEP, angle, by_group, header, load, own, row, sqrt_s, t_of_sqrt_s
from hp.evaluation.completion import valid_poses
from hp.models.inpainting import _igso3_noise, rsgm_inpaint
from hp.models.rsgm import exp_frame
from hp.models.score_completion import rsgm_denoise

GT_3DPW = "~/data/hmr_valid/3dpw_valid_330_gt.pt"
ROTATIONS = "~/data/AMASS_rotations_posedflow_c10"


def train_poses(n: int, seed: int = 0) -> torch.Tensor:
    q = torch.as_tensor(torch.load(Path(ROTATIONS).expanduser() / "PoseDFlow_train.pt", weights_only=True))
    pick = torch.randperm(len(q), generator=torch.Generator().manual_seed(seed))[:n]
    return roma.unitquat_to_rotmat(q[pick, 1:22].double())[:, KEEP]


def log_prob(model, x, chunk=500) -> np.ndarray:
    return torch.cat([model.log_prob(x[i:i + chunk].to(model.device).float()).cpu()
                      for i in range(0, len(x), chunk)]).double().numpy()


def noised(model, x0, r):
    return exp_frame(x0, _igso3_noise(model, r ** 2, x0.shape[:2]).double().cpu())


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--poses", type=int, default=1000)
    parser.add_argument("--draws", type=int, default=4)
    parser.add_argument("--steps", type=int, default=400, help="(c): steps of the whole grid")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.manual_seed(0)
    model = load(args.device)
    sets = {"held-out AMASS (valid split)": valid_poses(n=args.poses)[:, KEEP].double(),
            "training AMASS": train_poses(args.poses)}
    if Path(GT_3DPW).expanduser().is_file():
        sets["3DPW ground truth"] = own(torch.load(Path(GT_3DPW).expanduser(), weights_only=True)["body_pose"])
    print(f"fact_RDW s10; poses: {', '.join(f'{k} {len(v)}' for k, v in sets.items())}")

    print("\n(a) log p (nats), median [quartiles]")
    for label, x in sets.items():
        q = np.percentile(log_prob(model, x), [25, 50, 75])
        print(f"  {label:32s} {q[1]:7.1f} [{q[0]:6.1f}, {q[2]:6.1f}]")

    print(f"\n(b) one-step denoising: error (deg) of x0_hat against the truth, {args.draws} draws; the input in "
          "brackets")
    for label, x0 in sets.items():
        print(header(label, 34))
        for r in BANDS:
            t = torch.tensor(t_of_sqrt_s(model, r)).float().expand(len(x0)).to(args.device)
            before, after = [], []
            with torch.no_grad():
                for _ in range(args.draws):
                    xt = noised(model, x0, r)
                    x0_hat = rsgm_denoise(model, xt.float().to(args.device), t).double().cpu()
                    before.append(angle(xt, x0)), after.append(angle(x0_hat, x0))
            inp = torch.stack(before).mean()
            print(row(f"  sqrt(s) {r:4.2f} (input {inp:5.2f})", by_group(torch.stack(after)), 34))

    times = model.sample_times(args.steps, "edm")
    print(f"\n(c) the reverse SDE from the noised truth to the end ({args.steps}-step EDM grid): error (deg) at the "
          "end")
    for label, x0 in sets.items():
        print(header(label, 34))
        for band in BANDS:  # the grid time nearest to the band, and its own noise level
            at = float(times[int((times - t_of_sqrt_s(model, band)).abs().argmin())])
            r = sqrt_s(model, at)
            xt = noised(model, x0, r)
            with torch.no_grad():
                end = rsgm_inpaint(model, x0.float(), torch.zeros(19, dtype=torch.bool), steps=args.steps,
                                   schedule="edm", init=xt.float(), resume=at).double().cpu()
            print(row(f"  sqrt(s) {r:4.2f} (input {angle(xt, x0).mean():5.2f})", by_group(angle(end, x0)), 34))


if __name__ == "__main__":
    main()
