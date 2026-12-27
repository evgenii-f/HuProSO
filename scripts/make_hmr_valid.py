"""A synthetic validation set for mesh recovery: AMASS validation poses seen by an EHF-like camera, with noisy
keypoints. Settings of the HMR priors are chosen on it, not on EHF (the test).

    python scripts/make_hmr_valid.py --out ~/data/hmr_valid/synthetic_200.pt

Per image i (fixed seed):
  - body pose: a pose of PoseD-Flow's validation split (hp.evaluation.completion.valid_poses, all 21 joints);
  - shape: beta ~ N(0, I), 10 coefficients;
  - root: the SMPL mean root of the "theirs" start (upright, facing the camera) turned about the body's vertical
    axis by yaw ~ U(-90, 90) deg and tilted by pitch, roll ~ N(0, 5 deg);
  - translation: the start of the "theirs" protocol (CLIFF crop camera on the fixed box) plus U(-0.15, 0.15) m in x
    and y and U(-0.4, 0.4) m in depth; drawn again until all 25 keypoints lie in the image with a 20 px margin;
  - camera: 1600 x 1200 px, focal sqrt(W^2 + H^2) = 2000, principal point at the centre (EHF's);
  - keypoints: the 25 OpenPose joints of SMPL-X projected, plus N(0, sigma^2) px noise, sigma = 5 px; confidence
    U(0.6, 1); with probability 5% a keypoint is an outlier: N(0, 40^2) px more and confidence U(0.2, 0.5).
The ground truth vertices are stored in the camera frame (metrics with rotation [0, 0, 0]). Hands at their mean pose,
as in the fitting.
"""
import argparse
import math
from pathlib import Path

import roma
import torch

from hp.evaluation.completion import valid_poses
from hp.hmr.body import SMPLX, mean_pose_and_shape
from hp.hmr.camera import CROP_CAMERA, FIXED_BOX, box_center_scale, crop_to_full, focal_length, project

MEAN_PARAMS = "~/data/ehf/dposer_data/smpl_mean_params.npz"
WIDTH, HEIGHT = 1600.0, 1200.0


def make(n: int, seed: int, sigma: float = 5.0, outliers: float = 0.05) -> dict:
    g = torch.Generator().manual_seed(seed)
    body = SMPLX()
    poses = roma.rotmat_to_rotvec(valid_poses(n=n, seed=seed)).reshape(n, 63)
    betas = torch.randn(n, 10, generator=g)
    mean_pose, _ = mean_pose_and_shape(MEAN_PARAMS)
    yaw = (torch.rand(n, generator=g) * 2 - 1) * math.pi / 2
    tilt = torch.randn(n, 2, generator=g) * math.radians(5)
    turn = roma.rotvec_to_rotmat(torch.stack([tilt[:, 0], yaw, tilt[:, 1]], -1))
    root = roma.rotmat_to_rotvec(roma.rotvec_to_rotmat(mean_pose[:3]).expand(n, 3, 3) @ turn)
    height, width = torch.full((n,), HEIGHT), torch.full((n,), WIDTH)
    focal = focal_length(height, width)
    center = torch.stack([width, height], -1) / 2
    box_center, scale = box_center_scale(FIXED_BOX)
    start = crop_to_full(torch.tensor(CROP_CAMERA).expand(n, -1), box_center.expand(n, -1), torch.full((n,), scale),
                         height, width, focal)
    with torch.no_grad():
        _, _, joints = body(root, poses, betas, torch.zeros(n, 3))
        transl = torch.empty(n, 3)
        todo = torch.ones(n, dtype=torch.bool)
        for _ in range(100):
            k = int(todo.sum())
            if k == 0:
                break
            shift = (torch.rand(k, 3, generator=g) * 2 - 1) * torch.tensor([0.15, 0.15, 0.4])
            transl[todo] = start[todo] + shift
            pix = project(joints + transl[:, None], focal, center)
            inside = ((pix[..., 0] > 20) & (pix[..., 0] < WIDTH - 20) & (pix[..., 1] > 20)
                      & (pix[..., 1] < HEIGHT - 20)).all(-1)
            todo = todo & ~inside
        if todo.any():
            raise RuntimeError(f"{int(todo.sum())} bodies do not fit into the image.")
        vertices, _, joints = body(root, poses, betas, transl)
        pix = project(joints, focal, center)
    pix = pix + sigma * torch.randn(pix.shape, generator=g)
    conf = 0.6 + 0.4 * torch.rand(n, 25, generator=g)
    bad = torch.rand(n, 25, generator=g) < outliers
    pix = pix + bad[..., None] * 40.0 * torch.randn(pix.shape, generator=g)
    conf = torch.where(bad, 0.2 + 0.3 * torch.rand(n, 25, generator=g), conf)
    return {"keypoints": torch.cat([pix, conf[..., None]], -1), "vertices": vertices, "root": root,
            "body_pose": poses, "betas": betas, "transl": transl, "height": HEIGHT, "width": WIDTH,
            "seed": seed, "sigma": sigma, "outliers": outliers}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--n", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="~/data/hmr_valid/synthetic_200.pt")
    args = parser.parse_args()
    out = Path(args.out).expanduser()
    if out.exists():
        raise FileExistsError(f"{out} exists; the validation set is fixed once made.")
    out.parent.mkdir(parents=True, exist_ok=True)
    data = make(args.n, args.seed)
    torch.save(data, out)
    kp = data["keypoints"]
    print(f"written {out}: {len(kp)} images; keypoint y range {float(kp[..., 1].min()):.0f} .. "
          f"{float(kp[..., 1].max()):.0f} px; depth {float(data['transl'][:, 2].min()):.2f} .. "
          f"{float(data['transl'][:, 2].max()):.2f} m")


if __name__ == "__main__":
    main()
