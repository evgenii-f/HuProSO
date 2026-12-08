"""SMPLify in two stages as DPoser runs it on EHF (their run/tester/body/smplify.py and lib/body_model/
fitting_losses.py), with the pose prior as a parameter.

Stage 1 (camera_iters Adam steps, lr): the root orientation and the translation tau, the body pose and the shape
frozen, on the shoulders and hips:
    sum over the batch of  sum_j c_j^2 |proj(J_j) - k_j|^2 + depth_weight^2 (tau_z - tau_z^0)^2
Stage 2 (len(weights) stages of body_iters steps, one Adam for all of them, lr): root orientation, body pose
(axis-angle, the variable of their fitting) and shape, tau frozen; the confidences of OP Neck, RHip, LHip set to 0:
    mean over the batch of  sum_j c_j^2 sum_xy gmof(proj(J_j) - k_j, sigma)
                            + pose_w^2 E_p + angle_w^2 E_a + shape_w^2 |beta|^2
with the weights of the stage. E_a is SMPLify's angle prior of elbows and knees on the axis-angle coordinates.

Side view: where the shoulders of the keypoints are closer than side_view px, the body stage is run a second time from
the root orientation turned by 180 degrees about y, and the run with the smaller reprojection loss is kept. flip
"batch" is theirs: one distance over the whole batch (torch.dist), so on a batch of many images it practically never
fires; "image" decides per image; "none" never flips. Their second run also starts from the state the first left
behind (in-place tensors); here both runs start from the state after stage 1.
"""
from dataclasses import dataclass

import roma
import torch

from hp.hmr.body import IGNORED, L_SHOULDER, R_SHOULDER, SMPLX, TORSO
from hp.hmr.camera import project

ANGLE_COORDS = [52, 55, 9, 12]  # body-pose coordinates of their angle prior: elbows about y, knees about x
ANGLE_SIGNS = [1.0, -1.0, -1.0, -1.0]


@dataclass
class FitSettings:
    lr: float = 1e-2
    camera_iters: int = 100
    body_iters: int = 100  # per stage
    pose_weights: tuple = (50.0, 20.0, 10.0, 5.0, 2.0)
    shape_weights: tuple = (50.0, 20.0, 10.0, 5.0, 2.0)
    angle_weights: tuple = (150.0, 50.0, 30.0, 15.0, 5.0)
    sigma: float = 100.0  # GMoF, px
    depth_weight: float = 100.0
    side_view: float = 25.0  # px
    flip: str = "batch"  # batch (theirs) | image | none


def gmof(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Geman-McClure: sigma^2 x^2 / (sigma^2 + x^2)."""
    return sigma ** 2 * x ** 2 / (sigma ** 2 + x ** 2)


def angle_prior(body: torch.Tensor) -> torch.Tensor:
    """[B] SMPLify's prior on the bending of elbows and knees: sum exp(sign theta)^2."""
    signs = torch.tensor(ANGLE_SIGNS, device=body.device, dtype=body.dtype)
    return torch.exp(body[:, ANGLE_COORDS] * signs).pow(2).sum(-1)


def flip_root(root: torch.Tensor) -> torch.Tensor:
    """Their flip_orientations: R exp(pi e_y), the body turned by 180 degrees about its own vertical."""
    turn = roma.rotvec_to_rotmat(torch.tensor([0.0, torch.pi, 0.0], dtype=root.dtype, device=root.device))
    return roma.rotmat_to_rotvec(roma.rotvec_to_rotmat(root) @ turn)


class Fitter:
    def __init__(self, body: SMPLX, prior, settings: FitSettings = FitSettings()):
        self.body, self.prior, self.settings = body, prior, settings

    def reprojection(self, openpose, transl, keypoints, conf, focal, center):
        """[B] sum_j c_j^2 sum_xy gmof(proj - k)."""
        pixels = project(openpose + transl[:, None], focal, center)
        return (conf ** 2 * gmof(pixels - keypoints, self.settings.sigma).sum(-1)).sum(-1)

    def fit(self, keypoints, root, body_pose, betas, transl, focal, center) -> dict:
        """keypoints [B, 25, 3] (x, y, confidence); initial root [B, 3], body_pose [B, 63], betas [B, 10], transl
        [B, 3]; focal [B], center [B, 2]. Returns the fitted root, body_pose, betas, transl and the reprojection
        loss [B] of the body stage."""
        s = self.settings
        k2d, conf = keypoints[..., :2], keypoints[..., 2]
        root, transl = root.detach().clone().requires_grad_(True), transl.detach().clone()
        transl0 = transl.clone()
        transl.requires_grad_(True)
        optimizer = torch.optim.Adam([root, transl], lr=s.lr, betas=(0.9, 0.999))
        torso = torch.zeros_like(conf)
        torso[:, TORSO] = conf[:, TORSO]
        for _ in range(s.camera_iters):
            _, _, joints = self.body(root, body_pose, betas, torch.zeros_like(transl))
            pixels = project(joints + transl[:, None], focal, center)
            loss = (torso ** 2 * (pixels - k2d).pow(2).sum(-1)).sum(-1)
            loss = (loss + s.depth_weight ** 2 * (transl[:, 2] - transl0[:, 2]) ** 2).sum()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        root, transl = root.detach(), transl.detach()

        conf = conf.clone()
        conf[:, IGNORED] = 0.0
        first = self._body_stage(k2d, conf, root, body_pose, betas, transl, focal, center)
        shoulders = k2d[:, R_SHOULDER] - k2d[:, L_SHOULDER]
        if s.flip == "batch":
            side = torch.full((len(root),), bool(shoulders.norm() < s.side_view), device=root.device)
        elif s.flip == "image":
            side = shoulders.norm(dim=-1) < s.side_view
        elif s.flip == "none":
            side = torch.zeros(len(root), dtype=torch.bool, device=root.device)
        else:
            raise ValueError(f"flip must be batch, image or none, got {s.flip}.")
        if side.any():
            second = self._body_stage(k2d, conf, flip_root(root), body_pose, betas, transl, focal, center)
            take = side & (second["reprojection"] < first["reprojection"])
            first = {k: torch.where(take.reshape(-1, *[1] * (v.dim() - 1)), second[k], v) for k, v in first.items()}
        first["flipped"] = side
        return first

    def _body_stage(self, k2d, conf, root, body_pose, betas, transl, focal, center) -> dict:
        s = self.settings
        root = root.detach().clone().requires_grad_(True)
        body_pose = body_pose.detach().clone().requires_grad_(True)
        betas = betas.detach().clone().requires_grad_(True)
        optimizer = torch.optim.Adam([body_pose, betas, root], lr=s.lr, betas=(0.9, 0.999))
        stages = len(s.pose_weights)
        total = stages * s.body_iters
        for stage in range(stages):
            pose_w, shape_w, angle_w = s.pose_weights[stage], s.shape_weights[stage], s.angle_weights[stage]
            for i in range(s.body_iters):
                _, _, joints = self.body(root, body_pose, betas, torch.zeros_like(transl))
                data = self.reprojection(joints, transl, k2d, conf, focal, center)
                prior = self.prior.energy(body_pose, stage * s.body_iters + i, total)
                loss = (data + pose_w ** 2 * prior + angle_w ** 2 * angle_prior(body_pose)
                        + shape_w ** 2 * betas.pow(2).sum(-1)).mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        with torch.no_grad():
            _, _, joints = self.body(root, body_pose, betas, torch.zeros_like(transl))
            reprojection = self.reprojection(joints, transl, k2d, conf, focal, center)
        return {"root": root.detach(), "body_pose": body_pose.detach(), "betas": betas.detach(),
                "transl": transl.detach(), "reprojection": reprojection}
