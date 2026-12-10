"""Starts of the body stage drawn from the posterior p(pose | 2D keypoints) of an RSGM prior: mesh recovery as pose
completion, where the observation is not a set of known joints but the projection of all of them.

The sampler is that of rsgm_inpaint (hp/models/inpainting.py; reverse process from uniform rotations at t = 1 to eps,
DPS guidance through the network, RePaint repeats) with the loss
    L = sum_j c_j^2 gmof(proj(J_j(x0_hat)) - k_j, sigma) (tau_z / f)^2 / UNIT^2,
the robust reprojection error of the fitting turned from pixels to lengths at the depth of the body, in units of a
limb bone, so that it is of the order of the squared angles of the completion loss and its guidance weight carries over.
Two sizes of the guidance step per reverse step:
    guidance (default): -guidance grad L / sqrt(L), as in the completion. It does not shrink with the noise: on 3DPW it
         is lost in the noise at t = 1 and shakes the finished pose at the end (the loss rises again below t = 0.03);
    sigma_y: -beta dt grad L / (2 (sigma_y^2 + r_t^2)), the drift of the likelihood N(0, sigma_y^2 + r_t^2) of the
         residuals, r_t^2 = s / (1 + s / sigma_data^2) the variance of x0 given x_t for data of spread sigma_data
         (as in PiGDM, Song et al. 2023). It follows the noise as the drift of the prior does.
The camera is not known, and it cannot be fitted to the first x0_hat, which are far from any answer:
    tau  is fixed before the sampling: that of the camera stage ("stage") or the least squares solution for the start
         pose ("solve"). Solved anew at every step it collapses: the linear equations f (X + tau_x) = u (Z + tau_z)
         weigh the pixel error by the depth, so a pose that does not fit pulls the body to the camera (3DPW: 1.4 m
         for a mean pose with 1 rad of noise, 3.9 m without);
    root starts at the orientation of the camera stage and takes Adam steps on L (root_lr) once the noise of the pose
         is below root_below (rad).
The shape stays at its start, and so do the toes of a 19-joint prior; the fitting after it frees them.
Guided diffusion for mesh recovery is known (ScoreHMR, CVPR 2024, with an image-conditional model started from a
regression; ZeDO, WACV 2024); here the prior is unconditional, on SO(3)^J, and starts from pure noise.
"""
from dataclasses import dataclass
from typing import Optional

import roma
import torch

from hp.hmr.body import IGNORED, KeypointBody
from hp.hmr.camera import project
from hp.hmr.fit import DFlowFitter, Fitter, gmof
from hp.hmr.priors import joints_of
from hp.models.inpainting import _noise
from hp.models.rsgm import RSGM, exp_frame

UNIT = 0.3  # m, about the mean length of a limb bone


@dataclass
class PosteriorSettings:
    """The defaults are the inpainting setting of the completion tests of this family (scripts/evaluate_factorial.py,
    INPAINT), not tuned for mesh recovery."""
    steps: int = 200
    schedule: str = "edm"
    guidance: float = 0.09515197497012039
    resample: int = 5
    sigma_y: Optional[float] = None  # noise of the keypoints in units of UNIT; given: used instead of guidance
    sigma_data: float = 0.5  # rad, the spread of the joint angles, for r_t of sigma_y
    camera: str = "stage"  # stage | solve
    root_lr: float = 0.01
    root_below: float = 0.5  # rad: sqrt(s(t)) below which the root moves, about the spread of the joint angles
    sigma: float = 100.0  # GMoF, px


def solve_translation(joints: torch.Tensor, pixels: torch.Tensor, weight: torch.Tensor, focal: torch.Tensor,
                      center: torch.Tensor, min_depth: float = 0.5) -> torch.Tensor:
    """tau [B, 3] of the weighted linear least squares f (X + tau_x) = u (Z + tau_z), the same for y, with u the
    pixels relative to the center; joints [B, N, 3], pixels [B, N, 2], weight [B, N]."""
    uv = (pixels - center[:, None]) / focal[:, None, None]
    n, k = joints.shape[:2]
    a = joints.new_zeros(n, k, 2, 3)
    a[..., 0, 0] = a[..., 1, 1] = 1.0
    a[..., 2] = -uv
    b = uv * joints[..., 2:3] - joints[..., :2]
    w = weight[..., None, None]
    lhs = (w * a).flatten(1, 2).transpose(1, 2) @ a.flatten(1, 2)
    rhs = (w * a).flatten(1, 2).transpose(1, 2) @ b.flatten(1, 2)[..., None]
    lhs = lhs + 1e-6 * torch.eye(3, device=joints.device, dtype=joints.dtype)
    tau = torch.linalg.solve(lhs, rhs)[..., 0]
    return torch.cat([tau[:, :2], tau[:, 2:].clamp_min(min_depth)], -1)


def sample_posterior(model: RSGM, body: KeypointBody, keypoints: torch.Tensor, root: torch.Tensor,
                     body_pose: torch.Tensor, betas: torch.Tensor, transl: torch.Tensor, focal: torch.Tensor,
                     center: torch.Tensor, settings: PosteriorSettings = PosteriorSettings()) -> dict:
    """One draw per image (torch's global random state): root [B, 3], body_pose [B, 63], transl [B, 3], and the final
    loss [B] (L above). keypoints [B, 25, 3]; root [B, 3] the start of the orientation; transl [B, 3] that of the
    camera stage; body_pose [B, 63] the start pose, which gives the joints the prior does not have."""
    if model.joint_axes is not None:
        raise NotImplementedError("sample_posterior has no per-axis noise (joint_cov).")
    s = settings
    if s.camera not in ("stage", "solve"):
        raise ValueError(f"camera must be stage or solve, got {s.camera}.")
    if s.sigma_y is not None and s.sigma_y <= 0:
        raise ValueError(f"sigma_y must be > 0, got {s.sigma_y}.")
    n, own, dtype = len(keypoints), joints_of(model), model.dtype
    k2d, conf = keypoints[..., :2].to(dtype), keypoints[..., 2].to(dtype).clone()
    conf[:, IGNORED] = 0.0
    weight = conf ** 2
    rest = roma.rotvec_to_rotmat(body_pose.reshape(n, 21, 3)).to(dtype)
    turn = roma.rotvec_to_rotmat(root).to(dtype)
    x = roma.random_rotmat(n * len(own), device=model.device, dtype=dtype).reshape(n, len(own), 3, 3)
    moments = [torch.zeros(n, 3, device=x.device, dtype=dtype) for _ in range(2)]
    tau = transl.to(dtype)
    if s.camera == "solve":
        with torch.no_grad():
            tau = solve_translation(body(turn, rest, betas), k2d, weight, focal, center)
    everyone = torch.ones(len(own), dtype=torch.bool)
    times, turns = model.sample_times(s.steps, s.schedule), 0

    def loss_of(x0, turn):
        pose = rest.clone()
        pose[:, own] = x0
        joints = body(turn, pose, betas)
        error = gmof(project(joints + tau[:, None], focal, center) - k2d, s.sigma).sum(-1)
        return (weight * error).sum(-1) * (tau[:, 2] / focal / UNIT) ** 2

    for t64, t_next64 in zip(times[:-1], times[1:]):
        t, dt = t64.to(x.device, dtype).expand(n), (t64 - t_next64).to(x.device, dtype)
        beta = model.joint_beta(t)[..., None]
        s_t, s_next = model.joint_s(t64.reshape(1))[0], model.joint_s(t_next64.reshape(1))[0]
        if model.joint_scale is None:
            s_t, s_next = s_t[0], s_next[0]
        spread = float(model.s(t64)) / (1 + float(model.s(t64)) / s.sigma_data ** 2)  # r_t^2
        for r in range(s.resample):
            delta = torch.zeros(n, len(own), 3, device=x.device, dtype=dtype, requires_grad=True)
            spin = torch.zeros(n, 3, device=x.device, dtype=dtype, requires_grad=True)
            with torch.enable_grad():
                moved = exp_frame(x, delta)
                score = model.score(moved, t)
                x0 = exp_frame(moved, model.joint_s(t)[..., None] * score)
                loss = loss_of(x0, turn @ roma.rotvec_to_rotmat(spin))
                grad, grad_root = torch.autograd.grad(loss.sum(), (delta, spin))
            if s.sigma_y is None:
                kick = s.guidance * grad / loss.detach().sqrt().clamp_min(1e-12)[:, None, None]
            else:
                kick = beta * dt * grad / (2 * (s.sigma_y ** 2 + spread))
            step = beta * score.detach() * dt + torch.sqrt(beta * dt) * torch.randn_like(x[..., 0])
            x = exp_frame(x, step - kick)
            if float(model.s(t64)) ** 0.5 < s.root_below:
                turns += 1
                moments[0] = 0.9 * moments[0] + 0.1 * grad_root
                moments[1] = 0.999 * moments[1] + 0.001 * grad_root ** 2
                m, v = moments[0] / (1 - 0.9 ** turns), moments[1] / (1 - 0.999 ** turns)
                turn = turn @ roma.rotvec_to_rotmat(-s.root_lr * m / (v.sqrt() + 1e-8))
            if r < s.resample - 1:  # back from t_next to t by the forward Brownian motion
                x = exp_frame(x, _noise(model, s_t - s_next, everyone, n))
    with torch.no_grad():
        loss = loss_of(x, turn)
    pose = rest.clone()
    pose[:, own] = x
    out = dict(root=roma.rotmat_to_rotvec(turn), body_pose=roma.rotmat_to_rotvec(pose).reshape(n, 63), transl=tau)
    return {**{k: v.to(root.dtype) for k, v in out.items()}, "loss": loss}


class PosteriorFitter(Fitter):
    """Fitter whose body stage starts from a posterior sample (its pose, root orientation and translation) instead of
    the mean pose and the camera stage; the stage itself (weights, prior energy) is unchanged. start_pose False is the
    control: the camera of the sample with the mean pose. The samples are kept in `self.samples`."""

    def __init__(self, body, prior, settings, model: RSGM, posterior: PosteriorSettings = PosteriorSettings(),
                 start_pose: bool = True):
        super().__init__(body, prior, settings)
        self.model, self.posterior, self.start_pose = model, posterior, start_pose
        self.keypoint_body = KeypointBody(body)
        self.samples = None

    def fit(self, keypoints, *args) -> dict:
        self._keypoints = keypoints  # with the confidences before the body stage changes them
        return super().fit(keypoints, *args)

    def _body_stage(self, k2d, conf, root, body_pose, betas, transl, focal, center) -> dict:
        sample = sample_posterior(self.model, self.keypoint_body, self._keypoints, root, body_pose, betas, transl,
                                  focal, center, self.posterior)
        self.samples = {**sample, "betas": betas}
        pose = sample["body_pose"] if self.start_pose else body_pose
        return super()._body_stage(k2d, conf, sample["root"], pose, betas, sample["transl"], focal, center)


class PosteriorDFlowFitter(DFlowFitter):
    """DFlowFitter whose body stage starts at a posterior sample: its root orientation and translation, and as the
    latent the sample's own (prior: a ScorePrior with invert=True, guess_weight=1, so no noise is mixed in; the ODE
    from eps to 1 and back returns the sample to 0.7 deg per joint on 3DPW). Chosen on the 3DPW validation set
    (explore/hmr/posterior_dflow.py, sigma_y 0.1). The samples are kept in `self.samples`."""

    def __init__(self, body, prior, settings, dflow, seed: int, posterior: PosteriorSettings):
        if not (prior.invert and prior.guess_weight == 1.0):
            raise ValueError("the prior must be a ScorePrior with invert=True and guess_weight=1.")
        super().__init__(body, prior, settings, dflow, seed)
        self.posterior, self.keypoint_body, self.samples = posterior, KeypointBody(body), None

    def _body_stage(self, k2d, conf, root, body_pose, betas, transl, focal, center) -> dict:
        keypoints = torch.cat([k2d, conf[..., None]], -1)  # the confidences of IGNORED are zeroed by both
        sample = sample_posterior(self.prior.model, self.keypoint_body, keypoints, root, body_pose, betas, transl,
                                  focal, center, self.posterior)
        self.samples = {**sample, "betas": betas}
        return super()._body_stage(k2d, conf, sample["root"], sample["body_pose"], betas, sample["transl"], focal,
                                   center)
