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
pose_optimizer "riemannian": the body pose of stage 2 is kept as rotations R and moved by SO3Adam (PoseD-Flow's
RiemannianAdam, hp.models.dflow.SO3Adam: R <- R exp(-pose_lr m / (sqrt(v) + eps)), one second moment per joint), the
gradient taken at R exp(hat(delta)), delta = 0; root and shape keep Adam with lr. The loss is the same.

Side view: where the shoulders of the keypoints are closer than side_view px, the body stage is run a second time from
the root orientation turned by 180 degrees about y, and the run with the smaller reprojection loss is kept. flip
"batch" is theirs: one distance over the whole batch (torch.dist), so on a batch of many images it practically never
fires; "image" decides per image; "none" never flips. Their second run also starts from the state the first left
behind (in-place tensors); here both runs start from the state after stage 1.
"""
from dataclasses import dataclass
from typing import Optional

import roma
import torch

from hp.hmr.body import IGNORED, L_SHOULDER, R_SHOULDER, SMPLX, TORSO
from hp.hmr.camera import project
from hp.models.dflow import SO3Adam
from hp.models.posedflow import KEEP, projx
from hp.models.rsgm import exp_frame

ANGLE_COORDS = [52, 55, 9, 12]  # body-pose coordinates of their angle prior: elbows about y, knees about x
ANGLE_SIGNS = [1.0, -1.0, -1.0, -1.0]


@dataclass
class FitSettings:
    lr: float = 1e-2
    camera_lr: Optional[float] = None  # lr of stage 1; None: lr (theirs)
    camera_iters: int = 100
    body_iters: int = 100  # per stage
    pose_weights: tuple = (50.0, 20.0, 10.0, 5.0, 2.0)
    shape_weights: tuple = (50.0, 20.0, 10.0, 5.0, 2.0)
    angle_weights: tuple = (150.0, 50.0, 30.0, 15.0, 5.0)
    sigma: float = 100.0  # GMoF, px
    depth_weight: float = 100.0
    side_view: float = 25.0  # px
    flip: str = "batch"  # batch (theirs) | image | none
    pose_optimizer: str = "adam"  # body pose of stage 2: adam (theirs, per axis-angle coordinate) | riemannian
    pose_lr: Optional[float] = None  # lr of the riemannian body pose (SO3Adam); None: lr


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
        optimizer = torch.optim.Adam([root, transl], lr=s.camera_lr or s.lr, betas=(0.9, 0.999))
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
        if s.pose_optimizer not in ("adam", "riemannian"):
            raise ValueError(f"Unknown pose_optimizer '{s.pose_optimizer}'. Use 'adam' or 'riemannian'.")
        riemannian = s.pose_optimizer == "riemannian"
        root = root.detach().clone().requires_grad_(True)
        body_pose = body_pose.detach().clone().requires_grad_(not riemannian)
        betas = betas.detach().clone().requires_grad_(True)
        if riemannian:
            rot = roma.rotvec_to_rotmat(body_pose.reshape(len(body_pose), -1, 3))
            pose_optimizer = SO3Adam(rot, s.pose_lr or s.lr, betas=(0.9, 0.999))
            optimizer = torch.optim.Adam([betas, root], lr=s.lr, betas=(0.9, 0.999))
        else:
            optimizer = torch.optim.Adam([body_pose, betas, root], lr=s.lr, betas=(0.9, 0.999))
        stages = len(s.pose_weights)
        total = stages * s.body_iters
        for stage in range(stages):
            pose_w, shape_w, angle_w = s.pose_weights[stage], s.shape_weights[stage], s.angle_weights[stage]
            for i in range(s.body_iters):
                if riemannian:  # the pose at rot exp(hat(delta)), delta = 0: the gradient in the tangent space at rot
                    delta = torch.zeros(*rot.shape[:2], 3, device=rot.device, dtype=rot.dtype, requires_grad=True)
                    body_pose = roma.rotmat_to_rotvec(exp_frame(rot, delta)).reshape(len(rot), -1)
                _, _, joints = self.body(root, body_pose, betas, torch.zeros_like(transl))
                data = self.reprojection(joints, transl, k2d, conf, focal, center)
                prior = self.prior.energy(body_pose, stage * s.body_iters + i, total)
                loss = (data + pose_w ** 2 * prior + angle_w ** 2 * angle_prior(body_pose)
                        + shape_w ** 2 * betas.pow(2).sum(-1)).mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                if riemannian:
                    rot = pose_optimizer.step(rot, delta.grad)
        with torch.no_grad():
            if riemannian:
                body_pose = roma.rotmat_to_rotvec(rot).reshape(len(rot), -1)
            _, _, joints = self.body(root, body_pose, betas, torch.zeros_like(transl))
            reprojection = self.reprojection(joints, transl, k2d, conf, focal, center)
        return {"root": root.detach(), "body_pose": body_pose.detach(), "betas": betas.detach(),
                "transl": transl.detach(), "reprojection": reprojection}


@dataclass
class DFlowSettings:
    """The body stage of PoseD-Flow's HMR (their experiment/smplify.py, SMPLify.optimize_body): one stage of `iters`
    steps, weights not squared."""
    iters: int = 400
    angle_weight: float = 50.0
    shape_weight: float = 50.0
    running_weight: float = 50.0


class DFlowFitter(Fitter):
    """SMPLify with D-Flow as PoseD-Flow runs it on EHF. Stage 1 is Fitter's (theirs is the same code, with lr 0.1).
    Stage 2, the camera frozen: the latent x_0 of the flow (start projx(sqrt(w) F(y_0) + sqrt(1 - w) noise), y_0 the
    initial body pose, w = prior.guess_weight, theirs 3/4), the root orientation and the shape, for `iters` steps:
        mean over the batch of  sum_j c_j^2 sum_xy gmof(proj(J_j) - k_j, sigma)
                                + angle_w E_a(x_1) + shape_w |beta|^2 + running_w mean_t sum_joints (3 - tr x_t)
    with x_1 = F(x_0) the end of the ODE (the gradients through all its steps); their RiemannianAdam (SO3Adam) on x_0
    and Adam on root and shape, both with lr. As theirs, the body pose returned is the x_1 of the last forward pass
    (before the last step), the root and the shape those after it. The prior noise is drawn after
    torch.manual_seed(seed) (theirs: the index of the batch of 16).

    A prior of our 19 joints (ScorePrior of RSGM) leaves out the toes (SMPL joints 10, 11): they are free axis-angle
    parameters with the root and the shape (Adam, lr), fitted by the keypoints alone, as in the SDS rows."""

    def __init__(self, body: SMPLX, prior, settings: FitSettings = FitSettings(lr=0.1),
                 dflow: DFlowSettings = DFlowSettings(), seed: int = 0):
        super().__init__(body, prior, settings)
        self.dflow, self.seed = dflow, seed

    def _body_stage(self, k2d, conf, root, body_pose, betas, transl, focal, center) -> dict:
        s, d, prior = self.settings, self.dflow, self.prior
        dtype = prior.model.dtype
        root = root.detach().clone().requires_grad_(True)
        betas = betas.detach().clone().requires_grad_(True)
        own = list(range(21)) if prior.joints == 21 else list(KEEP)  # the joints of the prior
        rest = [j for j in range(21) if j not in own]  # the toes for a 19-joint prior
        start = body_pose.detach().reshape(-1, 21, 3)
        free = start[:, rest].clone().requires_grad_(True)
        y0 = roma.rotvec_to_rotmat(start[:, own]).to(dtype)
        torch.manual_seed(self.seed)
        noise = prior.noise(len(y0))
        w = prior.guess_weight
        x = projx(w ** 0.5 * prior.guess(y0) + (1 - w) ** 0.5 * noise)
        pose_optimizer = SO3Adam(x, s.lr)
        optimizer = torch.optim.Adam([betas, root] + ([free] if rest else []), lr=s.lr, betas=(0.9, 0.999))
        zero = torch.zeros_like(transl)
        with torch.enable_grad():
            for _ in range(d.iters):
                delta = torch.zeros(*x.shape[:2], 3, device=x.device, dtype=x.dtype).requires_grad_(True)
                x1, running = prior.generate(exp_frame(x, delta))
                pose = torch.zeros_like(start)
                pose[:, own] = roma.rotmat_to_rotvec(x1).to(root.dtype)
                pose[:, rest] = free
                pose = pose.reshape(len(x1), -1)
                _, _, joints = self.body(root, pose, betas, zero)
                data = self.reprojection(joints, transl, k2d, conf, focal, center).mean()
                loss = (data + d.angle_weight * angle_prior(pose).mean()
                        + d.shape_weight * betas.pow(2).sum(-1).mean() + d.running_weight * running)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                x = pose_optimizer.step(x, delta.grad)
        body_pose = pose.detach()
        with torch.no_grad():
            _, _, joints = self.body(root, body_pose, betas, zero)
            reprojection = self.reprojection(joints, transl, k2d, conf, focal, center)
        return {"root": root.detach(), "body_pose": body_pose, "betas": betas.detach(), "transl": transl.detach(),
                "reprojection": reprojection}

