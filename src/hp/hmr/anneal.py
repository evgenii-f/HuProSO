"""Annealed posterior fitting on SO(3)^J: the body stage of mesh recovery as posterior inference with an RSGM prior,
built from the model's own noise process, instead of DPoser's score distillation (SDS) or PoseD-Flow's D-Flow.

K particles per image (the batch holds them) run from t = 1 down to eps on the model's time grid. At every step:

1. denoise, one network call: x0_hat = x_t exp(u), u = s(t) score(x_t, t) (rsgm_denoise);
2. data step, proximal, through the body model only (no gradient through the network). With x0 = x_t exp(v) and the
   Gaussian approximation v | x_t ~ N(u, Sigma_t) of the prior:
       v* = argmin_v  L(x_t exp(v)) / (2 sigma_y^2) + (v - u)^T Sigma_t^-1 (v - u) / 2,     x0_tilde = x_t exp(v*),
   L the robust reprojection of hp.hmr.posterior (pixels turned to lengths at the depth of the body, in units of
   UNIT). Sigma_t by data_step:
       tweedie:   s(t) (I + s(t) H), H the symmetric part of d score / d v: the second-order Tweedie formula (the
                  covariance of x0 given x_t is s times the Jacobian of the denoiser). On SO(3)^J it is a 3J x 3J
                  matrix per pose, computed exactly (torch.func.jacfwd, as RSGM.log_prob does for the divergence; for
                  images it can only be approximated, as TMPD does), with the eigenvalues of I + s H clipped to
                  [floor, 1]. Directions the prior does not allow at this noise (off the manifold of poses) get a large
                  precision, so the keypoints move the pose along the manifold. On 66 images of 3DPW it raised the
                  median log p of the particles from 64 to 119 nats and lowered the error of the chosen particle from
                  93.17 to 81.52 mm (adam below; SDS 80.60, D-Flow 74.26);
       isotropic: r_t^2 I, r_t^2 = s(t) / (1 + s(t) / sigma_data^2), the variance of x0 given x_t for joint angles of
                  spread sigma_data (as PiGDM);
   both solved by gn_iters Gauss-Newton steps (the GMoF by reweighting, the Jacobian of the body model by forward-mode
   AD), each step scaled to at most max_turn rad per joint and then cut to 1, 1/2, 1/4 or 0 of itself, whichever has
   the lowest objective, per particle;
       adam:      the first prototype: isotropic, `inner` Adam steps on the offset delta at x0_hat (x0 = x0_hat
                  exp(delta), step lr_scale * r_t, at most lr_max). On 66 images of 3DPW it ended off the manifold of
                  poses: median log p 55 to 74 nats against 125 for SDS and 183 for D-Flow, with twice their
                  reprojection;
3. back to the next time from x0_tilde:
       explore (sqrt(s(t)) > explore_until): x_next = x0_tilde exp(eps), eps IGSO(3) noise of s(t_next) (fresh);
       refine (below):                       x_next = x0_tilde exp(sqrt(s(t_next) / s(t)) log(x0_hat^T x_t))
   (deterministic, as DDIM). The noise of the refine step is the network's own estimate, log(x0_hat^T x_t) = -u,
   carried over to x0_tilde, as DDNM does; the estimate recomputed from x0_tilde (DiffPIR with zeta 0) holds the data
   step itself, and the next step undoes most of it (on 4 images of 3DPW the reprojection stayed 3 to 15 times that
   of the SDS fit). explore_until defaults to sigma_data: above it the noise is larger than the spread of the joint
   angles, so the mode is not decided yet; below it re-noising only shrinks the hypotheses (the completion finding:
   resampling helps only at high noise).

The search, options of the exploring steps only (off by default; first used on EHF, explore/hmr/anneal_ehf.py):
    explore_particles N > particles K: N particles per image explore, K of them refine;
    smc: the particles of an image are weighted and resampled (systematic), as in Feynman-Kac steering. The potential
       of a particle is F = the minimum of the data step's objective, L(x0_tilde) / (2 sigma_y^2) + (v* - u)^T
       Sigma_t^-1 (v* - u) / 2, the Laplace estimate of -log p(y | x_t) without its determinant: a particle that fits
       the keypoints only by leaving what the prior expects pays for it, which L alone would not see. The log weight
       grows by F(previous time) - F(this time), so that without resampling it is -F of the last time and the
       keypoints are not counted once per step. Resampled when the effective sample size is below N / 2, and at the last
       exploring step, where K of the N are drawn. A heuristic, not an exact sampler: the particles are noised again
       from x0_tilde, and the weights do not correct for it;
    explore_repeats r: each exploring step is done r times at its noise level, with x0_tilde noised back to s(t) in
       between (RePaint's repeats, only at high noise as in the completion task). The weights use the last repeat;
    weight_power lambda (smc): the log weight grows by lambda (F(previous time) - F(this time)); below 1 it tempers
       weights that otherwise pick one parent for all N after the first exploring step (one traced 3DPW image);
    select_top k (smc): instead of the weights, every select_every-th exploring step keeps the k particles of an image
       with the lowest F, each N / k times (the fresh noise then sets the copies apart), and the last exploring step
       keeps the K lowest: greedy selection, the limit of a large lambda with resampling on a schedule (best-of-N or
       beam search over the denoising path);
    crossover_every r (smc): every r-th exploring step, before the selection, each particle takes, one kinematic chain
       after another (CHAINS: torso and head, then the legs and the arms), the angles of that chain from the particle
       of its image that lowers its F most, or keeps its own. F of a child is the particle's own data-step objective
       at the child, the prior's part with the particle's u and Sigma_t (the donor's angles in the particle's tangent
       coordinates, the principal logarithm), so a swap is taken only if it fits the keypoints better by more than it
       leaves what the prior expects of this particle: a jump of one limb to another basin of the reprojection, which
       the local Gauss-Newton step cannot make. The noise of the next step starts from the child.
A cascade of noise-level experts (hp.models.band.MultiBandRSGM with hard switches, blend 1) is taken as it is: at
each time the network that has all the weight gives the score and its Jacobian (torch.func cannot trace the cascade's
choice of rows), so its experts act where s(t) is below their edges, in the refining steps.
Without smc the particles do not interact, so exploring with more of them and dropping some at random would change
nothing but the time: N > K needs smc.

The camera translation stays that of the camera stage (as in every body stage here). The root orientation, the shape
and the joints the prior does not have (the toes of a 19-joint model) are frozen while exploring; while refining they
join the data step, with the prior |beta|^2 / 2 on the shape and none on the others (Gauss-Newton: more blocks of the
same step; adam: Adam steps with lr). Two options change what moves (Gauss-Newton only, off by default; first used in
explore/hmr/anneal_free.sh):
    joint: root and shape join the data step from the first step on, while the pose is still loose (as in SDS and
       D-Flow, which move them with the pose from the start); the toes still wait for refining;
    free_transl: the camera translation joins the data step while refining, without a prior (unit damping, as the
       root; in m). The weight of the keypoints stays at the depth of the camera stage;
    both: root, shape and camera move from the first step on.
With the camera free the fit comes closer to the detected keypoints than the true body is (3DPW: 3.8 against 20 px
per joint), which the next two options address (first used in explore/hmr/anneal_free.py):
    ignored: OpenPose joints left out of the data term besides IGNORED, e.g. (8,): MidHip, the mean of the detected
       hips, lies 7% of the body's height below the pelvis of SMPL-X on 3DPW;
    sample: the data step draws its result from its Laplace approximation, N(minimum, H^-1) with H the Gauss-Newton
       Hessian of the objective at the last iteration (all moved coordinates together), instead of taking the
       minimum, at every step; the potential of smc stays the minimum.
One option scales the fresh noise of the exploring steps (off by default; first used in explore/hmr/anneal_temp.sh):
    temperature T: eps is IGSO(3) noise of T^2 s(t_next) instead of s(t_next) (at small s the std times T, as
       reduced-temperature sampling in Glow and S_noise of EDM), while the network is still asked at s(t_next);
       T < 1 draws the particles closer to the mode the network sees, T = 0 leaves only the start to tell them
       apart. The repeats use it too.
The result of a particle is x0_tilde of the last step, with its posterior score
S = L / (2 sigma_y^2) + |beta|^2 / 2 - log p(x) (log p exact, RSGM.log_prob), by which the particles of an image are
chosen (hp.hmr.anneal.choose).

The closest published methods: DAPS (Zhang et al. 2024: denoise, MCMC on the data, re-noise at every step), DiffPIR
(half-quadratic splitting with a denoiser), PiGDM (r_t), TMPD (Boys et al. 2023: the Tweedie covariance in the
likelihood of a DPS-like guidance, approximated). Here: on SO(3)^J with the model's own noise, the exact Tweedie
covariance in a proximal step, exploration only above explore_until, and the exact likelihood as the judge.
"""
from dataclasses import dataclass
from typing import Optional

import roma
import torch
import torch.autograd.forward_ad as fwAD
from torch.func import jacfwd, vmap

from hp.hmr.body import IGNORED, KeypointBody
from hp.hmr.camera import project
from hp.hmr.fit import Fitter, gmof
from hp.hmr.posterior import UNIT
from hp.hmr.priors import joints_of
from hp.models.inpainting import _igso3_noise
from hp.models.rsgm import RSGM
from hp.models.score_completion import rsgm_denoise

DATA_STEPS = ("tweedie", "isotropic", "adam")
# the kinematic chains of the 21 body joints (SMPL order, pelvis left out), in the order crossover takes them: spine,
# neck and head; left and right hip, knee, ankle, foot; left and right collar, shoulder, elbow, wrist
CHAINS = ((2, 5, 8, 11, 14), (0, 3, 6, 9), (1, 4, 7, 10), (12, 15, 17, 19), (13, 16, 18, 20))
LINE = (1.0, 0.5, 0.25)  # the cuts of a Gauss-Newton step that its line search tries
JACOBIAN_ROWS = 1 << 17  # at most this many rows (copies of the batch) in one forward-mode pass of the body model
_HAT = {}  # (device, dtype) -> [3, 9]: v @ _HAT is hat(v) flattened


def rodrigues(v: torch.Tensor) -> torch.Tensor:
    """exp(hat(v)) [..., 3, 3] of rotation vectors v [..., 3]: I + a hat(v) + b hat(v)^2 with a = sin(t) / t and
    b = (1 - cos t) / t^2 = 2 (sin(t / 2) / t)^2 of the angle t (no cancellation), and their series below t = 1e-3,
    so that values and tangents stay finite at 0 (forward and backward AD, vmap). The rotation of
    roma.rotvec_to_rotmat in about a quarter of its operations, which the data step runs thousands of times."""
    key = (v.device, v.dtype)
    if key not in _HAT:
        hat = torch.zeros(3, 3, 3, dtype=v.dtype)
        for i, (j, k) in enumerate(((1, 2), (2, 0), (0, 1))):  # hat(e_i): +1 at (k, j), -1 at (j, k)
            hat[i, k, j], hat[i, j, k] = 1.0, -1.0
        _HAT[key] = hat.reshape(3, 9).to(v.device)
    t2 = (v * v).sum(-1)[..., None, None]
    small = t2 < 1e-6
    t = torch.where(small, torch.ones_like(t2), t2).sqrt()
    a = torch.where(small, 1 - t2 / 6, torch.sin(t) / t)
    half = torch.sin(0.5 * t) / t
    b = torch.where(small, 0.5 - t2 / 24, 2 * half * half)
    k = (v @ _HAT[key]).reshape(*v.shape[:-1], 3, 3)
    return torch.eye(3, device=v.device, dtype=v.dtype) + a * k + b * (k @ k)


def exp_frame(x: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """x @ exp(hat(v)) for rotations x [..., 3, 3] and tangent coordinates v [..., 3] (hp.models.rsgm.exp_frame by
    rodrigues)."""
    return x @ rodrigues(v)


@dataclass
class AnnealSettings:
    """data_step adam with the defaults was the first setting, fixed before its run on 66 images of the 3DPW
    validation set (explore/hmr/anneal_fit.py); tweedie with the defaults the second, fixed before its run on the same
    images. sigma_y and sigma_data as the posterior starts (hp.hmr.posterior, sigma_y chosen there); with tweedie,
    sigma_y 0.05 fits the keypoints as tightly as SDS but gave less plausible poses, 4.4 mm worse on the same images."""
    steps: int = 100
    schedule: str = "edm"
    sigma_y: float = 0.1  # noise of the keypoints in units of UNIT
    sigma_data: float = 0.5  # rad, the spread of the joint angles
    explore_until: Optional[float] = None  # rad of sqrt(s(t)); None: sigma_data
    data_step: str = "tweedie"  # tweedie | isotropic | adam
    gn_iters: int = 3  # tweedie, isotropic: Gauss-Newton steps per time step
    floor: float = 1e-3  # tweedie: the lowest eigenvalue of I + s H
    max_turn: float = 1.0  # tweedie, isotropic: rad, the largest turn of a joint, the root or a toe in one step
    inner: int = 10  # adam: Adam steps of the data step per time step
    lr_scale: float = 0.5  # adam: the step of the pose offset in units of r_t
    lr_max: float = 0.05  # adam: rad
    lr: float = 0.01  # adam: root, shape and the joints without prior, while refining
    sigma: float = 100.0  # GMoF, px
    start_at: Optional[float] = None  # rad of sqrt(s): None starts at t = 1 from uniform rotations; a value starts
    # where sqrt(s(t)) = start_at, from the start pose (the mean pose of the camera stage) times IGSO(3) noise of s(t)
    particles: int = 1  # K per image; only smc uses it (the rows of one image then depend on each other)
    explore_particles: Optional[int] = None  # N per image while exploring, with smc; None: particles
    smc: bool = False  # weight and resample the particles of an image while exploring
    explore_repeats: int = 1  # passes per exploring step
    joint: bool = False  # root and shape (and the camera, with free_transl) move while exploring too
    free_transl: bool = False  # the camera translation moves while refining
    ignored: tuple = ()  # OpenPose joints left out of the data term besides IGNORED
    sample: bool = False  # the data step draws from its Laplace approximation instead of taking the minimum
    temperature: float = 1.0  # the std of the fresh noise of the exploring steps, in units of sqrt(s(t_next))
    weight_power: float = 1.0  # smc: lambda, the factor of the potential's change in the log weights
    select_top: int = 0  # smc: 0 weights and resamples; k keeps the k particles of an image with the lowest F
    select_every: int = 1  # select_top: every r-th exploring step (and the last)
    crossover_every: int = 0  # smc: 0 off; r: chains swapped between the particles of an image every r-th step


def anneal_times(model: RSGM, steps: int, schedule: str, start_at: Optional[float] = None) -> torch.Tensor:
    """steps + 1 times (float64) from t = 1 (start_at None) or from the time of sqrt(s) = start_at down to eps, on
    the grid of `schedule` (edm: uniform in s^(1 / (2 rho)), as RSGM.sample_times)."""
    if start_at is None:
        return model.sample_times(steps, schedule)
    t0 = float(model.t_of_s(torch.tensor(start_at ** 2, dtype=torch.float64)))
    if schedule == "uniform":
        return torch.linspace(t0, model.eps, steps + 1, dtype=torch.float64)
    low = float(model.s(torch.tensor(model.eps, dtype=torch.float64))) ** 0.5
    ends = torch.tensor([start_at, low], dtype=torch.float64) ** (1 / model.schedule_rho)
    sigma = (ends[0] + torch.linspace(0, 1, steps + 1, dtype=torch.float64) * (ends[1] - ends[0])) ** model.schedule_rho
    times = model.t_of_s(sigma ** 2)
    times[0], times[-1] = t0, model.eps
    return times


def score_jacobian(model: RSGM, x: torch.Tensor, t: torch.Tensor) -> tuple:
    """The score [B, J, 3] at x [B, J, 3, 3], times t [B], and its Jacobian [B, 3J, 3J] with respect to the tangent
    coordinates of x (torch.func, as RSGM.velocity_and_divergence), without gradients. A cascade of experts
    (MultiBandRSGM) is split by the member that has all the weight of each row's t."""
    if hasattr(model, "experts") and hasattr(model, "weights"):
        weight = model.weights(t)
        if not bool(((weight == 0) | (weight == 1)).all()):
            raise ValueError("the anneal takes a cascade with hard switches only (blend 1).")
        member = weight.argmax(1)
        scores = [e.score for e in model.experts] + [lambda y, u: RSGM.score(model, y, u)]
        field = jacobian = None
        for j in member.unique().tolist():
            rows = (member == j).nonzero().squeeze(1)
            f, jac = _score_jacobian(scores[j], x[rows], t[rows])
            if field is None:
                field, jacobian = f.new_empty((len(x),) + f.shape[1:]), jac.new_empty((len(x),) + jac.shape[1:])
            field[rows], jacobian[rows] = f, jac
        return field, jacobian
    return _score_jacobian(model.score, x, t)


def _score_jacobian(score, x: torch.Tensor, t: torch.Tensor) -> tuple:
    n, joints = x.shape[:2]

    def one(delta, xi, ti):
        out = score(exp_frame(xi, delta)[None], ti[None])[0]
        return out, out

    zeros = torch.zeros(n, joints, 3, device=x.device, dtype=x.dtype)
    with torch.no_grad():
        jacobian, field = vmap(jacfwd(one, has_aux=True))(zeros, x, t)
    return field, jacobian.reshape(n, 3 * joints, 3 * joints)


def tweedie_precision(jacobian: torch.Tensor, s: float, floor: float) -> tuple:
    """The precision [B, D, D] (float64) of v | x_t, x0 = x_t exp(v): the inverse of s (I + s H), H the symmetric part
    of the score's Jacobian [B, D, D], with the eigenvalues of I + s H clipped to [floor, 1]; and those eigenvalues
    before clipping [B, D]."""
    jacobian = jacobian.double()
    eye = torch.eye(jacobian.shape[-1], dtype=torch.float64, device=jacobian.device)
    values, vectors = torch.linalg.eigh(eye + 0.5 * s * (jacobian + jacobian.transpose(-1, -2)))
    precision = (vectors / (s * values.clamp(floor, 1.0))[..., None, :]) @ vectors.transpose(-1, -2)
    return precision, values


def systematic(log_weight: torch.Tensor, count: int) -> torch.Tensor:
    """Indices [count, M] (int64) of a systematic resampling, per image, of N particles with the log weights [N, M]:
    particle i is drawn floor or ceil of count * w_i times (torch's global random state, one uniform per image)."""
    weight = torch.softmax(log_weight.double(), 0)
    edges = weight.cumsum(0)
    edges = edges / edges[-1:]
    offset = torch.rand(1, weight.shape[1], device=weight.device, dtype=torch.float64)
    points = (torch.arange(count, device=weight.device, dtype=torch.float64)[:, None] + offset) / count
    return torch.searchsorted(edges.T.contiguous(), points.T.contiguous(), right=True).clamp(max=len(weight) - 1).T


def anneal(model: RSGM, body: KeypointBody, keypoints: torch.Tensor, root: torch.Tensor, body_pose: torch.Tensor,
           betas: torch.Tensor, transl: torch.Tensor, focal: torch.Tensor, center: torch.Tensor,
           settings: AnnealSettings = AnnealSettings(), trace: Optional[list] = None) -> dict:
    """One particle per row of the batch (torch's global random state): root [B, 3], body_pose [B, 63], betas [B, 10],
    transl [B, 3], and the final loss L [B], log p [B] and posterior score S [B]. keypoints [B, 25, 3]; root, transl
    those of the camera stage; body_pose the start pose (the joints the prior does not have keep it until refining).
    With smc the B rows are particle-major, row p * M + i the particle p of image i of M, N particles per image, and
    K * M rows come back, ordered the same way; the rows of an image must have the same input.
    trace: a list that gets one dict per step (time, sqrt(s), whether refining, the loss of x0_hat and of x0_tilde,
    the mean turn of the data step per joint, x0_tilde, the root, for tweedie the eigenvalues of I + s H, the data
    step's objective F before and after crossover and the share of particles that took each chain), for diagnostics."""
    if model.joint_axes is not None:
        raise NotImplementedError("anneal has no per-axis noise (joint_cov).")
    if model.joint_scale is not None:
        raise NotImplementedError("anneal assumes an isotropic model (one s(t) for all joints).")
    s = settings
    if s.data_step not in DATA_STEPS:
        raise ValueError(f"data_step must be one of {DATA_STEPS}, got {s.data_step}.")
    if s.data_step == "adam" and (s.joint or s.free_transl):
        raise ValueError("joint and free_transl need a Gauss-Newton data step (tweedie or isotropic).")
    if s.sample and (s.data_step == "adam" or s.gn_iters < 1):
        raise ValueError("sample needs a Gauss-Newton data step with gn_iters >= 1.")
    if s.explore_repeats < 1:
        raise ValueError(f"explore_repeats must be at least 1, got {s.explore_repeats}.")
    explorers = s.explore_particles or s.particles
    if s.smc:
        if s.data_step == "adam":
            raise ValueError("smc needs a Gauss-Newton data step (tweedie or isotropic).")
        if explorers < s.particles or len(keypoints) % explorers:
            raise ValueError(f"smc: {len(keypoints)} rows, {explorers} exploring and {s.particles} final particles.")
    elif explorers != s.particles:
        raise ValueError("explore_particles needs smc: without it the extra particles change nothing.")
    if s.weight_power <= 0 or (s.weight_power != 1 and not s.smc):
        raise ValueError(f"weight_power must be positive and needs smc, got {s.weight_power} (smc {s.smc}).")
    if (s.select_top or s.crossover_every) and not s.smc:
        raise ValueError("select_top and crossover_every need smc: the particles of an image interact.")
    if not 0 <= s.select_top <= explorers or s.select_every < 1 or s.crossover_every < 0:
        raise ValueError(f"select_top {s.select_top} (at most {explorers}), select_every {s.select_every}, "
                         f"crossover_every {s.crossover_every}.")
    if s.select_top and s.weight_power != 1:
        raise ValueError("select_top uses no weights: leave weight_power at 1.")
    n, own, dtype, device = len(keypoints), joints_of(model), model.dtype, model.device
    rest = [j for j in range(21) if j not in own]
    dp, nr = 3 * len(own), len(rest)
    k2d, conf = keypoints[..., :2].to(dtype), keypoints[..., 2].to(dtype).clone()
    conf[:, IGNORED + list(s.ignored)] = 0.0
    weight = conf ** 2
    start = roma.rotvec_to_rotmat(body_pose.reshape(n, 21, 3).to(dtype))
    tau, focal, center = transl.to(dtype), focal.to(dtype), center.to(dtype)
    depth = (tau[:, 2] / focal / UNIT) ** 2
    until = s.explore_until if s.explore_until is not None else s.sigma_data
    # what the prior of the pose does not cover: root [n, 3, 3], shape [n, 10], toes [n, len(rest), 3, 3], camera [n, 3]
    state = dict(root=roma.rotvec_to_rotmat(root.to(dtype)), betas=betas.to(dtype).clone(),
                 toes=start[:, rest].clone(), transl=tau.clone())
    camera = ("transl",) if s.free_transl else ()
    exploring_moves = ("root", "betas") + camera if s.joint else ()
    refining_moves = ("root", "betas") + (("toes",) if rest else ()) + camera

    place = torch.tensor([(own + rest).index(j) for j in range(21)], device=device)  # [own, rest] -> the 21 joints

    def rep(v, copies):
        return v.repeat(copies, *[1] * (v.dim() - 1)) if copies > 1 else v

    def residual(own_pose, root_m, shape, toes, shift, copies=1):
        """Pixel residuals [copies * n, 25, 2]; own_pose, root_m, shape, toes and shift (the translation) with
        copies * n rows."""
        pose = (torch.cat([own_pose, toes], 1) if rest else own_pose)[:, place]
        joints = body(root_m, pose, shape)
        return project(joints + shift[:, None], rep(focal, copies), rep(center, copies)) - rep(k2d, copies)

    def data_loss(e, copies=1):
        """L [copies * n] of the pixel residuals e [copies * n, 25, 2]."""
        return (rep(weight, copies) * gmof(e, s.sigma).sum(-1)).sum(-1) * rep(depth, copies)

    def loss_of(own_pose):
        return data_loss(residual(own_pose, *(state[key] for key in ("root", "betas", "toes", "transl"))))

    if s.data_step == "adam":
        root_v = root.to(dtype).detach().clone().requires_grad_(True)
        betas_v = betas.to(dtype).detach().clone().requires_grad_(True)
        toes_v = body_pose.reshape(n, 21, 3)[:, rest].to(dtype).detach().clone().requires_grad_(True)
        slow = torch.optim.Adam([root_v, betas_v] + ([toes_v] if rest else []), lr=s.lr)

    def adam_step(x0_hat, r2, refine):
        """The offset delta [n, J, 3] at x0_hat of the first prototype; root, shape and toes take Adam steps while
        refining."""
        delta = torch.zeros(n, len(own), 3, device=device, dtype=dtype, requires_grad=True)
        fast = torch.optim.Adam([delta], lr=min(s.lr_max, s.lr_scale * r2 ** 0.5))
        with torch.enable_grad():
            for _ in range(s.inner):
                toes = roma.rotvec_to_rotmat(toes_v) if rest else None
                e = residual(exp_frame(x0_hat, delta), roma.rotvec_to_rotmat(root_v), betas_v, toes, tau)
                objective = data_loss(e) / (2 * s.sigma_y ** 2) + delta.pow(2).sum((-1, -2)) / (2 * r2)
                if refine:
                    objective = objective + 0.5 * betas_v.pow(2).sum(-1)
                fast.zero_grad()
                slow.zero_grad()
                objective.sum().backward()
                fast.step()
                if refine:
                    slow.step()
        state.update(root=roma.rotvec_to_rotmat(root_v.detach()), betas=betas_v.detach().clone(),
                     toes=roma.rotvec_to_rotmat(toes_v.detach()) if rest else state["toes"])
        return delta.detach()

    def gauss_newton(x, u, precision, moves):
        """v* [n, 3J] of the data step from v = u, x0 = x exp(v), and its objective [n] (float64); x [n, J, 3, 3], u
        [n, 3J], precision [n, 3J, 3J] (float64). The entries of `state` named in moves are moved with it."""
        at, d = {}, dp  # the coordinates of every moved entry
        for key in moves:
            size = dict(root=3, betas=10, toes=3 * nr, transl=3)[key]
            at[key], d = slice(d, d + size), d + size
        v = u.clone()

        def unpack(p, base):
            xb, root_b, shape_b, toes_b, transl_b = base
            own_pose = exp_frame(xb, p[:, :dp].reshape(len(p), -1, 3))
            if "root" in at:
                root_b = root_b @ rodrigues(p[:, at["root"]])
            if "betas" in at:
                shape_b = shape_b + p[:, at["betas"]]
            if "toes" in at:
                toes_b = toes_b @ rodrigues(p[:, at["toes"]].reshape(len(p), nr, 3))
            if "transl" in at:
                transl_b = transl_b + p[:, at["transl"]]
            return own_pose, root_b, shape_b, toes_b, transl_b

        def value(e, shape, p, copies=1):
            """The objective [copies * n] (float64) of the residuals e [copies * n, 25, 2] at the points p, the copies
            of the batch one after another, with the shape `shape` of p."""
            dv = (p[:, :dp] - rep(u, copies)).double().reshape(copies, n, dp)
            f = data_loss(e, copies).double() / (2 * s.sigma_y ** 2)
            f = f + 0.5 * (dv[..., None, :] @ precision @ dv[..., None]).reshape(-1)
            return f + 0.5 * shape.pow(2).sum(-1).double() if "betas" in at else f

        def linearize(p, base):
            """The residuals [n, 25, 2] at p and d residual / d p [n, 50, d], by forward-mode AD: the batch repeated
            once per coordinate of p, in as few passes of the body model as JACOBIAN_ROWS allows."""
            chunk, blocks = max(1, min(d, JACOBIAN_ROWS // n)), []
            for lo in range(0, d, chunk):
                c = min(chunk, d - lo)
                copies = tuple(rep(b, c) for b in base)
                tangent = torch.zeros(c, n, d, device=device, dtype=dtype)
                index = torch.arange(c, device=device)
                tangent[index, :, lo + index] = 1.0
                with fwAD.dual_level():
                    dual = fwAD.make_dual(rep(p, c), tangent.reshape(c * n, d))
                    e = fwAD.unpack_dual(residual(*unpack(dual, copies), copies=c))
                    blocks.append(e.tangent.reshape(c, n, 50))
                    if not lo:
                        at_p = e.primal[:n]
            return at_p, torch.cat(blocks).permute(1, 2, 0)

        with torch.no_grad():
            for _ in range(s.gn_iters):
                base = (x, state["root"], state["betas"], state["toes"], state["transl"])
                p = torch.zeros(n, d, device=device, dtype=dtype)
                p[:, :dp] = v
                at_p, jac = linearize(p, base)
                e, jac = at_p.reshape(n, 50).double(), jac.double()
                w = (weight[..., None] * depth[:, None, None]).expand(n, 25, 2).reshape(n, 50).double()
                w = w * s.sigma ** 4 / (s.sigma ** 2 + e ** 2) ** 2  # GMoF by reweighting
                hess = torch.einsum("nkd,nk,nke->nde", jac, w, jac) / s.sigma_y ** 2
                grad = torch.einsum("nkd,nk->nd", jac, w * e) / s.sigma_y ** 2
                hess[:, :dp, :dp] += precision
                grad[:, :dp] += (precision @ (v - u).double()[..., None])[..., 0]
                hess.diagonal(dim1=1, dim2=2)[:, dp:] += 1.0  # shape: N(0, I); the others: no prior, a unit damping
                if "betas" in at:
                    grad[:, at["betas"]] += state["betas"].double()
                step = -torch.linalg.solve_ex(hess, grad)[0].to(dtype)  # no error check: no sync with the host
                turns = [step[:, :dp].reshape(n, -1, 3).norm(dim=-1)]
                turns += [step[:, at[key]].reshape(n, -1, 3).norm(dim=-1) for key in ("root", "toes") if key in at]
                biggest = torch.cat(turns, 1).max(1).values
                step = step * (s.max_turn / biggest.clamp_min(1e-12)).clamp(max=1.0)[:, None]
                shape = (lambda q, b: b + q[:, at["betas"]]) if "betas" in at else (lambda q, b: b)
                best = value(at_p, shape(p, state["betas"]), p)
                share = torch.zeros(n, device=device, dtype=torch.float64)
                tries = torch.cat([p + a * step for a in LINE])  # all cuts in one pass of the body model
                moved = unpack(tries, tuple(rep(b, len(LINE)) for b in base))
                for a, f in zip(LINE, value(residual(*moved, copies=len(LINE)), moved[2], tries, len(LINE)).view(-1, n)):
                    share = torch.where(f < best, a, share)
                    best = torch.minimum(f, best)
                p = p + share.to(dtype)[:, None] * step
                v = p[:, :dp]
                if at:
                    state.update(zip(("root", "betas", "toes", "transl"), unpack(p, base)[1:]))
        if s.sample:  # p of the last iteration + H^-1/2 z, H = C C^T: the draw is C^-T z
            chol = torch.linalg.cholesky(hess)
            z = torch.randn(n, d, 1, device=device, dtype=torch.float64)
            p = p + torch.linalg.solve_triangular(chol.transpose(-1, -2), z, upper=True)[..., 0].to(dtype)
            v = p[:, :dp]
            if at:
                state.update(zip(("root", "betas", "toes", "transl"), unpack(p, base)[1:]))
        return v, best

    times = anneal_times(model, s.steps, s.schedule, s.start_at)
    if s.start_at is None:
        x = roma.random_rotmat(n * len(own), device=device, dtype=dtype).reshape(n, len(own), 3, 3)
    else:
        x = exp_frame(start[:, own], _igso3_noise(model, s.start_at ** 2, (n, len(own))).to(dtype))
    levels = [float(model.s(t)) for t in times]
    exploring = sum(level ** 0.5 > until for level in levels[:-1])
    if s.smc and not exploring:
        raise ValueError("smc: no exploring step (start_at is below explore_until).")
    if s.smc:
        log_weight = torch.zeros(explorers, n // explorers, device=device, dtype=torch.float64)
        potential = torch.zeros_like(log_weight)

    def fresh(level):
        """The fresh noise of an exploring step at the noise level `level`, scaled by the temperature."""
        if s.temperature == 0:
            return torch.zeros(n, len(own), 3, device=device, dtype=dtype)
        return _igso3_noise(model, s.temperature ** 2 * level, (n, len(own))).to(dtype)

    def denoise_and_fit(x, t, s_t, refine):
        """One pass at the time t: x0_hat, x0_tilde [n, J, 3, 3], the mean turn of the data step [n], its objective
        [n] (None for adam), the eigenvalues of I + s H (tweedie) and the data step's (u, v* [n, 3J], precision)."""
        r2 = s_t / (1 + s_t / s.sigma_data ** 2)
        if s.data_step == "adam":
            with torch.no_grad():
                x0_hat = rsgm_denoise(model, x, t)
            delta = adam_step(x0_hat, r2, refine)
            return x0_hat, exp_frame(x0_hat, delta), delta.norm(dim=-1).mean(-1), None, None, None
        eigen = None
        if s.data_step == "tweedie":
            field, jac = score_jacobian(model, x, t)
            precision, eigen = tweedie_precision(jac, s_t, s.floor)
        else:
            with torch.no_grad():
                field = model.score(x, t)
            precision = torch.eye(dp, dtype=torch.float64, device=device).expand(n, dp, dp) / r2
        u = (s_t * field).reshape(n, dp)
        v, objective = gauss_newton(x, u, precision, refining_moves if refine else exploring_moves)
        turned = (v - u).reshape(n, -1, 3).norm(dim=-1).mean(-1)
        return (exp_frame(x, u.reshape(n, -1, 3)), exp_frame(x, v.reshape(n, -1, 3)), turned, objective, eigen,
                (u, v, precision))

    chains = [torch.tensor([own.index(j) for j in chain if j in own], device=device) for chain in CHAINS]

    def crossover(x, fit):
        """x0_tilde [n, J, 3, 3] and F [n] (float64) after the chain swaps of crossover_every, and the share of the
        particles that took a chain from another, per chain; fit = (u, v*, precision) of the data step at x."""
        u, v, precision = fit
        images = n // explorers
        donors = exp_frame(x, v.reshape(n, -1, 3))  # x0_tilde before any swap: [n, J, 3, 3]
        v = v.reshape(n, -1, 3).clone()
        # the row of donor d for the particle in row b (copy d of the batch): d * images + b % images
        rows = (torch.arange(explorers, device=device)[:, None] * images
                + torch.arange(n, device=device)[None] % images).reshape(-1)
        moved = (state["root"], state["betas"], state["toes"], state["transl"])
        copies = tuple(rep(a, explorers) for a in moved)
        taken, f_now = [], None
        for chain in chains:
            child = rep(v, explorers).clone()  # [explorers * n, J, 3]
            chain_x = rep(x[:, chain], explorers)
            child[:, chain] = roma.rotmat_to_rotvec(chain_x.transpose(-1, -2) @ donors[rows][:, chain])
            e = residual(exp_frame(rep(x, explorers), child), *copies, copies=explorers)
            f = data_loss(e, explorers).double().reshape(explorers, n) / (2 * s.sigma_y ** 2)
            dv = (child.reshape(explorers, n, dp) - u).double()
            f = f + 0.5 * torch.einsum("cnd,nde,cne->cn", dv, precision, dv)
            if s.joint:
                f = f + 0.5 * state["betas"].pow(2).sum(-1).double()
            pick = f.argmin(0)  # [n]; the particle's own angles are among the candidates
            v = child.reshape(explorers, n, -1, 3)[pick, torch.arange(n, device=device)]
            f_now = f[pick, torch.arange(n, device=device)]
            taken.append((pick != torch.arange(n, device=device) // images).double().mean())
        return exp_frame(x, v), f_now, torch.stack(taken)

    for step, (t64, s_t, s_next) in enumerate(zip(times[:-1], levels[:-1], levels[1:])):
        t = t64.to(device, dtype).expand(n)
        refine = step >= exploring
        for again in range(1 if refine else s.explore_repeats):
            if again:
                x = exp_frame(x0, fresh(s_t))
            x0_hat, x0, turned, objective, eigen, fit = denoise_and_fit(x, t, s_t, refine)
        swapped, fitted = None, objective
        if s.smc and not refine and s.crossover_every and (step + 1) % s.crossover_every == 0:
            x0, objective, swapped = crossover(x, fit)
        if trace is not None:
            with torch.no_grad():
                trace.append(dict(t=float(t64), sqrt_s=s_t ** 0.5, refine=refine, loss_hat=loss_of(x0_hat).cpu(),
                                  loss=loss_of(x0).cpu(), delta=turned.cpu(), pose=x0.cpu(),
                                  root=roma.rotmat_to_rotvec(state["root"]).cpu(),
                                  eigen=None if eigen is None else eigen.float().cpu(),
                                  swapped=None if swapped is None else swapped.cpu(),
                                  objective=None if objective is None else objective.cpu(),
                                  fitted=None if fitted is None else fitted.cpu()))
        if s.smc and not refine:
            now = objective.reshape(explorers, -1)
            last = step == exploring - 1
            count = s.particles if last else explorers
            picked = torch.arange(explorers, device=device)[:, None].expand(explorers, n // explorers)
            if s.select_top:  # the lowest F, no weights
                ess = None
                if last or (step + 1) % s.select_every == 0:
                    keep = s.particles if last else s.select_top
                    picked = now.argsort(0)[torch.arange(count, device=device) % keep]
            else:
                log_weight, potential = log_weight + s.weight_power * (potential - now), now
                weight_now = torch.softmax(log_weight, 0)
                ess = 1 / weight_now.pow(2).sum(0)  # [M]
                if last:
                    picked = systematic(log_weight, count)
                else:
                    picked = torch.where(ess < explorers / 2, systematic(log_weight, count), picked)
                    log_weight = torch.where(ess < explorers / 2, torch.zeros_like(log_weight), log_weight)
                    potential = potential.gather(0, picked)
            images = n // explorers
            rows = (picked * images + torch.arange(images, device=device)).reshape(-1)
            x0, state = x0[rows], {key: value[rows] for key, value in state.items()}
            if trace is not None:
                trace[-1].update(ess=None if ess is None else ess.cpu(), ancestors=picked.cpu())
            if last and count < explorers:  # the other rows of an image hold the same input
                n = count * images
                k2d, conf, weight, depth, start, tau, focal, center = (
                    a[:n] for a in (k2d, conf, weight, depth, start, tau, focal, center))
        if refine:
            noise = roma.rotmat_to_rotvec(x0_hat.transpose(-1, -2) @ x)  # the network's estimate, -u
            x = exp_frame(x0, (s_next / s_t) ** 0.5 * noise)
        else:
            x = exp_frame(x0, fresh(s_next))
    with torch.no_grad():
        loss = loss_of(x0)
        log_p = model.log_prob(x0)
    pose = start.clone()
    pose[:, own] = x0
    if rest:
        pose[:, rest] = state["toes"]
    score = loss / (2 * s.sigma_y ** 2) + 0.5 * state["betas"].pow(2).sum(-1) - log_p
    out = dict(root=roma.rotmat_to_rotvec(state["root"]), body_pose=roma.rotmat_to_rotvec(pose).reshape(n, 63),
               betas=state["betas"], transl=state["transl"])
    return {**{k: v.to(root.dtype) for k, v in out.items()}, "loss": loss, "log_p": log_p, "score": score}


def choose(values: torch.Tensor, score: torch.Tensor) -> torch.Tensor:
    """Per image the value of the particle with the lowest score: values, score [K, N] -> [N]."""
    return values[score.argmin(0), torch.arange(values.shape[1])]


class AnnealFitter(Fitter):
    """Fitter whose body stage is `anneal` (one particle per row; repeat the images K times for K particles). The
    camera stage and the side-view rule are Fitter's. The result also holds loss, log_p and score of anneal, and the
    reprojection loss of the full body in pixels, as the other fitters."""

    def __init__(self, body, settings, model: RSGM, anneal_settings: AnnealSettings = AnnealSettings()):
        super().__init__(body, None, settings)
        self.model, self.anneal_settings = model, anneal_settings
        self.keypoint_body = KeypointBody(body)

    def _body_stage(self, k2d, conf, root, body_pose, betas, transl, focal, center) -> dict:
        keypoints = torch.cat([k2d, conf[..., None]], -1)  # the confidences of IGNORED are zeroed by both
        rows = (keypoints, root, body_pose, betas, transl, focal, center)
        s = self.anneal_settings
        if s.smc:  # K rows per image came in and go out; N per image explore
            if len(k2d) % s.particles:
                raise ValueError(f"{len(k2d)} rows are not {s.particles} particles per image.")
            images, copies = len(k2d) // s.particles, s.explore_particles or s.particles
            rows = [a[:images].repeat(copies, *[1] * (a.dim() - 1)) for a in rows]
        out = anneal(self.model, self.keypoint_body, *rows, s)
        with torch.no_grad():
            _, _, joints = self.body(out["root"], out["body_pose"], out["betas"], torch.zeros_like(out["transl"]))
            out["reprojection"] = self.reprojection(joints, out["transl"], k2d, conf, focal, center)
        return out
