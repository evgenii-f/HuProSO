"""Riemannian D-Flow for the models of the zoo that sample by an ODE: a pose problem is solved without task-specific
training by optimizing the start x_0 of the ODE so that its end x_1 = F(x_0) makes a loss small (Ben-Hamu et al. 2024;
on SO(3)^J as PoseD-Flow, Nadar, Foti, Birdal, CVPR 2026, their pose_completion.py):

    loss(x_1) + running_weight * mean_t sum_joints (3 - tr x_t),

the gradients going through all ODE steps; x_0 = start exp(hat(delta)) with Adam on delta. The start mixes noise with
a guess of the latent of the observations, as theirs: sqrt(w) guess + sqrt(1 - w) noise, w = guess_weight (theirs
1/4; smaller: more noise, more diverse hypotheses). A prior wraps the ODE of one model:
  - FlowPrior: the pretrained PoseD-Flow (hp/models/posedflow.py), 21 joints: their ambient Euler steps from t = 0
    to 1 without projection, their projx at the end; the start projx(sqrt(1/4) F(y_0) + sqrt(3/4) noise), F(y_0) the
    flow run from the observed pose y_0 (their code does exactly this, from the data side);
  - ScorePrior: RSGM (hp/models/rsgm.py), its 19 joints: the probability flow ODE from t = 1 to eps by geodesic
    Euler steps; the start the same mix with uniform rotations, and as theirs the sampling ODE run from y_0 as if it
    were noise (invert=True: the latent of y_0 instead, the ODE from eps to 1). The ODE steps can also be those of
    the RSGM samplers: sampler="heun" (two network calls per step) and schedule="edm" (the times of RSGM.sample_times);
    the running cost is taken at the ends of the steps either way;
  - DPoserPrior: DPoser (hp/models/dposer.py), a Euclidean prior: the probability flow ODE of its sub-VP SDE on the
    z-scored axis-angle vectors R^(3J), from t = 1 to sample_eps by Euler steps. The latent lives in R^(3J): x_0 =
    start + delta, N(0, I) noise, and the start sqrt(1/4) guess + sqrt(3/4) noise without a projection (the mix of
    D-Flow, which keeps a standard normal); the guess is the sampling ODE run from the normalized y_0
    (invert=True: the latent of y_0). The loss and the running cost see the trajectory decoded to rotations.
The gradients go back through the steps by autograd (no adjoint ODE), so the memory grows with the number of steps.
Their RiemannianAdam (weight decay 1e-4 on the point) is here Adam on the tangent coordinates at the start (on delta in
R^(3J) for DPoser).
"""
import math
from typing import Callable, Tuple

import roma
import torch

from hp.models.dposer import DPoser
from hp.models.posedflow import PoseDFlowPretrained, projx
from hp.models.rsgm import RSGM, exp_frame


def trace_cost(x: torch.Tensor, per_sample: bool = False) -> torch.Tensor:
    """Their running cost of one point of a trajectory x [B, J, 3, 3]: sum over the joints of 3 - tr, mean over B
    (per_sample: [B])."""
    cost = (3 - x.diagonal(dim1=-2, dim2=-1).sum(-1)).sum(-1)
    return cost if per_sample else cost.mean()


class _RotationLatent:
    """The latent of the priors on SO(3)^J: the start projx(sqrt(w) guess + sqrt(1 - w) noise), w = guess_weight
    (theirs 1/4), steps x exp(delta)."""
    guess_weight = 0.25

    def start(self, y0: torch.Tensor) -> torch.Tensor:
        w = self.guess_weight
        return projx(math.sqrt(w) * self.guess(y0) + math.sqrt(1 - w) * self.noise(y0.shape[0]))

    @staticmethod
    def zero_delta(start: torch.Tensor) -> torch.Tensor:
        return start.new_zeros(*start.shape[:2], 3)

    @staticmethod
    def shift(start: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
        return exp_frame(start, delta)


class FlowPrior(_RotationLatent):
    def __init__(self, model: PoseDFlowPretrained, ode_steps: int = 100, guess_weight: float = 0.25):
        self.model, self.ode_steps, self.joints, self.guess_weight = model, ode_steps, 21, guess_weight

    def _times(self):
        return torch.linspace(0.0, 1.0, self.ode_steps + 1, device=self.model.device, dtype=self.model.dtype)

    def noise(self, n: int) -> torch.Tensor:
        return self.model.base_sample(n)

    @torch.no_grad()
    def guess(self, y0: torch.Tensor) -> torch.Tensor:
        n, times, x = y0.shape[0], self._times(), y0.reshape(y0.shape[0], -1)
        for t0, t1 in zip(times[:-1], times[1:]):
            x = x + (t1 - t0) * self.model.field_ambient(t0, x)
        return x.view(n, 21, 3, 3)  # not projected, as theirs

    def generate(self, x0: torch.Tensor, per_sample: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
        n, times, x = x0.shape[0], self._times(), x0.reshape(x0.shape[0], -1)
        running = trace_cost(x0, per_sample)
        for t0, t1 in zip(times[:-1], times[1:]):
            x = x + (t1 - t0) * self.model.field_ambient(t0, x)
            running = running + trace_cost(x.view(n, 21, 3, 3), per_sample)
        return projx(x.view(n, 21, 3, 3)), running / (self.ode_steps + 1)


class ScorePrior(_RotationLatent):
    def __init__(self, model: RSGM, ode_steps: int = 100, invert: bool = False, sampler: str = "euler",
                 schedule: str = "uniform", guess_weight: float = 0.25):
        if sampler not in ("euler", "heun"):
            raise ValueError(f"Unknown sampler '{sampler}' for D-Flow. Use 'euler' or 'heun' (an ODE).")
        if schedule not in ("uniform", "edm"):
            raise ValueError(f"Unknown schedule '{schedule}'. Use 'uniform' or 'edm'.")
        self.model, self.ode_steps, self.joints, self.invert = model, ode_steps, model.num_joints, invert
        self.sampler, self.schedule, self.guess_weight = sampler, schedule, guess_weight

    @property
    def dtype(self):
        return self.model.dtype

    def _times(self, backwards: bool = True):
        """ode_steps + 1 times from 1 to eps (backwards, the sampling direction) or from eps to 1."""
        if self.schedule == "uniform":
            ends = (1.0, self.model.eps) if backwards else (self.model.eps, 1.0)
            return torch.linspace(*ends, self.ode_steps + 1, device=self.model.device, dtype=self.dtype)
        times = self.model.sample_times(self.ode_steps, schedule=self.schedule).to(self.model.device, self.dtype)
        return times if backwards else times.flip(0)

    def noise(self, n: int) -> torch.Tensor:
        return roma.random_rotmat(n * self.joints, device=self.model.device, dtype=self.dtype).view(n, self.joints, 3, 3)

    def _run(self, x: torch.Tensor, times, running: bool, per_sample: bool = False):
        n, cost = x.shape[0], trace_cost(x, per_sample) if running else None
        for t0, t1 in zip(times[:-1], times[1:]):
            h = t1 - t0
            v = self.model.velocity(x, t0.expand(n))
            if self.sampler == "heun":
                v = 0.5 * (v + self.model.velocity(exp_frame(x, h * v), t1.expand(n)))
            x = exp_frame(x, h * v)
            if running:
                cost = cost + trace_cost(x, per_sample)
        return x, cost

    @torch.no_grad()
    def guess(self, y0: torch.Tensor) -> torch.Tensor:
        return self._run(y0.to(self.model.device, self.dtype), self._times(not self.invert), False)[0]

    def generate(self, x0: torch.Tensor, per_sample: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
        x1, cost = self._run(x0, self._times(), True, per_sample)
        return x1, cost / (self.ode_steps + 1)


class DPoserPrior:
    def __init__(self, model: DPoser, ode_steps: int = 100, invert: bool = False, guess_weight: float = 0.25):
        if not model.isotropic_noise:
            raise NotImplementedError("DPoserPrior assumes N(0, I) noise; this DPoser has a noise_scale.")
        self.model, self.ode_steps, self.joints, self.invert = model, ode_steps, model.num_joints, invert
        self.guess_weight = guess_weight

    @property
    def dtype(self):
        return self.model.dtype

    def _times(self, backwards: bool = True):
        ends = (1.0, self.model.sample_eps) if backwards else (self.model.sample_eps, 1.0)
        return torch.linspace(*ends, self.ode_steps + 1, device=self.model.device, dtype=self.dtype)

    def _velocity(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """The probability flow dx/dt = -beta x / 2 - g^2 score / 2 of the sub-VP SDE."""
        m = self.model
        return -0.5 * m.beta(t)[:, None] * x - 0.5 * m.diffusion(t)[:, None] ** 2 * m.score(x, t)

    def noise(self, n: int) -> torch.Tensor:
        return torch.randn(n, 3 * self.joints, device=self.model.device, dtype=self.dtype)

    def _run(self, x: torch.Tensor, times, running: bool):
        n = x.shape[0]
        cost = trace_cost(self.model.denormalize(x)) if running else None
        for t0, t1 in zip(times[:-1], times[1:]):
            x = x + (t1 - t0) * self._velocity(x, t0.expand(n))
            if running:
                cost = cost + trace_cost(self.model.denormalize(x))
        return x, cost

    @torch.no_grad()
    def guess(self, y0: torch.Tensor) -> torch.Tensor:
        x = self.model.normalize(y0.to(self.model.device, self.dtype))
        return self._run(x, self._times(not self.invert), False)[0]

    def start(self, y0: torch.Tensor) -> torch.Tensor:
        w = self.guess_weight
        return math.sqrt(w) * self.guess(y0) + math.sqrt(1 - w) * self.noise(y0.shape[0])

    @staticmethod
    def zero_delta(start: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(start)

    @staticmethod
    def shift(start: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
        return start + delta

    def generate(self, x0: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x1, cost = self._run(x0, self._times(), True)
        return self.model.denormalize(x1), cost / (self.ode_steps + 1)


def prior_of(model, ode_steps: int = 100, **options):
    """The D-Flow prior of a model; options go to its prior class (all: guess_weight; ScorePrior: sampler, schedule,
    invert; DPoserPrior: invert)."""
    if isinstance(model, PoseDFlowPretrained):
        if set(options) - {"guess_weight"}:
            raise ValueError(f"The PoseD-Flow prior takes only guess_weight, got {sorted(options)}.")
        return FlowPrior(model, ode_steps, **options)
    if isinstance(model, RSGM):
        return ScorePrior(model, ode_steps, **options)
    if isinstance(model, DPoser):
        return DPoserPrior(model, ode_steps, **options)
    raise TypeError(f"No D-Flow prior for {type(model).__name__}.")


def geodesic_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-6, per_sample: bool = False) -> torch.Tensor:
    """Their geodesic_loss: the mean rotation angle between pred and target [B, J, 3, 3] (per_sample: over the joints
    of each pose, [B]; their mean is the plain loss)."""
    trace = (pred.transpose(-1, -2) @ target).diagonal(dim1=-2, dim2=-1).sum(-1)
    angle = torch.acos(torch.clamp((trace - 1) / 2, -1 + eps, 1 - eps))
    return angle.flatten(1).mean(1) if per_sample else angle.mean()


def dflow(prior, loss_fn: Callable[[torch.Tensor], torch.Tensor], start: torch.Tensor, steps: int = 200,
          lr: float = 0.1, running_weight: float = 1e-3, optimizer: str = "adam") -> torch.Tensor:
    """x_1 [B, J, 3, 3] of the last forward pass (as theirs, before the last step of the optimizer).

    optimizer "adam": Adam on the tangent coordinates delta at the start (per coordinate); "riemannian": their
    RiemannianAdam (geoopt) on their SO3Power, for the priors on SO(3)^J (riemannian_adam_dflow); "lbfgs": L-BFGS
    per pose on SO(3)^J (lbfgs_dflow; steps counts its passes through the ODE, lr is its first step, and loss_fn must
    take per_sample=True)."""
    if optimizer == "riemannian":
        return riemannian_adam_dflow(prior, loss_fn, start, steps, lr, running_weight)
    if optimizer == "lbfgs":
        return lbfgs_dflow(prior, lambda x: loss_fn(x, per_sample=True), start, steps, lr, running_weight)
    if optimizer != "adam":
        raise ValueError(f"Unknown optimizer '{optimizer}'. Use 'adam', 'riemannian' or 'lbfgs'.")
    start = start.detach()
    delta = prior.zero_delta(start).requires_grad_(True)
    optimizer = torch.optim.Adam([delta], lr=lr)
    x1 = None
    with torch.enable_grad():
        for _ in range(steps):
            optimizer.zero_grad()
            x1, running = prior.generate(prior.shift(start, delta))
            (loss_fn(x1) + running_weight * running).backward()
            optimizer.step()
    return x1.detach()


def riemannian_adam_dflow(prior, loss_fn: Callable[[torch.Tensor], torch.Tensor], start: torch.Tensor,
                          steps: int = 200, lr: float = 0.1, running_weight: float = 1e-3, betas=(0.9, 0.999),
                          eps: float = 1e-8) -> torch.Tensor:
    """D-Flow with their optimizer: geoopt's RiemannianAdam on their SO3Power (manifm/manifolds/so3power.py). The
    Riemannian gradient of a joint is the skew matrix hat(s) = skew(x^T dL/dx), s = g / 2 for g the gradient of the
    loss in the coordinates x exp(hat(delta)) at delta = 0; the second moment is per joint, their component_inner
    |hat(s)|_F^2 = 2 |s|^2 shared by the joint's entries; the step x <- x exp(-lr hat(m) / (sqrt(v) + eps)) with the
    bias corrections of Adam and the moments carried over unchanged (their transp is the identity). Their weight
    decay adds wd x to dL/dx, whose skew(x^T x) = 0: it has no effect and is left out. Rotation priors only."""
    x = start.detach().clone()
    optimizer = SO3Adam(x, lr, betas, eps)
    x1 = None
    with torch.enable_grad():
        for _ in range(steps):
            delta = torch.zeros(*x.shape[:2], 3, device=x.device, dtype=x.dtype).requires_grad_(True)
            x1, running = prior.generate(exp_frame(x, delta))
            (g,) = torch.autograd.grad(loss_fn(x1) + running_weight * running, delta)
            x = optimizer.step(x, g)
    return x1.detach()


def _two_loop(g: torch.Tensor, s: torch.Tensor, y: torch.Tensor, rho: torch.Tensor, newest: torch.Tensor,
              count: torch.Tensor) -> torch.Tensor:
    """-H g of L-BFGS for every pose at once: g [B, D], the pairs s, y [m, B, D] in ring buffers whose newest entry of
    pose b is newest[b] and which hold count[b] pairs; rho [m, B] = 1 / (s . y). H_0 = gamma I with gamma =
    s . y / y . y of the newest pair (1 without pairs)."""
    m, b = s.shape[:2]
    rows = torch.arange(b, device=g.device)
    q, alphas = g.clone(), []
    for k in range(m):  # newest to oldest
        i = (newest - k) % m
        on = (k < count).to(g.dtype)
        a = on * rho[i, rows] * (s[i, rows] * q).sum(-1)
        q = q - a[:, None] * y[i, rows]
        alphas.append((i, on, a))
    i = newest % m
    sy, yy = (s[i, rows] * y[i, rows]).sum(-1), y[i, rows].pow(2).sum(-1)
    gamma = torch.where(count > 0, sy / yy.clamp_min(1e-30), torch.ones_like(sy))
    r = gamma[:, None] * q
    for i, on, a in reversed(alphas):  # oldest to newest
        beta = on * rho[i, rows] * (y[i, rows] * r).sum(-1)
        r = r + (a - beta)[:, None] * s[i, rows]
    return -r


def lbfgs_dflow(prior, loss_fn: Callable[[torch.Tensor], torch.Tensor], start: torch.Tensor, steps: int = 200,
                lr: float = 0.1, running_weight: float = 1e-3, memory: int = 10, c1: float = 1e-4,
                min_step: float = 1e-3) -> torch.Tensor:
    """D-Flow by L-BFGS on SO(3)^J, every pose on its own (the poses of a batch do not interact, so each has its own
    objective f_b = loss_b + running_weight * running_b, its own curvature pairs and its own line search; the batch
    goes through the ODE together).

    The chart is re-centred at every accepted point x: the coordinates delta of x exp(hat(delta)), in which the
    gradient g and the direction d are taken; the pairs s = alpha d, y = g_new - g are carried to the next point
    unchanged (in these body coordinates, as their RiemannianAdam carries its moments). A pair with s . y <= 0 is
    dropped. The line search is Armijo backtracking (alpha 1, halved on failure, c1), asynchronous over the poses:
    every pass through the ODE (with its gradient) tries the current alpha of every pose; a pose that passes moves
    and gets its next direction, one that fails halves alpha and waits. So `steps` counts passes through the ODE with
    their backward pass, the cost unit of Adam's steps. The first direction of a pose, and its direction after a
    failed search (alpha below min_step), is steepest descent scaled to rms lr per coordinate, the size of the first
    step of Adam with this lr; the memory is then cleared. Returns x_1 of the best (last accepted) start of each pose."""
    if not isinstance(prior, _RotationLatent):
        raise ValueError("lbfgs_dflow is made for the priors on SO(3)^J (ScorePrior, FlowPrior).")
    x = start.detach().clone()
    b = x.shape[0]
    shape = x.shape[:2] + (3,)
    dim = shape[1] * 3
    dev, dt = x.device, x.dtype
    s = torch.zeros(memory, b, dim, device=dev, dtype=dt)
    y, rho = torch.zeros_like(s), torch.zeros(memory, b, device=dev, dtype=dt)
    newest = torch.full((b,), -1, device=dev, dtype=torch.long)
    count = torch.zeros(b, device=dev, dtype=torch.long)

    def evaluate(point):
        delta = torch.zeros(shape, device=dev, dtype=dt, requires_grad=True)
        with torch.enable_grad():
            x1, running = prior.generate(exp_frame(point, delta), per_sample=True)
            f = loss_fn(x1) + running_weight * running
            (g,) = torch.autograd.grad(f.sum(), delta)
        return f.detach(), g.reshape(b, dim), x1.detach()

    def steepest(g):
        return -lr * math.sqrt(dim) * g / g.norm(dim=-1, keepdim=True).clamp_min(1e-30)

    f, g, x1 = evaluate(x)
    d = steepest(g)
    alpha = torch.ones(b, device=dev, dtype=dt)
    for _ in range(steps - 1):
        trial = exp_frame(x, (alpha[:, None] * d).view(shape))
        f_t, g_t, x1_t = evaluate(trial)
        slope = (g * d).sum(-1)
        accept = torch.isfinite(f_t) & (f_t <= f + c1 * alpha * slope)
        if accept.any():
            step = alpha[:, None] * d
            sy = (step * (g_t - g)).sum(-1)
            push = accept & (sy > 1e-10 * step.norm(dim=-1) * (g_t - g).norm(dim=-1))
            slot = (newest + 1) % memory
            rows = torch.nonzero(push).squeeze(1)
            s[slot[rows], rows] = step[rows]
            y[slot[rows], rows] = (g_t - g)[rows]
            rho[slot[rows], rows] = 1 / sy[rows]
            newest = torch.where(push, slot, newest)
            count = torch.where(push, (count + 1).clamp_max(memory), count)
            a = accept[:, None, None, None]
            x = torch.where(a, trial, x)
            x1 = torch.where(a, x1_t, x1)
            f = torch.where(accept, f_t, f)
            g = torch.where(accept[:, None], g_t, g)
            d_new = _two_loop(g, s, y, rho, newest, count)
            bad = (g * d_new).sum(-1) >= 0  # not a descent direction: restart from steepest descent
            d_new = torch.where(bad[:, None], steepest(g), d_new)
            count = torch.where(accept & bad, torch.zeros_like(count), count)
            d = torch.where(accept[:, None], d_new, d)
        alpha = torch.where(accept, torch.ones_like(alpha), alpha / 2)
        failed = alpha < min_step  # the search failed: forget the curvature, steepest descent again
        if failed.any():
            count = torch.where(failed, torch.zeros_like(count), count)
            d = torch.where(failed[:, None], steepest(g), d)
            alpha = torch.where(failed, torch.ones_like(alpha), alpha)
    return x1
class SO3Adam:
    """Their RiemannianAdam on SO3Power as a step: given the rotations x [B, J, 3, 3] and the gradient g [B, J, 3] of
    the loss in the coordinates x exp(hat(delta)) at delta = 0, returns the next x (see riemannian_adam_dflow)."""

    def __init__(self, x: torch.Tensor, lr: float = 0.1, betas=(0.9, 0.999), eps: float = 1e-8):
        self.lr, self.betas, self.eps, self.count = lr, betas, eps, 0
        self.m = torch.zeros(*x.shape[:2], 3, device=x.device, dtype=x.dtype)
        self.v = torch.zeros(*x.shape[:2], 1, device=x.device, dtype=x.dtype)

    def step(self, x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        b1, b2 = self.betas
        self.count += 1
        s = g / 2
        self.m = b1 * self.m + (1 - b1) * s
        self.v = b2 * self.v + (1 - b2) * 2 * s.pow(2).sum(-1, keepdim=True)
        direction = (self.m / (1 - b1 ** self.count)) / ((self.v / (1 - b2 ** self.count)).sqrt() + self.eps)
        return exp_frame(x.detach(), -self.lr * direction).detach()


def complete(prior, observed: torch.Tensor, visible: torch.Tensor, steps: int = 200, lr: float = 0.1,
             running_weight: float = 1e-3, optimizer: str = "adam") -> torch.Tensor:
    """Poses [B, J, 3, 3] that keep the visible joints (bool [J]) of `observed` [B, J, 3, 3] (in the joints of the
    prior) and fill the others, as their pose completion: the start from the observed joints with the others at rest,
    the geodesic loss of the visible joints, the visible joints of the result replaced by the observed ones.
    optimizer: "adam" (per coordinate, the default of our earlier rows) or "riemannian" (their RiemannianAdam, as
    PoseD-Flow runs it; rotation priors only), see dflow()."""
    device = prior.model.device
    observed = observed.to(device, prior.noise(1).dtype)
    eye = torch.eye(3, device=device, dtype=observed.dtype).expand_as(observed)
    y0 = torch.where(visible.to(device)[None, :, None, None], observed, eye)
    start = prior.start(y0)
    x1 = dflow(prior, lambda x, per_sample=False: geodesic_loss(x[:, visible], observed[:, visible],
                                                                 per_sample=per_sample),
               start, steps, lr, running_weight, optimizer)
    return torch.where(visible.to(device)[None, :, None, None], observed, x1)
