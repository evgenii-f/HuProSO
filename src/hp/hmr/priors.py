"""Pose priors of the body stage: an energy E_p [B] of the body pose (axis-angle [B, 63], the variable of the fitting)
at step k of K, added with the weight lambda_p^2 (docs/hmr_plan.md).

DPoserPrior is their DPoser_loss (run/tester/body/smplify.py, one-step denoising): on the z-scored axis-angle u,
    u_t = alpha u + std z,  u0_hat = sg[(u_t + std^2 score(u_t, t)) / alpha],
    E_p = w(t) |u - u0_hat|^2,  w = 0.5 sqrt(1 + (alpha / std)^2),
t from 0.12 down to 0.08 over the K steps (their time strategy 3, "truncated annealing"), one z per step, one t for
the batch. With a model of 19 joints (ours, no toes) the toes have no prior term.

RSGMPrior is the same score distillation on SO(3)^J (the one-step denoising of hp.models.score_completion), with
DPoser's weights and units, so that no setting is chosen: at DPoser's time t_D our time t is the one whose Brownian
time, averaged over the joints, equals the variance of DPoser's noise in axis-angle units averaged over the same
joints (std(t_D)^2 times the variance of a joint's coordinates in DPoser's normalizer); the energy is
    E_p = w(t_D) sum_j d(x_j, x0_hat_j)^2 / var_j,
d the geodesic distance, var_j the mean variance of joint j's three coordinates in DPoser's normalizer, which makes a
pose error cost what it costs in DPoser's z-scored coordinates.

For tuning, RSGMPrior also takes its own schedule and a scale of the energy: times = (t_hi, t_lo) in our time, linear
over the K steps as DPoser's, and the weight w at the DPoser noise the same map gives back,
sigma_D^2 = s(t) mean_j c_j / mean_j var_j, alpha_D = sqrt(1 - sigma_D); E_p is multiplied by `scale`.
"""
import roma
import torch

from hp.evaluation.completion import KEEP
from hp.models.dposer import DPoser
from hp.models.rsgm import RSGM, exp_frame
from hp.models.score_completion import one_step_denoise, rsgm_denoise

T_MAX, T_MIN = 0.12, 0.08  # DPoser's truncated annealing on EHF


def dposer_time(step: int, total: int, t_max: float = T_MAX, t_min: float = T_MIN) -> float:
    """Their sample_continuous_time, strategy 3: t_min + (total - step - 1) / total (t_max - t_min)."""
    return t_min + (total - step - 1) / total * (t_max - t_min)


def subvp(t: torch.Tensor) -> tuple:
    """(alpha, std) of DPoser's sub-VP SDE (beta 0.1 ... 20): std = 1 - alpha^2."""
    log_alpha = -0.25 * t ** 2 * (20.0 - 0.1) - 0.5 * t * 0.1
    alpha = torch.exp(log_alpha)
    return alpha, 1 - alpha ** 2


def joints_of(model) -> list:
    """The body joints (0 ... 20) a model has: all 21, or our 19 without the toes."""
    if model.num_joints == 21:
        return list(range(21))
    if model.num_joints == len(KEEP):
        return list(KEEP)
    raise ValueError(f"a pose prior of {model.num_joints} joints: 21 or {len(KEEP)} expected.")


class NoPrior:
    def energy(self, body: torch.Tensor, step: int, total: int) -> torch.Tensor:
        return body.new_zeros(len(body))


class DPoserPrior:
    def __init__(self, model: DPoser, denoise_steps: int = 1):
        """denoise_steps > 1: the multi_denoise of their first version (branch dposer), deterministic DDIM steps from
        t down to t / 10, the result compared with u as it is (still at t / 10, as theirs)."""
        self.model, self.denoise_steps = model, denoise_steps
        self.coords = [3 * j + c for j in joints_of(model) for c in range(3)]

    @torch.no_grad()
    def _multi_denoise(self, u_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        model, x = self.model, u_t
        times = [t + (t / 10 - t) * k / self.denoise_steps for k in range(self.denoise_steps + 1)]
        for now, then in zip(times[:-1], times[1:]):
            a_now, s_now = model.marginal(now)
            a_then, s_then = model.marginal(then)
            eps = model.noise_prediction(x, now) * model.noise_d
            x = (a_then / a_now)[:, None] * (x - s_now[:, None] * eps) + s_then[:, None] * eps
        return x

    def energy(self, body: torch.Tensor, step: int, total: int) -> torch.Tensor:
        model = self.model
        t = torch.full((len(body),), dposer_time(step, total), device=body.device, dtype=body.dtype)
        u = (body[:, self.coords] - model.data_mean) / model.data_std
        alpha, std = model.marginal(t)
        u_t = alpha[:, None] * u + std[:, None] * model.noise_d * torch.randn_like(u)
        if self.denoise_steps == 1:
            u0 = one_step_denoise(model, u_t.detach(), t)
        else:
            u0 = self._multi_denoise(u_t.detach(), t)
        weight = 0.5 * torch.sqrt(1 + (alpha / std) ** 2)
        return weight * ((u - u0) ** 2).sum(-1)


class RSGMPrior:
    def __init__(self, model: RSGM, dposer_std: torch.Tensor, times: tuple = None, scale: float = 1.0):
        """dposer_std [63]: the std of the axis-angle coordinates in DPoser's normalizer (std_poses); times
        (t_hi, t_lo): our own schedule instead of DPoser's mapped one; scale: a factor of the energy."""
        self.model, self.times, self.scale = model, times, scale
        self.joints = joints_of(model)
        var = torch.as_tensor(dposer_std, dtype=torch.float64).reshape(21, 3).pow(2).mean(-1)
        self.var = var[self.joints]
        c = model.joint_scale
        self.mean_c = 1.0 if c is None else float(c.double().mean())

    def time(self, t_dposer: float) -> torch.Tensor:
        """Our time [1] (float64) for DPoser's time t_D."""
        std = subvp(torch.tensor(t_dposer, dtype=torch.float64))[1]
        s = std ** 2 * self.var.mean() / self.mean_c
        return self.model.t_of_s(s.reshape(1))

    def schedule(self, step: int, total: int) -> tuple:
        """(our time [1] float64, DPoser's alpha, DPoser's std) at step k of K."""
        if self.times is None:
            t_d = dposer_time(step, total)
            alpha, std = subvp(torch.tensor(t_d, dtype=torch.float64))
            return self.time(t_d), alpha, std
        t_hi, t_lo = self.times
        t = torch.tensor([dposer_time(step, total, t_hi, t_lo)], dtype=torch.float64)
        std = (self.model.s(t)[0] * self.mean_c / self.var.mean()).sqrt()
        return t, (1 - std).clamp_min(1e-12).sqrt(), std

    def energy(self, body: torch.Tensor, step: int, total: int) -> torch.Tensor:
        model, n = self.model, len(body)
        t, alpha, std = self.schedule(step, total)
        t64 = t.expand(n)
        x = roma.rotvec_to_rotmat(body.reshape(n, 21, 3)[:, self.joints])
        noise = model.tangent_noise(model.joint_s(t64)).to(x.device, x.dtype)
        x0 = rsgm_denoise(model, exp_frame(x.detach(), noise), t64.to(x.device, x.dtype))
        angle2 = roma.rotmat_to_rotvec(x.transpose(-1, -2) @ x0).pow(2).sum(-1)
        weight = self.scale * float(0.5 * torch.sqrt(1 + (alpha / std) ** 2))
        return weight * (angle2 / self.var.to(x.device, x.dtype)).sum(-1)
