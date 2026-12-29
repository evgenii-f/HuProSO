"""Annealed posterior fitting with SMC (hp.hmr.anneal, the setting chosen in mesh recovery) for motion denoising: every
frame of a chunk is fitted alone to its noisy 3D joints, and the frames then go through the pipeline that stands
(test_filter.py: Gaussian filter, the average of similar frames, filter). VALIDATION only.

Denoising has what mesh recovery lacks: the likelihood is known exactly. The root is the identity, betas are 0, and
the 22 joints y of a frame carry Gaussian noise of a known sigma (40 or 100 mm per coordinate). So the data step of
the anneal is the exact quadratic problem

    v* = argmin_v |J(x_t exp(v)) - y|^2 / (2 sigma^2) + (v - u)^T Sigma_t^-1 (v - u) / 2,

J the forward kinematics of SMPL-X (motion_denoising.Skeleton), u = s(t) score(x_t, t), Sigma_t the Tweedie covariance
s (I + s H) of hp.hmr.anneal.tweedie_precision; no robust loss, no weight to set. Everything else is hp.hmr.anneal
with the setting chosen there (explore/hmr/anneal_ehf.py, smc_t050): 100 EDM steps from uniform rotations, 3
Gauss-Newton steps per time step (turns of at most 1 rad, the best of the cuts 1, 1/2, 1/4, 0), 32 particles per frame
while sqrt(s) > sigma_data = 0.5 rad, weighted by the data step's objective and resampled (systematic, when the ESS is
below 16, and at the last exploring step, which keeps 8), fresh noise at temperature 0.5; below, the 8 refine with the
network's own noise (deterministic). The answer of a frame is the Karcher mean of its 8 particles; "one particle" is
the first of them. The toes (not in the 19 joints of the prior) move none of the 22 joints and stay at rest. The
frames are independent: the time enters only through the filter and the averaging afterwards.

This is the smoke (fixed before it, 2026-12-20): the first 10 of the 200 validation chunks (600 frames), 100 mm, model
fact_RDW s10. It checks that the anneal runs, that its raw frames are in the range of SDS's raw frames (the tuned
weights without the filter, smooth_edge.py: 35.6 mm MPJPE on 200 chunks), and how long it takes. Nothing is chosen
from it. The full validation (200 chunks, 40 and 100 mm) comes next if the smoke works; its rule: the anneal with
the pipeline must beat the pipeline that stands by more than 0.3 mm of MPJPE or 0.5 mm of MPVPE at either level.

Result of the smoke, per frame (2026-12-20, the first chunk only, before the 10): raw 67.07 mm MPJPE against 35.0 for
SDS, 29.46 against 23.79 with the pipeline. A frame alone has 66 noisy coordinates for 57 angles: SDS sees the chunk
through its temporal term, the per-frame anneal does not.

--temporal velocity (added 2026-12-20, after that smoke): the chunk is one problem. Its data step adds
sum_f |J(x_{f+1}) - J(x_f)|^2_W / 2 over the 59 pairs of frames, W = diag(1 / sigma_v^2) per joint, sigma_v the RMS
per coordinate of the frame-to-frame displacement of the true joints in the 200 validation chunks (2-24 mm; the
pelvis, the hips and spine1 do not move and get no term). The Gauss-Newton system is then block-tridiagonal (60 blocks
of 57 x 57 per particle, solved by block elimination, `thomas`); the line search and the SMC weights take the
objective of the whole chunk, so a particle is a trajectory of 60 frames, resampled as a whole (32 explore, 8
refine per chunk, as before). One setting, not tuned; same rule.

Diagnostics on the first chunk at 100 mm (2026-12-20; MPJPE / MPVPE, mm, raw and with the pipeline; SDS 34.95 / 50.12
and 23.79 / 41.94):
    velocity, no prior (data, term and kinematics alone, --no-prior)   49.39 / 68.63   49.20 / 67.03
    velocity, anneal                                                    49.34 / 68.77   49.44 / 66.80
    acceleration, no prior                                              28.59 / 50.98   26.67 / 47.41
    acceleration, anneal                                                25.96 / 44.67   25.07 / 42.25
The velocity term smooths far more than the true motion (its term at the fit 260 against 1625 at the truth) and the
prior then changes nothing; the acceleration term (--temporal acceleration: J_{f+1} - 2 J_f + J_{f-1}, sigma per joint
from the same 200 chunks, 2-8 mm; pentadiagonal, solved as block-tridiagonal in pairs of frames) fits the motion, and
the prior adds 2.6 mm. The trajectories degenerate in the SMC: one ancestor for the 8 at the end. The per-frame smoke
on 10 chunks: 67.46 / 108.65 raw, 30.90 / 52.58 with the pipeline, against SDS 37.08 / 51.19 and 28.52 / 46.94.

Next, the full validation (fixed before it): --temporal acceleration, 200 chunks, 100 and 40 mm, one setting. Beside
the pipeline that stands, "+ similar frames" (the averaging alone, matches on the anneal's own joints, no filter), as
the anneal's output is already smooth. Rule: the better of the two variants must beat the pipeline that stands (SDS
with filter, similar frames, filter) by more than 0.3 mm of MPJPE or 0.5 mm of MPVPE at either level to become a test
row; otherwise reported as measured. A run that stops resumes from valid_<mm>mm.partial.pt.

The full validation (workstation1, 2026-12-21/22, smc_accel): the rule fails, the anneal with similar frames is +0.89
[+0.50, +1.30] mm of MPJPE at 40 mm and +2.81 [+2.05, +3.62] at 100 mm behind the pipeline that stands. Without any
filter it is the best row on the first 100 chunks: 16.20 / 29.51 mm MPJPE at 40 / 100 mm against RSGM "ours" (SDS of
11-21) 18.57 / 30.79, DPoser 19.19 / 32.23 and PoseD-Flow 19.83 / 31.73. The 32 exploring particles meet within
2-3 mm by the 10th of 26 exploring steps (failures.py), so the SMC may add little.

Particle grid (--particles K, --explore E; fixed before it): (E, K) = (1, 1), (8, 1), (16, 1) against (32, 8) above,
same 200 chunks, 40 and 100 mm, raw anneal without filter. Rule: the cheapest setting whose paired MPJPE is within
0.3 mm of (32, 8) at both levels is taken; otherwise (32, 8) stays and K = 2, 4 may follow.

Run from the root (Mac, MPS; the 57 x 57 linear algebra in float64 on the CPU, on the GPU under CUDA; --temporal velocity | acceleration):
    PYTHONPATH=src python explore/evaluation/denoising_smc/anneal_denoise.py --chunks 10 --levels 100 \\
        --device mps --out ~/data/experiments/denoising/smc_smoke
"""
import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

import roma
import torch
from torch.func import vmap

ROOT = Path(__file__).resolve().parents[1] / "denoising_weights"
sys.path.insert(0, str(ROOT))
from filter_probes import H, filtered, nonlocal_average  # noqa: E402
from test_filter import ROWS, load  # noqa: E402

from hp.evaluation.denoising import Body, gt_joints, metrics, noisy_joints, sequences  # noqa: E402
from hp.evaluation.denoising_results import paired  # noqa: E402
from hp.hmr.anneal import (LINE, AnnealSettings, anneal_times, exp_frame, score_jacobian, systematic,  # noqa: E402
                           tweedie_precision)
from hp.hmr.priors import joints_of  # noqa: E402
from hp.models.inpainting import _igso3_noise  # noqa: E402
from hp.models.io import load_model  # noqa: E402

PRIOR = Path("~/data/experiments/factorial/rsgm_posedflow_fact_RDW_s10/run_0001").expanduser()
# the cuts of a Gauss-Newton step with a temporal term: the stiff acceleration term stalls with LINE (1, 1/2, 1/4) on a
# chunk even without the prior (a dense solve stalls the same way), so the cuts go down to 1/64
LINE_TEMPORAL = tuple(0.5 ** k for k in range(7))
CHOSEN = AnnealSettings(particles=8, explore_particles=32, smc=True, temperature=0.5)  # smc_t050 of mesh recovery


def karcher(r: torch.Tensor, iters: int = 5) -> torch.Tensor:
    """The geodesic mean over the first axis of rotations r [K, ..., 3, 3], started at the chordal mean."""
    m = roma.special_procrustes(r.sum(0))
    for _ in range(iters):
        m = m @ roma.rotvec_to_rotmat(roma.rotmat_to_rotvec(m.transpose(-1, -2)[None] @ r).mean(0))
    return m


COEF = {1: (-1.0, 1.0), 2: (1.0, -2.0, 1.0)}  # the differences of order 1 (velocity) and 2 (acceleration)


def velocity_precision(gt_joints_valid: torch.Tensor, floor_mm: float = 0.5, order: int = 1) -> torch.Tensor:
    """1 / sigma^2 [22] (1/m^2) per joint of the difference of the given order of the true joints [S, T, 22, 3] (RMS
    per coordinate); joints that do not move (the pelvis, the hips and spine1 with the root fixed) get 0."""
    d = gt_joints_valid
    for _ in range(order):
        d = d[:, 1:] - d[:, :-1]
    rms = d.pow(2).mean((0, 1, 3)).sqrt().double()
    return torch.where(rms > floor_mm / 1000, 1 / rms.clamp_min(1e-9) ** 2, torch.zeros_like(rms))


def thomas(diag: torch.Tensor, upper: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
    """Solve the block-tridiagonal systems with the symmetric blocks diag [..., T, d, d], upper [..., T - 1, d, d]
    (block (f, f + 1); block (f + 1, f) is its transpose) and rhs [..., T, d] (float64)."""
    steps = diag.shape[-3]
    c, r = [], []
    for f in range(steps):
        a, b = diag[..., f, :, :], rhs[..., f, :]
        if f:
            low = upper[..., f - 1, :, :].transpose(-1, -2)
            a = a - low @ c[-1]
            b = b - (low @ r[-1][..., None])[..., 0]
        if f < steps - 1:
            solved = torch.linalg.solve(a, torch.cat([upper[..., f, :, :], b[..., None]], -1))
            c.append(solved[..., :-1])
            r.append(solved[..., -1])
        else:
            r.append(torch.linalg.solve(a, b[..., None])[..., 0])
    out = [r[-1]]
    for f in range(steps - 2, -1, -1):
        out.append(r[f] - (c[f] @ out[-1][..., None])[..., 0])
    return torch.stack(out[::-1], -2)


def anneal_chunks(model, skeleton, y: torch.Tensor, sigma: float, inv_var=None, s: AnnealSettings = CHOSEN,
                  stats=None, order: int = 1, prior: bool = True, damping: float = 0.1, iters: int = 100,
                  trace=None, start=None, polish: int = 0, polish_floor: float = 1.0,
                  polish_level: float = 0.1, polish_turn: float = 0.1, init=None, sds_window=None,
                  sds_weight: float = 1.0, prior_scale: float = 1.0):
    """The K particles [K, G * T, J, 3, 3] (on the model's joints) of G groups of T frames with noisy joints
    y [G, T, 22, 3] (m). inv_var [22] (1/m^2): the velocity term sum_f |J_{f+1} - J_f|^2_W / 2 joins the data step
    and a particle is a whole group (its frames are weighted and resampled together); None: no coupling (give T = 1
    to have every frame a group of its own, the per-frame anneal). order 2: the term is on the accelerations
    J_{f+1} - 2 J_f + J_{f-1} instead (inv_var then of those). prior False: no network and no anneal, a diagnostic:
    `iters` damped Gauss-Newton passes (Levenberg, damping I / rad^2 about the current pose) from the rest pose, the
    fit of the data and the temporal term alone through the kinematics; one particle comes back. trace: a list that
    gets, per step, sqrt(s), whether refining, x0_tilde of every row [n, J, 3, 3] (before any resampling), the
    objective per particle and group, and while exploring the ancestors picked [P', G]. polish: after the anneal,
    that many Newton steps on the anneal's objective data + temporal term - log p_t at the last time t of the
    anneal (see polish_steps); start
    [K, G * T, J, 3, 3]: particles to polish instead of annealing. init [G * T, J, 3, 3]: the start of the anneal
    with s.start_at (rad of sqrt(s)): init times IGSO(3) noise of s(t) at that time, instead of uniform rotations at
    t = 1. sds_window (t_hi, t_lo): no anneal but score distillation with this solver (ablation.py), from init:
    s.steps steps, t from t_hi down to t_lo (DPoser's linear schedule); each step draws x_t = x exp(noise of s(t)),
    takes the Tweedie mean x0_hat of x_t and makes the Gauss-Newton data step about x with the prior term
    sds_weight |log(x^T x0_hat) - v|^2 / (2 s(t)) (at 1, the Tweedie precision with H = 0); one particle.
    prior_scale c: the anneal's data step weighs the prior term c (v - u)^T precision (v - u) / 2 (prior_scale.py:
    the frames of a chunk are not independent draws of the prior); 1 is the Tweedie precision as it is."""
    device, dtype = model.device, model.dtype
    # the float64 algebra (precision, Gauss-Newton, weights) on the GPU under CUDA; MPS has no float64: the CPU
    work = device if torch.device(device).type == "cuda" else torch.device("cpu")

    def f64(z):
        return z.to(work).double()  # moved first: MPS cannot cast to float64

    own = joints_of(model)
    rest = [j for j in range(21) if j not in own]
    place = torch.tensor([(own + rest).index(j) for j in range(21)], device=device)
    toes = torch.eye(3, device=device, dtype=dtype).expand(1, len(rest), 3, 3)
    groups, steps_t = y.shape[:2]
    dp, frames = 3 * len(own), groups * steps_t
    explorers = s.explore_particles or s.particles
    w = None if inv_var is None else f64(inv_var).repeat_interleave(3)  # [66]
    coef = COEF[order]

    def residual(v, x, target):  # one row: v [dp], x [J, 3, 3], target [22, 3] -> [66]
        pose = torch.cat([exp_frame(x[None], v.reshape(1, -1, 3)), toes], 1)[:, place]
        return (skeleton(pose)[0] - target).reshape(-1)

    parents = skeleton.parents
    below = []  # the joints whose position moves with the rotation of joint j (its proper descendants)
    for j in range(22):
        out = []
        for i in range(22):
            a = parents[i]
            while a >= 0 and a != j:
                a = parents[a]
            if a == j:
                out.append(i)
        below.append(out)

    def hat(u):  # [..., 3] -> [..., 3, 3]
        z = torch.zeros_like(u[..., 0])
        return torch.stack([torch.stack([z, -u[..., 2], u[..., 1]], -1),
                            torch.stack([u[..., 2], z, -u[..., 0]], -1),
                            torch.stack([-u[..., 1], u[..., 0], z], -1)], -2)

    def kinematics(v, x, target):
        """The residual e [n, 66] of the rows and its Jacobian [n, 66, dp] in v, in closed form (what
        vmap(jacfwd(residual)) gives, at a fraction of its cost): with the rotation x_j exp(hat(v_j)) of joint j, its
        world frame F_j and position p_j, d p_i / d v_j = -hat(p_i - p_j) F_j J_r(v_j) for every joint i below j,
        J_r the right Jacobian of SO(3)."""
        n = len(v)
        vv = v.reshape(n, -1, 3)
        pose = torch.cat([exp_frame(x, vv), toes.expand(n, -1, -1, -1)], 1)[:, place]
        rest_joints = skeleton.rest.to(v.dtype)
        frames = [torch.eye(3, dtype=v.dtype, device=v.device).expand(n, 3, 3)]
        positions = [rest_joints[0].expand(n, 3)]
        for j in range(1, 22):
            p = parents[j]
            positions.append(positions[p] + (frames[p] @ (rest_joints[j] - rest_joints[p])[:, None])[..., 0])
            frames.append(frames[p] @ pose[:, j - 1])
        joints = torch.stack(positions, 1)
        t2 = (vv * vv).sum(-1)[..., None, None]
        small = t2 < 1e-6
        safe = torch.where(small, torch.ones_like(t2), t2)
        t = safe.sqrt()
        b = torch.where(small, 0.5 - t2 / 24, (1 - torch.cos(t)) / safe)
        c = torch.where(small, 1 / 6 - t2 / 120, (t - torch.sin(t)) / (safe * t))
        h = hat(vv)
        right = torch.eye(3, dtype=v.dtype, device=v.device) - b * h + c * (h @ h)  # [n, J, 3, 3]
        jac = torch.zeros(n, 22, 3, len(own), 3, dtype=v.dtype, device=v.device)
        for a, k in enumerate(own):
            j = k + 1  # the SMPL index of body joint k
            if below[j]:
                arm = joints[:, below[j]] - joints[:, j:j + 1]
                jac[:, below[j], :, a, :] = -hat(arm) @ (frames[j] @ right[:, a])[:, None]
        return jac.reshape(n, 66, dp), (joints - target).reshape(n, 66)

    def gauss_newton(x, u, precision, target, particles, v0=None, max_turn=None):
        """v* [n, dp] and the objective of each group [particles, G] (float64, on `work`) at it; precision
        [n, dp, dp] float64 on `work`. Rows particle-major: p * frames + g * T + f. v0: the start (default u);
        max_turn: rad per step (default the settings')."""
        n = len(x)
        shape = (particles, groups, steps_t)
        y64 = f64(target).reshape(*shape, 66)
        prec = precision.reshape(*shape, dp, dp)
        v = (u if v0 is None else v0).clone()
        turn = s.max_turn if max_turn is None else max_turn

        def diff(joints):  # [P, G, T, 66] -> the differences [P, G, T - order, 66]
            return sum(c * joints[:, :, i:steps_t - order + i] for i, c in enumerate(coef))

        def total(vv, e):
            e = f64(e).reshape(*shape, 66)
            dv = f64(vv - u).reshape(*shape, dp, 1)
            f = e.pow(2).sum(-1) / (2 * sigma ** 2) + 0.5 * (dv.transpose(-1, -2) @ prec @ dv)[..., 0, 0]
            f = f.sum(-1)
            if w is not None:
                f = f + 0.5 * (diff(e + y64).pow(2) * w).sum((-1, -2))
            return f

        best = None
        for _ in range(s.gn_iters):
            jac, e = kinematics(v, x, target)
            jac, e64 = f64(jac).reshape(*shape, 66, dp), f64(e).reshape(*shape, 66)
            jt = jac.transpose(-1, -2)
            grad = (jt @ e64[..., None])[..., 0] / sigma ** 2
            grad = grad + (prec @ f64(v - u).reshape(*shape, dp, 1))[..., 0]
            diag = jt @ jac / sigma ** 2 + prec
            if w is not None and steps_t > order:
                r = diff(e64 + y64)  # [P, G, T - order, 66]
                pairs = steps_t - order
                pull = torch.zeros_like(e64)
                for i, c in enumerate(coef):
                    pull[:, :, i:i + pairs] += c * w * r
                grad = grad + (jt @ pull[..., None])[..., 0]
                frame = torch.arange(steps_t, device=work)

                def factor(delta):  # sum_a c_a c_{a + delta} over the terms g = f - a that exist, per frame f
                    out = torch.zeros(steps_t - delta, dtype=torch.float64, device=work)
                    for a in range(len(coef) - delta):
                        g = frame[:steps_t - delta] - a
                        out += coef[a] * coef[a + delta] * ((g >= 0) & (g < pairs)).double()
                    return out[:, None, None]

                diag = diag + factor(0) * (jt @ (jac * w[:, None]))
                bands = [factor(delta) * (jt[:, :, :-delta] @ (jac[:, :, delta:] * w[:, None]))
                         for delta in range(1, order + 1)]
                if order == 1:
                    step = -thomas(diag, bands[0], grad)
                else:  # pentadiagonal: pairs of frames as blocks of 2 dp, then block-tridiagonal
                    if steps_t % 2:
                        raise ValueError("order 2 needs an even number of frames.")
                    half = steps_t // 2
                    big = torch.zeros(*shape[:2], half, 2 * dp, 2 * dp, dtype=torch.float64, device=work)
                    big[..., :dp, :dp], big[..., dp:, dp:] = diag[:, :, 0::2], diag[:, :, 1::2]
                    big[..., :dp, dp:] = bands[0][:, :, 0::2]
                    big[..., dp:, :dp] = bands[0][:, :, 0::2].transpose(-1, -2)
                    up = torch.zeros(*shape[:2], half - 1, 2 * dp, 2 * dp, dtype=torch.float64, device=work)
                    up[..., :dp, :dp] = bands[1][:, :, 0::2]
                    up[..., dp:, :dp] = bands[0][:, :, 1::2][:, :, :half - 1]
                    up[..., dp:, dp:] = bands[1][:, :, 1::2]
                    step = -thomas(big, up, grad.reshape(*shape[:2], half, 2 * dp)).reshape(*shape, dp)
            else:
                step = -torch.linalg.solve(diag, grad[..., None])[..., 0]
            step = step.reshape(n, dp)
            biggest = step.reshape(n, -1, 3).norm(dim=-1).max(1).values
            step = (step * (turn / biggest.clamp_min(1e-12)).clamp(max=1.0)[:, None]).to(device, dtype)
            best = total(v, e)
            share = torch.zeros(particles, groups, dtype=torch.float64, device=work)
            cuts = LINE if w is None else LINE_TEMPORAL
            # all cuts through the kinematics in one call (the same numbers as one call per cut, fewer launches)
            tries = torch.stack([v + a * step for a in cuts])  # [cuts, n, dp]
            errors = vmap(residual)(tries.reshape(-1, dp), x.repeat(len(cuts), 1, 1, 1),
                                    target.repeat(len(cuts), 1, 1)).reshape(len(cuts), n, -1)
            for a, vv, ee in zip(cuts, tries, errors):
                f = total(vv, ee)
                share = torch.where(f < best, a, share)
                best = torch.minimum(f, best)
            per_row = share[:, :, None].expand(*shape).reshape(n)
            v = v + per_row.to(device, dtype)[:, None] * step
        return v, best

    if not prior:
        x = torch.eye(3, device=device, dtype=dtype).expand(frames, len(own), 3, 3).contiguous()
        target = y.reshape(frames, 22, 3).to(device, dtype)
        damp = torch.eye(dp, dtype=torch.float64, device=work).expand(frames, dp, dp) * damping
        zero = torch.zeros(frames, dp, device=device, dtype=dtype)
        for _ in range(iters):
            v, _ = gauss_newton(x, zero, damp, target, 1)
            x = exp_frame(x, v.reshape(frames, -1, 3))
        if stats is not None:
            fit = vmap(residual)(zero, x, target)
            stats.setdefault("fit_rms_mm", []).append(float(fit.reshape(frames, 22, 3).norm(dim=-1).mean()) * 1000)
        return x.reshape(1, frames, len(own), 3, 3)

    def finite_score(x, t):
        """The score [n, J, 3] at x and its Jacobian [n, dp, dp] (float64, on `work`)."""
        field, jac = score_jacobian(model, x, t)
        jac = f64(jac)
        # a row whose score or Jacobian is not finite (seen once on MPS, test 40 mm, 2026-12-23: eigh failed) gets
        # score 0 and Jacobian 0 (the precision then 1 / s, the data step alone); counted in stats
        bad = ~(torch.isfinite(jac).all((-1, -2)) & torch.isfinite(field).flatten(1).all(1).to(work))
        if bool(bad.any()):
            jac[bad] = 0.0
            field = torch.where(bad.to(device)[:, None, None], torch.zeros_like(field), field)
            if stats is not None:
                stats["nonfinite_rows"] = stats.get("nonfinite_rows", 0) + int(bad.sum())
        return field, jac

    def prior_step(x, t, s_t):
        """The score [n, J, 3] at x and the Tweedie precision [n, dp, dp] (float64, on `work`)."""
        field, jac = finite_score(x, t)
        try:
            precision = tweedie_precision(jac, s_t, s.floor)[0]
        except torch.linalg.LinAlgError:  # finite but eigh failed: once more with the Jacobian rounded to float32
            precision = tweedie_precision(jac.float().double(), s_t, s.floor)[0]
            if stats is not None:
                stats["eigh_retries"] = stats.get("eigh_retries", 0) + 1
        return field, precision

    times = anneal_times(model, s.steps, s.schedule, s.start_at)
    levels = [float(model.s(t)) for t in times]

    def polish_steps(x0, target, particles):
        """Gauss-Newton steps on S = data + temporal term - log p, as explore/hmr/anneal_polish.py (HMR session,
        2026-12-23): -log p by its quadratic model at x0 from the score and its Jacobian at the noise level
        sqrt(s) = polish_level (rad), the curvature -sym(d score) with its eigenvalues clipped from below at
        polish_floor (rad^-2); each step from v = 0, cut to polish_turn rad per joint, then the line search.
        Not the Tweedie precision (at least 1 / s, so each step is about s * score: 0.007 deg per step at the last
        time, smoke 2026-12-23), and not the last time itself: sqrt(s) = 0.0007 rad there, the curvature has
        eigenvalues down to -4000 and the steps blew up (smoke, floor 1). u = curvature^-1 score, so the step's
        prior gradient at v = 0 is -score."""
        n = len(x0)
        grid = torch.linspace(float(model.eps), 1.0, 200001, dtype=torch.float64)
        t = grid[(model.s(grid).sqrt() - polish_level).abs().argmin()].to(device, dtype).expand(n)
        turns = []
        for i in range(polish):
            field, jac = finite_score(x0, t)
            values, vectors = torch.linalg.eigh(-0.5 * (jac + jac.transpose(-1, -2)))
            values = values.clamp(min=polish_floor)
            precision = (vectors * values[..., None, :]) @ vectors.transpose(-1, -2)
            g = f64(field).reshape(n, dp, 1)
            u = (vectors @ ((vectors.transpose(-1, -2) @ g) / values[..., None]))[..., 0]
            v, _ = gauss_newton(x0, u.to(device, dtype), precision, target, particles,
                                v0=torch.zeros(n, dp, device=device, dtype=dtype), max_turn=polish_turn)
            x0 = exp_frame(x0, v.reshape(n, -1, 3))
            turns.append(float(v.reshape(n, -1, 3).norm(dim=-1).mean()) * 57.29578)  # mean turn, deg
        if stats is not None:
            stats.setdefault("polish_deg", []).append(turns)
        return x0

    if sds_window is not None:
        x = init.reshape(frames, len(own), 3, 3).to(device, dtype)
        target = y.reshape(frames, 22, 3).to(device, dtype)
        t_hi, t_lo = sds_window
        for i in range(s.steps):
            tt = t_lo + (s.steps - i - 1) / s.steps * (t_hi - t_lo)
            t64 = torch.tensor(tt, dtype=torch.float64)
            s_t = float(model.s(t64))
            x_t = exp_frame(x, _igso3_noise(model, s_t, (frames, len(own))).to(dtype))
            with torch.no_grad():
                field = model.score(x_t, t64.to(device, dtype).expand(frames))
            x0_hat = exp_frame(x_t, s_t * field)
            u = roma.rotmat_to_rotvec(x.transpose(-1, -2) @ x0_hat).reshape(frames, dp)
            precision = torch.eye(dp, dtype=torch.float64, device=work).expand(frames, dp, dp) * (sds_weight / s_t)
            v, _ = gauss_newton(x, u, precision, target, 1, v0=torch.zeros_like(u))
            x = exp_frame(x, v.reshape(frames, -1, 3))
        if stats is not None:
            fit = vmap(residual)(torch.zeros(frames, dp, device=device, dtype=dtype), x, target)
            stats.setdefault("fit_rms_mm", []).append(float(fit.reshape(frames, 22, 3).norm(dim=-1).mean()) * 1000)
        return x.reshape(1, frames, len(own), 3, 3)
    if start is not None:
        particles = len(start)
        x0 = start.reshape(-1, len(own), 3, 3).to(device, dtype)
        target = y.reshape(frames, 22, 3).to(device, dtype).repeat(particles, 1, 1)
        x0 = polish_steps(x0, target, particles)
        if stats is not None:
            fit = vmap(residual)(torch.zeros(len(x0), dp, device=device, dtype=dtype), x0, target)
            stats.setdefault("fit_rms_mm", []).append(float(fit.reshape(len(x0), 22, 3).norm(dim=-1).mean()) * 1000)
        return x0.reshape(particles, frames, len(own), 3, 3)
    until = s.explore_until if s.explore_until is not None else s.sigma_data
    exploring = sum(level ** 0.5 > until for level in levels[:-1])
    particles = explorers
    n = particles * frames
    target = y.reshape(frames, 22, 3).to(device, dtype).repeat(explorers, 1, 1)
    if init is None:
        x = roma.random_rotmat(n * len(own), device=device, dtype=dtype).reshape(n, len(own), 3, 3)
    else:  # the start pose times IGSO(3) noise of s at the first time (s.start_at)
        x = exp_frame(init.reshape(frames, len(own), 3, 3).to(device, dtype).repeat(explorers, 1, 1, 1),
                      _igso3_noise(model, levels[0], (n, len(own))).to(dtype))
    log_weight = torch.zeros(explorers, groups, dtype=torch.float64, device=work)
    potential = torch.zeros_like(log_weight)
    resampled = 0
    offsets = (torch.arange(groups, device=work)[:, None] * steps_t
               + torch.arange(steps_t, device=work)[None]).reshape(1, groups, steps_t)
    for step, (t64, s_t, s_next) in enumerate(zip(times[:-1], levels[:-1], levels[1:])):
        t = t64.to(device, dtype).expand(n)
        refine = step >= exploring
        field, precision = prior_step(x, t, s_t)
        if prior_scale != 1.0:
            precision = prior_scale * precision
        u = (s_t * field).reshape(n, dp)
        v, objective = gauss_newton(x, u, precision, target, particles)
        x0_hat, x0 = exp_frame(x, u.reshape(n, -1, 3)), exp_frame(x, v.reshape(n, -1, 3))
        if trace is not None:
            trace.append(dict(sqrt_s=s_t ** 0.5, refine=refine, x0=x0.cpu(), objective=objective.cpu()))
        if s.smc and not refine:
            now = objective
            log_weight, potential = log_weight + s.weight_power * (potential - now), now
            ess = 1 / torch.softmax(log_weight, 0).pow(2).sum(0)
            last = step == exploring - 1
            picked = torch.arange(explorers, device=work)[:, None].expand(explorers, groups)
            if last:
                picked = systematic(log_weight, s.particles)
            else:
                low = ess < explorers / 2
                resampled += int(low.sum())
                picked = torch.where(low, systematic(log_weight, explorers), picked)
                log_weight = torch.where(low, torch.zeros_like(log_weight), log_weight)
                potential = potential.gather(0, picked)
            if trace is not None:
                trace[-1]["picked"] = picked.cpu()
            rows = (picked[:, :, None] * frames + offsets).reshape(-1).to(device)
            x0, x0_hat, x = x0[rows], x0_hat[rows], x[rows]
            if last:
                if stats is not None:
                    stats.setdefault("ancestors_at_last_explore", []).append(float(
                        torch.tensor([len(picked[:, g].unique()) for g in range(groups)]).double().mean()))
                particles = s.particles
                n = particles * frames
                target = target[:n]
        if refine:
            noise = roma.rotmat_to_rotvec(x0_hat.transpose(-1, -2) @ x)
            x = exp_frame(x0, (s_next / s_t) ** 0.5 * noise)
        else:
            noise = _igso3_noise(model, s.temperature ** 2 * s_next, (n, len(own))).to(dtype)
            x = exp_frame(x0, noise)
    if stats is not None:
        stats["resampled_group_steps"] = stats.get("resampled_group_steps", 0) + resampled
        stats["exploring_steps"] = exploring
        fit = vmap(residual)(torch.zeros(n, dp, device=device, dtype=dtype), x0, target)
        stats.setdefault("fit_rms_mm", []).append(float(fit.reshape(n, 22, 3).norm(dim=-1).mean()) * 1000)
    if polish:
        x0 = polish_steps(x0, target, particles)
    return x0.reshape(s.particles, frames, len(own), 3, 3)


def to_body(r: torch.Tensor, own) -> torch.Tensor:
    """[..., J, 3, 3] on the model's joints -> [..., 21, 3, 3], the others at rest."""
    out = torch.eye(3, dtype=r.dtype).expand(*r.shape[:-3], 21, 3, 3).clone()
    out[..., own, :, :] = r
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--chunks", type=int, default=10)
    parser.add_argument("--levels", type=int, nargs="+", default=[100])
    parser.add_argument("--temporal", choices=["none", "velocity", "acceleration"], default="none",
                        help="none: every frame alone; velocity, acceleration: the chunk together with that term")
    parser.add_argument("--no-prior", action="store_true", help="diagnostic: fit data and temporal term alone")
    parser.add_argument("--frames-per-batch", type=int, default=25, help="per frame: frames per batch")
    parser.add_argument("--chunks-per-batch", type=int, default=1, help="temporal: chunks per batch")
    parser.add_argument("--particles", type=int, default=CHOSEN.particles, help="particles K after exploring")
    parser.add_argument("--explore", type=int, default=CHOSEN.explore_particles, help="exploring particles E")
    parser.add_argument("--split", choices=["valid", "test"], default="valid",
                        help="test: the 190 HumanEva chunks, once per row (W still from validation)")
    parser.add_argument("--model", type=Path, default=PRIOR, help="the prior's run folder (default fact_RDW s10)")
    parser.add_argument("--scale", type=float, default=1.0, help="factor on the temporal weights W")
    parser.add_argument("--polish", type=int, default=0, help="Newton steps on S at the last time after the anneal")
    parser.add_argument("--polish-floor", type=float, default=1.0, help="lowest prior curvature (rad^-2) in --polish")
    parser.add_argument("--polish-level", type=float, default=0.1, help="sqrt(s) (rad) of the score in --polish")
    parser.add_argument("--polish-turn", type=float, default=0.1, help="largest turn (rad) per --polish step")
    parser.add_argument("--start", type=Path, default=None,
                        help="a run folder whose particles are polished instead of annealed (needs --polish)")
    parser.add_argument("--weights", default="weights", help="weights file of --model (kx123: weights_ema)")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--oracle-t", type=float, default=None,
                        help="band diagnostic (explore/evaluation/band_oracle): start at the first time <= T of the "
                             "full anneal's grid from the true rotations noised to it, and run the grid's steps below")
    parser.add_argument("--floor", type=float, default=CHOSEN.floor,
                        help="the lowest eigenvalue of I + s H in the Tweedie step (band_oracle/calibration.py)")
    parser.add_argument("--score-scale", default=None,
                        help="a curve of band_oracle/score_scale.py: the prior's score times a(t)")
    parser.add_argument("--prior-scale", type=float, default=1.0,
                        help="factor c on the Tweedie precision in the anneal's data step (prior_scale.py)")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    order = 2 if args.temporal == "acceleration" else 1
    if not 1 <= args.particles <= args.explore:
        raise SystemExit("need 1 <= --particles <= --explore")
    settings = dataclasses.replace(CHOSEN, particles=args.particles, explore_particles=args.explore, floor=args.floor)
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    gt, names = sequences(args.split, n_valid=200)
    gt, names = gt[:args.chunks], names[:args.chunks]
    body = Body(device="cpu")
    model = load_model(args.model.expanduser(), device=args.device, weights=args.weights)
    own = joints_of(model)
    if args.score_scale is not None:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "band_oracle"))
        import score_scale
        score_scale.apply(model, args.score_scale, sys.modules[__name__])
    t_grid = None
    if args.oracle_t is not None:
        if args.start is not None or args.no_prior:
            raise SystemExit("--oracle-t takes neither --start nor --no-prior")
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "band_oracle"))
        from common import tail_settings
        settings, t_grid = tail_settings(model, settings, args.oracle_t)
        print(f"oracle start at t {t_grid:.4f} (sqrt(s) {settings.start_at:.3f} rad), {settings.steps} steps, "
              f"smc {settings.smc}", flush=True)
    skeleton = body.skeleton.to(args.device)
    report = {}
    for mm in args.levels:
        torch.manual_seed(args.seed)
        noisy = noisy_joints(gt_joints(gt, body), mm / 1000)
        flat = noisy.flatten(0, 1)
        inv_var = None
        if args.temporal != "none":  # from the true joints of all 200 validation chunks (validation chooses)
            all_gt, _ = sequences("valid", n_valid=200)
            inv_var = velocity_precision(gt_joints(all_gt, body), order=order) * args.scale
            if args.chunks_per_batch < 1:
                raise SystemExit("--chunks-per-batch must be at least 1")
            groups = noisy  # [S, T, 22, 3]
            per_batch = args.chunks_per_batch
        else:
            groups = flat[:, None]  # [S T, 1, 22, 3]
            per_batch = args.frames_per_batch
        file, partial = out / f"{args.split}_{mm}mm.pt", out / f"{args.split}_{mm}mm.partial.pt"
        what = dict(temporal=args.temporal, no_prior=args.no_prior, names=names)
        if (args.particles, args.explore) != (CHOSEN.particles, CHOSEN.explore_particles):
            what.update(n_particles=args.particles, n_explore=args.explore)  # the default (32, 8) has no such keys
        if args.model.expanduser() != PRIOR or args.weights != "weights":
            what.update(model=str(args.model.expanduser()), weights=args.weights)  # the default has no such keys
        if args.scale != 1.0:
            what.update(scale=args.scale)
        if args.floor != CHOSEN.floor:
            what.update(floor=args.floor)
        if args.score_scale is not None:
            what.update(score_scale=args.score_scale)
        if args.prior_scale != 1.0:
            what.update(prior_scale=args.prior_scale)
        if args.oracle_t is not None:
            what.update(oracle_t=args.oracle_t, t_grid=t_grid)
        polished = None
        if args.polish:
            what.update(polish=args.polish, polish_floor=args.polish_floor, polish_level=args.polish_level,
                        polish_turn=args.polish_turn, start=None if args.start is None else str(args.start.expanduser()))
        if args.start is not None:
            if not args.polish or args.temporal == "none":
                raise SystemExit("--start needs --polish and a temporal term")
            polished = torch.load(args.start.expanduser() / f"{args.split}_{mm}mm.pt", weights_only=True)["particles"]
            if polished.shape[1] < len(flat):
                raise SystemExit(f"{args.start}: fewer frames than asked")
        stats = {}
        if file.is_file():
            saved = torch.load(file, weights_only=True)
            if any(saved.get(key) != value for key, value in what.items()):
                raise SystemExit(f"{file} was made with other settings or chunks")
            particles, seconds, stats = saved["particles"], saved["seconds"], saved["stats"]
        else:
            parts, done_groups, before = [], 0, 0.0
            if partial.is_file():  # resume after a stop: the batches already done (the random stream differs)
                saved = torch.load(partial, weights_only=True)
                if any(saved.get(key) != value for key, value in what.items()):
                    raise SystemExit(f"{partial} was made with other settings or chunks")
                parts, done_groups, before, stats = [saved["particles"]], saved["groups"], saved["seconds"], saved["stats"]
                print(f"  {mm} mm: resumed after {done_groups} groups", flush=True)
            start, seconds = time.time(), before
            for lo in range(done_groups, len(groups), per_batch):
                frames_per = gt.shape[1]
                first = None if polished is None else polished[:, lo * frames_per:(lo + per_batch) * frames_per]
                truth = None
                if args.oracle_t is not None:  # the true rotations of the batch's frames, on the model's joints
                    whole = gt if args.temporal != "none" else gt.flatten(0, 1)[:, None]
                    truth = whole[lo:lo + per_batch][..., own, :, :].flatten(0, 1)
                parts.append(anneal_chunks(model, skeleton, groups[lo:lo + per_batch], mm / 1000, inv_var,
                                           s=settings, stats=stats, order=order, prior=not args.no_prior,
                                           start=first, polish=args.polish,
                                           polish_floor=args.polish_floor, polish_level=args.polish_level,
                                           polish_turn=args.polish_turn, init=truth,
                                           prior_scale=args.prior_scale).cpu())
                done_groups = min(lo + per_batch, len(groups))
                seconds = before + time.time() - start
                torch.save(dict(particles=torch.cat(parts, 1), groups=done_groups, seconds=seconds, stats=stats,
                                **what), partial)
                print(f"  {mm} mm: {sum(q.shape[1] for q in parts)}/{len(flat)} frames, {seconds:.0f} s, fit "
                      f"{stats['fit_rms_mm'][-1]:.1f} mm", flush=True)
            particles = torch.cat(parts, 1)
            torch.save(dict(particles=particles, seconds=seconds, stats=stats, **what), file)
            partial.unlink(missing_ok=True)
        shape = (len(gt), gt.shape[1])
        anneal = {f"anneal, Karcher mean of {len(particles)}":
                  to_body(karcher(particles.double()), own).view(*shape, 21, 3, 3),
                  "anneal, one particle": to_body(particles[0].double(), own).view(*shape, 21, 3, 3)}
        sds_file = ROWS["RSGM"][args.split].format(mm)
        if not Path(sds_file).is_file():  # e.g. on a server: the anneal is saved, evaluate it where SDS's rows are
            print(f"  {sds_file} is missing: no evaluation here", flush=True)
            continue
        sds = load(sds_file, mm, names)[:len(gt)]
        filt, k = ROWS["RSGM"]["chosen"][mm], ROWS["RSGM"]["k"][mm]

        def pipeline(raw):
            chosen = filtered(raw, filt)
            similar = nonlocal_average(raw, gt_joints(chosen.float(), body).double(), k, H[mm], False)[0]
            return filtered(similar, filt)

        rows = {"SDS raw": sds, "SDS + pipeline (stands)": pipeline(sds)}
        for label, raw in anneal.items():
            rows[f"{label}, raw"] = raw
            rows[f"{label} + pipeline"] = pipeline(raw)
            rows[f"{label} + similar frames"] = nonlocal_average(raw, gt_joints(raw.float(), body).double(), k, H[mm],
                                                                 False)[0]
        errors, entry = {}, dict(seconds=seconds, frames=len(flat), stats=stats, rows={}, paired={})
        print(f"== {args.split}, first {len(gt)} chunks, {mm} mm, MPJPE / MPVPE (mm); anneal {seconds / 60:.1f} min ==")
        for label, pred in rows.items():
            m = metrics(pred.float(), gt, noisy, body)
            errors[label] = {key: m[key].mean(1) for key in ("mpjpe", "mpvpe")}
            mean = {key: float(v.mean()) for key, v in errors[label].items()}
            entry["rows"][label] = mean
            print(f"  {label:38s} {mean['mpjpe']:6.2f} / {mean['mpvpe']:6.2f}", flush=True)
        mean_label = f"anneal, Karcher mean of {len(particles)}"
        for a, b in ((f"{mean_label}, raw", "SDS raw"), (f"{mean_label} + pipeline", "SDS + pipeline (stands)"),
                     (f"{mean_label} + similar frames", "SDS + pipeline (stands)")):
            p = {key: {name: float(val) for name, val in paired(errors[a][key], errors[b][key]).items()}
                 for key in ("mpjpe", "mpvpe")}
            entry["paired"][f"{a} - {b}"] = p
            print(f"  {a} - {b}: " + "  ".join(
                f"{key} {v['mean']:+.2f} [{v['lo']:+.2f}, {v['hi']:+.2f}]" for key, v in p.items()), flush=True)
        report[f"{mm}mm"] = entry
    (out / "report.json").write_text(json.dumps(report, indent=1))
    print("written", out / "report.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
