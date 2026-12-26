"""Geometry and paired controls for the stochastic interpolant pilot."""

import pytest
import torch

from explore.evaluation.joint_fm_score import FlowClock, sample
from explore.training.joint_fm_score import conditional_targets, examples, losses, models, sigma
from hp.models import igso3
from hp.models.poserfm import random_rotations
from hp.models.rsgm import exp_frame, log_rotations


def test_conditional_velocity_and_score():
    # Check the continuity equation at fixed X with finite differences in
    # time and in each orthonormal body direction (Haar divergence).
    t = torch.tensor([0.15, 0.5, 0.81], dtype=torch.double)
    rng = torch.Generator().manual_seed(100)
    u = torch.randn(3, 2, 3, generator=rng, dtype=t.dtype)
    origin = random_rotations((3, 2), rng, dtype=t.dtype)
    x = exp_frame(exp_frame(origin, t[:, None, None] * u), 0.15 * torch.randn(u.shape, generator=rng, dtype=t.dtype))

    def fields(x, t):
        center = exp_frame(origin, t[:, None, None] * u)
        e = center.mT @ x
        z = log_rotations(e)
        angle = z.norm(dim=-1)
        s = sigma(t)[:, None].square()
        logp = igso3.log_density(angle, s).sum(1)
        score = igso3.d_log_density(angle, s)[..., None] * z / angle[..., None]
        v = conditional_targets(u, e, sigma(t)[:, None, None] * score, t)
        return logp, score, v

    h = 1e-6
    _, score, v = fields(x, t)
    dt = (fields(x, t + h)[0] - fields(x, t - h)[0]) / (2 * h)
    div = torch.zeros_like(dt)
    for j in range(2):
        for k in range(3):
            delta = torch.zeros_like(u)
            delta[:, j, k] = h
            plus = fields(exp_frame(x, delta), t)
            minus = fields(exp_frame(x, -delta), t)
            torch.testing.assert_close((plus[0] - minus[0]) / (2 * h), score[:, j, k])
            div += (plus[2] - minus[2])[:, j, k] / (2 * h)
    torch.testing.assert_close(dt + div + (v * score).sum((1, 2)), torch.zeros_like(t), atol=1e-6, rtol=0)


def test_paired_models_and_samplers():
    nets = models(4, "cpu")
    rng = torch.Generator().manual_seed(77)
    poses = random_rotations((16, 19), rng)
    batch = examples(poses, nets["rsgm"], rng, "cpu")
    values = losses(nets, *batch)
    torch.testing.assert_close(values[2], values[3], rtol=0, atol=0)
    values.sum().backward()
    for m in nets.values():
        assert all(p.grad.isfinite().all() and p.grad.norm() > 0 for p in m.parameters())
    joint = nets["joint"]
    assert not any(p is q for p in joint.parameters() for q in nets["sfm"].parameters())
    assert sigma(0.0) == sigma(1.0) == 0.0
    t = batch[0]
    torch.testing.assert_close(joint.score(poses, t) * sigma(t)[:, None, None], joint(poses, t)[1])
    with pytest.raises(ValueError, match="Unscaling"):
        joint.score(poses, torch.zeros_like(t))
    ode = sample(joint, poses, 5, False)
    torch.testing.assert_close(ode, FlowClock(joint, 5).generate(poses)[0])
    torch.testing.assert_close(ode, sample(nets["sfm"], poses, 5, False))
    sde = sample(joint, poses, 5, True)
    assert not torch.allclose(ode, sde)
    torch.testing.assert_close(sde.det(), torch.ones(16, 19), atol=2e-5, rtol=0)
