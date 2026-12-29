"""Checks for the Joint endpoint adapter without the external annealer or body assets."""

import math
from types import SimpleNamespace

import pytest
import torch
from torch.func import jacfwd, vmap

from explore.evaluation.joint_fm_motion import Endpoint, compare, joint_times
from explore.training.joint_fm_score import Joint, sigma
from hp.models.poserfm import PoseRFM, random_rotations
from hp.models.rsgm import RSGM, exp_frame


def test_joint_clock_matches_rotation_moment_by_quadrature():
    levels = torch.tensor([3.75, 1.0, 0.25, 0.01, 5e-7], dtype=torch.float64)
    t = joint_times(levels)
    assert (t.diff() > 0).all() and 0 < t.min() and t.max() < 1
    angle = torch.linspace(0, math.pi, 16385, dtype=t.dtype)
    density = (1 - angle.cos()) / math.pi
    trace = 1 + 2 * torch.cos((1 - t[:, None]) * angle)
    moment = torch.trapezoid(trace * density / 3, angle) * torch.exp(-sigma(t).square())
    torch.testing.assert_close(moment, torch.exp(-levels), atol=1e-9, rtol=0)


def test_score_changes_endpoint_but_keeps_velocity_jacobian_at_same_pose():
    torch.manual_seed(30)
    model = Joint(PoseRFM(19, hidden=(16,))).eval()
    clock = RSGM(19, hidden=(16,), beta_f=7.5)
    cfg = SimpleNamespace(steps=100, schedule="edm")
    velocity, both = [Endpoint(model, clock, cfg, use_score) for use_score in (False, True)]
    tokens = both.sample_times(100, "edm")
    torch.testing.assert_close(both.s(tokens), clock.s(clock.sample_times(100, "edm")))
    with pytest.raises(ValueError):
        both.sample_times(10, "edm")
    index = tokens[[0, 25, 75]].float()
    x = random_rotations((len(index), 19))
    t = joint_times(both.s(index)).float()
    level = both.s(index).float()[:, None, None]
    v, q = model(x, t)
    a = (1 - t)[:, None, None]
    u = level * velocity.score(x, index)
    corrected = level * both.score(x, index)
    torch.testing.assert_close(u, a * v)
    torch.testing.assert_close(corrected, u + 1.2 * a.square() * q)
    assert (corrected - u).abs().max() > 1e-3

    def jacobian(adapter):
        def field(delta, pose, token):
            return adapter.score(exp_frame(pose, delta)[None], token[None])[0]

        return vmap(jacfwd(field))(torch.zeros_like(v), x, index)

    j = jacobian(velocity)
    assert j.abs().max() > 0
    torch.testing.assert_close(jacobian(both), j)


def test_paired_motion_contrasts_use_chunk_errors():
    rows = {
        key: dict(mpjpe=errors, mpvpe=errors[::-1])
        for key, errors in (("rsgm", [6, 9, 5]), ("velocity", [8, 11, 7]), ("both", [7, 12, 3]))
    }
    d = compare(rows)
    assert d["velocity_minus_rsgm"]["mpvpe"] == dict(mean=2, lo=2, hi=2, n=3, a_better=0)
    assert d["both_minus_velocity"]["mpjpe"]["mean"] == pytest.approx(-4 / 3)
    assert d["both_minus_velocity"]["mpjpe"]["a_better"] == pytest.approx(2 / 3)
    assert d["both_minus_rsgm"]["mpjpe"]["n"] == 3
