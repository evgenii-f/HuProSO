"""Synthetic controls for pose-space annealing and particle selection."""

import torch

from explore.evaluation import joint_fm_anneal as pilot
from explore.training.joint_fm_score import Joint
from hp.models.igso3 import AngleSampler
from hp.models.poserfm import PoseRFM, random_rotations
from hp.models.rsgm import exp_frame


def test_select_resets_only_resampled_poses():
    logw = torch.tensor([[0.0, -100.0, -100.0], [-0.1, -0.2, -0.3], [-100.0, -100.0, 0.0]], dtype=torch.double)
    rng = torch.Generator().manual_seed(123)
    ids, carry, ess, active = pilot.select(logw, rng, last=False)
    assert active.tolist() == [True, False, True]
    assert ids.tolist() == [[0, 0, 0], [0, 1, 2], [2, 2, 2]]
    assert ess[0] == ess[2] == 1 and 2.9 < ess[1] < 3
    assert not carry[active].any()
    torch.testing.assert_close(carry[1], logw[1])
    _, carry, _, active = pilot.select(logw, rng, last=True)
    assert active.all() and not carry.any()


def test_anneal_pairing_visibility_and_budget():
    torch.manual_seed(12)
    model = Joint(PoseRFM(19, hidden=(16,))).eval()
    angles = AngleSampler(1e-5, 0.09, levels=32, angles=128, quantiles=129)
    y = random_rotations((2, 19))
    visible = torch.arange(19) < 12
    changed = y.clone()
    changed[:, ~visible] = torch.eye(3)

    def run(obs, method, strength=1.0, schedule="constant"):
        calls = []
        with model.register_forward_hook(lambda *_: calls.append(1)):
            pred, trace = pilot.anneal(
                model, obs, visible, 3, angles, 123, method, steps=8, strength=strength, schedule=schedule
            )
        assert len(calls) == (8 if method == "velocity" else 16)
        assert torch.equal(pred[:, visible], y[:, visible].repeat_interleave(3, dim=0))
        torch.testing.assert_close(pred.det(), torch.ones(6, 19), rtol=0, atol=2e-5)
        if method == "smc":
            assert [r["t"] for r in trace] == [0.25, 0.5, 0.75]
            assert trace[-1]["resampled"] == 2
            assert all(1 <= r["ancestors"] <= 3 for r in trace)
        else:
            assert not trace
        return pred

    for method in pilot.METHODS:
        for schedule in pilot.SCHEDULES:
            assert torch.equal(run(y, method, schedule=schedule), run(changed, method, schedule=schedule))
    assert torch.equal(run(y, "velocity"), run(y, "score", strength=0.0))


def test_gain_uses_score_midpoints():
    class TimeScore:
        def velocity(self, x, t):
            return x.new_zeros(*x.shape[:2], 3)

        def __call__(self, x, t):
            q = self.velocity(x, t)
            q[..., 0] = t[:, None]
            return self.velocity(x, t), q

    y = random_rotations((1, 2))
    angles = AngleSampler(1e-5, 0.09, levels=32, angles=128, quantiles=129)
    args = (TimeScore(), y, torch.tensor([True, False]), 3, angles, 123)
    start, _ = pilot.anneal(*args, "velocity", steps=4)
    # All updates rotate about one axis, so the final angle is the sum of h * gain * q.
    for schedule, strength, exponent in (("constant", 1, 0), ("linear", 2, 1), ("power", 3, 2), ("power", 1, 0.5)):
        pred, _ = pilot.anneal(*args, "score", steps=4, schedule=schedule, strength=strength, power=exponent)
        angle = sum(strength * t**exponent * t for t in (1 / 8, 3 / 8, 5 / 8, 7 / 8)) / 4
        delta = y.new_zeros(3, 2, 3)
        delta[:, 1, 0] = angle
        torch.testing.assert_close(pred, exp_frame(start, delta))


def test_resampling_never_crosses_poses(monkeypatch):
    class Stationary:
        def velocity(self, x, t):
            return x.new_zeros(*x.shape[:2], 3)

        def __call__(self, x, t):
            return self.velocity(x, t), self.velocity(x, t)

    def force_selection(mid, *args):
        return mid.new_tensor([-100.0, -100.0, 0.0, 0.0, -100.0, -100.0])

    monkeypatch.setattr(pilot, "potential", force_selection)
    args = (
        Stationary(),
        random_rotations((2, 19)),
        torch.arange(19) < 12,
        3,
        AngleSampler(1e-5, 0.09, levels=32, angles=128, quantiles=129),
        123,
    )
    before, _ = pilot.anneal(*args, "score", steps=4)
    after, trace = pilot.anneal(*args, "smc", steps=4)
    assert torch.equal(after, before[[2, 2, 2, 3, 3, 3]])
    assert all(r["ancestors"] == 1 for r in trace)
