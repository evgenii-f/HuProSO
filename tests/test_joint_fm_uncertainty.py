"""Checks for the frozen readout and calibration on synthetic rotations."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from explore.evaluation.joint_fm_motion import (
    Endpoint,
    check_protocol,
    joint_times,
    uncertainty_solver,
)
from explore.evaluation.joint_fm_uncertainty import (
    evaluate,
    gaussian_metrics,
    jacobian_covariance,
    level,
    summarize,
)
from explore.training.joint_fm_score import Joint
from explore.training.joint_fm_uncertainty import (
    FactorHead,
    covariance,
    load_head,
    loss_fn,
    predict,
    variance,
)
from hp.models.poserfm import PoseRFM, random_rotations
from hp.models.rsgm import RSGM


def test_frozen_features_and_variance_scale():
    model = Joint(PoseRFM(2, hidden=(8,))).requires_grad_(False).eval()
    head = torch.nn.Linear(8, 2)
    t = torch.tensor([0.25, 0.8])
    v, logvar, _ = predict(model, head, random_rotations((2, 2)), t)
    displacement = torch.randn_like(v)
    loss = loss_fn(v, logvar, t, displacement)
    loss.backward()
    assert all(p.grad is None for p in model.parameters())
    assert all(p.grad.abs().sum() > 0 for p in head.parameters())
    var = variance(logvar, t)
    residual = displacement - (1 - t[:, None, None]) * v
    nll = torch.nn.functional.gaussian_nll_loss(torch.zeros_like(v), residual, var)
    torch.testing.assert_close(nll, loss + (1 - t).log().mean())


def test_full_nll_and_whitening():
    cov = torch.tensor([[[2.0, 1.0], [1.0, 3.0]]], dtype=torch.double)
    residual = torch.tensor([[2.0, -1.0]], dtype=torch.double)
    m = gaussian_metrics(residual, cov)
    dist = torch.distributions.MultivariateNormal(torch.zeros_like(residual), cov)
    torch.testing.assert_close(m["nll"], -dist.log_prob(residual) / 2)
    torch.testing.assert_close(m["z2"], (residual * torch.linalg.solve(cov, residual[..., None]).squeeze(-1)).mean(1))
    assert m["cover68"].item() == 0.5 and m["cover95"].item() == 1


def test_covariance_matches_clock_for_constant_velocity():
    model = Joint(PoseRFM(2, hidden=(8,))).eval()
    with torch.no_grad():
        model.v.weight.zero_()
    t = torch.tensor([0.003, 0.5, 0.997], dtype=torch.double)
    torch.testing.assert_close(joint_times(level(t)), t)
    cov = jacobian_covariance(model, random_rotations((3, 2)), t)
    torch.testing.assert_close(cov, level(t)[:, None, None] * torch.eye(6))


def test_learned_precision_keeps_mean_and_restores_solver():
    cfg = SimpleNamespace(steps=100, schedule="edm")
    solver = SimpleNamespace(score_jacobian=None, tweedie_precision=None)
    model = Joint(PoseRFM(19, hidden=(16,))).eval()
    head = torch.nn.Linear(16, 19)
    adapter = Endpoint(model, RSGM(19, hidden=(16,), beta_f=7.5), cfg, False)
    index = torch.tensor([0.0, 40.0, 99.0])
    x = random_rotations((3, 19))
    with uncertainty_solver(solver, head):
        field, var = solver.score_jacobian(adapter, x, index)
        torch.testing.assert_close(field, adapter.score(x, index))
        t, s = adapter.table[index.long()].unbind(1)
        expected = variance(predict(model, head, x, t)[1], t).repeat_interleave(3, 1).double()
        precision, ratios = solver.tweedie_precision(var, s[:, None], 0.001)
        torch.testing.assert_close(precision, torch.diag_embed(expected.reciprocal()))
        torch.testing.assert_close(ratios, expected / s[:, None])
        with pytest.raises(FloatingPointError):
            solver.tweedie_precision(torch.zeros_like(var), 1, 0.001)
    assert solver.score_jacobian is None and solver.tweedie_precision is None


def test_cache_requires_matching_protocol(tmp_path):
    (tmp_path / "settings.json").write_text('{"seed": 0, "names": ["a","b"]}')
    check_protocol(tmp_path, dict(seed=0, names=("a", "b")))
    with pytest.raises(ValueError, match="names"):
        check_protocol(tmp_path, dict(seed=0, names=("b", "a")))


def test_rotation_control_keeps_times_and_variance_distribution():
    model = Joint(PoseRFM(2, hidden=(8,))).requires_grad_(False).eval()
    head = torch.nn.Linear(8, 2)
    x = random_rotations((3, 2))
    t = torch.full((3,), 0.55, dtype=torch.double)
    v = model.velocity(x, t.float())
    d = (1 - t[:, None, None]) * v.double()
    rows = evaluate(model, head, x, t, d, rotate=True)
    torch.testing.assert_close(rows["rotated"]["nll"], rows["learned"]["nll"].roll(-1))
    with pytest.raises(ValueError, match="common time"):
        evaluate(model, head, x, t + torch.arange(3) * 0.1, d, rotate=True)


def test_advance_requires_nll_and_whitened_error_improvements():
    t = torch.tensor([0.3, 0.6, 0.95])

    def metrics(nll, z2):
        return dict(nll=torch.full_like(t, nll), z2=torch.full_like(t, z2))

    for nll, z2, advance in [(0.5, 0.9, True), (1.1, 1.0, False), (0.2, 0.5, False)]:
        batch = dict(jacobian=metrics(1.0, 1.3), learned=metrics(nll, z2))
        assert summarize([batch], t)["advance"] is advance


def test_hybrid_switches_at_exploration_boundary():
    cfg = SimpleNamespace(steps=100, schedule="edm")
    model = Joint(PoseRFM(19, hidden=(8,))).eval()
    head = torch.nn.Linear(8, 19)
    adapter = Endpoint(model, RSGM(19, hidden=(16,), beta_f=7.5), cfg, False)
    x = random_rotations((2, 19))
    marker = object()

    def field(model, x, index):
        return model.score(x, index), marker

    def precision(jac, s, floor):
        assert jac is marker
        return marker, None

    solver = SimpleNamespace(score_jacobian=field, tweedie_precision=precision)
    for boundary in (0.5, float(adapter.levels[26]) ** 0.5):
        with uncertainty_solver(solver, head, explore_until=boundary):
            for step in (0, 25, 26, 99):
                index = torch.full((2,), float(step))
                score, aux = solver.score_jacobian(adapter, x, index)
                torch.testing.assert_close(score, adapter.score(x, index))
                prec, _ = solver.tweedie_precision(aux, float(adapter.levels[step]), 0.001)
                assert (prec is marker) == (step >= 26)
            with pytest.raises(ValueError, match="single noise level"):
                solver.score_jacobian(adapter, x, torch.tensor([25.0, 26.0]))
        assert solver.score_jacobian is field and solver.tweedie_precision is precision


def test_factor_loss_and_gradients_match_dense_gaussian():
    torch.manual_seed(8)
    v = torch.randn(5, 3, 3, dtype=torch.double)
    d = torch.randn_like(v)
    t = torch.linspace(0.01, 0.95, 5, dtype=v.dtype)
    logvar = torch.randn(5, 3, dtype=v.dtype, requires_grad=True)
    factor = torch.randn(5, 9, 4, dtype=v.dtype, requires_grad=True)
    loss = loss_fn(v, logvar, t, d, factor)
    cov = covariance(logvar, factor, t)
    residual = (d - (1 - t[:, None, None]) * v).flatten(1)
    nll = gaussian_metrics(residual, cov)["nll"].mean()
    expected = nll - (1 - t).log().mean() - 0.5 * np.log(2 * np.pi)
    torch.testing.assert_close(loss, expected)
    params = logvar, factor
    torch.testing.assert_close(torch.autograd.grad(loss, params), torch.autograd.grad(expected, params))
    torch.testing.assert_close(loss_fn(v, logvar, t, d, factor * 0), loss_fn(v, logvar, t, d))


def test_rank_head_roundtrip_and_precision(tmp_path):
    cfg = SimpleNamespace(steps=100, schedule="edm")
    model = Joint(PoseRFM(19, hidden=(16,))).eval()
    adapter = Endpoint(model, RSGM(19, hidden=(16,), beta_f=7.5), cfg, False)
    head = FactorHead(16, 19, 4, "cpu")
    torch.save(head.state_dict(), tmp_path / "head.pt")
    (tmp_path / "settings.json").write_text('{"rank":4}')
    restored = load_head(tmp_path, model)
    index = torch.tensor([0.0, 50.0, 99.0])
    x = random_rotations((3, 19))
    solver = SimpleNamespace(score_jacobian=None, tweedie_precision=None)
    with uncertainty_solver(solver, restored):
        field, packed = solver.score_jacobian(adapter, x, index)
        torch.testing.assert_close(field, adapter.score(x, index))
        t, s = adapter.table[index.long()].unbind(1)
        _, logvar, f = predict(model, head, x, t)
        cov = covariance(logvar.double(), f.double(), t.double())
        precision, _ = solver.tweedie_precision(packed, s[:, None], 0.001)
        torch.testing.assert_close(
            precision @ cov, torch.eye(57, dtype=torch.double).expand_as(cov), atol=1e-6, rtol=1e-6
        )
        assert cov[:, 0, 4:].abs().max() > 0


def test_legacy_diagonal_head_and_cross_joint_control(tmp_path):
    model = Joint(PoseRFM(2, hidden=(8,))).eval()
    diagonal = torch.nn.Linear(8, 2)
    torch.save(diagonal.state_dict(), tmp_path / "head.pt")
    torch.testing.assert_close(load_head(tmp_path, model).state_dict(), diagonal.state_dict())
    head = FactorHead(8, 2, 1, "cpu")
    with torch.no_grad():
        for p in head.parameters():
            p.zero_()
        head.factors.bias.fill_(10)
    x = random_rotations((3, 2))
    t = torch.full((3,), 0.5, dtype=torch.double)
    d = model.velocity(x, t.float()).double() * 0.5
    rows = evaluate(model, head, x, t, d)
    block = (torch.eye(3, dtype=t.dtype) + 1) / 4
    expected = torch.block_diag(block, block).expand(3, 6, 6)
    torch.testing.assert_close(rows["within_joint"], gaussian_metrics(t.new_zeros(3, 6), expected))
    assert (rows["learned"]["nll"] < rows["within_joint"]["nll"]).all()
