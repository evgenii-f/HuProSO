"""The body metric (hp.models.body_metric) and the body-weighted term of RSGM's loss (docs/kinematic_loss_plan.md)."""
import numpy as np
import pytest
import roma
import torch

from hp.data.amass_cfg import AmassJoints4Learning
from hp.models import body_metric
from hp.models.body_metric import MEAN_DIAGONAL, BodyMetric
from hp.models.io import load_model, save_model
from hp.models.registry import build_model
from hp.models.rsgm import SMPL_PARENTS, exp_frame

D = torch.float64
LEARNED = [joint.value for joint in AmassJoints4Learning]
J = len(LEARNED)


@pytest.fixture(scope="module")
def rigid_body(tmp_path_factory):
    """A made-up body with the 22 body joints of SMPL-X, every vertex on one bone: for it the metric is exact."""
    rng = np.random.default_rng(0)
    n = 300
    regressor = rng.random((22, n))
    path = tmp_path_factory.mktemp("body") / "rigid.npz"
    np.savez(path, v_template=rng.normal(size=(n, 3)), f=rng.permuted(np.tile(np.arange(n), (200, 1)), axis=1)[:, :3],
             J_regressor=regressor / regressor.sum(1, keepdims=True), weights=np.eye(22)[rng.integers(0, 22, n)],
             kintree_table=np.stack([[2 ** 32 - 1, *SMPL_PARENTS[1:]], np.arange(22)]))
    return str(path)


def poses(n, seed=0):
    g = torch.Generator().manual_seed(seed)
    return roma.random_rotmat(n * J, generator=g, dtype=D).reshape(n, J, 3, 3)


def tangents(n, seed=1):
    return torch.randn(n, J, 3, dtype=D, generator=torch.Generator().manual_seed(seed))


def skinned(path, x):
    """The vertices of the rigid body in the poses x: linear blend skinning, the root and the unlearned joints fixed."""
    f = np.load(path)
    v, w = torch.as_tensor(f["v_template"]), torch.as_tensor(f["weights"])
    rest = torch.as_tensor(f["J_regressor"]) @ v
    local = torch.eye(3, dtype=D).repeat(len(x), 22, 1, 1)
    local[:, LEARNED] = x
    turn, place = [local[:, 0]], [rest[0].expand(len(x), 3)]
    for j in range(1, 22):
        p = SMPL_PARENTS[j]
        turn.append(turn[p] @ local[:, j])
        place.append(place[p] + turn[p] @ (rest[j] - rest[p]))
    return sum(w[:, j, None] * (place[j][:, None] + (v - rest[j]) @ turn[j].mT) for j in range(22))


def rsgm(**kwargs):
    torch.manual_seed(0)
    args = dict(num_joints=J, net="timeres", net_width=32, net_blocks=1, net_embed=16, dropout=0.0, net_level="t",
                net_zero_init=False, beta_f=7.5, loss_t_min=0.006, loss_t_max=0.06)
    return build_model("rsgm", **{**args, **kwargs}).double()


def test_the_metric_is_the_mean_squared_velocity_of_the_skin(rigid_body):
    metric, x, e, h = BodyMetric(rigid_body), poses(16), tangents(16), 1e-5
    velocity = (skinned(rigid_body, exp_frame(x, h * e)) - skinned(rigid_body, exp_frame(x, -h * e))) / (2 * h)
    expected = velocity.square().sum(-1) @ metric.area / MEAN_DIAGONAL
    assert torch.allclose(metric.energy(x, e), expected, rtol=1e-6)


def test_the_metric_is_a_positive_quadratic_form(rigid_body):
    metric, x, a, b = BodyMetric(rigid_body), poses(64), tangents(64, 1), tangents(64, 2)
    q = metric.energy
    assert (q(x, a) > 0).all()
    assert torch.allclose(q(x, -3 * a), 9 * q(x, a))
    assert torch.allclose(q(x, a + b) + q(x, a - b), 2 * q(x, a) + 2 * q(x, b))
    assert torch.allclose(q(x.float(), a.float()).double(), q(x, a), rtol=1e-4)


def test_on_smplx_the_metric_follows_the_mesh():
    try:
        from hp.evaluation.completion import KEEP, Body
        body, metric = Body(), BodyMetric()
    except (FileNotFoundError, KeyError, RuntimeError, ValueError) as error:
        pytest.skip(f"no SMPL-X body model here: {error}")
    g = torch.Generator().manual_seed(0)
    full = roma.rotvec_to_rotmat(0.4 * torch.randn(16, 21, 3, dtype=D, generator=g))
    e, h = tangents(16), 1e-2

    def moved(step):
        y = full.clone()
        y[:, KEEP] = exp_frame(full[:, KEEP], step * e)
        return body(y)[0].double()

    velocity = (moved(h) - moved(-h)) / (2 * h)
    ratio = metric.energy(full[:, KEEP], e) * MEAN_DIAGONAL / (velocity.square().sum(-1) @ metric.area)
    assert 0.95 < ratio.median() < 1.1 and ratio.min() > 0.85 and ratio.max() < 1.25


def test_the_weight_changes_the_training_loss_only(rigid_body, monkeypatch):
    monkeypatch.setattr(body_metric, "default_body", lambda: rigid_body)
    x = poses(64).reshape(64, -1)
    plain, zero, body = rsgm(), rsgm(loss_body_weight=0.0), rsgm(loss_body_weight=1.0)
    assert plain.state_dict().keys() == body.state_dict().keys()  # old weights load, no body model in a checkpoint

    def loss(model):
        torch.manual_seed(1)
        return model.loss(x)

    assert torch.equal(loss(plain.train()), loss(zero.train()))
    a, b = loss(plain.train()), loss(body.train())
    assert not torch.allclose(a, b)
    assert torch.equal(loss(plain.eval()), loss(body.eval()))  # validation: the plain loss
    energy = 2 * b - a  # (a + energy) / 2 = b
    assert energy > 0 and torch.allclose(loss(rsgm(loss_body_weight=3.0).train()), (a + 3 * energy) / 4)


def test_a_body_weighted_model_loads_without_the_body_model(tmp_path, monkeypatch):
    def missing():
        raise AssertionError("the body model was read")

    monkeypatch.setattr(body_metric, "default_body", missing)
    save_model(rsgm(loss_body_weight=1.0), tmp_path / "m")
    model = load_model(tmp_path / "m").double()
    assert model.loss_body_weight == 1.0
    model.loss(poses(4).reshape(4, -1))  # eval mode


def test_the_true_score_stays_the_minimizer(rigid_body, monkeypatch):
    """Uniform poses stay uniform, so their score is 0. At the score a * v(x_t) the slope of the loss in a is then 0 at
    a = 0 for any field v, with the body term as without it."""
    monkeypatch.setattr(body_metric, "default_body", lambda: rigid_body)
    model = rsgm(loss_body_weight=1.0).train()
    field = torch.randn(J * 9, J * 3, dtype=D, generator=torch.Generator().manual_seed(3))
    a = torch.zeros((), dtype=D, requires_grad=True)
    monkeypatch.setattr(model, "score", lambda x, t, f=None: (
        a * (x.reshape(len(x), -1) @ field).reshape(len(x), J, 3) / model.joint_std(t)[..., None]))
    torch.manual_seed(0)
    slopes = torch.stack([torch.autograd.grad(model.loss(poses(2000, seed=s).reshape(2000, -1)), a)[0]
                          for s in range(40)])
    assert slopes.mean().abs() < 4 * slopes.std() / len(slopes) ** 0.5


def test_the_arguments_are_checked():
    with pytest.raises(ValueError, match="loss_body_weight"):
        rsgm(loss_body_weight=-1.0)
    with pytest.raises(ValueError, match="19 joints"):
        rsgm(loss_body_weight=1.0, num_joints=4)
    with pytest.raises(ValueError, match="same"):
        rsgm(loss_body_weight=1.0, joint_scale=[1.0] * J)

