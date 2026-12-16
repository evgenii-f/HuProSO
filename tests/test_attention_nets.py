"""Self-attention over the joints as RSGM's score network (net="attn", hp/models/attention_nets.py)."""
import pytest
import roma
import torch

from hp.data.amass import AmassJoints4Learning
from hp.models.attention_nets import AttentionScoreNet, tree_distances
from hp.models.registry import build_model
from hp.models.rsgm import PARENTS19, exp_frame

J19 = len(AmassJoints4Learning)


def poses19(n, seed=0, dtype=torch.float64):
    return roma.random_rotmat(n * J19, generator=torch.Generator().manual_seed(seed), dtype=dtype).reshape(n, J19, 3, 3)


def small(**kwargs):
    torch.manual_seed(0)
    args = dict(num_joints=J19, net="attn", net_width=32, net_blocks=2, net_heads=4, net_embed=16, net_level="t")
    return build_model("rsgm", **{**args, **kwargs}).double()


def randomize(model):
    """Every parameter random, so that the zero-initialized gates and readout do not hide a bug."""
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(0, 0.3)
    return model


def test_the_tree_distances():
    d = tree_distances(PARENTS19)
    names = [j.name for j in AmassJoints4Learning]
    assert (d == d.T).all() and (d.diagonal() == 0).all()
    child = next(j for j, p in enumerate(PARENTS19) if p >= 0)
    assert d[child, PARENTS19[child]] == 1
    roots = [j for j, p in enumerate(PARENTS19) if p < 0]
    assert all(d[a, b] == 2 for a in roots for b in roots if a != b)  # through the root
    assert d[names.index("LeftFoot"), names.index("RightHand")] > 5


def test_the_network_starts_at_zero_and_has_the_planned_size():
    model = small().eval()
    x, t = poses19(3), torch.rand(3, dtype=torch.float64)
    assert torch.equal(model.score(x, t), torch.zeros(3, J19, 3, dtype=torch.float64))
    torch.manual_seed(0)
    full = build_model("rsgm", num_joints=J19, net="attn", net_width=256, net_blocks=4, net_heads=4)
    assert 4.5e6 < full.num_parameters() < 5.2e6


def test_permuting_the_joints_permutes_the_score():
    """No hidden position: with the joint embeddings and the distances permuted alike, the output is permuted."""
    torch.manual_seed(0)
    net = AttentionScoreNet(J19, PARENTS19, width=32, layers=2, heads=4, time_embed=16).double().eval()
    randomize(net)
    x, level = poses19(2), torch.tensor([0.1, 0.7], dtype=torch.float64)
    out = net(x, None, level).reshape(2, J19, 3)
    perm = torch.randperm(J19)
    with torch.no_grad():
        net.joint.copy_(net.joint[perm])
    net.dist = net.dist[perm][:, perm]
    assert torch.allclose(net(x[:, perm], None, level).reshape(2, J19, 3), out[:, perm], atol=1e-10)


def test_every_joint_sees_the_whole_pose_in_one_block():
    model = randomize(small(net_blocks=1)).eval()
    names = [j.name for j in AmassJoints4Learning]
    x, t = poses19(2), torch.full((2,), 0.1, dtype=torch.float64)
    e = torch.zeros(2, J19, 3, dtype=torch.float64)
    e[:, names.index("RightHand")] = 0.3
    with torch.no_grad():
        moved = model.score(exp_frame(x, e), t) - model.score(x, t)
    assert moved[:, names.index("LeftFoot")].abs().max() > 1e-6


@pytest.mark.parametrize("tokens", ["local", "local+global"])
def test_the_divergence_is_exact_and_the_model_trains(tokens):
    model = randomize(small(net_tokens=tokens))
    x, t = poses19(2, seed=1), torch.rand(2, dtype=torch.float64)
    model.eval()
    with torch.no_grad():
        _, divergence = model.velocity_and_divergence(x, t)
        numeric = torch.zeros(2, dtype=torch.float64)
        for joint in range(J19):
            for i in range(3):
                d = torch.zeros(2, J19, 3, dtype=torch.float64)
                d[:, joint, i] = 1e-5
                numeric += (model.velocity(exp_frame(x, d), t) - model.velocity(exp_frame(x, -d), t))[:, joint, i] / 2e-5
    assert torch.allclose(divergence, numeric, atol=1e-6)
    model = small(net_tokens=tokens).train()
    loss = model.loss(poses19(32).reshape(32, -1))
    loss.backward()
    assert torch.isfinite(loss)
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_the_global_rotations_change_the_tokens():
    a, b = randomize(small()).eval(), randomize(small(net_tokens="local+global")).eval()
    assert b.net.token_in.in_features == 18 and a.net.token_in.in_features == 9
    with pytest.raises(ValueError, match="net_tokens"):
        small(net_tokens="global")


def test_attn_needs_the_19_joints_and_no_condition():
    with pytest.raises(ValueError, match="attn"):
        build_model("rsgm", num_joints=J19, net="attn", inputs="local+pairs")
    with pytest.raises(ValueError, match="attn"):
        build_model("rsgm", num_joints=5, net="attn")
    with pytest.raises(ValueError, match="multiple"):
        small(net_width=30, net_heads=4)


def test_save_and_load(tmp_path):
    from hp.models.io import load_model, save_model

    model = randomize(small(net_tokens="local+global")).float().eval()
    save_model(model, tmp_path / "m")
    loaded = load_model(tmp_path / "m", device="cpu").eval()
    x, t = poses19(2, dtype=torch.float32), torch.full((2,), 0.3)
    assert torch.allclose(loaded.score(x, t), model.score(x, t))


def test_the_step_schedule_warms_up():
    from hp.training.trainer import TrainConfig, Trainer

    model = small().float()
    data = torch.utils.data.TensorDataset(poses19(64, dtype=torch.float32).reshape(64, -1))
    config = TrainConfig(lr=1e-3, scheduler="step", warmup_steps=10, max_iterations=100, batch_size=8, device="cpu",
                         valid_interval=0, ema_decay=0.0)
    trainer = Trainer(model, data, None, config)
    lrs = [trainer.scheduler.get_last_lr()[0]]
    for _ in range(80):
        trainer.optimizer.step()
        trainer.scheduler.step()
        lrs.append(trainer.scheduler.get_last_lr()[0])
    assert lrs[0] == pytest.approx(1e-4) and lrs[9] == pytest.approx(1e-3) and lrs[50] == pytest.approx(1e-3)
    assert lrs[75] == pytest.approx(5e-4)  # the step of StepLR at 0.7 of max_iterations


# ---- a time per joint (time_per_joint with net="attn") ----


def test_equal_levels_per_joint_are_one_level():
    torch.manual_seed(0)
    net = AttentionScoreNet(J19, PARENTS19, width=32, layers=2, heads=4, time_embed=16, clean_token=True)
    net = randomize(net.double()).eval()
    x, level = poses19(3), torch.tensor([0.01, 0.1, 0.7], dtype=torch.float64)
    per_joint = level[:, None].expand(-1, J19)
    assert torch.allclose(net(x, None, level), net(x, None, per_joint), atol=1e-12)
    assert torch.equal(net(x, None, per_joint, torch.zeros(3, J19, dtype=torch.bool)), net(x, None, per_joint))
    one, per = small().eval(), small(time_per_joint=True).eval()  # the only new weight is the vector of a clean joint
    assert per.num_parameters() - one.num_parameters() == 32
    randomize(one)
    per.load_state_dict({**one.state_dict(), "net.clean": torch.ones(32)})
    t = torch.tensor([0.01, 0.1, 0.7], dtype=torch.float64)
    assert torch.allclose(per.score(x, t), one.score(x, t), atol=1e-10)


@pytest.mark.parametrize("level", ["t", "log_s"])
def test_a_clean_joint_is_an_input_without_a_score(level):
    model = randomize(small(time_per_joint=True, net_level=level)).eval()
    x, t = poses19(3), torch.full((3, J19), 0.2, dtype=torch.float64)
    t[:, :7] = 0.0
    score = model.score(x, t)
    assert torch.equal(score[:, :7], torch.zeros_like(score[:, :7])) and torch.isfinite(score).all()
    moved = x.clone()
    moved[:, 0] = poses19(3, seed=5)[:, 0]
    assert (model.score(moved, t)[:, 7:] - score[:, 7:]).abs().max() > 1e-6
    later = t.clone()
    later[:, 7] = 0.9
    assert (model.score(x, later)[:, 8:] - score[:, 8:]).abs().max() > 1e-6  # the time of another joint is seen
    # below loss_t_min a noisy joint keeps the level of loss_t_min (a clean one does not), only the scale follows t
    low, floor = torch.where(t > 0, 5e-4, t), torch.where(t > 0, model.loss_t_min, t)
    ratio = (model.std(torch.tensor(model.loss_t_min).double()) / model.std(torch.tensor(5e-4).double()))
    assert torch.allclose(model.score(x, low), model.score(x, floor) * ratio, rtol=1e-8)


@pytest.mark.parametrize("options", [{}, {"net_level": "log_s", "time_parts": 0.5}])
def test_the_attention_with_a_time_per_joint_trains_and_has_a_likelihood(options, tmp_path):
    from hp.models.io import load_model, save_model

    model = randomize(small(time_per_joint=True, **options)).eval()
    x, t = poses19(2, seed=1), torch.rand(2, dtype=torch.float64)
    with torch.no_grad():
        _, divergence = model.velocity_and_divergence(x, t)
        numeric = torch.zeros(2, dtype=torch.float64)
        for joint in range(J19):
            for i in range(3):
                d = torch.zeros(2, J19, 3, dtype=torch.float64)
                d[:, joint, i] = 1e-5
                numeric += (model.velocity(exp_frame(x, d), t) - model.velocity(exp_frame(x, -d), t))[:, joint, i] / 2e-5
    assert torch.allclose(divergence, numeric, atol=1e-6)
    model = small(time_per_joint=True, dropout=0.1, **options).float().train()
    around = 0.2 * torch.randn(64, J19, 3, generator=torch.Generator().manual_seed(1))
    poses = exp_frame(poses19(1, dtype=torch.float32).expand(64, -1, -1, -1), around)  # one pose and its neighbours
    before = float(model.eval().loss(poses).detach())  # eval mode: the same noise before and after
    optimizer = torch.optim.Adam(model.train().parameters(), lr=3e-3)
    for _ in range(120):
        loss = model.loss(poses)
        optimizer.zero_grad(); loss.backward(); optimizer.step()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters()) and model.net.clean.abs().max() > 0
    assert float(model.eval().loss(poses).detach()) < 0.7 * before
    save_model(model, tmp_path)
    loaded, t = load_model(tmp_path), torch.rand(2, J19)
    t[:, ::3] = 0.0
    assert loaded.time_parts == options.get("time_parts", 0.0)
    assert torch.allclose(loaded.score(poses[:2], t), model.score(poses[:2], t))
