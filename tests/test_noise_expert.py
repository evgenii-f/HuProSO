"""An expert of small noise (docs/noise_expert_plan.md): RSGM's loss_t_max and loss_input_noise, the composite
BandRSGM (hp.models.band) and scripts/make_band_model.py."""
import importlib.util
from pathlib import Path

import pytest
import roma
import torch

from hp.models.io import load_model, save_model
from hp.models.registry import build_model
from hp.models.rsgm import exp_frame

J = 4
ROOT = Path(__file__).resolve().parents[1]


def poses(n, seed=0):
    return roma.random_rotmat(n * J, generator=torch.Generator().manual_seed(seed), dtype=torch.float64).reshape(n, J, 3, 3)


def rsgm(seed=0, **kwargs):
    torch.manual_seed(seed)
    args = dict(num_joints=J, net="timeres", net_width=32, net_blocks=1, net_embed=16, dropout=0.0, net_level="t",
                net_zero_init=False, beta_f=7.5, sample_steps=4, likelihood_steps=4)
    return build_model("rsgm", **{**args, **kwargs}).double()


def band(t_s=0.1, seed=0, **expert):
    base = rsgm(seed)
    expert_model = rsgm(seed + 1, **{"loss_t_max": 0.15, **expert})
    args = {k: v for k, v in base.build_args.items() if k not in ("name", "num_joints")}
    torch.manual_seed(seed)
    model = build_model("rsgm_band", J, expert=expert_model.build_args, t_s=t_s, **args).double()
    model.load_state_dict(base.state_dict() | {f"expert.{k}": v for k, v in expert_model.state_dict().items()})
    return model.eval(), base.eval(), expert_model.eval()


def test_the_loss_draws_its_times_below_loss_t_max():
    model = rsgm(loss_t_min=0.002, loss_t_max=0.15)
    t = model.loss_times(torch.rand(10_000, dtype=torch.float64))
    assert t.min() >= 0.002 and t.max() <= 0.15 and t.max() > 0.14
    with pytest.raises(ValueError, match="loss_t_max"):
        rsgm(loss_t_max=0.15, weighting="likelihood")
    with pytest.raises(ValueError, match="loss_t_min < loss_t_max"):
        rsgm(loss_t_min=0.2, loss_t_max=0.15)


def test_the_input_noise_changes_the_training_loss_only():
    x = poses(64).reshape(64, -1)
    plain, noisy = rsgm(), rsgm(loss_input_noise=0.1)
    noisy.load_state_dict(plain.state_dict())
    plain.eval(), noisy.eval()
    assert torch.equal(plain.loss(x), noisy.loss(x))  # validation: the plain loss
    zero = rsgm(loss_input_noise=0.0)  # built before the seeds below (rsgm() seeds the weights)
    zero.load_state_dict(plain.state_dict())
    plain.train(), noisy.train(), zero.train()
    torch.manual_seed(1)
    a = plain.loss(x)
    torch.manual_seed(1)
    assert torch.equal(zero.loss(x), a)  # gamma 0: the old loss, bit for bit
    torch.manual_seed(1)
    assert not torch.equal(noisy.loss(x), a)
    with pytest.raises(ValueError, match="loss_input_noise"):
        rsgm(loss_input_noise=-0.1)


def test_the_composite_takes_the_expert_below_t_s_and_the_base_above():
    model, base, expert = band(t_s=0.1)
    x = poses(6)
    t = torch.tensor([0.01, 0.05, 0.0999, 0.1, 0.5, 1.0], dtype=torch.float64)
    with torch.no_grad():
        out = model.score(x, t)
        low, high = t < 0.1, t >= 0.1
        assert torch.equal(out[low], expert.score(x[low], t[low]))
        assert torch.equal(out[high], base.score(x[high], t[high]))
        assert not torch.allclose(expert.score(x, t), base.score(x, t))  # the test can tell them apart
        assert torch.equal(model.score(x[:2], t[:2]), expert.score(x[:2], t[:2]))  # all below: no split
        assert torch.equal(model.score(x[4:], t[4:]), base.score(x[4:], t[4:]))


def test_the_exact_divergence_is_each_networks_own():
    model, base, expert = band(t_s=0.1)
    x = poses(4, seed=2)
    t = torch.tensor([0.03, 0.3, 0.07, 0.9], dtype=torch.float64)
    with torch.no_grad():
        v, div = model.velocity_and_divergence(x, t)
        low = t < 0.1
        v_e, div_e = expert.velocity_and_divergence(x[low], t[low])
        v_b, div_b = base.velocity_and_divergence(x[~low], t[~low])
        assert torch.allclose(v[low], v_e) and torch.allclose(div[low], div_e)
        assert torch.allclose(v[~low], v_b) and torch.allclose(div[~low], div_b)
        numeric = torch.zeros(4, dtype=torch.float64)
        for joint in range(J):
            for i in range(3):
                d = torch.zeros(4, J, 3, dtype=torch.float64)
                d[:, joint, i] = 1e-5
                numeric += (model.velocity(exp_frame(x, d), t) - model.velocity(exp_frame(x, -d), t))[:, joint, i] / 2e-5
        assert torch.allclose(div, numeric, atol=1e-6)
        assert torch.isfinite(model.log_prob(x)).all()


def test_gradients_flow_through_both_networks():
    model, _, _ = band(t_s=0.1)
    x = poses(4, seed=3).requires_grad_(True)
    t = torch.tensor([0.02, 0.5, 0.04, 0.8], dtype=torch.float64)
    model.score(x, t).square().sum().backward()
    assert torch.isfinite(x.grad).all() and (x.grad.abs().sum(dim=(1, 2, 3)) > 0).all()


def test_save_load_and_the_checks(tmp_path):
    model, _, _ = band(t_s=0.05)
    save_model(model, tmp_path / "m")
    loaded = load_model(tmp_path / "m").double()
    x, t = poses(3), torch.tensor([0.01, 0.2, 0.04], dtype=torch.float64)
    with torch.no_grad():
        assert torch.allclose(loaded.score(x, t), model.score(x, t))
    assert loaded.t_s == 0.05
    base = rsgm()
    args = {k: v for k, v in base.build_args.items() if k not in ("name", "num_joints")}
    with pytest.raises(ValueError, match="beta_f"):
        build_model("rsgm_band", J, expert=rsgm(beta_f=6.0, loss_t_max=0.15).build_args, t_s=0.1, **args)
    with pytest.raises(ValueError, match="training range"):
        build_model("rsgm_band", J, expert=rsgm(loss_t_max=0.15).build_args, t_s=0.2, **args)


def test_make_band_model_joins_two_runs(tmp_path):
    base, expert = rsgm(0).float().eval(), rsgm(1, loss_t_max=0.15).float().eval()
    for folder, m in (("base", base), ("expert", expert)):
        save_model(m, tmp_path / folder)
        save_model(m, tmp_path / folder, weights="weights_ema")
    spec = importlib.util.spec_from_file_location("make_band_model", ROOT / "scripts/make_band_model.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.make(tmp_path / "base", tmp_path / "expert", 0.1)
    x = poses(2).float()
    t = torch.tensor([0.05, 0.5])
    with torch.no_grad():
        out = model.score(x, t)
        assert torch.allclose(out[:1], expert.score(x[:1], t[:1])) and torch.allclose(out[1:], base.score(x[1:], t[1:]))


def test_init_weights_start_the_model_and_its_ema(tmp_path):
    from hp.training.trainer import TrainConfig, Trainer

    source = rsgm(5).float()
    save_model(source, tmp_path / "src")
    data = torch.utils.data.TensorDataset(poses(16).float().reshape(16, -1))
    trainer = Trainer(rsgm(6).float(), data, None, TrainConfig(max_iterations=1, batch_size=8, ema_decay=0.999,
                                                               init_weights=str(tmp_path / "src"), progress=False))
    for model in (trainer.model, trainer.ema.model):
        assert all(torch.equal(a, b) for a, b in zip(model.state_dict().values(), source.state_dict().values()))


def multiband(edges=(0.05, 0.2), blend=1.0, seed=0):
    """A base and len(edges) experts, expert i trained on a range around its band."""
    base = rsgm(seed)
    ranges = [(0.002, 0.3), (0.01, 0.5)][: len(edges)]
    experts = [rsgm(seed + 1 + i, loss_t_min=lo, loss_t_max=hi) for i, (lo, hi) in enumerate(ranges)]
    args = {k: v for k, v in base.build_args.items() if k not in ("name", "num_joints")}
    model = build_model("rsgm_multiband", J, experts=[e.build_args for e in experts], edges=list(edges), blend=blend,
                        **args).double()
    state = base.state_dict()
    for i, e in enumerate(experts):
        state |= {f"experts.{i}.{k}": v for k, v in e.state_dict().items()}
    model.load_state_dict(state)
    return model.eval(), base.eval(), [e.eval() for e in experts]


def test_the_multiband_hard_switch_takes_one_member_per_band():
    model, base, (e0, e1) = multiband(blend=1.0)
    x = poses(6, seed=4)
    t = torch.tensor([0.01, 0.0499, 0.05, 0.19, 0.2, 0.9], dtype=torch.float64)
    with torch.no_grad():
        out = model.score(x, t)
        for member, rows in ((e0, [0, 1]), (e1, [2, 3]), (base, [4, 5])):
            assert torch.allclose(out[rows], member.score(x[rows], t[rows]), atol=1e-12)
        assert torch.equal(model.score(x[:2], t[:2]), e0.score(x[:2], t[:2]))  # one member: no mixing at all


def test_one_expert_without_blend_is_the_band_model():
    model, base, (e0,) = multiband(edges=(0.1,), blend=1.0)
    band_model = build_model("rsgm_band", J, expert=e0.build_args, t_s=0.1,
                             **{k: v for k, v in base.build_args.items() if k not in ("name", "num_joints")}).double()
    band_model.load_state_dict(base.state_dict() | {f"expert.{k}": v for k, v in e0.state_dict().items()})
    x, t = poses(4, seed=5), torch.tensor([0.02, 0.09, 0.1, 0.6], dtype=torch.float64)
    with torch.no_grad():
        assert torch.allclose(model.score(x, t), band_model.eval().score(x, t), atol=1e-12)


def test_the_blend_is_log_linear_and_continuous():
    model, base, (e0, e1) = multiband(blend=1.5)
    w = model.weights(torch.tensor([0.01, 0.05 / 1.5, 0.05, 0.05 * 1.5, 0.1, 0.2, 0.5], dtype=torch.float64))
    assert torch.allclose(w.sum(1), torch.ones(7, dtype=torch.float64))
    assert torch.allclose(w[:, 0], torch.tensor([1, 1, 0.5, 0, 0, 0, 0], dtype=torch.float64))
    assert torch.allclose(w[5], torch.tensor([0, 0.5, 0.5], dtype=torch.float64))
    x = poses(1, seed=6).expand(3, J, 3, 3)
    t = torch.tensor([0.05, 0.05 * (1 - 1e-7), 0.05 * (1 + 1e-7)], dtype=torch.float64)
    with torch.no_grad():
        out = model.score(x, t)
        mix = 0.5 * e0.score(x[:1], t[:1]) + 0.5 * e1.score(x[:1], t[:1])
        assert torch.allclose(out[:1], mix, atol=1e-12)
        assert torch.allclose(out[1], out[2], atol=1e-5)  # no step at the edge


def test_the_multiband_divergence_and_gradients():
    model, _, _ = multiband(blend=1.5)
    x = poses(5, seed=7)
    t = torch.tensor([0.01, 0.04, 0.06, 0.25, 0.8], dtype=torch.float64)  # pure, blended, blended, blended, base
    with torch.no_grad():
        v, div = model.velocity_and_divergence(x, t)
        assert torch.allclose(v, model.velocity(x, t), atol=1e-12)
        numeric = torch.zeros(5, dtype=torch.float64)
        for joint in range(J):
            for i in range(3):
                d = torch.zeros(5, J, 3, dtype=torch.float64)
                d[:, joint, i] = 1e-5
                numeric += (model.velocity(exp_frame(x, d), t) - model.velocity(exp_frame(x, -d), t))[:, joint, i] / 2e-5
        assert torch.allclose(div, numeric, atol=1e-6)
        assert torch.isfinite(model.log_prob(x)).all()
    xg = x.clone().requires_grad_(True)
    model.score(xg, t).square().sum().backward()
    assert torch.isfinite(xg.grad).all() and (xg.grad.abs().sum(dim=(1, 2, 3)) > 0).all()


def test_the_multiband_saves_and_checks(tmp_path):
    model, base, experts = multiband(blend=1.5)
    save_model(model, tmp_path / "m")
    loaded = load_model(tmp_path / "m").double()
    x, t = poses(3), torch.tensor([0.01, 0.06, 0.4], dtype=torch.float64)
    with torch.no_grad():
        assert torch.allclose(loaded.score(x, t), model.score(x, t))
    assert loaded.edges == [0.05, 0.2] and loaded.blend == 1.5
    args = {k: v for k, v in base.build_args.items() if k not in ("name", "num_joints")}
    eb = [e.build_args for e in experts]
    with pytest.raises(ValueError, match="overlap"):
        build_model("rsgm_multiband", J, experts=eb, edges=[0.05, 0.08], blend=1.5, **args)
    with pytest.raises(ValueError, match="training range"):
        build_model("rsgm_multiband", J, experts=eb, edges=[0.05, 0.4], blend=1.5, **args)
    with pytest.raises(ValueError, match="one edge per expert"):
        build_model("rsgm_multiband", J, experts=eb, edges=[0.05], **args)


def test_make_band_model_joins_several_runs(tmp_path):
    base = rsgm(0).float().eval()
    experts = [rsgm(1, loss_t_max=0.3).float().eval(), rsgm(2, loss_t_min=0.01, loss_t_max=0.5).float().eval()]
    for folder, m in [("base", base)] + [(f"e{i}", e) for i, e in enumerate(experts)]:
        save_model(m, tmp_path / folder)
        save_model(m, tmp_path / folder, weights="weights_ema")
    spec = importlib.util.spec_from_file_location("make_band_model", ROOT / "scripts/make_band_model.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.make_multi(tmp_path / "base", [tmp_path / "e0", tmp_path / "e1"], [0.05, 0.2])
    x, t = poses(3).float(), torch.tensor([0.02, 0.1, 0.5])
    with torch.no_grad():
        out = model.score(x, t)
        for member, row in ((experts[0], 0), (experts[1], 1), (base, 2)):
            assert torch.allclose(out[row:row + 1], member.score(x[row:row + 1], t[row:row + 1]), atol=1e-6)


def test_log_bands():
    from hp.models.band import log_bands

    edges, ranges = log_bands(3)
    assert edges == [0.0062, 0.019, 0.06]
    assert ranges[0] == (0.002, round(0.0062 * 1.5, 6)) and ranges[2] == (round(0.019 / 1.5, 6), 0.09)
    for k in (1, 2, 5, 7):
        edges, ranges = log_bands(k)
        assert len(edges) == len(ranges) == k and edges[-1] == 0.06
        assert all(a < b for a, b in zip(edges, edges[1:]))
        lower = [0.002] + edges[:-1]
        assert all(lo <= a and b <= hi for (lo, hi), a, b in zip(ranges, lower, edges))  # each band inside its range
    with pytest.raises(ValueError):
        log_bands(0)


def test_members_average_the_experts_of_a_band(tmp_path):
    """members = 2: each band's score is the mean of its two experts; the base above the last edge; the divergence is
    the mean's; it saves and loads."""
    base = rsgm(0)
    experts = [rsgm(1, loss_t_max=0.3), rsgm(2, loss_t_max=0.3), rsgm(3, loss_t_min=0.01, loss_t_max=0.5),
               rsgm(4, loss_t_min=0.01, loss_t_max=0.5)]  # band 0: experts 0, 1; band 1: experts 2, 3
    args = {k: v for k, v in base.build_args.items() if k not in ("name", "num_joints")}
    model = build_model("rsgm_multiband", J, experts=[e.build_args for e in experts], edges=[0.05, 0.2], members=2,
                        **args).double()
    state = base.state_dict()
    for i, e in enumerate(experts):
        state |= {f"experts.{i}.{k}": v for k, v in e.state_dict().items()}
    model.load_state_dict(state)
    model.eval()
    x = poses(4, seed=8)
    t = torch.tensor([0.01, 0.04, 0.1, 0.6], dtype=torch.float64)
    with torch.no_grad():
        out = model.score(x, t)
        for (a, b), rows in (((experts[0], experts[1]), [0, 1]), ((experts[2], experts[3]), [2])):
            assert torch.allclose(out[rows], (a.score(x[rows], t[rows]) + b.score(x[rows], t[rows])) / 2, atol=1e-12)
        assert torch.allclose(out[3:], base.eval().score(x[3:], t[3:]), atol=1e-12)
        v, div = model.velocity_and_divergence(x, t)
        numeric = torch.zeros(4, dtype=torch.float64)
        for joint in range(J):
            for i in range(3):
                d = torch.zeros(4, J, 3, dtype=torch.float64)
                d[:, joint, i] = 1e-5
                numeric += (model.velocity(exp_frame(x, d), t) - model.velocity(exp_frame(x, -d), t))[:, joint, i] / 2e-5
        assert torch.allclose(div, numeric, atol=1e-6)
    save_model(model, tmp_path / "m")
    loaded = load_model(tmp_path / "m").double()
    assert loaded.members == 2
    with torch.no_grad():
        assert torch.allclose(loaded.score(x, t), out)
    with pytest.raises(ValueError, match="one edge per expert"):
        build_model("rsgm_multiband", J, experts=[e.build_args for e in experts[:3]], edges=[0.05, 0.2], members=2,
                    **args)
    from hp.hmr.anneal import score_jacobian  # the anneal (denoising, mesh recovery) splits the bands itself
    field, _ = score_jacobian(model, x, t)
    assert torch.allclose(field, out, atol=1e-10)


def test_make_ensemble_model_averages_cascades(tmp_path):
    base = rsgm(0).float().eval()
    for c in (0, 1):
        experts = [rsgm(10 + c, loss_t_max=0.3).float().eval(), rsgm(20 + c, loss_t_min=0.01, loss_t_max=0.5).float().eval()]
        args = {k: v for k, v in base.build_args.items() if k not in ("name", "num_joints")}
        m = build_model("rsgm_multiband", J, experts=[e.build_args for e in experts], edges=[0.05, 0.2], **args)
        state = base.state_dict()
        for i, e in enumerate(experts):
            state |= {f"experts.{i}.{k}": v for k, v in e.state_dict().items()}
        m.load_state_dict(state)
        save_model(m, tmp_path / f"c{c}")
        save_model(m, tmp_path / f"c{c}", weights="weights_ema")
    spec = importlib.util.spec_from_file_location("make_ensemble_model", ROOT / "scripts/make_ensemble_model.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    cascades = [tmp_path / "c0", tmp_path / "c1"]
    model = module.make(cascades)
    a, b = (load_model(c, "cpu", "weights_ema") for c in cascades)
    x, t = poses(3).float(), torch.tensor([0.02, 0.1, 0.5])
    with torch.no_grad():
        assert torch.allclose(model.score(x, t), (a.score(x, t) + b.score(x, t)) / 2 * torch.tensor([1, 1, 0.0])[:, None, None]
                              + a.score(x, t) * torch.tensor([0, 0, 1.0])[:, None, None], atol=1e-6)
