"""EDM2's training (magnitude-preserving network, isqrt schedule, post-hoc EMA) and the L-BFGS of D-Flow."""
import math

import numpy as np
import pytest
import roma
import torch
from test_trainer import Poses, config, make_gaussian  # noqa: F401  (make_gaussian is a fixture)

from hp.models.dflow import _RotationLatent, lbfgs_dflow, riemannian_adam_dflow
from hp.models.score_nets import MPLinear, TimeResNet, mp_silu, mp_sum
from hp.training import Trainer
from hp.training.phema import coefficients, exp_to_std, reconstruct, snapshots, std_to_exp


def mp_net():
    return TimeResNet(12, 6, 64, 2, 32, 0.0, "input", "scalar", True, False, False, mp=True)


def test_the_mp_network_starts_at_zero_and_keeps_unit_rows():
    torch.manual_seed(0)
    net = mp_net().train()
    out = net(torch.randn(8, 12), torch.rand(8))
    assert torch.equal(out, torch.zeros_like(out))  # out_gain starts at 0
    for m in net.modules():
        if isinstance(m, MPLinear):  # forced weight normalization: rows of rms 1 after a training pass
            rms = m.weight.pow(2).mean(1).sqrt()
            assert torch.allclose(rms, torch.ones_like(rms), atol=1e-3)


def test_mp_layers_preserve_the_magnitude():
    torch.manual_seed(1)
    x = torch.randn(20000, 256)
    assert mp_silu(x).pow(2).mean().item() == pytest.approx(1.0, abs=0.03)
    assert mp_sum(x, torch.randn_like(x)).pow(2).mean().item() == pytest.approx(1.0, abs=0.02)
    layer = MPLinear(256, 128).eval()
    assert layer(x).pow(2).mean().item() == pytest.approx(1.0, abs=0.03)


def test_the_mp_network_rejects_other_configurations():
    with pytest.raises(ValueError):
        TimeResNet(12, 6, 64, 2, 32, 0.0, "layers", "scalar", True, False, False, mp=True)


def test_the_isqrt_schedule_ramps_up_and_decays(make_gaussian):  # noqa: F811
    trainer = Trainer(make_gaussian(), Poses(), None, config(max_iterations=16, scheduler="isqrt", warmup_steps=2,
                                                             lr_ref_steps=4, valid_interval=1))
    lrs = []
    trainer.fit(callback=lambda step, _: lrs.append(trainer.optimizer.param_groups[0]["lr"]))
    assert lrs[0] == pytest.approx(0.05)  # (step + 1) / 2 = 1 after the first step
    assert lrs[3] == pytest.approx(0.05)
    assert lrs[15] == pytest.approx(0.05 / math.sqrt(16 / 4))


def test_profile_widths_round_trip():
    for std in (0.02, 0.05, 0.1, 0.2):
        assert exp_to_std(std_to_exp(std)) == pytest.approx(std, rel=1e-9)


def test_a_kept_profile_is_reconstructed_by_its_own_last_snapshot():
    steps = list(range(100, 1001, 100))
    x = coefficients(steps * 2, [0.05] * 10 + [0.1] * 10, 1000, 0.1)
    assert x[19] == pytest.approx(1.0, abs=1e-6) and abs(x[:19]).max() < 1e-6
    x = coefficients(steps * 2, [0.05] * 10 + [0.1] * 10, 1000, 0.07)  # in between: a mix that sums to 1
    assert x.sum() == pytest.approx(1.0)


def test_post_hoc_ema_snapshots_are_written_and_reconstructed(make_gaussian, tmp_path):  # noqa: F811
    trainer = Trainer(make_gaussian(), Poses(), None, config(max_iterations=8, phema_stds=[0.05, 0.1], phema_every=2),
                      run_dir=tmp_path)
    trainer.fit()
    found = snapshots(tmp_path)
    assert [(s, std) for s, std, _ in found] == [(s, std) for s in (2, 4, 6, 8) for std in (0.05, 0.1)]
    weights = reconstruct(tmp_path, 0.1)
    kept = trainer.phema.models[1].state_dict()
    for k, v in weights.items():
        assert torch.allclose(v, kept[k].float(), atol=2e-3)  # float16 snapshots


class Identity(_RotationLatent):  # x_1 = x_0, no running cost
    def generate(self, x, per_sample=False):
        return x, x.new_zeros(x.shape[0]) if per_sample else x.new_zeros(())


def _problem(n=3, joints=5):
    torch.manual_seed(3)
    start = roma.random_rotmat(n * joints).view(n, joints, 3, 3).double()
    target = roma.random_rotmat(n * joints).view(n, joints, 3, 3).double()
    scale = torch.linspace(0.5, 3.0, joints, dtype=torch.float64)[:, None]  # an ill-conditioned objective

    def loss(x, per_sample=True):
        r = roma.rotmat_to_rotvec(target.transpose(-1, -2) @ x)
        f = (scale * r).pow(2).sum((-1, -2))
        return f if per_sample else f.mean()
    return start, target, loss


def test_lbfgs_reaches_the_target_where_adam_does_not():
    start, target, loss = _problem()
    x = lbfgs_dflow(Identity(), loss, start, steps=40, lr=0.1, running_weight=0.0)
    assert roma.rotmat_geodesic_distance(x, target).max() < 1e-3
    adam = riemannian_adam_dflow(Identity(), lambda x: loss(x).mean(), start, steps=40, lr=0.1, running_weight=0.0)
    assert roma.rotmat_geodesic_distance(adam, target).max() > 1e-2


def test_lbfgs_treats_every_pose_on_its_own():
    start, _, loss = _problem()
    alone = lbfgs_dflow(Identity(), lambda x: loss(x)[:1] if x.shape[0] == 1 else loss(x), start[:1], steps=15,
                        lr=0.1, running_weight=0.0)
    together = lbfgs_dflow(Identity(), loss, start, steps=15, lr=0.1, running_weight=0.0)
    assert torch.allclose(alone[0], together[0], atol=1e-10)


def test_lbfgs_never_increases_the_objective():
    start, _, loss = _problem()
    before = loss(start)
    after = loss(lbfgs_dflow(Identity(), loss, start, steps=5, lr=3.0, running_weight=0.0))
    assert (after <= before + 1e-12).all() and np.isfinite(after.numpy()).all()
