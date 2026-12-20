"""A continuum of noise-level experts (hp.models.continuum): its two paths agree, it starts as its base, it is the base
from t_off on, and as the length goes to 0 it is the hard cascade of MultiBandRSGM with the same experts."""
import copy
import math

import pytest
import roma
import torch

from hp.models.registry import build_model

J = 4
BANDS = [[0.002, 0.009], [0.004, 0.03], [0.013, 0.09]]


def poses(n, seed=0):
    return roma.random_rotmat(n * J, generator=torch.Generator().manual_seed(seed), dtype=torch.float64).reshape(n, J, 3, 3)


def base_args(**kwargs):
    return dict(net="timeres", net_width=32, net_blocks=1, net_embed=16, dropout=0.0, net_level="t", net_zero_init=False,
                net_time_in="input", net_time_embed="scalar", beta_f=7.5, sample_steps=4, likelihood_steps=4, **kwargs)


def rsgm(seed=0, **kwargs):
    torch.manual_seed(seed)
    return build_model("rsgm", J, **base_args(**kwargs)).double().eval()


def continuum(base, seed=None, **kwargs):
    args = dict(centres=5, length=0.5, t_low=0.002, t_full=0.06, t_off=0.09, bands=BANDS) | kwargs
    model = build_model("rsgm_continuum", J, **base_args(loss_t_max=0.09), **args).double()
    model.load_state_dict(base.state_dict())
    if seed is not None:
        g = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            for p in model.offsets.values():
                p.copy_(0.3 * torch.randn(p.shape, generator=g, dtype=p.dtype))
    return model.eval()


def times(n, t):
    return torch.full((n,), t, dtype=torch.float64)


def test_it_starts_as_its_base():
    base = rsgm()
    model = continuum(base)
    x = poses(6)
    for t in (0.001, 0.005, 0.03, 0.08, 0.5):
        assert torch.allclose(model.score(x, times(6, t)), base.score(x, times(6, t)))
    mixed = torch.tensor([0.001, 0.005, 0.03, 0.08, 0.5, 0.9], dtype=torch.float64)
    assert torch.allclose(model.score(x, mixed), base.score(x, mixed))


def test_one_time_and_per_sample_paths_agree():
    model = continuum(rsgm(), seed=1)
    x = poses(5)
    for t in (0.001, 0.004, 0.012, 0.05, 0.07):
        shared = model.score(x, times(5, t))
        with model._per_sample():
            dense = model.score(x, times(5, t))
        assert torch.allclose(shared, dense, atol=1e-10)
        assert not torch.allclose(shared, rsgm().score(x, times(5, t)))  # the offsets act below t_off


def test_from_t_off_on_it_is_the_base():
    base = rsgm()
    model = continuum(base, seed=2)
    x = poses(4)
    for t in (0.09, 0.1, 0.4, 1.0):
        assert torch.allclose(model.score(x, times(4, t)), base.score(x, times(4, t)))
    t = torch.tensor([0.003, 0.2, 0.5, 0.95], dtype=torch.float64)  # per sample: the rows from t_off on are the base's
    assert torch.allclose(model.score(x, t)[1:], base.score(x, t)[1:])


def test_a_short_length_gives_the_hard_cascade():
    """centres whose midpoints in log t are the edges 0.006 and 0.02, length 1e-3: below 0.06 every t has one
    expert, as MultiBandRSGM with edges 0.006, 0.02, 0.06 and blend 1."""
    base = rsgm(0)
    experts = [rsgm(i + 1, loss_t_min=lo, loss_t_max=hi) for i, (lo, hi) in enumerate(BANDS)]
    centres = [0.006 ** 2 / 0.011, 0.011, 0.02 ** 2 / 0.011]
    model = continuum(base, centres=centres, length=1e-3)
    with torch.no_grad():
        for key, name in model._linears.items():
            b = base.net.get_submodule(name)
            for j, e in enumerate(experts):
                m = e.net.get_submodule(name)
                model.offsets[key + "_w"][j] = m.weight - b.weight
                model.offsets[key + "_b"][j] = m.bias - b.bias
    args = {k: v for k, v in base.build_args.items() if k not in ("name", "num_joints")}
    cascade = build_model("rsgm_multiband", J, experts=[e.build_args for e in experts], edges=[0.006, 0.02, 0.06],
                          **args).double()
    cascade.load_state_dict(base.state_dict() | {f"experts.{i}.{k}": v for i, e in enumerate(experts)
                                                 for k, v in e.state_dict().items()})
    cascade.eval()
    x = poses(5)
    for t in (0.001, 0.003, 0.0055, 0.0065, 0.015, 0.025, 0.05):
        assert torch.allclose(model.score(x, times(5, t)), cascade.score(x, times(5, t)), atol=1e-10), t
    t = torch.tensor([0.001, 0.0055, 0.0065, 0.025, 0.05], dtype=torch.float64)
    assert torch.allclose(model.score(x, t), cascade.score(x, t), atol=1e-10)


def test_one_offset_for_all_times():
    model = build_model("rsgm_continuum", J, **base_args(), centres=1, length=None).double()
    c = model.coefficients(torch.tensor([0.001, 0.01, 0.06, 0.07, 0.09, 0.5], dtype=torch.float64))
    assert c.shape == (6, 1)
    assert torch.allclose(c[:, 0], torch.tensor([1, 1, 1, 1 - math.log(7 / 6) / math.log(1.5), 0, 0],
                                                 dtype=torch.float64))
    with pytest.raises(ValueError, match="single centre"):
        build_model("rsgm_continuum", J, **base_args(), centres=3, length=None)


def test_the_weights_sum_to_the_envelope():
    model = continuum(rsgm(), centres=16, length=0.25)
    t = torch.exp(torch.linspace(math.log(1e-4), math.log(0.2), 200, dtype=torch.float64))
    c = model.coefficients(t)
    envelope = ((math.log(0.09) - torch.log(t.clamp(0.002, 0.09))) / math.log(1.5)).clamp(0, 1)
    assert torch.allclose(c.sum(1), envelope) and (c >= 0).all()


def test_only_the_offsets_learn():
    model = continuum(rsgm()).train()
    model.loss(poses(32)).backward()
    assert all(p.grad is None for p in model.net.parameters())
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.offsets.values())
    assert any(p.grad.abs().sum() > 0 for p in model.offsets.values())
    assert model.num_parameters() == sum(p.numel() for p in model.offsets.values())


def test_the_bands_draw_the_times_of_the_cascade():
    model = continuum(rsgm())
    t = model.loss_times(torch.rand(300_000, dtype=torch.float64, generator=torch.Generator().manual_seed(0)))
    assert t.min() >= 0.002 and t.max() <= 0.09
    for lo, hi in ((0.002, 0.004), (0.009, 0.013), (0.03, 0.09)):
        expected = sum(max(0.0, min(hi, b) - max(lo, a)) / (b - a) for a, b in BANDS) / 3
        assert abs(float(((t >= lo) & (t < hi)).double().mean()) - expected) < 0.005


def test_the_base_weights_load_and_other_keys_are_refused():
    base = rsgm()
    model = build_model("rsgm_continuum", J, **base_args(), centres=5).double()
    model.load_state_dict(base.state_dict())
    assert all((p == 0).all() for p in model.offsets.values())
    with pytest.raises(RuntimeError, match="do not fit"):
        model.load_state_dict(base.state_dict() | {"net.extra": torch.zeros(1)})
    full = continuum(base, seed=3).state_dict()
    model.load_state_dict(full)  # its own state dict, strictly
    assert all(torch.equal(model.state_dict()[k], v) for k, v in full.items())


def test_a_copy_uses_its_own_offsets():
    """The EMA is a deepcopy of the model: the hooks of the copy must read the copy's offsets."""
    base = rsgm()
    model = continuum(base)
    twin = copy.deepcopy(model)
    with torch.no_grad():
        for p in twin.offsets.values():
            p.normal_(0, 0.3)
    x, t = poses(4), torch.tensor([0.003, 0.01, 0.02, 0.04], dtype=torch.float64)
    assert torch.allclose(model.score(x, t), base.score(x, t))
    assert not torch.allclose(twin.score(x, t), base.score(x, t))


def test_the_divergence_runs_per_sample():
    model = continuum(rsgm(), seed=4)
    x, t = poses(3), times(3, 0.01)
    v, div = model.velocity_and_divergence(x, t)
    assert torch.allclose(v, model.velocity(x, t), atol=1e-10) and torch.isfinite(div).all()
    assert torch.isfinite(model.log_prob(poses(2))).all()


def test_the_kept_parameters_follow_the_offsets():
    """In eval mode the mixed parameters of a time are kept; a change of the offsets or the time renews them."""
    base = rsgm()
    model = continuum(base)
    x, t = poses(4), times(4, 0.01)
    assert torch.allclose(model.score(x, t), base.score(x, t))
    with torch.no_grad():
        for p in model.offsets.values():
            p.normal_(0, 0.3)
    changed = model.score(x, t)
    assert not torch.allclose(changed, base.score(x, t))
    with model._per_sample():
        assert torch.allclose(changed, model.score(x, t), atol=1e-10)
    assert torch.allclose(model.score(x, times(4, 0.02)), model.score(x, times(4, 0.02)))
    with torch.enable_grad():  # the guidance of the inpainting: a gradient with respect to the poses
        y = x.clone().requires_grad_(True)
        (grad,) = torch.autograd.grad(model.score(y, t).sum(), y)
    assert torch.isfinite(grad).all()


def test_from_cascade_gives_the_cascade_back_and_mixes_with_a_longer_length():
    """hp.models.continuum.from_cascade: offsets from the trained experts, the envelope a step at the last edge. A short
    length is the hard cascade; a longer one differs from it below the last edge only, and its offsets are the
    experts' differences from the base."""
    from hp.models.continuum import cascade_centres, from_cascade
    base = rsgm(0)
    experts = [rsgm(i + 1, loss_t_min=lo, loss_t_max=hi) for i, (lo, hi) in enumerate(BANDS)]
    args = {k: v for k, v in base.build_args.items() if k not in ("name", "num_joints")}
    cascade = build_model("rsgm_multiband", J, experts=[e.build_args for e in experts], edges=[0.006, 0.02, 0.06],
                          **args).double()
    cascade.load_state_dict(base.state_dict() | {f"experts.{i}.{k}": v for i, e in enumerate(experts)
                                                 for k, v in e.state_dict().items()})
    cascade.eval()
    c = cascade_centres([0.006, 0.02, 0.06])
    assert math.isclose(math.sqrt(c[0] * c[1]), 0.006) and math.isclose(math.sqrt(c[1] * c[2]), 0.02)
    x = poses(5)
    sharp = from_cascade(cascade, length=1e-3)
    for t in (0.001, 0.003, 0.0055, 0.0065, 0.015, 0.025, 0.05, 0.059, 0.06, 0.2):
        assert torch.allclose(sharp.score(x, times(5, t)), cascade.score(x, times(5, t)), atol=1e-10), t
    smooth = from_cascade(cascade, length=1.0)
    assert not torch.allclose(smooth.score(x, times(5, 0.0065)), cascade.score(x, times(5, 0.0065)))
    for t in (0.06, 0.1, 0.5):
        assert torch.allclose(smooth.score(x, times(5, t)), base.score(x, times(5, t)), atol=1e-10), t
    key, name = next(iter(smooth._linears.items()))
    assert torch.allclose(smooth.offsets[key + "_w"][2], experts[2].net.get_submodule(name).weight
                          - base.net.get_submodule(name).weight)
