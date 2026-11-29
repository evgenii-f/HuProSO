"""RSGM conditioned on how rare a pose is (condition="rarity"): the frozen Fisher energy of its groups of joints, the
null condition, the hiding in the loss and the bank of conditions of sample()."""
import roma
import torch
import pytest

from hp.models import build_model
from hp.models import conditioning
from hp.models.fisher_energy import GROUPS, FisherEnergy
from hp.models.io import load_model, save_model
from hp.models.so3_harmonics import wigner_d

J = 19
D = 9 * J


def random_fit(path, seed=0):
    """A fit file of boltzmann.py with random parameters (degrees 2 and 3)."""
    g = torch.Generator().manual_seed(seed)
    block = torch.arange(D) // 9
    state = {"a": torch.randn(D, generator=g, dtype=torch.float64),
             "m": 0.3 * torch.randn(D, D, generator=g, dtype=torch.float64),
             "upper": (block[:, None] < block[None, :]).double(),
             "c": 0.5 * torch.randn(J, 74, generator=g, dtype=torch.float64)}
    torch.save({"state": state, "degrees": [2, 3]}, path)
    return state


def reference_energy(state, x):
    """The energy as boltzmann.Boltzmann computes it: -<a, v> - v^T W v / 2 with W = M + M^T (j < k) - <C, D^{2,3}>."""
    v = x.reshape(-1, D)
    w = state["m"] * state["upper"]
    e = -(v @ state["a"]) - 0.5 * ((v @ (w + w.T)) * v).sum(-1)
    d = torch.cat([wigner_d(x, l).flatten(-2) for l in (2, 3)], -1)
    return e - (d * state["c"]).sum((-1, -2))


def poses(n, seed=0, dtype=torch.float64):
    """Uniform random poses, the same for the same seed (unit quaternions of one generator)."""
    q = torch.randn(n * J, 4, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)
    return roma.unitquat_to_rotmat(q / q.norm(dim=-1, keepdim=True)).reshape(n, J, 3, 3).to(dtype)


def model_with(tmp_path, **kwargs):
    path = tmp_path / "fit.pt"
    if not path.is_file():
        random_fit(path)
    args = dict(num_joints=J, net="timeres", net_width=32, net_blocks=1, condition="rarity", rarity_fit=str(path),
                rarity_mean=[0.0, 0.0, 0.0], rarity_std=[10.0, 10.0, 10.0], rarity_bank=64, sample_steps=3,
                likelihood_steps=2)
    args.update(kwargs)
    return build_model("rsgm", **args)


def test_the_groups_add_up_to_the_energy_of_the_fit(tmp_path):
    state = random_fit(tmp_path / "fit.pt")
    energy = FisherEnergy().double()
    energy.load_fit(tmp_path / "fit.pt")
    x = poses(5)
    assert torch.allclose(energy.energy(x), reference_energy(state, x), atol=1e-9)
    assert torch.allclose(energy.groups(x).sum(-1), reference_energy(state, x), atol=1e-9)
    assert sorted(j for g in GROUPS.values() for j in g) == list(range(J))


def test_a_fit_of_other_degrees_is_refused(tmp_path):
    random_fit(tmp_path / "fit.pt")
    with pytest.raises(ValueError, match="degrees"):
        FisherEnergy(degrees=(2,)).load_fit(tmp_path / "fit.pt")


def test_the_condition_is_the_z_scored_group_energies(tmp_path):
    model = model_with(tmp_path, rarity_mean=[1.0, 2.0, 3.0], rarity_std=[2.0, 4.0, 8.0])
    x = poses(4)
    raw = model.rarity_energy.double().groups(x)
    expected = (raw - torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)) / torch.tensor([2.0, 4.0, 8.0],
                                                                                         dtype=torch.float64)
    assert torch.allclose(model.rarity_condition(x).double(), expected, atol=1e-4)


def test_settings_of_the_rarity_condition_are_checked(tmp_path):
    with pytest.raises(ValueError, match="rarity_mean"):
        model_with(tmp_path, rarity_mean=None)
    with pytest.raises(ValueError, match="cond_mask"):
        model_with(tmp_path, cond_mask="random")
    with pytest.raises(ValueError, match="3 entries"):
        model_with(tmp_path, rarity_std=[1.0, 1.0])


def test_drop_groups_hides_the_whole_condition_or_single_entries():
    cond = torch.zeros(200_000, 3)
    out = conditioning.drop_groups(cond, 0.2, torch.Generator().manual_seed(0))
    hidden = torch.isnan(out)
    assert abs(hidden.all(1).float().mean() - (0.2 + 0.8 * 0.2 ** 3)) < 0.005
    assert abs(hidden.float().mean() - (0.2 + 0.8 * 0.2)) < 0.005


def test_an_unknown_entry_is_its_mask_bit_whatever_its_value_and_no_condition_is_the_null_one(tmp_path):
    model = model_with(tmp_path)
    c = torch.tensor([[0.5, float("nan"), -1.0]])
    assert torch.equal(model.cond_features(c, 1), model.cond_features(torch.tensor([[0.5, float("nan"), -1.0]]), 1))
    null = torch.full((2, 3), float("nan"))
    assert torch.equal(model.cond_features(None, 2), model.cond_features(null, 2))
    assert not torch.equal(model.cond_features(torch.zeros(2, 3), 2), model.cond_features(null, 2))
    x, t = poses(2, dtype=torch.float32), torch.full((2,), 0.3)
    for p in model.parameters():  # leave the zero init of the output, so that the condition reaches the score
        torch.nn.init.normal_(p, std=0.1)
    assert torch.equal(model.score(x, t), model.score(x, t, model.cond_features(null, 2)))
    assert not torch.allclose(model.score(x, t), model.score(x, t, model.cond_features(torch.zeros(2, 3), 2)))


def test_the_training_loss_fills_the_bank_and_the_validation_loss_does_not(tmp_path):
    model = model_with(tmp_path)
    x = poses(40, dtype=torch.float32)
    model.eval()
    assert torch.isfinite(model.loss(x)) and int(model.rarity_count) == 0
    assert model.loss(x).item() == model.loss(x).item()
    model.train()
    model.loss(x)
    model.loss(poses(40, seed=1, dtype=torch.float32))
    assert int(model.rarity_count) == 80
    bank = model.rarity_bank  # a ring: 80 conditions in 64 places
    first, second = model.rarity_condition(x), model.rarity_condition(poses(40, seed=1, dtype=torch.float32))
    assert torch.allclose(bank[16:40], first[16:], atol=1e-5)
    assert torch.allclose(bank[40:], second[:24], atol=1e-5) and torch.allclose(bank[:16], second[24:], atol=1e-5)


def test_sample_draws_its_conditions_from_the_bank_and_needs_one(tmp_path):
    model = model_with(tmp_path).eval()
    with pytest.raises(RuntimeError, match="bank"):
        model.sample(3)
    model.train()
    model.loss(poses(10, dtype=torch.float32))
    model.eval()
    assert model.sample(3).shape == (3, J, 3, 3)
    assert model.sample(3, torch.zeros(3, 3)).shape == (3, J, 3, 3)
    assert model.sample_ode(2).shape == (2, J, 3, 3)
    assert torch.isfinite(model.log_prob(poses(2, dtype=torch.float32))).all()


def test_the_energy_must_be_loaded(tmp_path):
    model = model_with(tmp_path, rarity_fit=str(tmp_path / "missing.pt"))
    with pytest.raises(RuntimeError, match="not loaded"):
        model.loss(poses(4, dtype=torch.float32))


def test_the_energy_and_the_bank_are_saved_with_the_weights(tmp_path):
    model = model_with(tmp_path)
    model.train()
    model.loss(poses(10, dtype=torch.float32))
    save_model(model, tmp_path / "run")
    (tmp_path / "fit.pt").unlink()  # the loaded model has the energy from its weights alone
    loaded = load_model(tmp_path / "run")
    x = poses(3, dtype=torch.float32)
    assert torch.equal(loaded.rarity_condition(x), model.rarity_condition(x))
    assert torch.equal(loaded.rarity_bank, model.rarity_bank) and int(loaded.rarity_count) == 10
