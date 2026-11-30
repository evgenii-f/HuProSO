"""The Fisher energy as a base of RSGM (hp.models.fisher_energy, RSGM base="fisher")."""
import roma
import torch

from hp.models.fisher_energy import FisherEnergy
from hp.models import build_model
from hp.models.io import load_model, save_model
from hp.models.rsgm import exp_frame

J, D = 19, 171


def fake_fit(path, degrees=(2, 3), seed=0):
    g = torch.Generator().manual_seed(seed)
    block = torch.arange(D) // 9
    state = {"a": torch.randn(D, generator=g, dtype=torch.float64),
             "m": 0.1 * torch.randn(D, D, generator=g, dtype=torch.float64),
             "upper": (block[:, None] < block[None, :]).double(),
             "c": torch.randn(J, sum((2 * l + 1) ** 2 for l in degrees), generator=g, dtype=torch.float64)}
    torch.save({"state": state, "degrees": list(degrees), "ridge": 1e-4}, path)
    return state


def test_energy_matches_the_formula(tmp_path):
    state = fake_fit(tmp_path / "fit.pt", degrees=())
    e = FisherEnergy(J, ()).from_fit(tmp_path / "fit.pt").double()
    x = roma.random_rotmat(8 * J, dtype=torch.float64).reshape(8, J, 3, 3)
    v = x.reshape(8, D)
    w = state["m"] * state["upper"]
    expected = -(v @ state["a"]) - 0.5 * ((v @ (w + w.T)) * v).sum(-1)
    assert torch.allclose(e.energy(x), expected, atol=1e-8)


def test_score_is_minus_the_gradient_in_the_frame(tmp_path):
    fake_fit(tmp_path / "fit.pt")
    e = FisherEnergy(J).from_fit(tmp_path / "fit.pt").double()
    x = roma.random_rotmat(4 * J, dtype=torch.float64).reshape(4, J, 3, 3)
    score = e.score(x)
    h = 1e-6
    for j, c in ((0, 0), (7, 1), (18, 2)):
        d = torch.zeros(4, J, 3, dtype=torch.float64)
        d[:, j, c] = h
        fd = (e.energy(exp_frame(x, d)) - e.energy(exp_frame(x, -d))) / (2 * h)
        assert torch.allclose(score[:, j, c], -fd, rtol=1e-5, atol=1e-6)


def test_rsgm_base_adds_the_shrunk_score_and_survives_saving(tmp_path):
    fake_fit(tmp_path / "fit.pt")
    torch.manual_seed(0)
    model = build_model("rsgm", num_joints=J, net="timeres", net_width=32, net_blocks=1, base="fisher",
                        base_fit=str(tmp_path / "fit.pt"))
    model.eval()
    x = roma.random_rotmat(5 * J).reshape(5, J, 3, 3)
    t = torch.rand(5)
    a = 1 / (1 + model.joint_s(t) / model.base_s0)
    expected = model.net_score(x, t) + a[..., None] * model.base_energy.score(x)
    assert torch.allclose(model.score(x, t), expected, atol=1e-5)
    save_model(model, tmp_path / "run")
    (tmp_path / "fit.pt").unlink()  # the energy comes back from the weights alone
    loaded = load_model(tmp_path / "run")
    assert torch.allclose(loaded.score(x, t), model.score(x, t), atol=1e-5)
    assert float(loaded.base_energy.coupling.abs().sum()) > 0
