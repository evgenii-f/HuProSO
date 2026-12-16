"""RSGM on SO(3)^J (hp/models/rsgm.py).

The main checks put the exact score of a known distribution into the model (an "oracle"): data from IGSO(3) around
a mean mu with time s0, so p_t is IGSO(3) around mu with time s0 + s(t). Then log_prob must give the analytic
density and sample() must draw from it. That tests the ODE, the divergence, the base measure and the sampler
without any training.
"""
import math

import pytest
import roma
import torch

from hp.models import build_model, igso3
from hp.models.rsgm import PARENTS19, RSGM, connected_parts, exp_frame
from test_igso3 import ks_distance


def log_map(r: torch.Tensor) -> torch.Tensor:
    """Rotation vectors of rotations [..., 3, 3] with angles in (0, pi), in plain ops (torch.func can vmap it)."""
    angle = torch.arccos(((r.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1, 1))
    axis = torch.stack([r[..., 2, 1] - r[..., 1, 2], r[..., 0, 2] - r[..., 2, 0], r[..., 1, 0] - r[..., 0, 1]], -1)
    return axis / axis.norm(dim=-1, keepdim=True) * angle[..., None]


class Oracle(RSGM):
    """RSGM with the exact score of data from IGSO(3) around mu with time s0."""

    s0 = 0.1

    def __init__(self, num_joints, **kwargs):
        super().__init__(num_joints, hidden=[4], **kwargs)
        self.double()
        self.mu = roma.random_rotmat(num_joints, generator=torch.Generator().manual_seed(1)).double()

    def score(self, x, t, f=None):
        v = log_map(self.mu.transpose(-1, -2) @ x)
        angle = v.norm(dim=-1)
        return (igso3.d_log_density(angle, self.s0 + self.s(t)[:, None]) / angle)[..., None] * v

    def data(self, n, seed=0):
        """n poses from the oracle's distribution and their angles to mu."""
        generator = torch.Generator().manual_seed(seed)
        angles = igso3.AngleSampler(1e-3, 1.0).sample(torch.full((n, self.num_joints), self.s0), generator)
        poses = exp_frame(self.mu.expand(n, -1, 3, 3), angles[..., None] * igso3.random_axes((n, self.num_joints), generator))
        return poses, angles


def test_log_prob_of_the_oracle_is_the_analytic_density():
    # beta_f = 20: p_1 is uniform to 1e-8, so the only error left is the ODE solver's
    model = Oracle(2, beta_f=20.0, likelihood_steps=100)
    poses, angles = model.data(300)
    exact = igso3.log_density(angles, model.s0 + model.s(torch.tensor(model.eps))).sum(-1)
    error = model.log_prob(poses) - exact
    assert error.mean().abs() < 0.01 and error.abs().max() < 0.1


def test_with_the_default_schedule_the_likelihood_is_off_only_by_the_base_mismatch():
    """beta_f = 6 (the JAX so3 experiment): p_1 is not quite uniform, which costs about 0.01 nats per joint."""
    model = Oracle(2, likelihood_steps=100)
    poses, angles = model.data(300)
    exact = igso3.log_density(angles, model.s0 + model.s(torch.tensor(model.eps))).sum(-1)
    assert (model.log_prob(poses) - exact).mean().abs() < 0.05


def test_samples_of_the_oracle_follow_its_distribution():
    model = Oracle(2, beta_f=20.0, sample_steps=200)
    torch.manual_seed(0)
    angles = log_map(model.mu.transpose(-1, -2) @ model.sample(10_000)).norm(dim=-1)
    for joint in range(2):
        assert ks_distance(angles[:, joint], model.s0) < 1.63 / math.sqrt(10_000)


# The ODE with Euler needs ~1000 steps here (Euler-Maruyama 200), and more with "edm": rho = 7 spends the steps on
# noise levels far below the scale of the oracle's data (s0 = 0.1), while Heun with "edm" passes with 20.
@pytest.mark.parametrize("sampler, schedule, steps", [("heun", "uniform", 50), ("heun", "edm", 20), ("euler", "uniform", 1000)])
def test_the_other_samplers_of_the_oracle_follow_its_distribution(sampler, schedule, steps):
    model = Oracle(2, beta_f=20.0, sample_steps=steps, sampler=sampler, schedule=schedule)
    torch.manual_seed(0)
    angles = log_map(model.mu.transpose(-1, -2) @ model.sample(10_000)).norm(dim=-1)
    for joint in range(2):
        assert ks_distance(angles[:, joint], model.s0) < 1.63 / math.sqrt(10_000)


def test_heun_is_second_order():
    """Without noise the error of the end point against a fine solution falls as h^2 for Heun and as h for Euler."""
    model = Oracle(2, beta_f=20.0)  # one oracle: a new one has another mu

    def end(sampler, steps):
        model.sampler, model.sample_steps = sampler, steps
        torch.manual_seed(0)
        return model.sample(200)

    reference = end("heun", 1000)
    for sampler, order in (("heun", 2), ("euler", 1)):
        errors = [(log_map(reference.transpose(-1, -2) @ end(sampler, steps)).norm(dim=-1)).mean() for steps in (20, 40)]
        assert abs(math.log2(errors[0] / errors[1]) - order) < 0.35


def test_the_edm_schedule_runs_from_1_to_eps_with_the_small_steps_at_the_end():
    model = RSGM(2, hidden=[4], schedule="edm")
    times = model.sample_times(10)
    steps = -times.diff()
    assert times[0] == 1.0 and times[-1] == model.eps and (steps > 0).all() and steps[-1] < steps[0] / 100
    assert torch.allclose(model.s(model.t_of_s(model.s(times))), model.s(times))


def test_the_sampler_settings_are_checked_and_counted():
    assert RSGM(2, hidden=[4], sampler="heun", sample_steps=10).sample_nfe == 20
    assert RSGM(2, hidden=[4], sample_steps=10).sample_nfe == 10
    with pytest.raises(ValueError):
        RSGM(2, hidden=[4], sampler="rk4")
    with pytest.raises(ValueError):
        RSGM(2, hidden=[4], schedule="cosine")


def test_ode_samples_of_the_oracle_follow_its_distribution_and_are_a_map_of_the_start():
    model = Oracle(2, beta_f=20.0, sample_steps=100)
    torch.manual_seed(0)
    start = roma.random_rotmat(10_000 * 2).double().reshape(10_000, 2, 3, 3)
    poses = model.sample_ode(10_000, start=start)
    angles = log_map(model.mu.transpose(-1, -2) @ poses).norm(dim=-1)
    for joint in range(2):
        assert ks_distance(angles[:, joint], model.s0) < 1.63 / math.sqrt(10_000)
    assert torch.equal(model.sample_ode(5, start=start[:5]), poses[:5])  # deterministic


def test_the_target_of_the_loss_is_the_riemannian_gradient_of_the_heat_kernel():
    """d log f / d omega * u, in the frame of x_t, against autograd of log f(angle(x0^T x_t exp(hat(delta))))."""
    torch.manual_seed(0)
    s = torch.tensor(0.3, dtype=torch.float64)
    x0 = roma.random_rotmat(5).double()
    omega = torch.rand(5, dtype=torch.float64) * 2 + 0.2
    axis = igso3.random_axes((5,))
    xt = exp_frame(x0, omega[:, None] * axis)
    delta = torch.zeros(5, 3, dtype=torch.float64, requires_grad=True)
    angle = log_map(x0.transpose(-1, -2) @ exp_frame(xt, delta)).norm(dim=-1)
    igso3.log_density(angle, s).sum().backward()
    assert torch.allclose(delta.grad, igso3.d_log_density(omega, s)[:, None] * axis, atol=1e-8)


def test_the_divergence_is_the_one_of_finite_differences():
    torch.manual_seed(0)
    model = build_model("rsgm", num_joints=3, hidden=[32, 32]).double()
    x, t = roma.random_rotmat(6 * 3).double().reshape(6, 3, 3, 3), torch.rand(6, dtype=torch.float64)
    with torch.no_grad():
        _, divergence = model.velocity_and_divergence(x, t)
        numeric = torch.zeros(6, dtype=torch.float64)
        for joint in range(3):
            for i in range(3):
                e = torch.zeros(6, 3, 3, dtype=torch.float64)
                e[:, joint, i] = 1e-5
                numeric += (model.velocity(exp_frame(x, e), t) - model.velocity(exp_frame(x, -e), t))[:, joint, i] / 2e-5
    assert torch.allclose(divergence, numeric, atol=1e-6)


def test_the_validation_loss_is_the_same_every_time_and_the_training_loss_is_not():
    model = build_model("rsgm", num_joints=2, hidden=[16])
    pose = roma.random_rotmat(16 * 2).reshape(16, 2, 3, 3)
    model.eval()
    assert model.loss(pose).item() == model.loss(pose).item()
    model.train()
    assert model.loss(pose).item() != model.loss(pose).item()


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs mps")
def test_the_training_loss_stays_finite_on_mps():
    """On mps, a copy that changes device and dtype in one .to() sometimes returns garbage (torch 2.13)."""
    torch.manual_seed(0)
    model = build_model("rsgm", num_joints=19, hidden=[64]).to("mps")
    pose = roma.random_rotmat(256 * 19).reshape(256, 19, 3, 3).to("mps")
    assert all(torch.isfinite(model.loss(pose)) for _ in range(100))


def test_likelihood_weighting_draws_the_times_with_density_beta_over_std_squared():
    model = build_model("rsgm", num_joints=1, hidden=[8], beta_f=10.0, weighting="likelihood")
    t = model.loss_times(torch.rand(50_000, dtype=torch.float64, generator=torch.Generator().manual_seed(0))).sort().values
    assert t.min() >= model.loss_t_min - 1e-12 and t.max() <= 1 + 1e-12
    # the CDF of q(t) ~ beta / std^2 is log(exp(s(t)) - 1), normalized
    log_em1 = lambda tt: torch.log(torch.expm1(model.s(torch.as_tensor(tt, dtype=torch.float64))))
    cdf = (log_em1(t) - log_em1(model.loss_t_min)) / (log_em1(1.0) - log_em1(model.loss_t_min))
    empirical = torch.arange(1, len(t) + 1, dtype=torch.float64) / len(t)
    assert (cdf - empirical).abs().max() < 1.63 / math.sqrt(len(t))
    std = build_model("rsgm", num_joints=1, hidden=[8], beta_f=10.0)
    assert torch.equal(std.loss_times(torch.tensor([0.0, 1.0], dtype=torch.float64)), torch.tensor([std.loss_t_min, 1.0], dtype=torch.float64))
    with pytest.raises(ValueError, match="weighting"):
        build_model("rsgm", num_joints=1, weighting="uniform")


# ---- conditioning on keypoints ----

from hp.data.amass_cfg import AmassJoints4Learning  # noqa: E402
from hp.data.conditions import keypoints  # noqa: E402
from hp.models.io import load_model, save_model  # noqa: E402

J19 = len(AmassJoints4Learning)


def poses19(n, seed=0, dtype=torch.float32):
    return roma.random_rotmat(n * J19, generator=torch.Generator().manual_seed(seed), dtype=dtype).reshape(n, J19, 3, 3)


def test_an_unconditional_model_has_no_condition_weights():
    model = build_model("rsgm", num_joints=2, hidden=[8])
    assert model.cond_dim == 0 and not any(k.startswith("cond_net") for k in model.state_dict())
    with pytest.raises(ValueError):
        model.loss(roma.random_rotmat(2 * 2).reshape(2, 2, 3, 3), torch.zeros(2, 66))


def test_the_condition_sets_cond_dim_and_bad_settings_are_refused():
    assert build_model("rsgm", num_joints=J19, hidden=[8], condition="3D").cond_dim == 66
    assert build_model("rsgm", num_joints=J19, hidden=[8], condition="2D").cond_dim == 44
    with pytest.raises(ValueError):
        build_model("rsgm", num_joints=J19, hidden=[8], cond_dim=66, cond_mask="random")  # a mask needs keypoints
    with pytest.raises(ValueError):
        build_model("rsgm", num_joints=J19, hidden=[8], condition="3D", cond_dim=44)
    with pytest.raises(ValueError):
        build_model("rsgm", num_joints=J19, hidden=[8], condition="3D", cond_mask="joints")


def test_without_a_condition_the_loss_takes_the_keypoints_of_the_poses():
    torch.manual_seed(0)
    model = build_model("rsgm", num_joints=J19, hidden=[16], condition="3D").eval()
    pose = poses19(32)
    assert model.loss(pose).item() == model.loss(pose, keypoints(pose).reshape(32, -1)).item()
    assert model.loss(pose).item() != model.loss(pose, keypoints(poses19(32, seed=1)).reshape(32, -1)).item()


def test_a_hidden_joint_is_its_mask_bit_whatever_its_keypoint():
    torch.manual_seed(0)
    model = build_model("rsgm", num_joints=J19, hidden=[16], condition="3D")
    c = keypoints(poses19(4)).reshape(4, 22, 3)
    a, b = c.clone(), c.clone()
    a[:, 5], b[:, 5] = float("nan"), 0.0
    b[:, 5, 0] = float("nan")  # one NaN coordinate hides the whole joint
    fa, fb = model.cond_features(a.reshape(4, -1), 4), model.cond_features(b.reshape(4, -1), 4)
    assert torch.isfinite(fa).all() and torch.equal(fa, fb)
    assert not torch.equal(fa, model.cond_features(c.reshape(4, -1), 4))


def test_random_masks_hide_half_of_the_joints_on_average(monkeypatch):
    model = build_model("rsgm", num_joints=J19, hidden=[16], condition="3D", cond_mask="random").eval()
    seen = []
    features = model.cond_features
    monkeypatch.setattr(model, "cond_features", lambda cond, batch: seen.append(cond.clone()) or features(cond, batch))
    model.loss(poses19(2000))
    hidden = torch.isnan(seen[0].reshape(2000, 22, 3)).all(-1)
    assert abs(hidden.float().mean().item() - 0.5) < 0.02
    # the share of hidden joints varies from pose to pose (p ~ U(0, 1)), not around a fixed p
    assert hidden.float().mean(1).std() > 0.25


def test_sample_and_log_prob_need_the_condition_and_depend_on_it():
    torch.manual_seed(0)
    model = build_model("rsgm", num_joints=J19, hidden=[16], condition="3D", sample_steps=5, likelihood_steps=3).eval()
    pose = poses19(3)
    c, other = keypoints(pose).reshape(3, -1), keypoints(poses19(3, seed=1)).reshape(3, -1)
    assert model.sample(3, c).shape == (3, J19, 3, 3)
    with pytest.raises(ValueError):
        model.sample(3)
    lp = model.log_prob(pose, c)
    assert lp.shape == (3,) and torch.isfinite(lp).all() and not torch.allclose(lp, model.log_prob(pose, other))


def test_the_conditional_divergence_is_the_one_of_finite_differences():
    torch.manual_seed(0)
    model = build_model("rsgm", num_joints=J19, hidden=[32], condition="2D").double()
    x, t = poses19(4, dtype=torch.float64), torch.rand(4, dtype=torch.float64)
    f = model.cond_features(keypoints(poses19(4, seed=2, dtype=torch.float64), "2D").reshape(4, -1), 4)
    with torch.no_grad():
        _, divergence = model.velocity_and_divergence(x, t, f)
        numeric = torch.zeros(4, dtype=torch.float64)
        for joint in range(J19):
            for i in range(3):
                e = torch.zeros(4, J19, 3, dtype=torch.float64)
                e[:, joint, i] = 1e-5
                numeric += (model.velocity(exp_frame(x, e), t, f) - model.velocity(exp_frame(x, -e), t, f))[:, joint, i] / 2e-5
    assert torch.allclose(divergence, numeric, atol=1e-6)


def test_the_parents_are_those_of_the_skeleton_file():
    from hp.data.conditions import _skeleton
    from hp.models.rsgm import SMPL_PARENTS
    try:
        parents, _ = _skeleton()
    except FileNotFoundError:
        pytest.skip("needs body_models/smpl_skeleton.npz")
    assert parents[1:] == SMPL_PARENTS[1:]


def test_a_global_rotation_is_the_product_along_the_chain_to_the_root():
    from hp.models.rsgm import global_rotations
    pose = poses19(5, dtype=torch.float64)
    names = [joint.name for joint in AmassJoints4Learning]
    g = global_rotations(pose)
    # LeftHand <- LeftElbow <- LeftArm <- LeftShoulder <- Spine2 <- Spine1 <- Spine0 <- root
    chain = ["Spine0", "Spine1", "Spine2", "LeftShoulder", "LeftArm", "LeftElbow", "LeftHand"]
    product = pose[:, names.index(chain[0])]
    for name in chain[1:]:
        product = product @ pose[:, names.index(name)]
    assert torch.allclose(g[:, names.index("LeftHand")], product)
    assert torch.equal(g[:, names.index("LeftUpLeg")], pose[:, names.index("LeftUpLeg")])  # a child of the root


def test_global_inputs_and_time_features_keep_the_divergence_exact():
    torch.manual_seed(0)
    model = build_model("rsgm", num_joints=J19, hidden=[32], inputs="local+global", time_features=4).double()
    assert model.net[0].in_features == 2 * 9 * J19 + 1 + 8
    x, t = poses19(3, dtype=torch.float64), torch.rand(3, dtype=torch.float64)
    with torch.no_grad():
        _, divergence = model.velocity_and_divergence(x, t)
        numeric = torch.zeros(3, dtype=torch.float64)
        for joint in range(J19):
            for i in range(3):
                e = torch.zeros(3, J19, 3, dtype=torch.float64)
                e[:, joint, i] = 1e-5
                numeric += (model.velocity(exp_frame(x, e), t) - model.velocity(exp_frame(x, -e), t))[:, joint, i] / 2e-5
    assert torch.allclose(divergence, numeric, atol=1e-6)
    with pytest.raises(ValueError, match="inputs"):
        build_model("rsgm", num_joints=3, inputs="local+global")
    with pytest.raises(ValueError, match="inputs"):
        build_model("rsgm", num_joints=J19, inputs="global")


def test_a_conditional_model_is_saved_and_loaded(tmp_path):
    torch.manual_seed(0)
    model = build_model("rsgm", num_joints=J19, hidden=[16], condition="3D", cond_mask="random")
    save_model(model, tmp_path)
    loaded = load_model(tmp_path)
    assert loaded.condition == "3D" and loaded.cond_mask == "random"
    c = keypoints(poses19(2)).reshape(2, -1)
    assert torch.equal(model.cond_features(c, 2), loaded.cond_features(c, 2))


def test_the_timeres_net_starts_at_a_zero_score_and_keeps_the_shapes():
    import roma
    model = RSGM(19, net="timeres", net_width=64, net_blocks=2, net_embed=32).eval()
    x = roma.random_rotmat(3 * 19).view(3, 19, 3, 3)
    t = torch.tensor([0.003, 0.1, 0.9])
    assert model.score(x, t).shape == (3, 19, 3)
    assert torch.equal(model.score(x, t), torch.zeros(3, 19, 3))  # the last layer is zero at the start
    assert model.dtype == torch.float32


def test_the_timeres_net_learns_and_samples_and_has_a_likelihood():
    import roma
    torch.manual_seed(0)
    model = RSGM(19, net="timeres", net_width=64, net_blocks=1, net_embed=32, dropout=0.1, sample_steps=5,
                 likelihood_steps=5, inputs="local+global")
    poses = roma.random_rotmat(64 * 19).view(64, 19, 3, 3)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    model.train()
    first = None
    for _ in range(30):
        loss = model.loss(poses)
        first = first if first is not None else float(loss)
        optimizer.zero_grad(); loss.backward(); optimizer.step()
    assert float(loss) < first
    model.eval()
    samples = model.sample(4)
    assert samples.shape == (4, 19, 3, 3) and torch.isfinite(samples).all()
    assert torch.isfinite(model.log_prob(poses[:3])).all()


def test_the_timeres_net_is_saved_and_loaded(tmp_path):
    from hp.models import build_model
    from hp.models.io import load_model, save_model
    import roma
    model = build_model("rsgm", num_joints=19, net="timeres", net_width=32, net_blocks=1, net_embed=16).eval()
    torch.nn.init.normal_(model.net.last.weight)  # a non-trivial score
    save_model(model, tmp_path)
    loaded = load_model(tmp_path)
    x, t = roma.random_rotmat(2 * 19).view(2, 19, 3, 3), torch.tensor([0.01, 0.5])
    assert loaded.net_kind == "timeres" and torch.allclose(loaded.score(x, t), model.score(x, t))


def test_the_timeres_net_refuses_time_features():
    import pytest
    with pytest.raises(ValueError):
        RSGM(19, net="timeres", time_features=4)
    with pytest.raises(ValueError):
        RSGM(19, net="transformer")


def test_timeres_with_every_component_off_is_a_plain_mlp_with_the_level_at_the_input():
    from hp.models.score_nets import TimeResNet
    torch.manual_seed(0)
    net = TimeResNet(20, 6, width=16, blocks=2, time_in="input", time_embed="scalar", residual=False, norm=False,
                     zero_init=False, dropout=0.0)
    layers = [net.first] + [layer for block in net.blocks for layer in block]
    assert all(layer.dense_t is None and isinstance(layer.norm, torch.nn.Identity) for layer in layers)
    mlp = []
    for layer in layers:
        mlp += [layer.dense, torch.nn.SiLU()]
    mlp = torch.nn.Sequential(*mlp, net.last)
    x, level = torch.randn(5, 20), torch.rand(5)
    assert torch.allclose(net(x, level), mlp(torch.cat([x, level[:, None]], 1)), atol=1e-6)


def test_timeres_switches_change_only_their_component():
    from hp.models.score_nets import TimeResNet
    full = TimeResNet(20, 6, width=16, blocks=1)
    assert full.first.dense_t is not None and isinstance(full.first.norm, torch.nn.LayerNorm) and full.residual
    assert torch.equal(full.last.weight, torch.zeros_like(full.last.weight))
    assert TimeResNet(20, 6, width=16, blocks=1, time_in="input").first.dense.in_features == 20 + 256
    assert TimeResNet(20, 6, width=16, blocks=1, time_embed="scalar").first.dense_t.in_features == 1
    assert TimeResNet(20, 6, width=16, blocks=1, zero_init=False).last.weight.abs().sum() > 0
    model = RSGM(19, net="timeres", net_width=16, net_blocks=1, net_level="t")
    x = __import__("roma").random_rotmat(2 * 19).view(2, 19, 3, 3)
    assert model.score(x, torch.tensor([0.01, 0.5])).shape == (2, 19, 3)
    import pytest
    with pytest.raises(ValueError):
        RSGM(19, net="timeres", net_level="sigma")
    with pytest.raises(ValueError):
        TimeResNet(20, 6, time_in="everywhere")


# ---- the z-scored tangent input (inputs="local+z") ----

from hp.models.rsgm import z_statistics  # noqa: E402


def concentrated_poses(n, seed=0):
    """Poses around a random mean M_j with a different spread per joint and per axis (in the frame of M_j)."""
    generator = torch.Generator().manual_seed(seed)
    means = roma.random_rotmat(J19, generator=generator, dtype=torch.float64)
    scale = torch.linspace(0.05, 0.6, J19, dtype=torch.float64)[:, None] * torch.tensor([1.0, 0.5, 0.25], dtype=torch.float64)
    v = torch.randn(n, J19, 3, generator=generator, dtype=torch.float64) * scale
    return exp_frame(means.expand(n, -1, 3, 3), v), means, scale


def test_the_z_statistics_are_the_karcher_mean_and_the_spread_around_it():
    poses, means, scale = concentrated_poses(20_000)
    z_mean, z_std = z_statistics(poses, chunk=7_000)
    m = roma.rotvec_to_rotmat(torch.tensor(z_mean, dtype=torch.float64).reshape(J19, 3))
    logs = roma.rotmat_to_rotvec(m.transpose(-1, -2) @ poses)
    assert logs.mean(0).abs().max() < 1e-9  # the Karcher mean: the logs average to zero
    assert roma.rotmat_geodesic_distance(m, means).max() < 0.02  # near the mean of the generating distribution
    assert torch.allclose(torch.tensor(z_std, dtype=torch.float64).reshape(J19, 3), scale, rtol=0.05)


def z_model(seed=0, **kwargs):
    torch.manual_seed(seed)
    poses, _, _ = concentrated_poses(2_000, seed)
    z_mean, z_std = z_statistics(poses)
    return build_model("rsgm", num_joints=J19, inputs="local+z", z_mean=z_mean, z_std=z_std, **kwargs), poses


def test_the_z_input_is_z_scored_and_kept_as_buffers(tmp_path):
    model, poses = z_model(hidden=[16])
    assert model.net[0].in_features == 9 * J19 + 3 * J19 + 1
    assert {"z_rot", "z_std"} <= set(dict(model.named_buffers()))
    assert not any(name.startswith("z_") for name, _ in model.named_parameters())
    z = roma.rotmat_to_rotvec(model.z_rot.double().transpose(-1, -2) @ poses) / model.z_std.double()
    assert z.mean(0).abs().max() < 1e-4 and (z.std(0) - 1).abs().max() < 1e-4
    save_model(model, tmp_path)
    state = torch.load(tmp_path / "weights.pt", weights_only=True)
    assert torch.equal(state["z_rot"], model.z_rot) and torch.equal(state["z_std"], model.z_std)
    loaded = load_model(tmp_path)
    x, t = poses19(3), torch.tensor([0.01, 0.3, 0.9])
    with torch.no_grad():
        assert torch.equal(model.eval().score(x, t), loaded.score(x, t))


def test_the_timeres_net_takes_the_z_input():
    model, _ = z_model(net="timeres", net_width=64, net_blocks=2, net_embed=32, net_zero_init=False)
    x, t = poses19(3), torch.tensor([0.003, 0.1, 0.9])
    assert model.eval().score(x, t).shape == (3, J19, 3)
    assert torch.isfinite(model.loss(poses19(8)))


def test_the_z_input_keeps_the_divergence_exact():
    model, _ = z_model(hidden=[32])
    model = model.double()
    x, t = poses19(3, dtype=torch.float64), torch.rand(3, dtype=torch.float64)
    with torch.no_grad():
        _, divergence = model.velocity_and_divergence(x, t)
        numeric = torch.zeros(3, dtype=torch.float64)
        for joint in range(J19):
            for i in range(3):
                e = torch.zeros(3, J19, 3, dtype=torch.float64)
                e[:, joint, i] = 1e-5
                numeric += (model.velocity(exp_frame(x, e), t) - model.velocity(exp_frame(x, -e), t))[:, joint, i] / 2e-5
    assert torch.allclose(divergence, numeric, atol=1e-6)


def test_the_z_input_needs_its_statistics_and_only_it_takes_them():
    with pytest.raises(ValueError, match="z_mean"):
        build_model("rsgm", num_joints=J19, inputs="local+z")
    with pytest.raises(ValueError, match="z_mean"):
        build_model("rsgm", num_joints=J19, z_mean=[0.0] * 57, z_std=[1.0] * 57)
    with pytest.raises(ValueError, match="positive"):
        build_model("rsgm", num_joints=J19, inputs="local+z", z_mean=[0.0] * 57, z_std=[0.0] * 57)


# ---- the ACE descriptors at the input (inputs="local+ace") ----

from hp.models.ace_features import AceFeatures, ace_statistics  # noqa: E402

SMALL_ACE = dict(ace_radial=2, ace_angular=1, ace_triple_radial=1, ace_twist=1, ace_hops=1)


def ace_model(seed=0, **kwargs):
    torch.manual_seed(seed)
    poses, _, _ = concentrated_poses(2_000, seed)
    ace = AceFeatures(*(SMALL_ACE[k] for k in ("ace_radial", "ace_angular", "ace_triple_radial", "ace_twist", "ace_hops")))
    mean, std = ace_statistics(ace, poses)
    model = build_model("rsgm", num_joints=J19, inputs="local+ace", ace_mean=mean, ace_std=std, **SMALL_ACE, **kwargs)
    return model, poses, ace


def test_the_ace_input_is_z_scored_and_kept_as_buffers(tmp_path):
    model, poses, ace = ace_model(hidden=[16])
    assert model.net[0].in_features == 9 * J19 + ace.dim + 1
    assert {"ace_mean", "ace_std"} <= set(dict(model.named_buffers()))
    assert not any("ace" in name for name, _ in model.named_parameters())
    z = (model.ace(poses.float()) - model.ace_mean) / model.ace_std
    assert z.mean(0).abs().max() < 1e-3
    free = model.ace_std > 0.1 + 1e-6  # above the std floor of ace_statistics: unit std, below it: less
    assert (z.std(0)[free] - 1).abs().max() < 1e-3 and (z.std(0) <= 1 + 1e-3).all()
    save_model(model, tmp_path)
    state = torch.load(tmp_path / "weights.pt", weights_only=True)
    assert set(k for k in state if "ace" in k) == {"ace_mean", "ace_std"}  # the descriptor tables are rebuilt
    loaded = load_model(tmp_path)
    x, t = poses19(3), torch.tensor([0.01, 0.3, 0.9])
    with torch.no_grad():
        assert torch.equal(model.eval().score(x, t), loaded.score(x, t))


def test_the_timeres_net_takes_the_ace_input():
    model, _, _ = ace_model(net="timeres", net_width=64, net_blocks=2, net_embed=32, net_zero_init=False)
    x, t = poses19(3), torch.tensor([0.003, 0.1, 0.9])
    assert model.eval().score(x, t).shape == (3, J19, 3)
    assert torch.isfinite(model.loss(poses19(8)))


def test_the_ace_input_keeps_the_divergence_exact():
    model, _, _ = ace_model(hidden=[32])
    model = model.double()
    x, t = poses19(3, dtype=torch.float64), torch.rand(3, dtype=torch.float64)
    with torch.no_grad():
        _, divergence = model.velocity_and_divergence(x, t)
        numeric = torch.zeros(3, dtype=torch.float64)
        for joint in range(J19):
            for i in range(3):
                e = torch.zeros(3, J19, 3, dtype=torch.float64)
                e[:, joint, i] = 1e-5
                numeric += (model.velocity(exp_frame(x, e), t) - model.velocity(exp_frame(x, -e), t))[:, joint, i] / 2e-5
    assert torch.allclose(divergence, numeric, atol=1e-6)


def test_the_ace_input_needs_its_statistics_and_only_it_takes_them():
    dim = AceFeatures().dim
    with pytest.raises(ValueError, match="ace_mean"):
        build_model("rsgm", num_joints=J19, inputs="local+ace")
    with pytest.raises(ValueError, match="ace_mean"):
        build_model("rsgm", num_joints=J19, ace_mean=[0.0] * dim, ace_std=[1.0] * dim)
    with pytest.raises(ValueError, match="entries"):
        build_model("rsgm", num_joints=J19, inputs="local+ace", ace_mean=[0.0] * 5, ace_std=[1.0] * 5)
    with pytest.raises(ValueError, match="positive"):
        build_model("rsgm", num_joints=J19, inputs="local+ace", ace_mean=[0.0] * dim, ace_std=[0.0] * dim)


def test_the_plain_log_is_roma_s_away_from_pi():
    from hp.models.rsgm import log_rotations
    r = roma.random_rotmat(10_000, generator=torch.Generator().manual_seed(3), dtype=torch.float64)
    v = roma.rotmat_to_rotvec(r)
    far = v.norm(dim=-1) < math.pi - 1e-3
    assert torch.allclose(log_rotations(r)[far], v[far], atol=1e-9)
    assert torch.equal(log_rotations(torch.eye(3)), torch.zeros(3))


# ---- per-joint noise (joint_scale) ----

from hp.models.rsgm import fit_joint_scale  # noqa: E402


class AnisoOracle(Oracle):
    """The oracle with the Brownian time c_j s(t) per joint: p_t is IGSO(3) around mu with time s0 + c_j s(t)."""

    def score(self, x, t, f=None):
        v = log_map(self.mu.transpose(-1, -2) @ x)
        angle = v.norm(dim=-1)
        return (igso3.d_log_density(angle, self.s0 + self.joint_s(t)) / angle)[..., None] * v


def test_log_prob_of_the_per_joint_oracle_is_the_analytic_density():
    model = AnisoOracle(2, beta_f=20.0, likelihood_steps=100, joint_scale=[1.0, 4.0])
    poses, angles = model.data(300)
    s_eps = model.s(torch.tensor(model.eps, dtype=torch.float64)) * torch.tensor([1.0, 4.0], dtype=torch.float64)
    exact = igso3.log_density(angles, model.s0 + s_eps).sum(-1)
    error = model.log_prob(poses) - exact
    assert error.mean().abs() < 0.01 and error.abs().max() < 0.1


@pytest.mark.parametrize("sampler", ["euler_maruyama", "heun"])
def test_samples_of_the_per_joint_oracle_follow_its_distribution(sampler):
    model = AnisoOracle(2, beta_f=20.0, sample_steps=200, sampler=sampler, joint_scale=[1.0, 4.0])
    torch.manual_seed(0)
    angles = log_map(model.mu.transpose(-1, -2) @ model.sample(10_000)).norm(dim=-1)
    for joint in range(2):
        assert ks_distance(angles[:, joint], model.s0) < 1.63 / math.sqrt(10_000)


def test_the_loss_noises_every_joint_with_its_own_time(monkeypatch):
    model = build_model("rsgm", num_joints=3, hidden=[8], joint_scale=[1.0, 2.0, 5.0]).eval()
    seen = []
    real = model.angles.sample
    monkeypatch.setattr(model.angles, "sample", lambda s, g=None: seen.append(s) or real(s, g))
    model.loss(roma.random_rotmat(4 * 3).reshape(4, 3, 3, 3))
    assert torch.allclose(seen[0] / seen[0][:, :1], torch.tensor([1.0, 2.0, 5.0], dtype=torch.float64))


def test_unit_joint_scale_is_the_isotropic_model():
    torch.manual_seed(0)
    iso = build_model("rsgm", num_joints=J19, hidden=[16]).eval()
    unit = build_model("rsgm", num_joints=J19, hidden=[16], joint_scale=[1.0] * J19).eval()
    unit.load_state_dict(iso.state_dict() | {"joint_scale": unit.joint_scale})
    x, t = poses19(3), torch.tensor([0.01, 0.3, 0.9])
    with torch.no_grad():
        assert torch.allclose(iso.score(x, t), unit.score(x, t), rtol=1e-5)
        poses = poses19(8)
        assert torch.allclose(iso.loss(poses), unit.loss(poses), rtol=1e-5)


def test_joint_scale_is_a_buffer_and_is_saved_and_loaded(tmp_path):
    poses, _, scale = concentrated_poses(5_000)
    _, z_std = z_statistics(poses)
    c = fit_joint_scale(z_std)
    rms = scale.pow(2).mean(-1)
    assert min(c) == 1.0 and torch.allclose(torch.tensor(c, dtype=torch.float64), rms / rms.min(), rtol=0.05)
    torch.manual_seed(0)
    model = build_model("rsgm", num_joints=J19, net="timeres", net_width=32, net_blocks=1, net_embed=16,
                        net_zero_init=False, joint_scale=c)
    assert "joint_scale" in dict(model.named_buffers()) and "joint_scale" not in dict(model.named_parameters())
    save_model(model, tmp_path)
    loaded = load_model(tmp_path)
    x, t = poses19(3), torch.tensor([0.01, 0.3, 0.9])
    with torch.no_grad():
        assert torch.equal(model.eval().score(x, t), loaded.score(x, t))
    with pytest.raises(ValueError, match="joint_scale"):
        build_model("rsgm", num_joints=J19, joint_scale=[1.0] * 3)


def test_the_brownian_time_of_a_joint_stops_at_the_cap():
    from hp.models.rsgm import S_CAP
    model = build_model("rsgm", num_joints=2, hidden=[8], beta_f=7.5, joint_scale=[1.0, 50.0])
    t = torch.tensor([0.01, 0.5, 1.0], dtype=torch.float64)
    s, beta = model.joint_s(t), model.joint_beta(t)
    assert torch.allclose(s[:, 0], model.s(t)) and s[:, 1].max() == S_CAP
    assert beta[2, 1] == 0 and beta[0, 1] == 50 * model.beta(t[0])
    assert torch.isfinite(model.loss(roma.random_rotmat(64 * 2).reshape(64, 2, 3, 3)))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs cuda")
@pytest.mark.parametrize("weighting", ["std", "likelihood"])
@pytest.mark.parametrize("joint_scale", [None, [1.0, 4.0, 9.0]])
def test_the_training_loss_on_cuda_draws_its_noise_there_with_the_cpu_distribution(weighting, joint_scale):
    """On cuda the times, angles and axes of the training loss are drawn on the device in float64: the same loss in
    distribution as on the CPU (mean over many draws), and the validation loss (CPU generator) the same number."""
    torch.manual_seed(0)
    model = build_model("rsgm", num_joints=3, hidden=[32], weighting=weighting, joint_scale=joint_scale)
    pose = roma.random_rotmat(512 * 3).reshape(512, 3, 3, 3)
    cpu = [model.loss(pose).item() for _ in range(300)]
    model.eval()
    valid_cpu = model.loss(pose).item()
    model.to("cuda").train()
    gpu = [model.loss(pose.cuda()).item() for _ in range(300)]
    model.eval()
    assert model.loss(pose.cuda()).item() == pytest.approx(valid_cpu, rel=1e-5)
    se = math.sqrt(torch.tensor(cpu).var() / 300 + torch.tensor(gpu).var() / 300)
    assert abs(sum(gpu) / 300 - sum(cpu) / 300) < 4 * se


# ---- per-axis noise (joint_cov, aniso_x) ----

def _cov(lams, seed=0):
    """A covariance [3, 3] of eigenvalues lams on random principal axes."""
    v = roma.random_rotmat(1, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)[0]
    return v @ torch.diag(torch.tensor(lams, dtype=torch.float64)) @ v.T


def aniso_model(**kwargs):
    torch.manual_seed(0)
    cov = torch.stack([_cov([2.5, 0.4, 0.1], 0), _cov([1.0, 1.0, 1.0], 1)])
    return build_model("rsgm", num_joints=2, hidden=[32, 32], joint_scale=[1.0, 1.0],
                       joint_cov=cov.reshape(-1).tolist(), **kwargs).eval()


def _stein(model, s_value, n=200_000, proj=None):
    """E[score . w + div w] for x_t = exp(eps) of tangent_noise, w(R) = P vee(R - R^T) / 2 = P sin(theta) u (smooth on
    SO(3); P = proj [3, 3] or I), div w = sum_i d/d delta_i w_i(R exp(delta)): 0 for the exact score of the
    distribution of x_t."""
    p = torch.eye(3, dtype=torch.float64) if proj is None else proj
    g = torch.Generator().manual_seed(1)
    s = torch.full((n, 2), s_value, dtype=torch.float64)
    eps = model.tangent_noise(s, g)
    score = model.noise_score(eps, s)
    r = roma.rotvec_to_rotmat(eps)

    def w(rot):
        a = rot - rot.transpose(-1, -2)
        return torch.stack([a[..., 2, 1], a[..., 0, 2], a[..., 1, 0]], -1) / 2 @ p.T

    delta = torch.zeros_like(eps, requires_grad=True)
    ww = w(r @ roma.rotvec_to_rotmat(delta))
    div = sum(torch.autograd.grad(ww[..., i].sum(), delta, retain_graph=True)[0][..., i] for i in range(3))
    terms = (score * w(r)).sum(-1) + div  # [n, 2]
    return terms.mean(0), terms.std(0) / n ** 0.5, div.mean(0)


@pytest.mark.parametrize("s_value", [0.02, 0.3, 2.0])  # the full shape, the blend, IGSO(3)
def test_the_score_of_the_per_axis_noise_satisfies_steins_identity(s_value):
    mean, sem, scale = _stein(aniso_model(), s_value)
    assert (mean.abs() < 5 * sem + 1e-3 * scale.abs()).all(), (mean, sem, scale)


def test_a_wrong_score_breaks_steins_identity():
    m = aniso_model()
    axis = m.joint_axes[0, :, 2].double()  # the first principal axis of joint 0 (eigenvalue 2.5)
    m.noise_score = lambda eps, s: -eps / s[..., None]  # the isotropic Gaussian score: wrong for the shaped joint
    mean, sem, _ = _stein(m, 0.02, n=50_000, proj=torch.outer(axis, axis))
    assert mean[0].abs() > 10 * sem[0]
    assert _stein(aniso_model(), 0.02, n=50_000, proj=torch.outer(axis, axis))[0][0].abs() < 5 * sem[0]


def test_the_wrapped_normal_is_igso3_at_small_times_and_gaussian_for_a_shape():
    from hp.models.rsgm import wrapped_normal_score

    s = torch.full((1000,), 1e-3, dtype=torch.float64)
    eye = torch.eye(3, dtype=torch.float64).expand(1000, 3, 3)
    eps = torch.randn(1000, 3, dtype=torch.float64, generator=torch.Generator().manual_seed(0)) * s.sqrt()[:, None]
    omega = eps.norm(dim=-1)
    exact = igso3.d_log_density(omega, s)[:, None] * eps / omega[:, None]
    wrapped = wrapped_normal_score(eps, s, eye, torch.ones(1000, 3, dtype=torch.float64))
    assert ((wrapped - exact).norm(dim=-1) / exact.norm(dim=-1)).max() < 1e-2
    axes = roma.random_rotmat(1, generator=torch.Generator().manual_seed(3), dtype=torch.float64)[0].expand(1000, 3, 3)
    k = torch.tensor([2.5, 0.4, 0.1], dtype=torch.float64).expand(1000, 3)
    eps = (axes @ ((k * s[:, None]).sqrt() * torch.randn(1000, 3, dtype=torch.float64))[..., None])[..., 0]
    gauss = -(axes @ ((axes.transpose(-1, -2) @ eps[..., None])[..., 0] / (k * s[:, None]))[..., None])[..., 0]
    gauss = gauss - 0.5 * torch.linalg.cross(eps, gauss)  # to the frame of x_t: J_r^(-1)(eps)^T = I - hat(eps) / 2 + ...
    wrapped = wrapped_normal_score(eps, s, axes, k)
    assert ((wrapped - gauss).norm(dim=-1) / gauss.norm(dim=-1)).max() < 1e-2


def test_the_shape_is_full_below_s_aniso_and_isotropic_from_s_iso():
    from hp.models.rsgm import S_ANISO, S_ISO

    m = aniso_model()
    k = m.joint_k(torch.tensor([[S_ANISO / 2, S_ANISO / 2], [S_ISO, S_ISO], [5.0, 5.0]], dtype=torch.float64))
    lam = torch.tensor([0.1, 0.4, 2.5], dtype=torch.float64)
    assert torch.allclose(k[0, 0], lam / lam.mean(), atol=1e-6) and torch.allclose(k[0, 1], torch.ones(3, dtype=torch.float64))
    assert torch.allclose(k[1:], torch.ones(2, 2, 3, dtype=torch.float64))
    v, s = torch.randn(4, 2, 3, dtype=torch.float64), torch.full((4, 2), 0.01, dtype=torch.float64)
    m = m.double()
    assert torch.allclose(m.shape_apply(m.shape_apply(v, s, 0.5), s, -0.5), v)
    assert torch.allclose(m.shape_apply(m.shape_apply(v, s, 0.5), s, 0.5), m.shape_apply(v, s))


def test_per_axis_noise_trains_and_denoises_but_has_no_likelihood():
    from hp.models.inpainting import rsgm_inpaint
    from hp.models.score_completion import rsgm_denoise

    m = aniso_model()
    pose = roma.random_rotmat(16 * 2, generator=torch.Generator().manual_seed(0)).reshape(16, 2, 3, 3)
    m.train()
    loss = m.loss(pose)
    loss.backward()
    assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in m.parameters())
    m.eval()
    t = torch.full((16,), 0.05)
    s = m.joint_s(t)
    with torch.no_grad():
        expected = exp_frame(pose, m.shape_apply(s[..., None] * m.score(pose, t), s))
    assert torch.allclose(rsgm_denoise(m, pose, t), expected)
    assert not m.has_log_prob and RSGM.has_log_prob
    with pytest.raises(NotImplementedError):
        m.log_prob(pose[:2])
    with pytest.raises(NotImplementedError):
        rsgm_inpaint(m, pose[:2], torch.tensor([True, False]), steps=2)
    assert m.sample(3).shape == (3, 2, 3, 3)
    with pytest.raises(ValueError, match="joint_scale"):
        build_model("rsgm", num_joints=2, hidden=[32], joint_cov=[1.0] * 18)


def test_joint_covariance_is_the_covariance_of_the_logs_around_the_means():
    from hp.models.rsgm import joint_covariance, z_statistics

    poses = roma.random_rotmat(300 * 2, generator=torch.Generator().manual_seed(0)).reshape(300, 2, 3, 3)
    poses = exp_frame(poses[:1].expand(300, 2, 3, 3), 0.3 * roma.rotmat_to_rotvec(poses))  # spread around a mean
    z_mean, _ = z_statistics(poses)
    cov = torch.tensor(joint_covariance(poses, z_mean, chunk=70), dtype=torch.float64).reshape(2, 3, 3)
    m = roma.rotvec_to_rotmat(torch.tensor(z_mean, dtype=torch.float64).reshape(2, 3))
    v = roma.rotmat_to_rotvec(m.transpose(-1, -2) @ poses.double())
    assert torch.allclose(cov, torch.stack([torch.cov(v[:, j].T) for j in range(2)]))



def test_the_alpha_family_of_the_noise():
    from hp.models.rsgm import fit_joint_scale, joint_cov_power

    z_std = [0.1, 0.1, 0.1, 0.4, 0.2, 0.2]
    assert fit_joint_scale(z_std, 0.0) == [1.0, 1.0]
    c1, c05 = fit_joint_scale(z_std), fit_joint_scale(z_std, 0.5)
    assert c1[0] == 1.0 and math.isclose(c05[1], math.sqrt(c1[1]))
    cov = torch.stack([_cov([2.5, 0.4, 0.1], 0), _cov([1.0, 1.0, 1.0], 1)])
    assert torch.allclose(torch.tensor(joint_cov_power(cov.reshape(-1).tolist())).reshape(2, 3, 3), cov.float(), atol=1e-6)
    half = torch.tensor(joint_cov_power(cov.reshape(-1).tolist(), 0.5), dtype=torch.float64).reshape(2, 3, 3)
    assert torch.allclose(half @ half, cov, atol=1e-10)
    assert torch.allclose(torch.linalg.eigvalsh(half[0]), torch.tensor([0.1, 0.4, 2.5], dtype=torch.float64).sqrt())


def test_lognormal_weighting_draws_log_s_from_the_truncated_normal():
    model = build_model("rsgm", num_joints=1, hidden=[8], weighting="lognormal", loss_log_s_mean=-4.0, loss_log_s_std=1.5)
    u = torch.rand(100_000, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
    t = model.loss_times(u)
    assert t.min() >= model.loss_t_min - 1e-12 and t.max() <= 1 + 1e-12
    log_s = torch.log(model.s(t))
    lo, hi = math.log(float(model.s(torch.tensor(model.loss_t_min, dtype=torch.float64)))), math.log(float(model.s(torch.tensor(1.0, dtype=torch.float64))))
    # truncated normal: compare the empirical CDF with the truncated normal CDF
    normal = torch.distributions.Normal(-4.0, 1.5)
    p_lo, p_hi = normal.cdf(torch.tensor(lo)), normal.cdf(torch.tensor(hi))
    x = log_s.sort().values.float()
    cdf = (normal.cdf(x) - p_lo) / (p_hi - p_lo)
    empirical = torch.arange(1, len(x) + 1) / len(x)
    assert (cdf - empirical).abs().max() < 1.63 / math.sqrt(len(x)) + 1e-4
    assert abs(float(log_s.median()) + 4.0) < 0.05  # the median of N(-4, 1.5^2) lies well inside the range
    with pytest.raises(ValueError, match="loss_log_s_std"):
        build_model("rsgm", num_joints=1, hidden=[8], weighting="lognormal", loss_log_s_std=0.0)


# ---- the Wigner inputs of RSGM (the harmonics themselves: tests/test_so3_harmonics.py) ----


def test_wigner_inputs_keep_the_divergence_exact():
    torch.manual_seed(0)
    model = build_model("rsgm", num_joints=J19, hidden=[32], inputs="local+wigner").double()
    assert model.net[0].in_features == (9 + 25 + 49) * J19 + 1
    x, t = poses19(3, dtype=torch.float64), torch.rand(3, dtype=torch.float64)
    with torch.no_grad():
        _, divergence = model.velocity_and_divergence(x, t)
        numeric = torch.zeros(3, dtype=torch.float64)
        for joint in range(J19):
            for i in range(3):
                e = torch.zeros(3, J19, 3, dtype=torch.float64)
                e[:, joint, i] = 1e-5
                numeric += (model.velocity(exp_frame(x, e), t) - model.velocity(exp_frame(x, -e), t))[:, joint, i] / 2e-5
    assert torch.allclose(divergence, numeric, atol=1e-6)


def test_a_timeres_model_with_wigner_inputs_has_finite_losses_and_gradients():
    torch.manual_seed(0)
    model = build_model("rsgm", num_joints=J19, net="timeres", net_width=64, net_blocks=1, inputs="local+wigner",
                        net_zero_init=False)  # a zero last layer would stop the gradients of the others
    assert model.net.first.dense.in_features == (9 + 25 + 49) * J19  # the time goes to every layer
    x = poses19(64)
    loss = model.loss(x.reshape(64, -1))
    loss.backward()
    assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in model.parameters())
    assert model.net.first.dense.weight.grad[:, 9 * J19:].abs().sum() > 0  # the harmonics reach the network
    assert torch.isfinite(model.score(x, torch.full((64,), 0.1))).all()


def test_pair_inputs_keep_the_divergence_exact():
    from hp.models.so3_harmonics import WIGNER_PAIRS

    torch.manual_seed(0)
    model = build_model("rsgm", num_joints=J19, hidden=[16], inputs="local+wigner+pairs").double()
    assert model.net[0].in_features == (9 + 25 + 49) * J19 + (J19 + len(WIGNER_PAIRS)) * 83 + 1
    x, t = poses19(2, dtype=torch.float64), torch.rand(2, dtype=torch.float64)
    with torch.no_grad():
        _, divergence = model.velocity_and_divergence(x, t)
        numeric = torch.zeros(2, dtype=torch.float64)
        for joint in range(J19):
            for i in range(3):
                e = torch.zeros(2, J19, 3, dtype=torch.float64)
                e[:, joint, i] = 1e-5
                numeric += (model.velocity(exp_frame(x, e), t) - model.velocity(exp_frame(x, -e), t))[:, joint, i] / 2e-5
    assert torch.allclose(divergence, numeric, atol=1e-6)


def test_the_pair_control_with_l1_is_the_rotations_of_the_joints_and_pairs():
    """inputs="local+pairs": D^1 of G_j and of G_i^T G_k, i.e. the matrices themselves in the order y, z, x."""
    from hp.models.rsgm import global_rotations
    from hp.models.so3_harmonics import WIGNER_PAIRS, pair_wigner_features

    x = poses19(3, dtype=torch.float64)
    f = pair_wigner_features(global_rotations(x), (1,))
    p = len(WIGNER_PAIRS)
    assert f.shape == (3, (J19 + p) * 9)
    g = global_rotations(x)
    order = [1, 2, 0]
    names = [j.name for j in AmassJoints4Learning]
    a, b = names.index("LeftElbow"), names.index("RightElbow")
    elbows = list(WIGNER_PAIRS).index(("LeftElbow", "RightElbow"))
    joints, pairs = f[:, :J19 * 9].reshape(3, J19, 3, 3), f[:, J19 * 9:].reshape(3, p, 3, 3)
    assert torch.allclose(joints, g[:, :, order][:, :, :, order], atol=1e-10)
    rel = g[:, a].transpose(-1, -2) @ g[:, b]
    assert torch.allclose(pairs[:, elbows], rel[:, order][:, :, order], atol=1e-10)
    model = build_model("rsgm", num_joints=J19, hidden=[16], inputs="local+pairs").double()
    assert model.net[0].in_features == 9 * J19 + (J19 + p) * 9 + 1
    t = torch.rand(3, dtype=torch.float64)
    with torch.no_grad():
        _, divergence = model.velocity_and_divergence(x, t)
        numeric = torch.zeros(3, dtype=torch.float64)
        for joint in range(J19):
            for i in range(3):
                e = torch.zeros(3, J19, 3, dtype=torch.float64)
                e[:, joint, i] = 1e-5
                numeric += (model.velocity(exp_frame(x, e), t) - model.velocity(exp_frame(x, -e), t))[:, joint, i] / 2e-5
    assert torch.allclose(divergence, numeric, atol=1e-6)
    with pytest.raises(ValueError, match="inputs"):
        build_model("rsgm", num_joints=3, inputs="local+pairs")


# ---- the graph score network (net="mace", hp.models.graph_nets) ----

def test_the_graph_has_the_tree_and_the_pairs_in_both_directions():
    from hp.models.rsgm import PARENTS19, graph_edges
    from hp.models.so3_harmonics import PAIR_INDEX

    edges = graph_edges()
    tree = [(p, j) for j, p in enumerate(PARENTS19) if p >= 0]
    assert len(edges) == 2 * (len(tree) + len(PAIR_INDEX)) == len(set(edges))
    for i, k in tree + list(PAIR_INDEX):
        assert (i, k) in edges and (k, i) in edges


def test_the_graph_network_sees_only_its_neighbourhood():
    """With one layer the score of a joint depends on its own rotation and on the joints that send it an edge, not on
    a joint two edges away (the right arm and the right hand, through the elbow); with two layers it does."""
    torch.manual_seed(0)
    names = [j.name for j in AmassJoints4Learning]
    x, t = poses19(2, dtype=torch.float64), torch.full((2,), 0.1, dtype=torch.float64)
    arm, hand = names.index("RightArm"), names.index("RightHand")
    e = torch.zeros(2, J19, 3, dtype=torch.float64)
    e[:, hand] = 0.3
    moved = {}
    for layers in (1, 2):
        model = build_model("rsgm", num_joints=J19, net="mace", net_width=32, net_blocks=layers).double().eval()
        with torch.no_grad():
            moved[layers] = model.score(exp_frame(x, e), t) - model.score(x, t)
    assert moved[1][:, arm].abs().max() < 1e-12 and moved[1][:, hand].abs().max() > 1e-6
    assert moved[2][:, arm].abs().max() > 1e-8


def test_the_graph_network_keeps_the_divergence_exact_and_trains():
    torch.manual_seed(0)
    model = build_model("rsgm", num_joints=J19, net="mace", net_width=16, net_blocks=2).double()
    x, t = poses19(2, dtype=torch.float64), torch.rand(2, dtype=torch.float64)
    model.eval()
    with torch.no_grad():
        _, divergence = model.velocity_and_divergence(x, t)
        numeric = torch.zeros(2, dtype=torch.float64)
        for joint in range(J19):
            for i in range(3):
                e = torch.zeros(2, J19, 3, dtype=torch.float64)
                e[:, joint, i] = 1e-5
                numeric += (model.velocity(exp_frame(x, e), t) - model.velocity(exp_frame(x, -e), t))[:, joint, i] / 2e-5
    assert torch.allclose(divergence, numeric, atol=1e-6)
    model.train()
    loss = model.loss(poses19(32, dtype=torch.float64).reshape(32, -1))
    loss.backward()
    assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    with pytest.raises(ValueError, match="mace"):
        build_model("rsgm", num_joints=J19, net="mace", inputs="local+pairs")


def test_the_global_node_lets_a_joint_see_the_whole_pose_in_one_layer():
    torch.manual_seed(0)
    names = [j.name for j in AmassJoints4Learning]
    x, t = poses19(2, dtype=torch.float64), torch.full((2,), 0.1, dtype=torch.float64)
    foot, hand = names.index("LeftFoot"), names.index("RightHand")
    e = torch.zeros(2, J19, 3, dtype=torch.float64)
    e[:, hand] = 0.3
    model = build_model("rsgm", num_joints=J19, net="mace", net_width=32, net_blocks=1, net_global=True).double().eval()
    with torch.no_grad():
        moved = model.score(exp_frame(x, e), t) - model.score(x, t)
    assert moved[:, foot].abs().max() > 1e-6  # 9 edges apart, one layer
    x2 = poses19(2, seed=1, dtype=torch.float64)
    with torch.no_grad():
        _, divergence = model.velocity_and_divergence(x2, t)
        numeric = torch.zeros(2, dtype=torch.float64)
        for joint in range(J19):
            for i in range(3):
                d = torch.zeros(2, J19, 3, dtype=torch.float64)
                d[:, joint, i] = 1e-5
                numeric += (model.velocity(exp_frame(x2, d), t) - model.velocity(exp_frame(x2, -d), t))[:, joint, i] / 2e-5
    assert torch.allclose(divergence, numeric, atol=1e-6)


def test_the_timeres_net_with_the_input_in_every_layer_starts_at_zero_and_is_saved(tmp_path):
    torch.manual_seed(0)
    model = build_model("rsgm", num_joints=19, net="timeres", net_width=32, net_blocks=2, net_embed=16,
                        net_input_in="layers", net_input_embed=8).eval()
    plain = build_model("rsgm", num_joints=19, net="timeres", net_width=32, net_blocks=2, net_embed=16).eval()
    assert model.num_parameters() > plain.num_parameters()
    assert model.net.input is not None and model.net.first.dense_x is not None
    x, t = roma.random_rotmat((4, 19)), torch.full((4,), 0.3)
    assert torch.allclose(model.score(x, t), torch.zeros(4, 19, 3), atol=1e-6)  # zero-initialized last layer
    with torch.no_grad():
        model.net.last.weight.normal_()
    save_model(model, tmp_path)
    loaded = load_model(tmp_path)
    assert loaded.net.input is not None and torch.allclose(loaded.score(x, t), model.score(x, t))


def test_the_fitted_time_embedding_has_unit_norm_and_tells_apart_the_small_noise_levels():
    from hp.models.score_nets import FITTED_PERIODS, fitted_embedding, timestep_embedding
    c = torch.tensor([-2.746, -2.306, -1.622, 0.330])  # log(s) / 4 at t = 0.002, 0.005, 0.02, 1
    emb = fitted_embedding(c, 16)
    assert emb.shape == (4, 16) and torch.allclose(emb.norm(dim=1), torch.ones(4))
    near = fitted_embedding(c[:2], 256)
    assert (near[0] - near[1]).norm() > 0.5  # t = 0.002 and 0.005 are far apart, not one point
    slow = 2 * math.pi * FITTED_PERIODS[0] * (c[3] - c[0])
    assert 2.5 < slow < 3.5  # the slowest channel turns about half a period over the whole range
    assert timestep_embedding(1000 * c, 16).shape == emb.shape


def test_the_fitted_time_embedding_needs_log_s_and_is_saved(tmp_path):
    with pytest.raises(ValueError, match="fitted"):
        build_model("rsgm", num_joints=19, net="timeres", net_level="t", net_time_embed="fitted")
    torch.manual_seed(0)
    model = build_model("rsgm", num_joints=19, net="timeres", net_width=32, net_blocks=2, net_embed=16,
                        net_level="log_s", net_time_embed="fitted").eval()
    x, t = roma.random_rotmat((4, 19)), torch.tensor([0.002, 0.005, 0.2, 1.0])
    assert torch.allclose(model.score(x, t), torch.zeros(4, 19, 3), atol=1e-6)  # zero-initialized last layer
    with torch.no_grad():
        model.net.last.weight.normal_()
    save_model(model, tmp_path)
    loaded = load_model(tmp_path)
    assert loaded.net.time_embed == "fitted" and torch.allclose(loaded.score(x, t), model.score(x, t))


def test_the_fitted_time_embedding_holds_the_level_below_the_training_range():
    torch.manual_seed(0)
    kw = dict(num_joints=19, net="timeres", net_width=32, net_blocks=2, net_embed=16, net_level="log_s",
              loss_t_min=0.002)
    model = build_model("rsgm", **kw, net_time_embed="fitted").eval()
    plain = build_model("rsgm", **kw, net_time_embed="sinusoidal").eval()
    assert model.level_t_min == 0.002 and plain.level_t_min == 0.0
    with torch.no_grad():
        model.net.last.weight.normal_()
    x = roma.random_rotmat((1, 19)).expand(3, 19, 3, 3)
    t = torch.tensor([2e-4, 1e-3, 0.002])
    seen = []
    model.net.register_forward_hook(lambda m, inp, out: seen.append(inp[1].clone()))
    model.score(x, t)
    assert torch.allclose(seen[0], seen[0][2].expand(3))  # one level below 0.002
    assert not torch.allclose(model.score(x, t)[0], model.score(x, t)[2])  # the score still scales with the true t


# ---- a time per joint (time_per_joint) ----

JT = dict(net="timeres", net_width=32, net_blocks=1, net_level="t", net_time_in="input", net_time_embed="scalar",
          net_norm=False, net_zero_init=False)


def jt_model(seed=0, **kwargs):
    torch.manual_seed(seed)
    return RSGM(19, **{**JT, "time_per_joint": True, **kwargs}).eval()


def one_time_twin(model):
    """The model with one time that has the same network at equal times: the weights of the 19 times of the first
    layer (the last columns of its input) summed into the weight of the one time."""
    twin = RSGM(19, **JT).eval()
    state = dict(model.state_dict())
    weight = state["net.first.dense.weight"]
    state["net.first.dense.weight"] = torch.cat([weight[:, :-19], weight[:, -19:].sum(1, keepdim=True)], 1)
    twin.load_state_dict(state)
    return twin


def test_with_equal_times_the_model_with_a_time_per_joint_is_the_model_with_one_time():
    model = jt_model()
    twin = one_time_twin(model)
    x, t = poses19(4), torch.tensor([0.002, 0.03, 0.4, 1.0])
    assert torch.equal(model.score(x, t), model.score(x, t[:, None].expand(-1, 19)))
    assert torch.allclose(model.score(x, t), twin.score(x, t), rtol=1e-4, atol=1e-5)
    model.time_mix = (1.0, 0.0, 0.0)  # the loss at equal times draws the noise of the model with one time
    pose = poses19(64)
    assert float(model.loss(pose)) == pytest.approx(float(twin.loss(pose)), rel=1e-5)
    torch.manual_seed(3)
    a = model.sample(2)
    torch.manual_seed(3)
    assert torch.allclose(a, twin.sample(2), atol=1e-4)
    assert torch.allclose(model.log_prob(x[:2]), twin.log_prob(x[:2]), atol=1e-3)


def test_a_clean_joint_has_no_score_and_the_others_see_its_rotation():
    model = jt_model()
    x = poses19(3)
    t = torch.full((3, 19), 0.2)
    t[:, :7] = 0.0
    score = model.score(x, t)
    assert torch.equal(score[:, :7], torch.zeros(3, 7, 3)) and torch.isfinite(score).all()
    assert score[:, 7:].abs().min() > 0
    moved = x.clone()
    moved[:, 0] = poses19(3, seed=5)[:, 0]
    assert (model.score(moved, t)[:, 7:] - score[:, 7:]).abs().max() > 1e-4  # the clean joint is an input
    later = t.clone()
    later[:, 7] = 0.9
    assert (model.score(x, later)[:, 8:] - score[:, 8:]).abs().max() > 1e-4  # and so is the time of another joint


def test_the_times_of_the_loss_are_of_three_kinds():
    model = jt_model()
    shared = model.loss_times(torch.rand(60_000, dtype=torch.float64, generator=torch.Generator().manual_seed(0)))
    t, noisy = model.loss_time_vectors(shared, torch.Generator().manual_seed(1))
    assert t.shape == noisy.shape == (60_000, 19) and t.dtype == torch.float64
    assert torch.equal(noisy, t > 0) and noisy.any(1).all()
    assert t[noisy].min() >= model.loss_t_min and t.max() <= 1.0
    some_clean = ~noisy.all(1)
    at_shared = ((t == shared[:, None]) | ~noisy).all(1)
    # kind 1 leaves no joint clean with probability 1 / 19 (the number of clean joints is uniform on 0 ... 18)
    assert some_clean.double().mean().item() == pytest.approx(18 / 19 / 3, abs=0.01)
    assert (~at_shared).double().mean().item() == pytest.approx(1 / 3, abs=0.01)  # kind 2: own times
    assert not (some_clean & ~at_shared).any()  # the noisy joints of a pose with clean ones share its time
    assert (~noisy)[some_clean].double().sum(1).mean().item() == pytest.approx(9.5, abs=0.2)
    assert t[~at_shared].std(1).mean() > 0.2  # independent times
    model.time_mix = (0.0, 0.0, 1.0)
    t, noisy = model.loss_time_vectors(shared, torch.Generator().manual_seed(1))
    assert noisy.all() and not (t == shared[:, None]).any()


def test_the_connected_parts_are_one_or_two_parts_of_every_size():
    parts = connected_parts(20_000, torch.Generator().manual_seed(0))
    size = parts.sum(1)
    assert parts.shape == (20_000, 19) and size.min() == 1 and size.max() == 18
    assert (torch.bincount(size, minlength=19)[1:] / 20_000).sub(1 / 18).abs().max() < 0.01
    edges = [(j, p if p >= 0 else 19) for j, p in enumerate(PARENTS19)]
    counts = []
    for row in parts[:2000].tolist():
        nodes = {j for j, hidden in enumerate(row) if hidden} | {19}  # the root connects what hangs from it
        links = sum(a in nodes and b in nodes for a, b in edges)
        counts.append(len(nodes) - links)  # the components of a forest, the one of the root among them
    assert max(counts) <= 3 and min(counts) == 1  # two parts, and the root apart from both
    legs = [j for j, joint in enumerate(AmassJoints4Learning) if "Leg" in joint.name or "Foot" in joint.name]
    others = [j for j in range(19) if j not in legs]
    assert (parts[:, legs].all(1) & (parts[:, others].sum(1) <= 2)).double().mean() > 0.005  # independent: 5e-5


def test_a_share_of_the_clean_masks_hides_connected_parts():
    model = jt_model(time_mix=(0.0, 1.0, 0.0), time_parts=1.0)
    shared = model.loss_times(torch.rand(20_000, dtype=torch.float64, generator=torch.Generator().manual_seed(0)))
    t, noisy = model.loss_time_vectors(shared, torch.Generator().manual_seed(1))
    known = {tuple(row) for row in model._parts["cpu"].tolist()}
    assert all(tuple(row) in known for row in noisy[:500].tolist())
    assert ((t == shared[:, None]) | ~noisy).all() and noisy.any(1).all() and (~noisy).any(1).all()
    # without a share the draws are those of the model before it
    a, b = jt_model(), jt_model(time_parts=0.5)
    kind, clean, own = a.loss_time_kinds(5000, "cpu", torch.Generator().manual_seed(2))
    kind2, clean2, own2 = b.loss_time_kinds(5000, "cpu", torch.Generator().manual_seed(2))
    assert torch.equal(kind, kind2) and torch.equal(own, own2)
    same = (clean == clean2).all(1)
    assert same[kind != 1].all() and same[kind == 1].double().mean().item() == pytest.approx(0.5, abs=0.06)


def test_with_log_s_a_clean_joint_is_apart_from_every_noisy_one(monkeypatch):
    model = jt_model(net_level="log_s")
    seen = {}
    real = model.net.forward
    monkeypatch.setattr(model.net, "forward", lambda f, level: seen.update(level=level) or real(f, level))
    t = torch.tensor([0.0, model.eps, model.loss_t_min, 1.0]).repeat(2, 5)[:, :19]
    assert torch.isfinite(model.score(poses19(2), t)).all()
    clean, low, floor, top = seen["level"][0, :4].tolist()
    assert clean < low - 0.5 and low == pytest.approx(floor) and top > 0


def test_the_loss_leaves_the_clean_joints_without_noise_and_without_a_term(monkeypatch):
    model = jt_model(time_mix=(0.0, 1.0, 0.0))
    pose, seen = poses19(256), {}
    real = model.score
    monkeypatch.setattr(model, "score", lambda x, t, f=None: seen.update(x=x, t=t) or real(x, t, f))
    loss = model.loss(pose)
    clean = seen["t"] == 0
    assert clean.any() and (~clean).any(1).all() and torch.isfinite(loss)
    assert torch.allclose(seen["x"][clean], pose[clean], atol=1e-6)  # the network sees them as they are
    assert roma.rotmat_geodesic_distance(seen["x"][~clean], pose[~clean]).min() > 0
    assert float(model.loss(pose)) == float(loss)  # eval mode: the same draw
    # the term of a joint does not depend on what the network gives for the clean joints
    monkeypatch.setattr(model, "score", lambda x, t, f=None: real(x, t, f) + 5.0 * (t == 0)[..., None])
    assert float(model.loss(pose)) == pytest.approx(float(loss), rel=1e-6)


def test_the_model_with_a_time_per_joint_learns_and_is_saved_and_loaded(tmp_path):
    torch.manual_seed(0)
    model = build_model("rsgm", num_joints=19, **JT, time_per_joint=True, time_mix=[1, 2, 1], dropout=0.1)
    poses = roma.random_rotmat(64 * 19).view(64, 19, 3, 3)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    model.train()
    losses = []
    for _ in range(40):
        loss = model.loss(poses)
        losses.append(float(loss))
        optimizer.zero_grad(); loss.backward(); optimizer.step()
    assert sum(losses[-10:]) < sum(losses[:10]) and losses[0] != losses[1]
    save_model(model.eval(), tmp_path)
    loaded = load_model(tmp_path)
    t = torch.rand(2, 19)
    t[:, ::3] = 0.0
    assert loaded.time_per_joint and loaded.time_mix == (1.0, 2.0, 1.0)
    assert torch.allclose(loaded.score(poses[:2], t), model.score(poses[:2], t))


def test_a_time_per_joint_needs_its_network_and_other_models_refuse_such_times():
    for bad in (dict(net="mlp"), dict(net_time_embed="sinusoidal"), dict(joint_scale=[1.0] * 19),
                dict(time_mix=(0.0, 0.0, 0.0)), dict(time_mix=(1.0, 1.0)), dict(time_parts=1.5),
                dict(time_per_joint=False, time_parts=0.5)):
        with pytest.raises(ValueError):
            RSGM(19, **{**JT, "time_per_joint": True, **bad})
    with pytest.raises(ValueError):
        RSGM(19, **JT).score(poses19(2), torch.rand(2, 19))
    with pytest.raises(ValueError):
        jt_model().net(torch.randn(2, 171), torch.rand(2))


# ---- a learned noise schedule (time_schedule) ----

def schedule_model(seed=0, **kwargs):
    torch.manual_seed(seed)
    return RSGM(19, **{**JT, "time_per_joint": True, "time_schedule": 8, "time_mix": (1, 1, 0), **kwargs}).eval()


def test_the_path_starts_with_all_joints_together_log_uniform_in_s_and_stays_monotone():
    model = schedule_model()
    lo, hi = (float(model.s(torch.tensor(t, dtype=torch.float64))) for t in (model.loss_t_min, 1.0))
    tau = torch.linspace(0, 1, 33, dtype=torch.float64)[:, None].expand(-1, 19)
    s, rate = model.noise_path(tau)
    assert torch.allclose(s[0], torch.full((19,), lo, dtype=torch.float64)) and torch.allclose(s[-1].float(), torch.tensor(hi))
    assert torch.allclose(s.log(), (math.log(lo) + (math.log(hi) - math.log(lo)) * tau), atol=1e-9) and rate.eq(1).all()
    with torch.no_grad():
        model.schedule_logits.normal_(std=2.0)
    s, rate = model.noise_path(tau)
    assert (s[1:] > s[:-1]).all() and torch.allclose(s[0], torch.full((19,), lo, dtype=torch.float64))
    assert torch.allclose(s[-1].float(), torch.full((19,), hi)) and s[16].std() > 0  # other paths, the same ends
    fine = torch.linspace(0, 1, 8001, dtype=torch.float64)[:-1, None].expand(-1, 19) + 1 / 16000
    assert torch.allclose(model.noise_path(fine)[1].mean(0), torch.ones(19, dtype=torch.float64), atol=1e-6)
    d = (model.noise_path(tau + 1e-6)[0].log() - model.noise_path(tau)[0].log())[:-1] / 1e-6
    assert torch.allclose(d / (math.log(hi) - math.log(lo)), rate[:-1], rtol=1e-4)  # rate is d log s / d tau


def test_the_loss_along_the_path_is_the_std_loss_reweighted_and_its_gradient_reaches_the_logits():
    model = schedule_model().double()
    pose = poses19(128, dtype=torch.float64)
    loss = model.loss(pose)
    assert torch.isfinite(loss) and float(model.loss(pose)) == float(loss)
    (grad,) = torch.autograd.grad(loss, model.schedule_logits)
    assert torch.isfinite(grad).all() and grad.abs().max() > 0
    assert grad.sum(1).abs().max() < 1e-9  # a shift of the logits of a joint changes nothing (softmax)
    direction = torch.randn(19, 8, dtype=torch.float64, generator=torch.Generator().manual_seed(3))
    values = []
    for sign in (1, -1):  # central difference along a direction; the angle table is piecewise linear in log s
        with torch.no_grad():
            model.schedule_logits += sign * 1e-4 * direction
        values.append(float(model.loss(pose)))
        with torch.no_grad():
            model.schedule_logits -= sign * 1e-4 * direction
    assert (values[0] - values[1]) / 2e-4 == pytest.approx(float((grad * direction).sum()), rel=0.05, abs=1e-3)


def test_the_fixed_schedule_is_not_trained_and_a_schedule_needs_a_time_per_joint():
    fixed = schedule_model(schedule_learn=False).train()
    fixed.loss(poses19(32)).backward()
    assert not fixed.schedule_logits.requires_grad and fixed.schedule_logits.grad is None
    assert "schedule_logits" in fixed.state_dict()
    for bad in (dict(time_per_joint=False), dict(time_schedule=1), dict(cond_dim=4)):
        with pytest.raises(ValueError):
            RSGM(19, **{**JT, "time_per_joint": True, "time_schedule": 8, **bad})


def test_a_model_with_a_schedule_samples_and_completes_along_its_path_and_is_saved(tmp_path):
    from hp.models.inpainting import rsgm_inpaint
    torch.manual_seed(0)
    model = build_model("rsgm", num_joints=19, **JT, time_per_joint=True, time_schedule=8, time_mix=[1, 1, 0],
                        sample_steps=20).eval()
    with torch.no_grad():
        model.schedule_logits.normal_()
    times = model.schedule_times(20)
    assert times.shape == (21, 19) and times[0].eq(1).all() and times[-1].eq(model.eps).all()
    assert times[18].eq(model.loss_t_min).all() and (times[1:] <= times[:-1]).all() and times[9].std() > 0
    samples = model.sample(4)
    assert samples.shape == (4, 19, 3, 3) and (samples.transpose(-1, -2) @ samples - torch.eye(3)).abs().max() < 1e-4
    assert not model.has_log_prob
    observed, visible = poses19(3), torch.arange(19) < 12
    out = rsgm_inpaint(model, observed, visible, steps=20, clean=True, path="learned")
    assert torch.equal(out[:, visible], observed[:, visible]) and torch.isfinite(out).all()
    with pytest.raises(ValueError):
        rsgm_inpaint(jt_model(), observed, visible, steps=20, clean=True, path="learned")
    save_model(model, tmp_path)
    loaded = load_model(tmp_path)
    assert torch.equal(loaded.schedule_logits, model.schedule_logits) and loaded.time_schedule == 8
    assert torch.equal(loaded.schedule_times(20), times)
