"""Inpainting with the reverse process of RSGM (hp/models/inpainting.py) and run(method="inpaint")."""
import pytest
import roma
import torch

from hp.evaluation.completion import OCCLUSIONS, run
from hp.models.dposer import DPoser
from hp.models.inpainting import (_dposer_guidance, _dposer_renoise, _guidance, dposer_inpaint, dposer_times,
                                  resample_calls, rsgm_inpaint)
from hp.models.rsgm import RSGM, exp_frame


def small_rsgm():
    torch.manual_seed(0)
    return RSGM(19, hidden=(32, 32)).eval()


def angle(a, b):
    return roma.rotmat_geodesic_distance(a, b)


def test_inpainting_keeps_the_visible_joints_and_gives_rotations():
    gt = roma.random_rotmat(2 * 21).view(2, 21, 3, 3)
    pred = run(small_rsgm(), gt, "arms", k=2, method="inpaint", progress=False,
               prior=dict(steps=5, resample=2, guidance=0.1))
    visible = [j for j in range(21) if j not in OCCLUSIONS["arms"]]
    assert torch.allclose(pred[:, :, visible], gt[:, None, visible].expand(2, 2, len(visible), 3, 3), atol=1e-5)
    assert (pred.transpose(-1, -2) @ pred - torch.eye(3)).abs().max() < 1e-4
    hidden = list(OCCLUSIONS["arms"])
    assert angle(pred[:, 0, hidden], pred[:, 1, hidden]).mean() > 1e-3  # the hypotheses differ


def test_with_the_score_of_a_point_mass_the_hidden_joints_reach_it(monkeypatch):
    """A prior concentrated at the pose x*: its score at small s is -log(x*^T x) / s in the frame of x. The reverse
    process must bring the hidden joints to x*, whatever the visible ones are. On the EDM grid (dense at small t);
    the uniform grid of 200 steps leaves about 0.03 rad of discretization error (0.005 at 1000 steps)."""
    model = small_rsgm()
    target = roma.random_rotmat(19).view(1, 19, 3, 3)
    monkeypatch.setattr(model, "score", lambda x, t: -roma.rotmat_to_rotvec(target.transpose(-1, -2) @ x)
                        / model.s(t)[:, None, None])
    observed = roma.random_rotmat(3 * 19).view(3, 19, 3, 3)
    visible = torch.zeros(19, dtype=torch.bool)
    visible[:10] = True
    torch.manual_seed(1)
    out = rsgm_inpaint(model, observed, visible, steps=200, schedule="edm")
    assert angle(out[:, ~visible], target[:, ~visible].expand(3, -1, -1, -1)).max() < 0.01
    assert torch.allclose(out[:, visible], observed[:, visible])


def test_the_network_is_called_steps_times_resample(monkeypatch):
    model = small_rsgm()
    calls = []
    real = model.score
    monkeypatch.setattr(model, "score", lambda x, t: calls.append(1) or real(x, t))
    observed = roma.random_rotmat(2 * 19).view(2, 19, 3, 3)
    visible = torch.arange(19) < 5
    rsgm_inpaint(model, observed, visible, steps=4, resample=3)
    assert len(calls) == 12


def test_resample_above_repeats_only_the_steps_above_it(monkeypatch):
    model = small_rsgm()
    calls = []
    real = model.score
    monkeypatch.setattr(model, "score", lambda x, t: calls.append(float(t[0])) or real(x, t))
    observed = roma.random_rotmat(2 * 19).view(2, 19, 3, 3)
    visible = torch.arange(19) < 5
    times = model.sample_times(4, "uniform")  # 1, 0.75, 0.5, 0.25 (to eps): two steps above 0.6
    rsgm_inpaint(model, observed, visible, steps=4, resample=3, resample_above=0.6)
    assert len(calls) == 3 + 3 + 1 + 1 == resample_calls(model, 4, "uniform", 3, 0.6)
    assert calls[-2:] == pytest.approx([float(times[2]), float(times[3])], abs=1e-6)
    assert resample_calls(model, 4, "uniform", 3) == 12


def test_resample_above_zero_is_the_default():
    model = small_rsgm()
    observed = roma.random_rotmat(2 * 19).view(2, 19, 3, 3)
    visible = torch.arange(19) < 5
    torch.manual_seed(0)
    a = rsgm_inpaint(model, observed, visible, steps=4, resample=3)
    torch.manual_seed(0)
    b = rsgm_inpaint(model, observed, visible, steps=4, resample=3, resample_above=0.0)
    assert torch.equal(a, b)


def test_resample_below_repeats_only_the_steps_in_the_window(monkeypatch):
    model = small_rsgm()
    calls = []
    real = model.score
    monkeypatch.setattr(model, "score", lambda x, t: calls.append(float(t[0])) or real(x, t))
    observed = roma.random_rotmat(2 * 19).view(2, 19, 3, 3)
    visible = torch.arange(19) < 5
    times = model.sample_times(4, "uniform")  # 1, 0.75, 0.5, 0.25: only 0.5 and 0.25 at or below 0.6
    rsgm_inpaint(model, observed, visible, steps=4, resample=3, resample_below=0.6)
    assert len(calls) == 1 + 1 + 3 + 3 == resample_calls(model, 4, "uniform", 3, resample_below=0.6)
    assert calls[:2] == pytest.approx([float(times[0]), float(times[1])], abs=1e-6)
    calls.clear()
    rsgm_inpaint(model, observed, visible, steps=4, resample=3, resample_above=0.3, resample_below=0.6)
    assert len(calls) == 1 + 1 + 3 + 1 == resample_calls(model, 4, "uniform", 3, 0.3, 0.6)


@pytest.mark.parametrize("guidance, replace", [(0.1, False), (0.0, True)])
def test_a_pass_stopped_and_resumed_is_the_whole_pass(guidance, replace):
    model = small_rsgm()
    observed = roma.random_rotmat(2 * 19).view(2, 19, 3, 3)
    visible = torch.arange(19) < 5
    options = dict(steps=6, schedule="edm", resample=2, guidance=guidance, replace=replace, resample_above=0.01)
    torch.manual_seed(3)
    whole = rsgm_inpaint(model, observed, visible, **options)
    torch.manual_seed(3)
    t = float(model.sample_times(6, "edm")[3])
    middle = rsgm_inpaint(model, observed, visible, stop=t, **options)
    assert not torch.allclose(middle[:, visible], observed[:, visible])  # the noisy state, not replaced
    rest = rsgm_inpaint(model, observed, visible, resume=t, init=middle, **options)
    assert torch.allclose(rest, whole, atol=1e-6)
    with pytest.raises(ValueError):
        rsgm_inpaint(model, observed, visible, resume=t, **options)


def test_guidance_low_changes_only_the_steps_below_its_time(monkeypatch):
    model = small_rsgm()
    observed = roma.random_rotmat(2 * 19).view(2, 19, 3, 3)
    visible = torch.arange(19) < 5
    options = dict(steps=6, schedule="edm", resample=2, guidance=0.1, replace=False)
    t = float(model.sample_times(6, "edm")[3])
    runs = []
    for extra in ({}, dict(guidance_low=0.1, guidance_below=t), dict(guidance_low=0.5, guidance_below=t)):
        torch.manual_seed(4)
        runs.append(rsgm_inpaint(model, observed, visible, **options, **extra))
    assert torch.equal(runs[0], runs[1])  # the same value below: the same pass
    torch.manual_seed(4)
    upper = rsgm_inpaint(model, observed, visible, stop=t, **options)
    torch.manual_seed(4)
    upper_low = rsgm_inpaint(model, observed, visible, stop=t, guidance_low=0.5, guidance_below=t, **options)
    assert torch.equal(upper, upper_low)  # above its time the schedule is the plain guidance
    assert not torch.allclose(runs[0], runs[2])
    calls = []
    real = model.score
    monkeypatch.setattr(model, "score", lambda x, t: calls.append(1) or real(x, t))
    rsgm_inpaint(model, observed, visible, guidance_low=0.0, guidance_below=t, **options)
    assert len(calls) == resample_calls(model, 6, "edm", 2)  # zero guidance below: plain score calls


def test_the_guidance_step_lowers_the_error_of_the_visible_joints(monkeypatch):
    """With a zero score x0_hat = x_t, so the guidance gradient is that of the squared angles of the visible joints
    to the observation; a small step against it must lower them and leave the hidden joints."""
    model = small_rsgm()
    monkeypatch.setattr(model, "score", lambda x, t: torch.zeros(*x.shape[:2], 3, dtype=x.dtype))
    x = roma.random_rotmat(2 * 19).view(2, 19, 3, 3)
    y = roma.random_rotmat(2 * 19).view(2, 19, 3, 3)
    vis = torch.arange(19) < 7
    score, grad = _guidance(model, x, torch.full((2,), 0.3), y, vis)
    assert torch.equal(score, torch.zeros_like(score))
    assert grad[:, ~vis].abs().max() == 0
    moved = exp_frame(x, -1e-2 * grad)
    assert (angle(moved[:, vis], y[:, vis]) <= angle(x[:, vis], y[:, vis]) + 1e-6).all()
    assert (angle(moved[:, vis], y[:, vis]).sum() < angle(x[:, vis], y[:, vis]).sum())


def test_inpainting_needs_replacement_or_guidance_and_an_rsgm():
    observed = roma.random_rotmat(19).view(1, 19, 3, 3)
    with pytest.raises(ValueError):
        rsgm_inpaint(small_rsgm(), observed, torch.arange(19) < 5, steps=2, replace=False)
    with pytest.raises(TypeError):
        run(torch.nn.Linear(1, 1), roma.random_rotmat(21).view(1, 21, 3, 3), "arms", k=1, method="inpaint",
            progress=False)


def test_without_visible_joints_inpainting_is_sampling():
    model = small_rsgm()
    observed = roma.random_rotmat(2 * 19).view(2, 19, 3, 3)
    out = rsgm_inpaint(model, observed, torch.zeros(19, dtype=torch.bool), steps=3)
    assert out.shape == observed.shape
    assert (out.transpose(-1, -2) @ out - torch.eye(3)).abs().max() < 1e-4


def skew_between(joints, seed=0):
    """A random skew-symmetric matrix [19, 19] of spectral norm 1 between the joints of the mask, zero elsewhere."""
    index = joints.nonzero().flatten()
    m = torch.randn(len(index), len(index), generator=torch.Generator().manual_seed(seed))
    a = torch.zeros(19, 19)
    a[index[:, None], index] = (m - m.T) / torch.linalg.matrix_norm(m - m.T, ord=2)
    return a


def test_circulation_adds_the_skew_term_to_the_drift_only(monkeypatch):
    """circulation=A: the reverse step uses score + A score; no matrix and the zero matrix are the pass without it.
    The pass with A between the hidden joints is that of a model whose score is score + A score, with guidance too:
    the DPS term reads the one-step denoising of the visible joints only, which such an A leaves alone. With A
    between all joints the two passes differ, as the DPS term denoises with the score itself."""
    model = small_rsgm()
    observed = roma.random_rotmat(2 * 19).view(2, 19, 3, 3)
    visible = torch.arange(19) < 10
    a, everyone = skew_between(~visible), skew_between(torch.ones(19, dtype=torch.bool))

    def inpaint(seed=3, **options):
        torch.manual_seed(seed)
        return rsgm_inpaint(model, observed, visible, steps=6, resample=2, **options)

    plain, with_a = inpaint(), inpaint(circulation=a)
    assert torch.equal(inpaint(circulation=None), plain) and torch.allclose(inpaint(circulation=0 * a), plain)
    assert angle(with_a[:, ~visible], plain[:, ~visible]).max() > 1e-3
    assert torch.allclose(with_a[:, visible], observed[:, visible])
    guided, guided_everyone = inpaint(circulation=a, guidance=0.1), inpaint(circulation=everyone, guidance=0.1)
    real = model.score

    def score_with(matrix):
        monkeypatch.setattr(model, "score",
                            lambda x, t: real(x, t) + torch.einsum("ij,bjk->bik", matrix, real(x, t)))

    score_with(a)
    assert torch.allclose(inpaint(), with_a, atol=1e-6)
    assert torch.allclose(inpaint(guidance=0.1), guided, atol=1e-6)
    score_with(everyone)
    assert angle(inpaint(guidance=0.1)[:, ~visible], guided_everyone[:, ~visible]).max() > 1e-4


def test_with_circulation_the_hidden_joints_still_reach_the_point_mass(monkeypatch):
    """The point-mass test with a circulation between the hidden joints: the added field keeps the marginals of the
    process for the exact score, so the hidden joints must still end at x*."""
    model = small_rsgm()
    target = roma.random_rotmat(19).view(1, 19, 3, 3)
    monkeypatch.setattr(model, "score", lambda x, t: -roma.rotmat_to_rotvec(target.transpose(-1, -2) @ x)
                        / model.s(t)[:, None, None])
    observed = roma.random_rotmat(3 * 19).view(3, 19, 3, 3)
    visible = torch.zeros(19, dtype=torch.bool)
    visible[:10] = True
    torch.manual_seed(1)
    out = rsgm_inpaint(model, observed, visible, steps=200, schedule="edm", circulation=skew_between(~visible))
    assert angle(out[:, ~visible], target[:, ~visible].expand(3, -1, -1, -1)).max() < 0.01
    assert torch.allclose(out[:, visible], observed[:, visible])


def test_circulation_needs_a_skew_matrix_and_an_isotropic_model():
    observed = roma.random_rotmat(19).view(1, 19, 3, 3)
    visible = torch.arange(19) < 10
    with pytest.raises(ValueError):
        rsgm_inpaint(small_rsgm(), observed, visible, steps=2, circulation=torch.ones(19, 19))
    per_joint = RSGM(19, hidden=(32, 32), joint_scale=torch.linspace(1.0, 30.0, 19).tolist()).eval()
    with pytest.raises(NotImplementedError):
        rsgm_inpaint(per_joint, observed, visible, steps=2, circulation=skew_between(~visible))


# ---- DPoser ----

def small_dposer():
    torch.manual_seed(0)
    return DPoser(21, hidden=64, embed=32, blocks=1).eval()


def test_dposer_inpainting_keeps_the_visible_joints_and_gives_rotations():
    gt = roma.random_rotmat(2 * 21).view(2, 21, 3, 3)
    pred = run(small_dposer(), gt, "legs", k=2, method="inpaint", progress=False,
               prior=dict(steps=5, resample=2, guidance=0.1, schedule="edm"))
    visible = [j for j in range(21) if j not in OCCLUSIONS["legs"]]
    assert torch.allclose(pred[:, :, visible], gt[:, None, visible].expand(2, 2, len(visible), 3, 3), atol=1e-5)
    assert (pred.transpose(-1, -2) @ pred - torch.eye(3)).abs().max() < 1e-4
    hidden = list(OCCLUSIONS["legs"])
    assert angle(pred[:, 0, hidden], pred[:, 1, hidden]).mean() > 1e-3


def test_dposer_times():
    model = small_dposer()
    for schedule in ("uniform", "edm"):
        times = dposer_times(model, 50, schedule)
        assert times[0] == 1.0 and times[-1] == model.sample_eps and len(times) == 51
        assert (times[1:] < times[:-1]).all()
    edm = dposer_times(model, 50, "edm")
    assert (edm[-2] - edm[-1]) < (edm[0] - edm[1])  # dense at small t
    with pytest.raises(ValueError):
        dposer_times(model, 5, "cosine")


def test_dposer_renoising_is_the_forward_transition():
    """x_0 noised to t_next by the marginal and then to t by the transition must have the marginal at t."""
    model = small_dposer()
    torch.manual_seed(2)
    x0 = torch.full((200_000, 1), 0.7)
    t, t_next = torch.tensor(0.6, dtype=torch.float64), torch.tensor(0.3, dtype=torch.float64)
    alpha_next, std_next = model.marginal(t_next)
    x = _dposer_renoise(model, alpha_next.float() * x0 + std_next.float() * torch.randn_like(x0), t, t_next)
    alpha, std = model.marginal(t)
    assert abs(x.mean().item() - 0.7 * alpha.item()) < 5e-3
    assert abs(x.std().item() - std.item()) < 5e-3


def test_dposer_with_the_score_of_a_point_mass_the_hidden_joints_reach_it(monkeypatch):
    """A prior concentrated at x* in the normalized space: the score of N(alpha x*, std^2) is -(x - alpha x*) / std^2.
    The reverse process must bring the hidden joints to x*, whatever the visible ones are."""
    model = small_dposer()
    target = 0.5 * torch.randn(1, 63)
    monkeypatch.setattr(model, "score", lambda x, t: -(x - model.marginal(t)[0][:, None] * target)
                        / model.marginal(t)[1][:, None] ** 2)
    observed = roma.random_rotmat(3 * 21).view(3, 21, 3, 3)
    visible = torch.arange(21) < 10
    torch.manual_seed(1)
    out = dposer_inpaint(model, observed, visible, steps=200, schedule="edm")
    goal = model.denormalize(target)
    assert angle(out[:, ~visible], goal[:, ~visible].expand(3, -1, -1, -1)).max() < 0.01
    assert torch.allclose(out[:, visible], observed[:, visible])


def test_dposer_guidance_lowers_the_error_of_the_visible_joints(monkeypatch):
    model = small_dposer()
    monkeypatch.setattr(model, "noise_prediction", lambda x, t: torch.zeros_like(x))
    torch.manual_seed(3)
    x = 0.3 * torch.randn(2, 63)
    y = roma.random_rotmat(2 * 21).view(2, 21, 3, 3)
    vis = torch.arange(21) < 7
    t = torch.full((2,), 0.01)
    score, grad = _dposer_guidance(model, x, t, y, vis)
    assert torch.equal(score, torch.zeros_like(score))
    assert grad.view(2, 21, 3)[:, ~vis].abs().max() == 0
    alpha = model.marginal(t)[0][:, None]

    def error(z):
        return angle(model.denormalize(z / alpha)[:, vis], y[:, vis]).sum()

    assert error(x - 1e-3 * grad) < error(x)


def test_dposer_inpainting_needs_replacement_or_guidance():
    with pytest.raises(ValueError):
        dposer_inpaint(small_dposer(), roma.random_rotmat(21).view(1, 21, 3, 3), torch.arange(21) < 5, steps=2,
                       replace=False)


def test_with_per_joint_noise_the_hidden_joints_reach_the_point_mass(monkeypatch):
    """As the point-mass test, for a model with per-joint noise (joint_scale): the score of the point mass at small s_j
    is -log(x*^T x) / s_j(t), and replacement, resampling and guidance must all use the per-joint times."""
    torch.manual_seed(0)
    c = torch.linspace(1.0, 30.0, 19).tolist()
    model = RSGM(19, hidden=(32, 32), joint_scale=c).eval()
    target = roma.random_rotmat(19).view(1, 19, 3, 3)
    monkeypatch.setattr(model, "score", lambda x, t: -roma.rotmat_to_rotvec(target.transpose(-1, -2) @ x)
                        / model.joint_s(t)[..., None].to(x.dtype))
    observed = roma.random_rotmat(3 * 19).view(3, 19, 3, 3)
    visible = torch.zeros(19, dtype=torch.bool)
    visible[:10] = True
    torch.manual_seed(1)
    out = rsgm_inpaint(model, observed, visible, steps=200, schedule="edm", resample=2, guidance=0.05)
    assert angle(out[:, ~visible], target[:, ~visible].expand(3, -1, -1, -1)).max() < 0.01
    assert torch.allclose(out[:, visible], observed[:, visible])


# ---- clean visible joints: a model with a time per joint ----

def small_jt():
    torch.manual_seed(0)
    return RSGM(19, net="timeres", net_width=32, net_blocks=1, net_level="t", net_time_in="input",
                net_time_embed="scalar", net_norm=False, net_zero_init=False, time_per_joint=True).eval()


def test_clean_inpainting_gives_the_network_the_observation_at_time_zero(monkeypatch):
    model = small_jt()
    calls = []
    real = model.score
    monkeypatch.setattr(model, "score", lambda x, t: calls.append((x.clone(), t.clone())) or real(x, t))
    observed = roma.random_rotmat(3 * 19).view(3, 19, 3, 3)
    visible = torch.arange(19) < 11
    out = rsgm_inpaint(model, observed, visible, steps=4, resample=2, clean=True)
    times = model.sample_times(4, "uniform")
    assert len(calls) == 8
    for i, (x, t) in enumerate(calls):
        assert t.shape == (3, 19) and torch.equal(t[:, visible], torch.zeros(3, 11))
        assert torch.allclose(t[:, ~visible], times[i // 2].float().expand(3, 8))
        assert torch.equal(x[:, visible], observed[:, visible])
    assert torch.equal(out[:, visible], observed[:, visible])
    assert (out.transpose(-1, -2) @ out - torch.eye(3)).abs().max() < 1e-4
    assert angle(out[0, ~visible], out[1, ~visible]).mean() > 1e-3


def test_with_the_conditional_score_of_a_point_mass_the_hidden_joints_reach_it(monkeypatch):
    model = small_jt()
    target = roma.random_rotmat(19).view(1, 19, 3, 3)

    def score(x, t):  # of the hidden joints (t > 0) only, as the model returns it
        pull = -roma.rotmat_to_rotvec(target.transpose(-1, -2) @ x) / model.s(t).clamp_min(1e-12)[..., None]
        return torch.where((t > 0)[..., None], pull, torch.zeros_like(pull))

    monkeypatch.setattr(model, "score", score)
    observed = roma.random_rotmat(3 * 19).view(3, 19, 3, 3)
    visible = torch.zeros(19, dtype=torch.bool)
    visible[:10] = True
    torch.manual_seed(1)
    out = rsgm_inpaint(model, observed, visible, steps=200, schedule="edm", clean=True)
    assert angle(out[:, ~visible], target[:, ~visible].expand(3, -1, -1, -1)).max() < 0.01
    assert torch.equal(out[:, visible], observed[:, visible])


def test_clean_inpainting_needs_a_time_per_joint_and_takes_no_guidance():
    observed, visible = roma.random_rotmat(2 * 19).view(2, 19, 3, 3), torch.arange(19) < 5
    with pytest.raises(TypeError):
        rsgm_inpaint(small_rsgm(), observed, visible, steps=3, clean=True)
    for bad in (dict(guidance=0.1), dict(replace=False, guidance=0.1), dict(circulation=torch.zeros(19, 19))):
        with pytest.raises(ValueError):
            rsgm_inpaint(small_jt(), observed, visible, steps=3, clean=True, **bad)


def test_run_completes_with_clean_visible_joints():
    gt = roma.random_rotmat(2 * 21).view(2, 21, 3, 3)
    pred = run(small_jt(), gt, "legs", k=3, method="inpaint", progress=False, together=True,
               prior=dict(steps=5, schedule="edm", clean=True))
    visible = [j for j in range(21) if j not in OCCLUSIONS["legs"]]
    assert pred.shape == (2, 3, 21, 3, 3)
    assert torch.allclose(pred[:, :, visible], gt[:, None, visible].expand(2, 3, len(visible), 3, 3), atol=1e-5)


# ---- the hidden joints one rank after the other: paths in the times of the joints ----

from hp.evaluation.completion import KEEP  # noqa: E402
from hp.models.inpainting import joint_depths, rsgm_path_inpaint, staggered_times  # noqa: E402


def visible19(occlusion):
    return torch.tensor([j not in OCCLUSIONS[occlusion] for j in KEEP])


def test_the_depth_of_a_joint_counts_the_edges_to_a_visible_joint_or_the_root():
    legs = joint_depths(visible19("legs"))  # hips 1 (on the root), knees 2, feet 3
    assert legs[[0, 1, 3, 4, 6, 7]].tolist() == [1, 1, 2, 2, 3, 3] and legs[visible19("legs")].eq(0).all()
    assert joint_depths(visible19("arms"))[[10, 13, 15, 17]].tolist() == [1, 2, 3, 4]
    # the trunk: spine0 on the root, spine2 and the upper arms next to visible joints, spine1 between two hidden ones
    assert joint_depths(visible19("trunk"))[[2, 5, 8, 13, 14]].tolist() == [1, 2, 1, 1, 1]
    assert joint_depths(torch.zeros(19, dtype=torch.bool)).max() == 7  # all hidden: the hands, from the root


def test_staggered_times_let_the_ranks_follow_each_other_on_their_own_grid():
    model, visible = small_jt(), visible19("left_leg")
    near = staggered_times(model, 40, "edm", visible, "near", lag=5)
    own = model.sample_times(30, "edm")  # 40 steps - 5 * 2 ranks to wait for
    assert near.shape == (41, 19) and near.dtype == torch.float64 and near[:, visible].eq(0).all()
    assert torch.equal(near[:31, 0], own) and near[30:, 0].eq(model.eps).all()  # the hip: at once, then it waits
    assert near[:11, 6].eq(1).all() and torch.equal(near[10:, 6], own)  # the foot: 10 steps later
    assert (near[20, 0] < near[20, 3] < near[20, 6]) and (near[1:] <= near[:-1]).all()
    far = staggered_times(model, 40, "edm", visible, "far", lag=5)
    assert torch.equal(far[:, 0], near[:, 6]) and torch.equal(far[:, 6], near[:, 0]) and torch.equal(far[:, 3], near[:, 3])
    together = staggered_times(model, 40, "edm", visible, "near", lag=0)
    assert torch.equal(together[:, ~visible], model.sample_times(40, "edm")[:, None].expand(-1, 3))
    for bad in (dict(order="up"), dict(lag=20), dict(lag=-1)):
        with pytest.raises(ValueError):
            staggered_times(model, 40, "edm", visible, **{"order": "near", "lag": 5, **bad})


def test_a_path_with_the_hidden_joints_together_is_clean_inpainting():
    model, visible = small_jt(), visible19("arms")
    torch.nn.init.normal_(model.net.last.weight, std=0.5)  # a score that moves the joints
    observed = roma.random_rotmat(3 * 19).view(3, 19, 3, 3)
    torch.manual_seed(2)
    a = rsgm_inpaint(model, observed, visible, steps=6, schedule="edm", clean=True)
    torch.manual_seed(2)
    b = rsgm_inpaint(model, observed, visible, steps=6, schedule="edm", clean=True, order="near", lag=0)
    assert torch.allclose(a, b, atol=1e-5) and angle(a[:, ~visible], observed[:, ~visible]).min() > 1e-2


def test_staggered_inpainting_calls_the_network_at_the_times_of_the_path_and_moves_only_the_joints_in_turn(monkeypatch):
    model, visible = small_jt(), visible19("left_leg")
    calls = []
    real = model.score
    monkeypatch.setattr(model, "score", lambda x, t: calls.append((x.clone(), t.clone())) or real(x, t))
    observed = roma.random_rotmat(2 * 19).view(2, 19, 3, 3)
    out = rsgm_inpaint(model, observed, visible, steps=12, clean=True, order="near", lag=3)
    times = staggered_times(model, 12, "uniform", visible, "near", 3)
    assert len(calls) == 12
    for i, (x, t) in enumerate(calls):
        assert torch.allclose(t, times[i].float().expand(2, 19)) and torch.equal(x[:, visible], observed[:, visible])
    assert torch.equal(calls[0][0][:, 6], calls[6][0][:, 6])  # the foot waits for 6 steps
    assert angle(calls[0][0][:, 0], calls[6][0][:, 0]).min() > 1e-3  # while the hip moves
    assert torch.equal(calls[7][0][:, 0], calls[11][0][:, 0])  # and the hip has ended when the foot goes on
    assert torch.equal(out[:, visible], observed[:, visible])
    assert (out.transpose(-1, -2) @ out - torch.eye(3)).abs().max() < 1e-4


def test_with_the_conditional_score_of_a_point_mass_a_staggered_pass_reaches_it(monkeypatch):
    model, visible = small_jt(), visible19("arms")
    target = roma.random_rotmat(19).view(1, 19, 3, 3)

    def score(x, t):
        pull = -roma.rotmat_to_rotvec(target.transpose(-1, -2) @ x) / model.s(t).clamp_min(1e-12)[..., None]
        return torch.where((t > 0)[..., None], pull, torch.zeros_like(pull))

    monkeypatch.setattr(model, "score", score)
    observed = roma.random_rotmat(3 * 19).view(3, 19, 3, 3)
    torch.manual_seed(1)
    for order in ("near", "far"):
        out = rsgm_inpaint(model, observed, visible, steps=400, schedule="edm", clean=True, order=order, lag=50)
        assert angle(out[:, ~visible], target[:, ~visible].expand(3, -1, -1, -1)).max() < 0.01
        assert torch.equal(out[:, visible], observed[:, visible])


def test_a_path_needs_a_time_per_joint_and_an_order_needs_clean_joints():
    observed, visible = roma.random_rotmat(2 * 19).view(2, 19, 3, 3), visible19("legs")
    with pytest.raises(TypeError):
        rsgm_path_inpaint(small_rsgm(), observed, visible, staggered_times(small_jt(), 4, "uniform", visible))
    for bad in (dict(clean=False), dict(resample=2), dict(stop=0.5)):
        with pytest.raises(ValueError):
            rsgm_inpaint(small_jt(), observed, visible, **{"steps": 4, "clean": True, "order": "near", **bad})
    times = staggered_times(small_jt(), 4, "uniform", visible)
    with pytest.raises(ValueError):
        rsgm_path_inpaint(small_jt(), observed, visible, times.flip(0))
