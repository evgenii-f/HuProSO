"""Inpainting with the reverse process of RSGM (hp/models/inpainting.py) and run(method="inpaint")."""
import pytest
import roma
import torch

from hp.evaluation.completion import OCCLUSIONS, run
from hp.models.dposer import DPoser
from hp.models.inpainting import (_dposer_guidance, _dposer_renoise, _guidance, dposer_inpaint, dposer_times, ess,
                                  resample_calls, rsgm_inpaint, systematic_resample)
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


def test_a_corrector_of_one_is_repainting_as_it_was():
    model = small_rsgm()
    observed = roma.random_rotmat(2 * 19).view(2, 19, 3, 3)
    visible = torch.arange(19) < 5
    runs = []
    for extra in ({}, dict(corrector=1.0)):
        torch.manual_seed(0)
        runs.append(rsgm_inpaint(model, observed, visible, steps=4, resample=3, guidance=0.1, replace=False, **extra))
    assert torch.equal(*runs)


def test_a_corrector_scales_the_moves_at_t_but_not_the_last_step(monkeypatch):
    """corrector c: the noise back to t of every move is c times as long, the calls stay r per step, and with the same
    random numbers the result changes."""
    import hp.models.inpainting as inp

    model = small_rsgm()
    observed = roma.random_rotmat(2 * 19).view(2, 19, 3, 3)
    visible = torch.arange(19) < 5
    back = {1.0: [], 2.5: []}
    real = inp._noise
    out = {}
    for c in back:
        monkeypatch.setattr(inp, "_noise", lambda m, s, j, n, c=c: back[c].append(float(s)) or real(m, s, j, n))
        torch.manual_seed(0)
        out[c] = rsgm_inpaint(model, observed, visible, steps=4, resample=3, guidance=0.1, replace=False, corrector=c)
    assert len(back[1.0]) == len(back[2.5]) == 4 * 2  # two moves per step
    assert back[2.5] == pytest.approx([2.5 * s for s in back[1.0]])
    assert not torch.allclose(out[1.0], out[2.5])
    for bad in (dict(corrector=0.0), dict(corrector=2.0, particles=2)):
        with pytest.raises(ValueError):
            rsgm_inpaint(model, observed, visible, steps=3, guidance=0.1, replace=False, **bad)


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


# ---- twisted SMC (particles > 1) ----

def test_systematic_resampling_follows_the_weights():
    torch.manual_seed(0)
    sure = torch.tensor([[0.0, -1e9, -1e9, -1e9], [-1e9, -1e9, 0.0, -1e9]])
    assert systematic_resample(sure).tolist() == [[0, 0, 0, 0], [2, 2, 2, 2]]
    assert systematic_resample(torch.zeros(3, 5)).tolist() == [list(range(5))] * 3  # equal weights: each once
    half = torch.log(torch.tensor([[0.5, 0.25, 0.25, 0.0]]))
    assert sorted(systematic_resample(half)[0].tolist()) == [0, 0, 1, 2]
    assert torch.allclose(ess(torch.zeros(2, 4)), torch.tensor([4.0, 4.0]))


@pytest.mark.parametrize("proposal", ["dps", "twist"])
def test_twisted_inpainting_keeps_the_visible_joints_and_gives_rotations(proposal):
    gt = roma.random_rotmat(2 * 21).view(2, 21, 3, 3)
    pred = run(small_rsgm(), gt, "arms", k=2, method="inpaint", progress=False,
               prior=dict(steps=5, guidance=0.1, replace=False, particles=3, twist=0.5, proposal=proposal))
    visible = [j for j in range(21) if j not in OCCLUSIONS["arms"]]
    assert pred.shape == (2, 2, 21, 3, 3)
    assert torch.allclose(pred[:, :, visible], gt[:, None, visible].expand(2, 2, len(visible), 3, 3), atol=1e-5)
    assert (pred.transpose(-1, -2) @ pred - torch.eye(3)).abs().max() < 1e-4
    hidden = list(OCCLUSIONS["arms"])
    assert angle(pred[:, 0, hidden], pred[:, 1, hidden]).mean() > 1e-3


def test_twisted_inpainting_calls_the_network_once_per_step_for_all_particles(monkeypatch):
    model = small_rsgm()
    batches = []
    real = model.score
    monkeypatch.setattr(model, "score", lambda x, t: batches.append(len(x)) or real(x, t))
    observed = roma.random_rotmat(2 * 19).view(2, 19, 3, 3)
    rsgm_inpaint(model, observed, torch.arange(19) < 5, steps=4, guidance=0.1, replace=False, particles=3)
    assert batches == [6] * 4
    assert resample_calls(model, 4, particles=3) == 12


def test_repeats_with_particles_call_the_network_r_times_per_step_above_t_c(monkeypatch):
    """resample = r with particles: the move of r - 1 repeats, then the weighted step, r calls of n * P poses at the
    steps above resample_above, one below."""
    model = small_rsgm()
    batches = []
    real = model.score
    monkeypatch.setattr(model, "score", lambda x, t: batches.append(len(x)) or real(x, t))
    observed = roma.random_rotmat(2 * 19).view(2, 19, 3, 3)
    times = model.sample_times(4, "uniform")
    above = float(times[2])  # steps 0 and 1 above
    pred = rsgm_inpaint(model, observed, torch.arange(19) < 5, steps=4, guidance=0.1, replace=False, particles=3,
                        resample=3, resample_above=above)
    assert batches == [6] * 8 and pred.shape == observed.shape
    assert resample_calls(model, 4, resample=3, resample_above=above, particles=3) == 24


def test_with_a_flat_twist_and_no_guidance_the_weights_stay_equal():
    """twist -> infinity makes p~ = 1 and guidance 0 makes q = p: every weight stays 1, nothing is resampled."""
    model = small_rsgm()
    observed = roma.random_rotmat(2 * 19).view(2, 19, 3, 3)
    trace = {}
    torch.manual_seed(0)
    rsgm_inpaint(model, observed, torch.arange(19) < 5, steps=6, replace=False, particles=4, twist=1e12, trace=trace)
    assert trace["ess"] == pytest.approx([1.0] * 6)
    assert trace["resampled"] == [0.0] * 6 and trace["ancestors"] == [4, 4]
    trace = {}
    rsgm_inpaint(model, observed, torch.arange(19) < 5, steps=6, replace=False, particles=4, twist=1e12, resample=3,
                 trace=trace)  # the move changes no weight either
    assert trace["ess"] == pytest.approx([1.0] * 6) and trace["ancestors"] == [4, 4]


def test_a_sharp_twist_resamples_and_a_wide_one_does_not():
    """The one-step denoisings of the particles differ, so a sharp twist (small variance) makes the weights unequal
    and resamples, and the populations lose ancestors; a wide one hardly does."""
    model = small_rsgm()
    observed = roma.random_rotmat(4 * 19).view(4, 19, 3, 3)
    visible = torch.arange(19) < 10
    sharp, wide = {}, {}
    for twist, trace in ((1e-3, sharp), (1e6, wide)):
        torch.manual_seed(0)
        rsgm_inpaint(model, observed, visible, steps=20, schedule="edm", guidance=0.05, replace=False, particles=8,
                     twist=twist, trace=trace)
    assert max(sharp["resampled"]) > 0 and min(sharp["ancestors"]) < 8
    assert min(wide["ess"]) > min(sharp["ess"])


def test_twisted_inpainting_rejects_what_it_does_not_combine_with():
    model = small_rsgm()
    observed = roma.random_rotmat(19).view(1, 19, 3, 3)
    visible = torch.arange(19) < 5
    for bad in (dict(resample=0), dict(replace=True), dict(twist=0.0), dict(stop=0.5), dict(proposal='x')):
        with pytest.raises(ValueError):
            rsgm_inpaint(model, observed, visible, steps=3, guidance=0.1, particles=2,
                         **{"replace": False, **bad})
