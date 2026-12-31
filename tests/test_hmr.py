"""Mesh recovery (hp.hmr): keypoint conversion, camera, Procrustes, the time map of RSGMPrior, the flip, and a
fit on synthetic keypoints (needs the SMPL-X model)."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import roma
import torch

from hp.hmr.body import vitpose_to_openpose
from hp.hmr.camera import CROP_CAMERA, FIXED_BOX, box_center_scale, crop_to_full, focal_length, project
from hp.hmr.ehf import procrustes
from hp.hmr.fit import flip_root
from hp.hmr.priors import RSGMPrior, dposer_time, subvp

SMPLX_FILE = Path("~/data/body_models/smplx/SMPLX_NEUTRAL.npz").expanduser()
MEAN_PARAMS = Path("~/data/ehf/dposer_data/smpl_mean_params.npz").expanduser()


def test_vitpose_to_openpose():
    kp = np.stack([np.arange(133.0), 10 * np.arange(133.0), np.linspace(0.1, 1.0, 133)], -1)
    op = vitpose_to_openpose(kp)
    np.testing.assert_allclose(op[0], kp[0])  # nose
    np.testing.assert_allclose(op[2], kp[6])  # right shoulder
    np.testing.assert_allclose(op[12], kp[11])  # left hip
    np.testing.assert_allclose(op[19], kp[17])  # left big toe
    np.testing.assert_allclose(op[24], kp[22])  # right heel
    np.testing.assert_allclose(op[1, :2], (kp[5, :2] + kp[6, :2]) / 2)  # neck
    assert op[8, 2] == pytest.approx(kp[11, 2] * kp[12, 2])  # MidHip: product of the confidences


def test_3dpw_coco18_to_body25():
    import importlib.util
    spec = importlib.util.spec_from_file_location("make3dpw", Path(__file__).parents[1] / "scripts" / "make_hmr_valid_3dpw.py")
    make3dpw = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(make3dpw)
    coco = np.stack([np.arange(18.0), 10 * np.arange(18.0), np.linspace(0.1, 1.0, 18)], -1)
    op = make3dpw.to_body25(coco)
    np.testing.assert_allclose(op[:8], coco[:8])  # nose, neck, arms
    np.testing.assert_allclose(op[9:19], coco[8:18])  # hips, legs, eyes, ears
    np.testing.assert_allclose(op[8, :2], (coco[8, :2] + coco[11, :2]) / 2)  # MidHip
    assert op[8, 2] == pytest.approx(coco[8, 2] * coco[11, 2])
    assert (op[19:, 2] == 0).all()  # no feet


def test_fixed_box_camera_of_their_ehf_run():
    h, w = torch.tensor([1200.0]), torch.tensor([1600.0])
    f = focal_length(h, w)
    center, scale = box_center_scale(FIXED_BOX)
    t = crop_to_full(torch.tensor([CROP_CAMERA]), center[None], torch.tensor([scale]), h, w, f)
    np.testing.assert_allclose(t[0].numpy(), [-0.1837, 0.0918, 3.6731], atol=1e-3)


def test_project_centre():
    p = torch.tensor([[[0.0, 0.0, 2.0], [1.0, -1.0, 4.0]]])
    px = project(p, torch.tensor([100.0]), torch.tensor([[50.0, 60.0]]))
    np.testing.assert_allclose(px[0].numpy(), [[50.0, 60.0], [75.0, 35.0]])


def test_procrustes_removes_a_similarity():
    torch.manual_seed(0)
    gt = torch.randn(3, 22, 3, dtype=torch.float64)
    rot = roma.random_rotmat(3, dtype=torch.float64)
    pred = 0.7 * gt @ rot.transpose(1, 2) + torch.randn(3, 1, 3, dtype=torch.float64)
    np.testing.assert_allclose(procrustes(pred, gt).numpy(), gt.numpy(), atol=1e-9)


def test_flip_root_twice_is_identity():
    root = torch.tensor([[0.3, -1.2, 2.0]])
    np.testing.assert_allclose(roma.rotvec_to_rotmat(flip_root(flip_root(root))).numpy(),
                               roma.rotvec_to_rotmat(root).numpy(), atol=1e-5)


def test_dposer_time_runs_from_t_max_to_t_min():
    assert dposer_time(0, 500) == pytest.approx(0.12 - 0.04 / 500)
    assert dposer_time(499, 500) == pytest.approx(0.08)


def test_rsgm_time_matches_dposer_noise():
    std = torch.full((63,), 0.2)
    model = SimpleNamespace(num_joints=21, joint_scale=None, t_of_s=lambda s: s)  # t = s for the test
    prior = RSGMPrior(model, std)
    s = prior.time(0.1)
    expected = subvp(torch.tensor(0.1, dtype=torch.float64))[1] ** 2 * 0.04
    assert float(s) == pytest.approx(float(expected))


@pytest.mark.skipif(not (SMPLX_FILE.is_file() and MEAN_PARAMS.is_file()), reason="SMPL-X or the mean pose is missing")
def test_fit_reduces_the_reprojection_of_synthetic_keypoints():
    from hp.hmr.body import SMPLX, mean_pose_and_shape
    from hp.hmr.fit import Fitter, FitSettings
    from hp.hmr.priors import NoPrior

    torch.manual_seed(0)
    body = SMPLX()
    pose, shape = mean_pose_and_shape(MEAN_PARAMS)
    n = 2
    root, body_pose = pose[:3].expand(n, -1).clone(), pose[3:].expand(n, -1).clone()
    betas = shape.expand(n, -1).clone()
    true_pose = body_pose + 0.15 * torch.randn_like(body_pose)
    transl = torch.tensor([[0.0, 0.2, 4.0]]).expand(n, -1)
    focal, center = torch.full((n,), 2000.0), torch.tensor([[800.0, 600.0]]).expand(n, -1)
    with torch.no_grad():
        _, _, joints = body(root, true_pose, betas, transl)
    keypoints = torch.cat([project(joints, focal, center), torch.ones(n, 25, 1)], -1)
    fitter = Fitter(body, NoPrior(), FitSettings(camera_iters=30, body_iters=20, flip="none"))
    with torch.no_grad():
        _, _, start_joints = body(root, body_pose, betas, torch.zeros(n, 3))
        conf = keypoints[..., 2].clone()
        conf[:, [1, 9, 12]] = 0
        before = fitter.reprojection(start_joints, transl, keypoints[..., :2], conf, focal, center)
    fitted = fitter.fit(keypoints, root, body_pose, betas, transl + torch.tensor([0.05, -0.05, 0.3]), focal, center)
    assert (fitted["reprojection"] < 0.2 * before).all()


def test_fit_toes_at_rest_stay_at_rest():
    """SDS and D-Flow with a 19-joint prior on a toy body (keypoint j follows joint j): free, the toes follow
    keypoints made with turned toes; with toes_at_rest they stay at the identity; other priors refuse the option."""
    from hp.hmr.body import IGNORED
    from hp.hmr.fit import DFlowFitter, DFlowSettings, Fitter, FitSettings
    from hp.hmr.priors import NoPrior
    from hp.models.dflow import ScorePrior
    from hp.models.posedflow import KEEP, TOES
    from hp.models.rsgm import RSGM

    torch.manual_seed(0)
    n, base = 2, 0.3 * torch.randn(25, 3)

    def body(root, pose, betas, transl):
        joints = base + 0.5 * torch.nn.functional.pad(pose.reshape(len(pose), 21, 3), (0, 0, 0, 4))
        return None, None, joints @ roma.rotvec_to_rotmat(root).transpose(-1, -2) + transl[:, None]

    tau = torch.tensor([[0.0, 0.0, 5.0]]).expand(n, 3)
    focal, center = torch.full((n,), 1000.0), torch.full((n, 2), 500.0)
    turned = torch.zeros(n, 21, 3)
    turned[:, list(TOES), 0] = 0.5
    _, _, joints = body(torch.zeros(n, 3), turned.reshape(n, 63), None, tau)
    keypoints = torch.cat([project(joints, focal, center), torch.ones(n, 25, 1)], -1)
    seen = [i for i, j in enumerate(TOES) if j not in IGNORED]  # toes whose keypoint (here keypoint j) counts

    def toes(fitter):
        out = fitter.fit(keypoints, torch.zeros(n, 3), torch.zeros(n, 63), torch.zeros(n, 10), tau, focal, center)
        return out["body_pose"].reshape(n, 21, 3)[:, list(TOES)].norm(dim=-1)

    sds = SimpleNamespace(joints=list(KEEP), energy=lambda pose, step, total: pose.new_zeros(len(pose)))
    options = dict(camera_iters=2, body_iters=10, flip="none")
    assert toes(Fitter(body, sds, FitSettings(**options)))[:, seen].min() > 0.05
    assert toes(Fitter(body, sds, FitSettings(**options, toes_at_rest=True))).abs().max() == 0
    flow = ScorePrior(RSGM(19, hidden=(32, 32)).eval(), ode_steps=2, guess_weight=0.75)
    for at_rest in (False, True):
        fitter = DFlowFitter(body, flow, FitSettings(lr=0.1, **options, toes_at_rest=at_rest), DFlowSettings(iters=10))
        moved = toes(fitter)
        assert moved.abs().max() == 0 if at_rest else moved[:, seen].min() > 0.05
    for prior in (NoPrior(), SimpleNamespace(joints=21)):
        with pytest.raises(ValueError):
            Fitter(body, prior, FitSettings(toes_at_rest=True))


def test_best_of_keeps_lowest_reprojection():
    import numpy as np
    import torch

    from hp.hmr.results import Row, best_of

    error = np.array([[10.0, 50.0], [20.0, 40.0], [30.0, 60.0], [1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    reprojection = np.array([[3.0, 1.0], [2.0, 2.0], [1.0, 3.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])
    row = Row("r", [], ["a", "b"], list(range(6)), {"pa_mpjpe": error}, reprojection,
              {"root": torch.zeros(6, 2, 3), "body_pose": torch.zeros(6, 2, 63)})
    out = best_of(row, 3)
    assert out["groups"] == [[0, 1, 2], [3, 4, 5]]
    assert out["pick"].tolist() == [[2, 0], [3, 3]]
    assert out["metrics"]["pa_mpjpe"].tolist() == [[30.0, 50.0], [1.0, 2.0]]
    mean, std, n = out["summary"]["pa_mpjpe"]
    assert (mean, n) == ((40.0 + 1.5) / 2, 2)


def test_solve_translation_recovers_the_camera():
    from hp.hmr.camera import project
    from hp.hmr.posterior import solve_translation

    torch.manual_seed(0)
    joints = torch.randn(4, 25, 3, dtype=torch.float64) * 0.4
    tau = torch.tensor([[0.2, -0.1, 4.0], [0.0, 0.3, 6.0], [-1.0, 0.2, 9.0], [0.5, 0.5, 3.0]], dtype=torch.float64)
    focal, center = torch.full((4,), 2000.0, dtype=torch.float64), torch.tensor([[800.0, 600.0]]).double().expand(4, 2)
    pixels = project(joints + tau[:, None], focal, center)
    assert torch.allclose(solve_translation(joints, pixels, torch.ones(4, 25).double(), focal, center), tau, atol=1e-3)


def test_keypoint_body_equals_the_mesh_model():
    import roma
    from pathlib import Path

    from hp.hmr.body import SMPLX, KeypointBody

    if not (Path("~/data/body_models").expanduser() / "smplx" / "SMPLX_NEUTRAL.npz").is_file():
        pytest.skip("no SMPL-X model")
    body = SMPLX()
    torch.manual_seed(0)
    root, pose, betas = torch.randn(3, 3), torch.randn(3, 63) * 0.5, torch.randn(3, 10)
    _, _, joints = body(root, pose, betas, torch.zeros(3, 3))
    light = KeypointBody(body)(roma.rotvec_to_rotmat(root), roma.rotvec_to_rotmat(pose.reshape(3, 21, 3)), betas)
    assert torch.allclose(light, joints, atol=1e-5)


def test_posterior_guidance_that_follows_the_noise():
    from hp.hmr.camera import project
    from hp.hmr.posterior import PosteriorSettings, sample_posterior
    from hp.models.rsgm import RSGM

    torch.manual_seed(0)
    n, model = 8, RSGM(19, hidden=(32, 32)).eval()

    def body(root, pose, betas):  # 25 points, each turned by one joint
        points = torch.cat([pose[..., 0], pose[:, :4, :, 1]], 1) * 0.5
        return points @ root.transpose(-1, -2)

    root, rest, tau = torch.zeros(n, 3), torch.zeros(n, 63), torch.tensor([[0.0, 0.0, 5.0]]).expand(n, 3)
    focal, center = torch.full((n,), 1000.0), torch.full((n, 2), 500.0)
    truth = roma.rotvec_to_rotmat(0.5 * torch.randn(n, 21, 3))
    pixels = project(body(torch.eye(3).expand(n, 3, 3), truth, None) + tau[:, None], focal, center)
    keypoints = torch.cat([pixels, torch.ones(n, 25, 1)], -1)

    def loss(sigma_y):
        torch.manual_seed(1)
        return sample_posterior(model, body, keypoints, root, rest, torch.zeros(n, 10), tau, focal, center,
                                PosteriorSettings(steps=50, resample=1, sigma_y=sigma_y))["loss"].mean()

    assert loss(0.1) < 0.5 * loss(1e3)  # 1e3: no guidance
    with pytest.raises(ValueError):
        loss(0.0)


def test_tweedie_precision_of_a_gaussian_prior_is_the_isotropic_one():
    from hp.hmr.anneal import tweedie_precision

    s, var = 0.3, 0.25  # for a Gaussian prior of variance var: H = -1 / (var + s), Cov[x0 | x_t] = r_t^2
    precision, values = tweedie_precision((-torch.eye(6) / (var + s)).expand(2, 6, 6), s, 1e-3)
    r2 = s / (1 + s / var)
    assert torch.allclose(precision, torch.eye(6, dtype=torch.float64).expand(2, 6, 6) / r2)
    assert torch.allclose(values, torch.full((2, 6), var / (var + s), dtype=torch.float64))


def test_annealed_fit_follows_the_keypoints():
    from hp.hmr.anneal import AnnealSettings, anneal, anneal_times
    from hp.models.rsgm import RSGM

    torch.manual_seed(0)
    n, model = 4, RSGM(19, hidden=(32, 32)).eval()
    times = anneal_times(model, 10, "edm", 0.5)
    assert abs(float(model.s(times[0])) ** 0.5 - 0.5) < 1e-9 and float(times[-1]) == model.eps

    def body(root, pose, betas):  # 25 points, each turned by one joint
        points = torch.cat([pose[..., 0], pose[:, :4, :, 1]], 1) * 0.5
        return points @ root.transpose(-1, -2)

    root, rest, tau = torch.zeros(n, 3), torch.zeros(n, 63), torch.tensor([[0.0, 0.0, 5.0]]).expand(n, 3)
    focal, center = torch.full((n,), 1000.0), torch.full((n, 2), 500.0)
    truth = roma.rotvec_to_rotmat(0.5 * torch.randn(n, 21, 3))
    pixels = project(body(torch.eye(3).expand(n, 3, 3), truth, None) + tau[:, None], focal, center)
    keypoints = torch.cat([pixels, torch.ones(n, 25, 1)], -1)

    def loss(data_step, sigma_y):
        torch.manual_seed(1)
        settings = AnnealSettings(steps=20, sigma_y=sigma_y, data_step=data_step, gn_iters=2, inner=3)
        out = anneal(model, body, keypoints, root, rest, torch.zeros(n, 10), tau, focal, center, settings)
        assert out["body_pose"].shape == (n, 63) and torch.isfinite(out["score"]).all()
        return out["loss"].mean()

    for data_step in ("tweedie", "isotropic", "adam"):
        assert loss(data_step, 0.1) < 0.5 * loss(data_step, 1e3)  # 1e3: the keypoints barely count
    with pytest.raises(ValueError):
        loss("sds", 0.1)


def test_systematic_resampling_follows_the_weights():
    from hp.hmr.anneal import systematic

    torch.manual_seed(0)
    weight = torch.tensor([[0.5, 0.0], [0.25, 1.0], [0.25, 0.0], [0.0, 0.0]], dtype=torch.float64)
    picked = systematic(weight.log(), 8)
    assert picked.shape == (8, 2)
    assert torch.equal(torch.bincount(picked[:, 0], minlength=4), torch.tensor([4, 2, 2, 0]))
    assert (picked[:, 1] == 1).all()


def _toy_anneal(**options):
    """anneal on a toy body of 2 images (25 points, each turned by one joint), `rows` particles each, from the start
    `root` [1, 3] and the true camera moved by `shift` [1, 3]."""
    from hp.hmr.anneal import AnnealSettings, anneal
    from hp.models.rsgm import RSGM

    rows, images = options.pop("rows"), 2
    root, shift = options.pop("root", torch.zeros(1, 3)), options.pop("shift", torch.zeros(1, 3))
    torch.manual_seed(0)
    model = RSGM(19, hidden=(32, 32)).eval()

    def body(root, pose, betas):
        return torch.cat([pose[..., 0], pose[:, :4, :, 1]], 1) * 0.5 @ root.transpose(-1, -2)

    tau = torch.tensor([[0.0, 0.0, 5.0]]).expand(images, 3)
    focal, center = torch.full((images,), 1000.0), torch.full((images, 2), 500.0)
    truth = roma.rotvec_to_rotmat(0.5 * torch.randn(images, 21, 3))
    pixels = project(body(torch.eye(3).expand(images, 3, 3), truth, None) + tau[:, None], focal, center)
    keypoints = torch.cat([pixels, torch.ones(images, 25, 1)], -1)
    start = (keypoints, root.expand(images, 3), torch.zeros(images, 63), torch.zeros(images, 10), tau + shift, focal,
             center)
    torch.manual_seed(1)
    trace = []
    out = anneal(model, body, *(a.repeat(rows, *[1] * (a.dim() - 1)) for a in start),
                 AnnealSettings(**{**dict(steps=12, gn_iters=1, data_step="isotropic"), **options}), trace)
    return out, trace


def test_anneal_resamples_the_explorers_of_an_image():
    out, trace = _toy_anneal(rows=8, particles=2, explore_particles=8, smc=True)
    assert out["body_pose"].shape == (4, 63) and torch.isfinite(out["score"]).all()  # 2 particles x 2 images
    explored = [step for step in trace if not step["refine"]]
    assert explored and all(step["pose"].shape[0] == 16 for step in explored)
    assert all(step["pose"].shape[0] == 4 for step in trace if step["refine"])
    assert explored[-1]["ancestors"].shape == (2, 2)
    assert all(((step["ess"] >= 1 - 1e-9) & (step["ess"] <= 8 + 1e-9)).all() for step in explored)
    # each image keeps its own keypoints: the loss of the result is that of a good fit for both
    plain, _ = _toy_anneal(rows=2)
    assert (out["loss"].reshape(2, 2).mean(0) < 5 * plain["loss"].reshape(2, 2).mean(0) + 1.0).all()


def test_anneal_repeats_only_the_exploring_steps():
    from hp.hmr import anneal as module

    calls, original = [], module._igso3_noise
    module._igso3_noise = lambda model, s, shape: calls.append(s) or original(model, s, shape)
    try:
        _, trace = _toy_anneal(rows=1)
        once = len(calls)
        calls.clear()
        _, again = _toy_anneal(rows=1, explore_repeats=3)
    finally:
        module._igso3_noise = original
    exploring = sum(not step["refine"] for step in trace)
    assert once == exploring and len(calls) == 3 * exploring and len(again) == len(trace) == 12


def test_anneal_refuses_settings_that_do_nothing():
    with pytest.raises(ValueError):
        _toy_anneal(rows=8, particles=2, explore_particles=8)  # no smc: the particles do not interact
    with pytest.raises(ValueError):
        _toy_anneal(rows=8, particles=2, explore_particles=8, smc=True, start_at=0.3)  # no exploring step
    with pytest.raises(ValueError):
        _toy_anneal(rows=1, explore_repeats=0)
    with pytest.raises(ValueError):
        _toy_anneal(rows=1, weight_power=0.5)  # no smc: there are no weights


def test_anneal_moves_the_root_and_the_camera_only_when_asked():
    turned = torch.tensor([[0.0, 0.3, 0.0]])  # the start root is off by 0.3 rad, the start camera by 0.2 m

    def moved(**options):
        out, trace = _toy_anneal(rows=1, root=turned, shift=torch.tensor([[0.2, 0.0, 0.0]]), **options)
        explored = [step["root"] for step in trace if not step["refine"]]
        root = max(float((r - turned).norm(dim=-1).max()) for r in explored)
        return root > 1e-4, bool((out["transl"] != torch.tensor([0.2, 0.0, 5.0])).any()), out["loss"].mean()

    root, camera, base = moved()
    assert not root and not camera  # the root is frozen while exploring, the camera always
    root, camera, _ = moved(joint=True)
    assert root and not camera
    root, camera, loss = moved(free_transl=True)
    assert not root and camera and loss < base
    assert not moved(free_transl=True, explore_until=0.0)[1]  # exploring steps only: the camera waits for refining
    assert moved(free_transl=True, joint=True, explore_until=0.0)[1]  # both: it moves while exploring too
    with pytest.raises(ValueError):
        _toy_anneal(rows=1, joint=True, data_step="adam")


def test_anneal_shape_weight_holds_the_shape():
    from hp.hmr.anneal import AnnealSettings, anneal
    from hp.models.rsgm import RSGM

    def fitted(**options):
        torch.manual_seed(0)
        model = RSGM(19, hidden=(32, 32)).eval()
        n = 2
        tau = torch.tensor([[0.0, 0.0, 5.0]]).expand(n, 3)
        focal, center = torch.full((n,), 1000.0), torch.full((n, 2), 500.0)
        grow = torch.zeros(n, 10)
        grow[:, 0] = 2.0  # the keypoints of a body twice as large as the mean along beta 0

        def body(root, pose, betas):
            return (torch.cat([pose[..., 0], pose[:, :4, :, 1]], 1) * 0.5 @ root.transpose(-1, -2)) \
                * (1 + 0.25 * betas[:, :1, None])

        pixels = project(body(torch.eye(3).expand(n, 3, 3), torch.eye(3).expand(n, 21, 3, 3), grow) + tau[:, None],
                         focal, center)
        keypoints = torch.cat([pixels, torch.ones(n, 25, 1)], -1)
        settings = AnnealSettings(**{**dict(steps=12, gn_iters=2, data_step="isotropic", start_at=0.3), **options})
        torch.manual_seed(1)
        return anneal(model, body, keypoints, torch.zeros(n, 3), torch.zeros(n, 63), torch.zeros(n, 10), tau, focal,
                      center, settings)

    plain, light, heavy = fitted(), fitted(shape_weight=1e-3), fitted(shape_weight=1e6)
    assert plain["betas"][:, 0].min() > 1.0 and light["betas"][:, 0].min() > 1.0  # the data grows the body
    assert heavy["betas"].abs().max() < 0.05  # a heavy prior holds it at the mean
    assert torch.isfinite(heavy["score"]).all()
    with pytest.raises(ValueError):
        fitted(shape_weight=50.0, data_step="adam")


def test_anneal_toes_at_rest_stay_at_rest():
    from hp.hmr.anneal import AnnealSettings, anneal
    from hp.hmr.body import IGNORED
    from hp.hmr.priors import joints_of
    from hp.models.rsgm import RSGM

    torch.manual_seed(0)
    model = RSGM(19, hidden=(32, 32)).eval()
    toes = [j for j in range(21) if j not in joints_of(model)]
    seen = [i for i, j in enumerate(toes) if j not in IGNORED]  # toes whose keypoint (here keypoint j) counts
    n = 2
    tau = torch.tensor([[0.0, 0.0, 5.0]]).expand(n, 3)
    focal, center = torch.full((n,), 1000.0), torch.full((n, 2), 500.0)

    def body(root, pose, betas):
        return torch.cat([pose[..., 0], pose[:, :4, :, 1]], 1) * 0.5 @ root.transpose(-1, -2)

    turned = torch.eye(3).repeat(n, 21, 1, 1)
    turned[:, toes] = roma.rotvec_to_rotmat(torch.tensor([0.0, 0.0, 0.5]))  # keypoints of turned toes
    pixels = project(body(torch.eye(3).expand(n, 3, 3), turned, None) + tau[:, None], focal, center)
    keypoints = torch.cat([pixels, torch.ones(n, 25, 1)], -1)

    def fitted(**options):
        settings = AnnealSettings(**{**dict(steps=12, gn_iters=2, data_step="isotropic", start_at=0.3), **options})
        torch.manual_seed(1)
        out = anneal(model, body, keypoints, torch.zeros(n, 3), torch.zeros(n, 63), torch.zeros(n, 10), tau, focal,
                     center, settings)
        return out["body_pose"].reshape(n, 21, 3)[:, toes].norm(dim=-1)

    assert fitted()[:, seen].min() > 0.1  # free, the toes follow the keypoints
    assert fitted(toes_at_rest=True).abs().max() == 0  # at rest they stay at the identity
    with pytest.raises(ValueError):
        fitted(toes_at_rest=True, data_step="adam")


def test_anneal_resamples_the_root_with_its_particle():
    # explore_until 0: the last exploring step is the last step, so the result is the drawn particles themselves
    out, trace = _toy_anneal(rows=8, particles=2, explore_particles=8, smc=True, joint=True, explore_until=0.0)
    roots, ancestors = trace[-1]["root"].reshape(8, 2, 3), trace[-1]["ancestors"]
    assert roots.std(0).max() > 1e-3  # every particle has its own root
    drawn = torch.stack([roots[ancestors[:, i], i] for i in range(2)], 1).reshape(4, 3)
    assert torch.allclose(out["root"], drawn, atol=1e-5)


def test_anneal_ignores_the_joints_it_is_told_to():
    from hp.hmr.anneal import AnnealSettings, anneal
    from hp.models.rsgm import RSGM

    model = RSGM(19, hidden=(32, 32)).eval()

    def body(root, pose, betas):
        return torch.cat([pose[..., 0], pose[:, :4, :, 1]], 1) * 0.5 @ root.transpose(-1, -2)

    tau, focal, center = torch.tensor([[0.0, 0.0, 5.0]]), torch.full((1,), 1000.0), torch.full((1, 2), 500.0)
    torch.manual_seed(0)
    keypoints = torch.cat([500 + 50 * torch.randn(1, 25, 2), torch.ones(1, 25, 1)], -1)
    moved = keypoints.clone()
    moved[:, 8, :2] += 300.0

    def fit(points, ignored):
        torch.manual_seed(1)
        return anneal(model, body, points, torch.zeros(1, 3), torch.zeros(1, 63), torch.zeros(1, 10), tau, focal,
                      center, AnnealSettings(steps=6, gn_iters=1, data_step="isotropic", ignored=ignored))

    assert torch.equal(fit(keypoints, (8,))["body_pose"], fit(moved, (8,))["body_pose"])
    assert not torch.equal(fit(keypoints, ())["body_pose"], fit(moved, ())["body_pose"])


def test_anneal_sampling_stays_off_the_minimum():
    out, _ = _toy_anneal(rows=8, free_transl=True)
    drawn, _ = _toy_anneal(rows=8, free_transl=True, sample=True)
    assert torch.isfinite(drawn["score"]).all() and torch.isfinite(drawn["transl"]).all()
    assert drawn["loss"].mean() > out["loss"].mean()  # a draw of the posterior does not sit at its minimum
    with pytest.raises(ValueError):
        _toy_anneal(rows=1, sample=True, gn_iters=0)


def test_anneal_temperature_scales_the_exploring_noise():
    def spread(out):  # the mean angle between the particles of an image and their first one, rad
        pose = roma.rotvec_to_rotmat(out["body_pose"].reshape(8, 2, 21, 3))
        return roma.rotmat_geodesic_distance(pose, pose[:1]).mean()

    hot, _ = _toy_anneal(rows=8, start_at=1.0)
    same, _ = _toy_anneal(rows=8, start_at=1.0, temperature=1.0)
    cold, _ = _toy_anneal(rows=8, start_at=1.0, temperature=0.0)
    assert torch.equal(hot["body_pose"], same["body_pose"])
    assert torch.isfinite(cold["score"]).all() and spread(cold) < spread(hot)


def test_rodrigues_matches_roma_with_tangents_at_zero():
    import torch.autograd.forward_ad as fwAD

    from hp.hmr.anneal import rodrigues

    torch.manual_seed(0)
    v = torch.cat([torch.zeros(1, 3), 1e-5 * torch.randn(10, 3), 1e-3 * torch.randn(10, 3), torch.randn(100, 3)])
    v = v.double()
    assert torch.allclose(rodrigues(v), roma.rotvec_to_rotmat(v), atol=1e-12)
    dv = torch.randn_like(v)
    with fwAD.dual_level():
        ours = fwAD.unpack_dual(rodrigues(fwAD.make_dual(v, dv))).tangent
        theirs = fwAD.unpack_dual(roma.rotvec_to_rotmat(fwAD.make_dual(v, dv))).tangent
    assert torch.allclose(ours, theirs, atol=1e-9)
    grad = v.clone().requires_grad_(True)
    rodrigues(grad).sum().backward()
    assert torch.isfinite(grad.grad).all()


def test_score_jacobian_of_a_cascade_is_that_of_the_member_of_each_time():
    from hp.hmr.anneal import _score_jacobian, score_jacobian
    from hp.models.registry import build_model

    torch.manual_seed(0)
    args = dict(hidden=[16, 16], sample_steps=5, likelihood_steps=5)
    experts = [dict(name="rsgm", num_joints=3, **args, loss_t_min=0.0002, loss_t_max=0.01),
               dict(name="rsgm", num_joints=3, **args, loss_t_min=0.01, loss_t_max=0.05)]
    cascade = build_model("rsgm_multiband", 3, experts=experts, edges=[0.01, 0.05], **args).double().eval()
    x = roma.random_rotmat(18, dtype=torch.float64).reshape(6, 3, 3, 3)
    t = torch.tensor([0.003, 0.003, 0.02, 0.02, 0.3, 0.3], dtype=torch.float64)
    field, jacobian = score_jacobian(cascade, x, t)
    with torch.no_grad():
        assert torch.allclose(field, cascade.score(x, t), atol=1e-10)
    for score, rows in ((cascade.experts[0].score, [0, 1]), (cascade.experts[1].score, [2, 3])):
        assert torch.allclose(jacobian[rows], _score_jacobian(score, x[rows], t[rows])[1], atol=1e-10)
    with cascade._base():
        assert torch.allclose(jacobian[4:], _score_jacobian(cascade.score, x[4:], t[4:])[1], atol=1e-10)
    assert not torch.allclose(jacobian[0], _score_jacobian(cascade.experts[1].score, x[:1], t[:1])[1][0])
