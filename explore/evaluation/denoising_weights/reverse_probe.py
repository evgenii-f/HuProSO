"""Motion denoising by the reverse process of RSGM, guided by the likelihood of the noisy joints, as inpainting does
completion: does it beat score distillation (SDS, "ours")? A probe of a few settings on VALIDATION sequences, not a
study; nothing here is chosen for the test.

The sampler (reverse_denoise) is that of rsgm_inpaint (geodesic Euler-Maruyama on SO(3)^J) with the posterior score
in place of the guidance on visible joints: every step adds -guidance * beta dt * grad_x of

    L(x_t) = sum over frames and joints of |FK(x0_hat) - y|^2 / (2 v(t))  [+ temp_weight * the same of the velocities]

where x0_hat = x_t exp(s(t) score(x_t, t)) is the one-step denoising (Tweedie), FK the 22 joints of SMPL-X (betas 0,
root at the identity, the toes at rest), y the noisy joints and v(t) = sigma^2 + lever^2 s(t) the variance of the
noise plus a rough variance of the joints of x0_hat (lever ~ the length of a limb, s(t) the variance of an angle);
the gradient is taken through the network and the body model, as DPS (Chung et al. 2023) but with the likelihood's
own scale (guidance 1) instead of their normalization. The pass starts at t0 from `init` noised by IGSO(3) of s(t0)
(SDEdit; init: the SDS result "ours") or at t0 = 1 from uniform rotations, and runs to eps on the grid of 400 EDM
steps. K samples per sequence are drawn independently; the estimate is either one sample or their mean (per joint the
rotation nearest to the mean of the K rotation matrices): the error of a mean is lower than that of a sample, and the
posterior mean is the estimate of least squared error.

Settings (each against "ours" of the same run, the first 100 validation sequences of the earlier studies, 40 and
100 mm):

    a     init SDS, t0 0.06, K 1, guidance 1
    b     init SDS, t0 0.06, K 8 (mean), guidance 1
    b g2 / b g4    the same, guidance 2 / 4 (a sample of a calibrated posterior has about sqrt(2) times the error of
                   the posterior mean; a stronger likelihood narrows it)
    c     b with temp_weight 1
    d     from noise (t0 = 1), K 8 (mean), guidance 1, temp_weight 1: the whole reverse process, as inpainting
    c v10 / c v20 / c v40  c with the temporal term on its own scale: the velocities of the joints divided by a
                   velocity of 10 / 20 / 40 mm per frame instead of v(t), the guidance step clipped to 0.02 rad
                   (2026-12-07, after the first run: with v(t) the temporal term is 6 times weaker at 100 mm than
                   at 40 mm, and c lost 6.7 mm to SDS there; without the clip the stiff term diverges)

Every mean of K, and "ours", is also reported after smooth_poses with sigma 1 frame (hp.models.motion_denoising;
the study rsgm_rdw_weights_100mm found it worth 2 mm for SDS). The default settings are those of the second run.

Run from the root (cuda, one GPU: about 6 minutes per setting of K 8 and noise level; the first run, all settings,
went to reverse_probe, the second, the default settings, to reverse_probe2):

    PYTHONPATH=src python explore/evaluation/denoising_weights/reverse_probe.py --device cuda:0 \\
        --out ~/data/experiments/denoising/reverse_probe2
"""
import argparse
import json
import sys
import time
from pathlib import Path

import roma
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
from evaluate_denoising import SDS  # noqa: E402

from hp.evaluation.completion import KEEP  # noqa: E402
from hp.evaluation.denoising import Body, build, gt_joints, metrics, noisy_joints, run, sequences  # noqa: E402
from hp.models.inpainting import _first_step, _igso3_noise  # noqa: E402
from hp.models.motion_denoising import smooth_poses  # noqa: E402
from hp.models.rsgm import exp_frame  # noqa: E402

RUN = "~/data/experiments/factorial/rsgm_posedflow_fact_RDW_s10/run_0001"
SETTINGS = {
    "a": dict(init="sds", t0=0.06, k=1, guidance=1.0),
    "b": dict(init="sds", t0=0.06, k=8, guidance=1.0),
    "b g2": dict(init="sds", t0=0.06, k=8, guidance=2.0),
    "b g4": dict(init="sds", t0=0.06, k=8, guidance=4.0),
    "c": dict(init="sds", t0=0.06, k=8, guidance=1.0, temp_weight=1.0),
    "d": dict(init="noise", t0=1.0, k=8, guidance=1.0, temp_weight=1.0),
    "c v10": dict(init="sds", t0=0.06, k=8, guidance=1.0, temp_weight=1.0, velocity=0.01, max_step=0.02),
    "c v20": dict(init="sds", t0=0.06, k=8, guidance=1.0, temp_weight=1.0, velocity=0.02, max_step=0.02),
    "c v40": dict(init="sds", t0=0.06, k=8, guidance=1.0, temp_weight=1.0, velocity=0.04, max_step=0.02),
}
DEFAULT = ["c v10", "c v20", "c v40"]


def reverse_denoise(model, body_model, noisy: torch.Tensor, init, sigma: float, t0: float = 0.06, k: int = 1,
                    guidance: float = 1.0, temp_weight: float = 0.0, lever: float = 0.25, steps: int = 400,
                    schedule: str = "edm", velocity: float = 0.0, max_step: float = 0.0) -> torch.Tensor:
    """K samples [K, S, T, 21, 3, 3] of the poses of noisy joints [S, T, 22, 3] (see the module doc); init [S, T, 21,
    3, 3] the start at t0 < 1 (None with t0 = 1: uniform rotations); the toes (not in a 19-joint model) at rest.
    velocity > 0: the temporal term divides the squared velocities by 2 velocity^2 (m per frame) instead of 2 v(t).
    max_step > 0: the guidance step of every joint is clipped to this angle (rad); the explicit step of a stiff
    temporal term diverges without it."""
    if model.joint_scale is not None or model.joint_axes is not None:
        raise NotImplementedError("isotropic RSGM only")
    device, dtype = model.device, model.dtype
    s_, t_ = noisy.shape[:2]
    keep = list(range(21)) if model.num_joints == 21 else list(KEEP)
    n, j = k * s_ * t_, len(keep)
    y = noisy.to(device, dtype).repeat(k, 1, 1, 1)  # [K S, T, 22, 3]
    if t0 >= 1:
        x = roma.random_rotmat(n * j, device=device, dtype=dtype).view(n, j, 3, 3)
    else:
        x = init[:, :, keep].to(device, dtype).reshape(s_ * t_, j, 3, 3).repeat(k, 1, 1, 1)
        x = exp_frame(x, _igso3_noise(model, model.s(torch.tensor(t0, dtype=torch.float64)), (n, j)))
    times = model.sample_times(steps, schedule)
    eye = torch.eye(3, device=device, dtype=dtype).expand(n, 21, 3, 3)
    for i in range(_first_step(times, t0), steps):
        t64, t_next64 = times[i], times[i + 1]
        t = t64.to(device, dtype).expand(n)
        dt = (t64 - t_next64).to(device, dtype)
        beta, s_t = model.beta(t64).to(device, dtype), float(model.s(t64))
        delta = torch.zeros(n, j, 3, device=device, dtype=dtype, requires_grad=True)
        with torch.enable_grad():
            xx = exp_frame(x, delta)
            score = model.score(xx, t)
            x0 = exp_frame(xx, model.joint_s(t)[..., None] * score)
            full = eye.clone()
            full[:, keep] = x0
            joints = body_model(pose_body=roma.rotmat_to_rotvec(full).reshape(n, 63)).Jtr[:, :22]
            joints = joints.view(k * s_, t_, 22, 3)
            var = sigma ** 2 + lever ** 2 * s_t
            loss = (joints - y).pow(2).sum() / (2 * var)
            if temp_weight > 0:
                scale = velocity ** 2 if velocity > 0 else var
                loss = loss + temp_weight * (joints[:, 1:] - joints[:, :-1]).pow(2).sum() / (2 * scale)
            (grad,) = torch.autograd.grad(loss, delta)
        step = beta * score.detach() * dt + torch.sqrt(beta * dt) * torch.randn(n, j, 3, device=device, dtype=dtype)
        pull = guidance * beta * dt * grad
        if max_step > 0:
            norm = pull.norm(dim=-1, keepdim=True)
            pull = pull * (max_step / norm.clamp_min(1e-12)).clamp(max=1.0)
        x = exp_frame(x, step - pull)
    out = eye.clone()
    out[:, keep] = x
    return out.view(k, s_, t_, 21, 3, 3)


def rotation_mean(samples: torch.Tensor) -> torch.Tensor:
    """Per joint the rotation nearest to the mean of the K rotation matrices of samples [K, ...,  3, 3]."""
    return roma.special_procrustes(samples.mean(0))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", default=RUN)
    parser.add_argument("--sequences", type=int, default=100)
    parser.add_argument("--sigmas", type=float, nargs="+", default=[0.04, 0.1])
    parser.add_argument("--settings", nargs="+", default=DEFAULT)
    parser.add_argument("--batch", type=int, default=5, help="sequences per batch (x K samples)")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    body = Body(device=args.device)
    gt, names = sequences("valid", n_valid=args.sequences)
    joints_gt = gt_joints(gt, body)
    model = build({"run": args.run}, args.device)
    bm = body.model.to(args.device)
    rows = []
    for sigma in args.sigmas:
        noisy = noisy_joints(joints_gt, sigma)
        start = time.perf_counter()
        sds = run(model, gt, noisy, sigma, body, "dposer", 10, progress=False, **SDS[sigma])
        minutes = (time.perf_counter() - start) / 60
        for label, pred in (("ours (SDS)", sds), ("ours (SDS) + smooth 1", smooth_poses(sds, 1.0))):
            m = metrics(pred, gt, noisy, body)
            rows.append(dict(sigma_mm=int(round(sigma * 1000)), setting=label, mpjpe=float(m["mpjpe"].mean()),
                             mpvpe=float(m["mpvpe"].mean()), minutes=minutes))
            print(f"{rows[-1]['sigma_mm']:3d} mm  {label:22s} MPJPE {rows[-1]['mpjpe']:6.2f}  MPVPE "
                  f"{rows[-1]['mpvpe']:6.2f}  ({minutes:.1f} min)", flush=True)
        for name in args.settings:
            setting = dict(SETTINGS[name])
            init_kind = setting.pop("init")
            start, means, firsts = time.perf_counter(), [], []
            for first in range(0, len(gt), args.batch):
                torch.manual_seed(first)
                init = sds[first:first + args.batch] if init_kind == "sds" else None
                samples = reverse_denoise(model, bm, noisy[first:first + args.batch].to(args.device), init, sigma,
                                          **setting).float().cpu()
                means.append(rotation_mean(samples))
                firsts.append(samples[0])
            minutes = (time.perf_counter() - start) / 60
            mean = torch.cat(means)
            preds = ((f"{name}, mean of K", mean), (f"{name}, mean of K + smooth 1", smooth_poses(mean, 1.0)),
                     (f"{name}, one sample", torch.cat(firsts)))
            for label, pred in preds:
                if setting["k"] == 1 and "mean of K" in label:
                    continue
                m = metrics(pred, gt, noisy, body)
                rows.append(dict(sigma_mm=int(round(sigma * 1000)), setting=label, mpjpe=float(m["mpjpe"].mean()),
                                 mpvpe=float(m["mpvpe"].mean()), minutes=minutes, options=SETTINGS[name]))
                print(f"{rows[-1]['sigma_mm']:3d} mm  {label:30s} MPJPE {rows[-1]['mpjpe']:6.2f}  MPVPE "
                      f"{rows[-1]['mpvpe']:6.2f}  ({minutes:.1f} min)", flush=True)
            (out / "probe.json").write_text(json.dumps(dict(args=vars(args), rows=rows), indent=1))
    print("written", out / "probe.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
