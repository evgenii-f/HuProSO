"""Motion denoising by RSGM's reverse process with a proximal data step (DiffPIR, Zhu et al. 2023; ReSample, Song et al.
2024), on SO(3)^J: does it improve on score distillation with tuned weights? A probe of a few settings on VALIDATION
sequences, not a study; nothing here is chosen for the test. The second try of the reverse process after
reverse_probe.py (DPS-like guidance, closed as negative: 38.2 against 28.8 mm at 100 mm), with the three changes
that probe lacked:

    A  hard data consistency: at every step the one-step denoising x0_hat (Tweedie) is replaced by the solution of
           min_x  |FK(x) - y|^2 / (2 sigma^2) + |velocities of FK(x)|^2 / (2 sigma_v^2)
                  + d(x, x0_hat)^2 / (2 lam s(t))
       (M Adam steps on the tangent of x0_hat, d the angle per joint), and the next state is that solution noised to
       s(t_next) with the predicted noise log(x0_hat^-1 x_t) and fresh IGSO(3) noise mixed by zeta (DiffPIR's
       re-noising); at the last step the solution is the output.
    B  a small start: from the SDS result (tuned weights and filter, rsgm_rdw_weights_{40,100}mm) noised to t0 of
       0.005-0.02 (reverse_probe.py started at 0.06 and lost more than it could recover);
    C  the filter inside the loop: x0_hat smoothed over the frames (smooth_poses, sigma 1) before the data step.

N steps log-spaced in t from t0 to 1e-3, K = 1; the data step is 50 Adam steps of lr 0.002 (a first version with 20
steps of lr 0.01 moved every coordinate by about lr whatever the gradient and added noise of its own; with the noise
removed, t0 1e-3 and one step, the data step alone reproduces SDS: 30.03 against 29.97 mm on 4 chunks at 100 mm).
On 4 validation chunks at 100 mm (Mac, 2026-12-08) the reverse pass lost 2.6 / 11 mm to SDS at t0 0.005 / 0.02, and
lam 0.1 (closer to x0_hat) was better than lam 1: the less the per-frame prior moves the poses, the
better. Every setting is reported as is and after the filter of sigma 2
(the SDS rows' own). Rows: SDS with the tuned weights (the start and the reference), without its filter, and the
settings. The rule, written before the run: if no setting beats the reference by more than 0.3 mm at 100 mm, the
reverse process is closed for denoising. MPJPE / MPVPE in mm. Run from the root (cuda, one GPU, the first 100
validation sequences, both noise levels: about 40 minutes):

    PYTHONPATH=src python explore/evaluation/denoising_weights/prox_probe.py --device cuda:0 \\
        --out ~/data/experiments/denoising/prox_probe
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import roma
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
from tune_denoising import BATCH, SETTING_KEYS, STUDY_DIR  # noqa: E402

from hp.evaluation.completion import KEEP  # noqa: E402
from hp.evaluation.denoising import Body, build, gt_joints, metrics, noisy_joints, run, sequences  # noqa: E402
from hp.models.inpainting import _igso3_noise  # noqa: E402
from hp.models.motion_denoising import smooth_poses  # noqa: E402
from hp.models.rsgm import exp_frame  # noqa: E402

RUN = "~/data/experiments/factorial/rsgm_posedflow_fact_RDW_s10/run_0001"
STUDIES = {0.04: "rsgm_rdw_weights_40mm", 0.1: "rsgm_rdw_weights_100mm"}
SETTINGS = {
    "p t0.005": dict(t0=0.005),
    "p t0.01": dict(t0=0.01),
    "p t0.02": dict(t0=0.02),
    "p t0.01 lam 0.1": dict(t0=0.01, lam=0.1),
    "p t0.01 filt": dict(t0=0.01, inner_smooth=1.0),
}


def tuned_sds(sigma: float) -> dict:
    """The settings of the best trial of the weights study at this noise level (with its filter)."""
    best = json.loads((Path(STUDY_DIR).expanduser() / f"{STUDIES[sigma]}.json").read_text())
    values = {**best["config"]["fixed"], **best["params"]}
    values["t_min"] = values.pop("t_min_fraction") * values["t_max"]
    return {k: v for k, v in values.items() if k in SETTING_KEYS}


def prox_denoise(model, body_model, noisy: torch.Tensor, init: torch.Tensor, sigma: float, t0: float = 0.02,
                 steps: int = 20, t_end: float = 1e-3, prox_steps: int = 50, prox_lr: float = 0.002, lam: float = 1.0,
                 sigma_v: float = 0.02, zeta: float = 0.3, inner_smooth: float = 0.0) -> torch.Tensor:
    """Poses [S, T, 21, 3, 3] of noisy joints [S, T, 22, 3] from init [S, T, 21, 3, 3] (see the module doc); the
    toes (not in a 19-joint model) at rest."""
    if model.joint_scale is not None or model.joint_axes is not None:
        raise NotImplementedError("isotropic RSGM only")
    device, dtype = model.device, model.dtype
    s_, t_ = noisy.shape[:2]
    keep = list(range(21)) if model.num_joints == 21 else list(KEEP)
    n, j = s_ * t_, len(keep)
    y = noisy.to(device, dtype)
    eye = torch.eye(3, device=device, dtype=dtype).expand(n, 21, 3, 3)

    def full(x):
        out = eye.clone()
        out[:, keep] = x
        return out

    def joints_of(x):
        pose = roma.rotmat_to_rotvec(full(x)).reshape(n, 63)
        return body_model(pose_body=pose).Jtr[:, :22].view(s_, t_, 22, 3)

    times = torch.exp(torch.linspace(math.log(t0), math.log(t_end), steps + 1, dtype=torch.float64))
    s_of = [float(model.s(t)) for t in times]
    x = init[:, :, keep].to(device, dtype).reshape(n, j, 3, 3)
    x = exp_frame(x, _igso3_noise(model, s_of[0], (n, j)))
    for i in range(steps + 1):
        t = times[i].to(device, dtype).expand(n)
        with torch.no_grad():
            x0_hat = exp_frame(x, model.joint_s(t)[..., None] * model.score(x, t))
            if inner_smooth > 0:
                x0_hat = smooth_poses(full(x0_hat).view(s_, t_, 21, 3, 3), inner_smooth).view(n, 21, 3, 3)[:, keep]
        delta = torch.zeros(n, j, 3, device=device, dtype=dtype, requires_grad=True)
        optimizer = torch.optim.Adam([delta], prox_lr)
        with torch.enable_grad():
            for _ in range(prox_steps):
                optimizer.zero_grad()
                joints = joints_of(exp_frame(x0_hat, delta))
                loss = ((joints - y).pow(2).sum() / (2 * sigma ** 2)
                        + (joints[:, 1:] - joints[:, :-1]).pow(2).sum() / (2 * sigma_v ** 2)
                        + delta.pow(2).sum() / (2 * lam * s_of[i]))
                loss.backward()
                optimizer.step()
        with torch.no_grad():
            x0 = exp_frame(x0_hat, delta.detach())
            if i == steps:
                return full(x0).view(s_, t_, 21, 3, 3)
            predicted = roma.rotmat_to_rotvec(x0_hat.transpose(-1, -2) @ x) * math.sqrt(s_of[i + 1] / s_of[i])
            fresh = _igso3_noise(model, s_of[i + 1], (n, j))
            x = exp_frame(x0, math.sqrt(1 - zeta) * predicted + math.sqrt(zeta) * fresh)
    raise AssertionError("unreachable")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", default=RUN)
    parser.add_argument("--sequences", type=int, default=100)
    parser.add_argument("--sigmas", type=float, nargs="+", default=[0.1, 0.04])
    parser.add_argument("--settings", nargs="+", default=list(SETTINGS))
    parser.add_argument("--batch", type=int, default=10)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    body = Body(device=args.device)
    gt, _ = sequences("valid", n_valid=args.sequences)
    joints_gt = gt_joints(gt, body)
    model = build({"run": args.run}, args.device)
    bm = body.model.to(args.device)
    rows = []

    def report(sigma, label, pred, minutes, options=None):
        m = metrics(pred, gt, noisy, body)
        rows.append(dict(sigma_mm=int(round(sigma * 1000)), setting=label, mpjpe=float(m["mpjpe"].mean()),
                         mpvpe=float(m["mpvpe"].mean()), minutes=minutes, options=options))
        print(f"{rows[-1]['sigma_mm']:3d} mm  {label:32s} MPJPE {rows[-1]['mpjpe']:6.2f}  MPVPE "
              f"{rows[-1]['mpvpe']:6.2f}  ({minutes:.1f} min)", flush=True)
        (out / "probe.json").write_text(json.dumps(dict(args=vars(args), rows=rows), indent=1))

    for sigma in args.sigmas:
        noisy = noisy_joints(joints_gt, sigma)
        settings = tuned_sds(sigma)
        start = time.perf_counter()
        raw = run(model, gt, noisy, sigma, body, "dposer", BATCH, progress=False, **{**settings, "post_smooth": 0.0})
        minutes = (time.perf_counter() - start) / 60
        sds = smooth_poses(raw, settings["post_smooth"])
        report(sigma, "SDS tuned weights", sds, minutes)
        report(sigma, "SDS tuned weights, no filter", raw, minutes)
        for name in args.settings:
            options = SETTINGS[name]
            start, preds = time.perf_counter(), []
            for first in range(0, len(gt), args.batch):
                torch.manual_seed(first)
                preds.append(prox_denoise(model, bm, noisy[first:first + args.batch].to(args.device),
                                          sds[first:first + args.batch], sigma, **options).float().cpu())
            minutes = (time.perf_counter() - start) / 60
            pred = torch.cat(preds)
            report(sigma, name, pred, minutes, options)
            report(sigma, f"{name} + filter 2", smooth_poses(pred, 2.0), minutes, options)
    print("written", out / "probe.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
