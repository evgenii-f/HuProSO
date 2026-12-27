"""The particles of one anneal on one image of the 3DPW validation set, step by step, for pictures: the setting sent to
EHF (SMC with 32 explorers, 8 refine, temperature 0.5, MidHip in, camera frozen), on the CPU, seed 0. Saves per step
the denoised and fitted pose of every particle (x0_tilde on the model's joints, root), the ancestors of SMC's
resampling, the loss, and at the end the fits, the camera-stage start, the keypoints and the ground truth. An
illustration, not a result: one image, one seed, the Mac's random numbers.

    PYTHONPATH=src python explore/hmr/anneal_particles.py --image 55 --out ~/data/experiments/hmr/valid3dpw/anneal_particles/i055.pt
"""
import argparse
import sys
from pathlib import Path

import roma
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from anneal_fit import MODEL, TRUTH, VALID  # noqa: E402
from evaluate_hmr import MEAN_PARAMS  # noqa: E402
from hp.hmr.anneal import AnnealFitter, AnnealSettings, anneal  # noqa: E402
from hp.hmr.body import SMPLX  # noqa: E402
from hp.hmr.ehf import EHF, initial, load_valid, score  # noqa: E402
from hp.hmr.fit import FitSettings  # noqa: E402
from hp.hmr.priors import joints_of  # noqa: E402
from hp.models.io import load_model  # noqa: E402

SETTINGS = AnnealSettings(particles=8, explore_particles=32, smc=True, temperature=0.5)


class Traced(AnnealFitter):
    """AnnealFitter that keeps the trace of anneal and the start of the body stage."""

    def _body_stage(self, k2d, conf, root, body_pose, betas, transl, focal, center):
        self.stage = dict(root=root[:1], body_pose=body_pose[:1], betas=betas[:1], transl=transl[:1])
        s, self.trace = self.anneal_settings, []
        keypoints = torch.cat([k2d, conf[..., None]], -1)
        rows = [a[:1].repeat(s.explore_particles, *[1] * (a.dim() - 1))
                for a in (keypoints, root, body_pose, betas, transl, focal, center)]
        return anneal(self.model, self.keypoint_body, *rows, s, self.trace)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--image", type=int, default=55, help="index in the 330 images")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = Path(args.out).expanduser()
    if out.exists():
        raise SystemExit(f"exists: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    full, body = load_valid(VALID), SMPLX(device="cpu")
    rows = [args.image] * SETTINGS.particles
    data = EHF([full.names[i] for i in rows], full.keypoints[rows], full.height[rows], full.width[rows],
               joints=full.joints[rows], boxes=full.boxes[rows])
    model = load_model(Path(MODEL).expanduser(), device="cpu", weights="weights_ema")
    fitter = Traced(body, FitSettings(camera_lr=0.1), model, SETTINGS)
    start = initial(data, body, "theirs", MEAN_PARAMS, None)
    torch.manual_seed(args.seed)
    keys = ("root", "body_pose", "betas", "transl", "focal", "center")
    fitted = fitter.fit(data.keypoints, *(start[key] for key in keys))
    error = score(body, fitted, data)["pa_mpjpe"]
    truth = torch.load(Path(TRUTH).expanduser(), map_location="cpu", weights_only=True)
    steps = [{key: (v.detach().cpu() if torch.is_tensor(v) else v) for key, v in step.items()
              if key in ("t", "sqrt_s", "refine", "loss", "pose", "root", "ancestors")} for step in fitter.trace]
    torch.save({"image": args.image, "name": full.names[args.image], "seed": args.seed,
                "settings": SETTINGS.__dict__, "own": joints_of(model), "steps": steps,
                "start": {key: v.detach().cpu() for key, v in fitter.stage.items()},
                "fitted": {key: v.detach().cpu() for key, v in fitted.items()}, "pa_mpjpe": error.cpu(),
                "keypoints": full.keypoints[args.image], "joints": full.joints[args.image],
                "truth": {key: truth[key][args.image] for key in ("root", "body_pose", "betas")},
                "true_pose": roma.rotvec_to_rotmat(truth["body_pose"][args.image].reshape(21, 3))}, out)
    print(f"{full.names[args.image]}: PA-MPJPE of the 8 particles {error.numpy().round(1)}\nwritten {out}")


if __name__ == "__main__":
    main()
