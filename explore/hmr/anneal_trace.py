"""Step-by-step trace of the annealed posterior fitting (hp.hmr.anneal) on the first images of the 3DPW validation set
(every 5th, as explore/hmr/anneal_fit.py): the loss of x0_hat and x0_tilde, the turn of the data step, the PA-MPJPE of
x0_tilde every 5 steps and, for the Tweedie step, how many eigenvalues of I + s H are small, clipped or above 1. A
diagnostic, not a result: settings are given as key=value of AnnealSettings.

    PYTHONPATH=src python explore/hmr/anneal_trace.py 4 2                          # 4 images, 2 particles, defaults
    PYTHONPATH=src python explore/hmr/anneal_trace.py 8 2 data_step=adam sigma_y=0.03
"""
import sys
import time
from pathlib import Path

import numpy as np
import roma
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from evaluate_hmr import MEAN_PARAMS  # noqa: E402
from hp.hmr.anneal import AnnealFitter, AnnealSettings, anneal  # noqa: E402
from hp.hmr.body import SMPLX  # noqa: E402
from hp.hmr.ehf import EHF, initial, load_valid, score  # noqa: E402
from hp.hmr.fit import FitSettings  # noqa: E402
from hp.hmr.priors import joints_of  # noqa: E402
from hp.hmr.results import load_row  # noqa: E402
from hp.models.io import load_model  # noqa: E402

limit, k = int(sys.argv[1]), int(sys.argv[2])
over = dict(a.split("=") for a in sys.argv[3:])
settings = AnnealSettings(**{key: type(getattr(AnnealSettings, key))(v) if getattr(AnnealSettings, key) is not None
                             else float(v) for key, v in over.items()})
print(settings)
full = load_valid("~/data/hmr_valid/3dpw_valid_330.pt")
keep = list(range(0, len(full), 5))[:limit]
n = len(keep)
rep = [i for _ in range(k) for i in keep]
data = EHF([full.names[i] for i in rep], full.keypoints[rep], full.height[rep], full.width[rep],
           joints=full.joints[rep], boxes=full.boxes[rep])
body = SMPLX(device="cpu")
model = load_model(Path("~/data/experiments/factorial/rsgm_posedflow_fact_RDW_s10/run_0001").expanduser(), device="cpu",
                   weights="weights_ema")
own = joints_of(model)
start = initial(data, body, "theirs", MEAN_PARAMS, None)


class Traced(AnnealFitter):
    def _body_stage(self, k2d, conf, root, body_pose, betas, transl, focal, center):
        self.stage = dict(root=root, body_pose=body_pose, betas=betas, transl=transl)
        self.trace = []
        keypoints = torch.cat([k2d, conf[..., None]], -1)
        out = anneal(self.model, self.keypoint_body, keypoints, root, body_pose, betas, transl, focal, center,
                     self.anneal_settings, self.trace)
        with torch.no_grad():
            _, _, joints = self.body(out["root"], out["body_pose"], out["betas"], torch.zeros_like(out["transl"]))
            out["reprojection"] = self.reprojection(joints, out["transl"], k2d, conf, focal, center)
        return out


tic = time.time()
torch.manual_seed(0)
fitter = Traced(body, FitSettings(camera_lr=0.1), model, settings)
keys = ("root", "body_pose", "betas", "transl", "focal", "center")
fitted = fitter.fit(data.keypoints, *(start[key] for key in keys))
st = fitter.stage
print(f"{time.time() - tic:.1f} s for the fit")
pa = lambda fit: score(body, fit, data)["pa_mpjpe"].double().reshape(k, n).numpy()
print("camera stage, mean pose:", pa(st).mean(0).round(1))
rest = roma.rotvec_to_rotmat(st["body_pose"].reshape(-1, 21, 3))
for i, tr in enumerate(fitter.trace):
    if i % 5 and i != len(fitter.trace) - 1:
        continue
    pose = rest.clone()
    pose[:, own] = tr["pose"].float()
    fit = dict(root=tr["root"].float(), body_pose=roma.rotmat_to_rotvec(pose).reshape(-1, 63), betas=st["betas"],
               transl=st["transl"])
    eig, extra = tr.get("eigen"), ""
    if eig is not None:
        count = lambda mask: mask.float().sum(-1).mean()
        extra = (f"  eig<0.1 {count(eig < 0.1):5.1f}  eig<=floor {count(eig <= settings.floor):5.1f}"
                 f"  eig>1 {count(eig > 1):5.1f}")
    phase = "R" if tr["refine"] else "E"
    print(f"step {i:3d} sqrt_s {tr['sqrt_s']:6.3f} {phase}  L(x0_hat) {tr['loss_hat'].mean():8.3f}"
          f"  L(x0_tilde) {tr['loss'].mean():8.3f}  |turn| {tr['delta'].mean():6.3f}  PA {pa(fit).mean():7.1f}{extra}")
print("final PA per image (particle 0):", pa(fitted)[0].round(1))
print("final L", fitted["loss"].reshape(k, n).numpy().round(3))
print("log p", fitted["log_p"].reshape(k, n).numpy().round(1))
print("reprojection (px^2)", fitted["reprojection"].reshape(k, n).numpy().round(0))
row = load_row(Path("~/data/experiments/hmr/valid3dpw").expanduser(), ["v3_rsgm_rdw_s10_cam01"])
print("SDS stored: PA", np.asarray(row.metrics["pa_mpjpe"])[0][keep].round(1), "reprojection",
      np.asarray(row.reprojection)[0][keep].round(0))
