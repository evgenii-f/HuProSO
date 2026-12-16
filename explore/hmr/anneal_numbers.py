"""Numbers of the annealed posterior fitting (hp.hmr.anneal) on the 66 images of the 3DPW validation set (every 5th),
from the files of explore/hmr/anneal_fit.py: per run the PA-MPJPE of the particles (mean, chosen by the posterior score
S, by the reprojection alone, by -log p alone, the oracle), the share of fits over 150 mm, and the median log p and
reprojection; next to the stored rows on the same images, with log p of their poses under the same model. Paired
differences of the chosen particle against SDS and D-Flow with bootstrap 95% intervals over the images. Validation
only.

    PYTHONPATH=src python explore/hmr/anneal_numbers.py
"""
import sys
from pathlib import Path

import numpy as np
import roma
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "explore" / "hmr")]

from phase_numbers import V, ci, pick, stored  # noqa: E402
from hp.models.io import load_model  # noqa: E402
from hp.models.posedflow import KEEP  # noqa: E402

MODEL = "~/data/experiments/factorial/rsgm_posedflow_fact_RDW_s10/run_0001"
IMAGES = list(range(0, 330, 5))
RUNS = {"annealed, isotropic Adam step": "anneal_sub66_k8",
        "  the same, start at sqrt(s) 0.5": "anneal_sub66_k8_start05",
        "annealed, Tweedie Gauss-Newton step": "anneal_sub66_k8_tweedie",
        "  the same, sigma_y 0.05": "anneal_sub66_k8_tweedie_y005"}
ROWS = {"SDS, camera lr 0.1": (["v3_rsgm_rdw_s10_cam01"], [0]),
        "fact_RDW D-Flow": (["v3_rsgm_rdw_s10_dflow", "v3_rsgm_rdw_s10_dflow_s12"], [0, 1, 2]),
        "PoseD-Flow": (["v3_posedflow", "v3_posedflow_s12"], [0, 1, 2])}


def main():
    path = Path(MODEL).expanduser()
    model = load_model(path, device="cpu", weights="weights_ema" if (path / "weights_ema.pt").is_file() else "weights")
    print(f"{'PA-MPJPE (mm), 66 images':36s} {'mean':>7s} {'by S':>7s} {'reproj':>7s} {'-log p':>7s} {'oracle':>7s} "
          f"{'> 150':>6s} {'log p':>7s} {'reproj':>8s} {'min':>5s}")
    print(f"{'':36s} {'':7s} {'':7s} {'':7s} {'':7s} {'':7s} {'':6s} {'median':>7s} {'median':>8s}")
    chosen = {}
    for name, stem in RUNS.items():
        file = V / f"{stem}.pt"
        if not file.is_file():
            print(f"{name}: no file")
            continue
        out = torch.load(file, map_location="cpu", weights_only=True)
        assert out["images"] == IMAGES, "not the 66 images"
        e = np.asarray(out["metrics"]["pa_mpjpe"], dtype=float)
        s, r, lp = (np.asarray(out[k], dtype=float) for k in ("score", "reprojection", "log_p"))
        cols = np.arange(e.shape[1])
        chosen[name] = e[s.argmin(0), cols]
        print(f"{name:36s} {e.mean():7.2f} {chosen[name].mean():7.2f} {pick(e, r).mean():7.2f} "
              f"{pick(e, -lp).mean():7.2f} "
              f"{e.min(0).mean():7.2f} {100 * (e > 150).mean():5.1f}% {np.median(lp):7.1f} {np.median(r):8.0f} "
              f"{out['minutes']:5.1f}")
    reference = {}
    for name, (names, seeds) in ROWS.items():
        e, r, _ = (np.asarray(a, dtype=float) for a in stored(names, seeds, IMAGES))
        fit = torch.load(V / f"{names[0]}.pt", map_location="cpu", weights_only=True)[0]
        x = roma.rotvec_to_rotmat(fit["body_pose"][IMAGES].reshape(-1, 21, 3)[:, list(KEEP)].float())
        lp = model.log_prob(x).numpy()
        reference[name] = e
        best = f"{pick(e, r).mean():7.2f}" if len(e) > 1 else "      -"
        oracle = f"{e.min(0).mean():7.2f}" if len(e) > 1 else "      -"
        label = f"{name}, seeds {seeds[0]}-{seeds[-1]}" if len(seeds) > 1 else f"{name}, seed {seeds[0]}"
        print(f"{label:36s} {e.mean():7.2f} {'-':>7s} {best} {'-':>7s} {oracle} {100 * (e > 150).mean():5.1f}% "
              f"{np.median(lp):7.1f} {np.median(r[0]):8.0f} {'':>5s}")
    print("(log p and the reprojection of the stored rows: seed 0; 'reproj' of a stored row: best of its seeds)")
    print("\npaired, chosen particle minus the row (mm, mean [95% bootstrap interval] over the 66 images)")
    for name, c in chosen.items():
        sds, dflow = reference["SDS, camera lr 0.1"][0], reference["fact_RDW D-Flow"].mean(0)
        print(f"  {name:36s} vs SDS {ci(c - sds)}   vs D-Flow (mean of seeds) {ci(c - dflow)}")
    tight, loose = "  the same, sigma_y 0.05", "annealed, Tweedie Gauss-Newton step"
    if tight in chosen and loose in chosen:
        print(f"  Tweedie, sigma_y 0.05 minus 0.1: {ci(chosen[tight] - chosen[loose])}")
    print("\nper image, chosen particle against SDS: share of images where it is better, median difference (mm)")
    for name, c in chosen.items():
        d = c - reference["SDS, camera lr 0.1"][0]
        print(f"  {name:36s} {100 * (d < 0).mean():5.1f}%  {np.median(d):+6.2f}")


if __name__ == "__main__":
    main()
