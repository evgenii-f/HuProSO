"""Is the post-smoothing at the edge of the studies' grid (sigma 2, the largest value) worth a wider grid? A check on
VALIDATION sequences, after the studies config/denoising_tuning/rsgm_rdw_weights_{40,100}mm.yaml (and the DPoser
studies dposer_weights_{40,100}mm.yaml), whose best trials all chose post_smooth 2.

The filter (smooth_poses of hp.models.motion_denoising) is applied to the output of the optimization and nothing
else depends on it, so one run of a study's best settings without the filter gives every sigma at once: the same
sequences, noise and seeds as the study (run() with batch 10), so the row of the study's own sigma reproduces its
best value (checked and printed). Sigmas 0, 1, 1.5, 2, 2.5, 3, 4 and a box of the window (sigma infinite), on
DPoser's window of 3 frames either side and on 5. MPJPE / MPVPE in mm. Run from the root (cuda; both RSGM studies:
about 25 minutes):

    PYTHONPATH=src python explore/evaluation/denoising_weights/smooth_edge.py --device cuda:0 \\
        --studies rsgm_rdw_weights_40mm rsgm_rdw_weights_100mm \\
        --out ~/data/experiments/denoising/smooth_edge
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
from tune_denoising import BATCH, SETTING_KEYS, STUDY_DIR, spec_of  # noqa: E402

from hp.evaluation.denoising import Body, build, gt_joints, metrics, noisy_joints, run, sequences  # noqa: E402
from hp.models.motion_denoising import smooth_poses  # noqa: E402

SIGMAS = [0.0, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, float("inf")]
WINDOWS = [3, 5]


def settings_of(best: dict) -> dict:
    """The settings of a study's best trial (its <name>.json), without the filter."""
    values = {**best["config"]["fixed"], **best["params"]}
    if "t_min_fraction" in values:
        values["t_min"] = values.pop("t_min_fraction") * values["t_max"]
    values["post_smooth"] = 0.0
    return {k: v for k, v in values.items() if k in SETTING_KEYS}


def smoothed(pred: torch.Tensor, sigma: float, window: int) -> torch.Tensor:
    if sigma == 0:
        return pred
    return smooth_poses(pred, 1e6 if sigma == float("inf") else sigma, window)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--studies", nargs="+", required=True)
    parser.add_argument("--sequences", type=int, default=None, help="fewer sequences than the study's (a smoke test)")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    body = Body(device=args.device)
    rows = []
    for name in args.studies:
        best = json.loads((Path(STUDY_DIR).expanduser() / f"{name}.json").read_text())
        config, settings = best["config"], settings_of(best)
        gt, _ = sequences("valid", n_valid=args.sequences or config["sequences"])
        noisy = noisy_joints(gt_joints(gt, body), config["sigma"])
        model = build(spec_of(config["model"]), args.device)
        start = time.perf_counter()
        pred = run(model, gt, noisy, config["sigma"], body, config["method"], BATCH, progress=False, **settings)
        minutes = (time.perf_counter() - start) / 60
        torch.save(pred.half(), out / f"{name}.pt")
        for window in WINDOWS:
            for sigma in SIGMAS:
                if sigma == 0 and window != WINDOWS[0]:
                    continue
                m = metrics(smoothed(pred, sigma, window), gt, noisy, body)
                row = dict(study=name, window=window, sigma=sigma, mpjpe=float(m["mpjpe"].mean()),
                           mpvpe=float(m["mpvpe"].mean()))
                rows.append(row)
                mark = "  <- study" if window == 3 and sigma == best["params"]["post_smooth"] else ""
                print(f"{name:26s} window {window}  sigma {sigma:4g}  MPJPE {row['mpjpe']:6.2f}  "
                      f"MPVPE {row['mpvpe']:6.2f}{mark}", flush=True)
        print(f"{name}: {minutes:.1f} min; the study's best value {best['value']:.2f} mm", flush=True)
        (out / "smooth_edge.json").write_text(json.dumps(dict(args=vars(args), rows=rows), indent=1))
    print("written", out / "smooth_edge.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
