"""How much of the tuned RSGM denoising is the prior, and does RSGM gain from DPoser's number of steps?
VALIDATION sequences only, one setting per noise level and variant (no search).

The best trials of rsgm_rdw_weights_{40,100}mm (their <name>.json in the Optuna folder) with one change:

- none: prior=None in dposer_denoise; the steps, lr, temporal and data weights stay RSGM's. The weights were not tuned
  for it, so RSGM - none is the share of the prior at RSGM's weights, rather too large than too small.
- budget: steps_per_iter of the DPoser studies (133 at 40 mm, 267 at 100 mm) instead of 67 and 133.

The 200 validation chunks, noise and seeds of the studies; the runs are saved without the filter. Compared per chunk
(95% bootstrap over chunks) with RSGM (smooth_edge/<name>.pt, the study's settings on cuda) and DPoser
(smooth_edge_dposer/, its study's filter and the filter chosen in robust_filter.py). Read before the run: at 40 mm a
prior worth less than 1 mm MPJPE means the row rests mostly on the data and the filter; the step budget matters if it
gains more than 0.3 mm MPJPE. Run from the root (cuda: 20-60 minutes):

    PYTHONPATH=src python explore/evaluation/denoising_weights/prior_share.py --device cuda:0 \\
        --out ~/data/experiments/denoising/prior_share
"""
import argparse
import json
import sys
import time
from pathlib import Path

import roma
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
from tune_denoising import BATCH, STUDY_DIR, spec_of  # noqa: E402

from hp.evaluation.denoising import Body, build, gt_joints, metrics, noisy_joints, run, sequences  # noqa: E402
from hp.evaluation.denoising_results import paired  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from robust_filter import apply  # noqa: E402
from smooth_edge import settings_of  # noqa: E402

DATA = Path("~/data/experiments/denoising").expanduser()
BUDGET = {40: 133, 100: 267}  # steps_per_iter of dposer_weights_{40,100}mm
DPOSER_CHOSEN = {40: ("gauss", 1.5), 100: ("huber", 1.5, 3.0)}  # robust_filter.py: replaced only if > 0.3 mm better


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--variants", nargs="+", default=["none", "budget"], choices=["none", "budget"])
    parser.add_argument("--sigmas", type=int, nargs="+", default=[40, 100], help="mm")
    parser.add_argument("--sequences", type=int, default=200, help="the first n chunks (fewer: a smoke test)")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    body_run, body = Body(device=args.device), Body(device="cpu")
    gt = sequences("valid", n_valid=200)[0][:args.sequences]
    report = {}

    def errors(pred, filt, noisy):
        smooth = roma.rotvec_to_rotmat(apply(roma.rotmat_to_rotvec(pred.double()), filt)[0])
        m = metrics(smooth.float(), gt, noisy, body)
        return {k: m[k].mean(1) for k in ("mpjpe", "mpvpe")}  # per chunk [N]

    for variant in args.variants:
        for mm in args.sigmas:
            name = f"rsgm_rdw_weights_{mm}mm"
            best = json.loads((Path(STUDY_DIR).expanduser() / f"{name}.json").read_text())
            config, settings = best["config"], settings_of(best)
            noisy = noisy_joints(gt_joints(gt, body), config["sigma"])
            model = None
            if variant == "budget":
                settings["steps_per_iter"] = BUDGET[mm]
                model = build(spec_of(config["model"]), args.device)
            start = time.perf_counter()
            pred = run(model, gt, noisy, config["sigma"], body_run, config["method"], BATCH, seed=0, progress=False,
                       **settings)
            minutes = (time.perf_counter() - start) / 60
            torch.save(pred.half(), out / f"{variant}_{mm}mm.pt")
            load = lambda f: torch.load(DATA / f, weights_only=True)[:len(gt)]  # noqa: E731
            dposer = load(f"smooth_edge_dposer/dposer_weights_{mm}mm.pt")
            rows = {variant: errors(pred, ("gauss", 2.0), noisy),
                    "rsgm": errors(load(f"smooth_edge/{name}.pt"), ("gauss", 2.0), noisy),
                    "dposer_study": errors(dposer, ("gauss", 1.5), noisy),
                    "dposer_chosen": errors(dposer, DPOSER_CHOSEN[mm], noisy)}
            report[f"{variant}_{mm}mm"] = entry = dict(
                settings=settings, minutes=minutes, sequences=len(gt),
                rows={r: {k: float(v.mean()) for k, v in e.items()} for r, e in rows.items()},
                paired={f"{variant} - {r}": {k: paired(rows[variant][k], e[k]) for k in e}
                        for r, e in rows.items() if r != variant})
            print(f"== {variant}, {mm} mm (validation, {len(gt)} chunks, {minutes:.1f} min) ==")
            for r, e in entry["rows"].items():
                print(f"  {r:14s} MPJPE {e['mpjpe']:6.2f}  MPVPE {e['mpvpe']:6.2f}")
            for r, e in entry["paired"].items():
                print(f"  {r:24s} " + "  ".join(f"{k} {p['mean']:+.2f} [{p['lo']:+.2f}, {p['hi']:+.2f}]"
                                                for k, p in e.items()), flush=True)
            (out / "prior_share.json").write_text(json.dumps(dict(args=vars(args), report=report), indent=1))
    print("written", out / "prior_share.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
