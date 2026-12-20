"""Does RSGM's score distillation in denoising gain from Gauss-Newton steps instead of Adam? VALIDATION sequences only.

The best trials of rsgm_rdw_weights_{40,100}mm (fact_RDW s10) with one change: after every network call, instead of
one Adam step on the axis-angle pose, a Gauss-Newton (Levenberg-Marquardt) step on the whole objective of that call
(hp.models.motion_denoising.gauss_newton_step: the norms by IRLS, the normal equations by 30 steps of matrix-free
conjugate gradients through the body model, the step cut to 1, 1/2, 1/4 or 0 by the objective; the prior term is then
a proximal term towards this call's x0_hat). The times, noise draws, weights, filter and 200 chunks are the study's;
only the number of network calls changes (steps_per_iter; Adam: 3 x 67 = 201 at 40 mm, 3 x 133 = 399 at 100 mm):
    gn10       10 calls per iteration (30 in all), full steps
    gn10_r0.5  the same, every step halved (the pose follows the noisy x0_hat of a single draw less)
    gn30       30 calls per iteration (90 in all), full steps
Adam is run again here (the study's setting, seed 0) for its time on the same GPU. On 4 validation chunks at 100 mm
(Mac, no filter) Adam gave 37.47 / 51.28 mm, gn10 39.47 / 52.38, gn10_r0.5 38.81 / 52.81, gn30 38.27 / 51.74, at
2.1 and 7 times Adam's time.

Rule, written before the run, at each noise level, with the filter of the RSGM rows (Gaussian, sigma 2), paired over
the chunks: GN is worth more if a setting is better than Adam by more than 0.3 mm MPJPE or 0.5 mm MPVPE (the rule of
the 2026-12-17 ideas), or if it is within 0.1 mm MPJPE and 0.2 mm MPVPE of Adam with at most half of its network calls
and no more wall time. Otherwise Adam stays. Run from the root (cuda, one GPU, about 6 h for both noise levels):

    PYTHONPATH=src python explore/evaluation/denoising_weights/gauss_newton.py --device cuda:0 \\
        --out ~/data/experiments/denoising/gauss_newton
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

FILTER = ("gauss", 2.0)  # the filter of the RSGM rows
SETTINGS = {
    "gn10": dict(steps_per_iter=10, gn_relax=1.0),
    "gn10_r0.5": dict(steps_per_iter=10, gn_relax=0.5),
    "gn30": dict(steps_per_iter=30, gn_relax=1.0),
}
GN = dict(optimizer="gn", gn_steps=1, gn_cg=30, gn_damping=0.1)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--settings", nargs="+", default=list(SETTINGS))
    parser.add_argument("--sigmas", type=int, nargs="+", default=[40, 100], help="mm")
    parser.add_argument("--sequences", type=int, default=200, help="the first n chunks (fewer: a smoke test)")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    body_run, body = Body(device=args.device), Body(device="cpu")
    gt = sequences("valid", n_valid=200)[0][:args.sequences]
    file = out / "gauss_newton.json"
    report = json.loads(file.read_text())["report"] if file.exists() else {}

    def errors(pred, noisy):
        smooth = roma.rotvec_to_rotmat(apply(roma.rotmat_to_rotvec(pred.double()), FILTER)[0])
        m = metrics(smooth.float(), gt, noisy, body)
        return {k: m[k].mean(1) for k in ("mpjpe", "mpvpe")}  # per chunk [N]

    def predict(name, model, noisy, sigma, settings):
        path = out / f"{name}.pt"
        if path.exists() and name in report.get("_minutes", {}):
            return torch.load(path, weights_only=True).float(), report["_minutes"][name]
        start = time.perf_counter()
        pred = run(model, gt, noisy, sigma, body_run, "dposer", BATCH, seed=0, progress=False, **settings)
        minutes = (time.perf_counter() - start) / 60
        torch.save(pred.half(), path)
        report.setdefault("_minutes", {})[name] = minutes
        return pred, minutes

    for mm in args.sigmas:
        name = f"rsgm_rdw_weights_{mm}mm"
        best = json.loads((Path(STUDY_DIR).expanduser() / f"{name}.json").read_text())
        config, study = best["config"], settings_of(best)
        noisy = noisy_joints(gt_joints(gt, body), config["sigma"])
        model = build(spec_of(config["model"]), args.device)
        pred, adam_minutes = predict(f"adam_{mm}mm", model, noisy, config["sigma"], study)
        adam = errors(pred, noisy)
        adam_calls = 3 * study["steps_per_iter"]
        print(f"== {mm} mm, Adam: {adam_calls} calls, {adam_minutes:.1f} min; " + "  ".join(
            f"{k} {v.mean():.2f}" for k, v in adam.items()), flush=True)
        for setting in args.settings:
            settings = {**study, **GN, **SETTINGS[setting]}
            pred, minutes = predict(f"{setting}_{mm}mm", model, noisy, config["sigma"], settings)
            mine = errors(pred, noisy)
            calls = 3 * settings["steps_per_iter"]
            entry = report[f"{setting}_{mm}mm"] = dict(
                settings=settings, minutes=minutes, calls=calls, adam_minutes=adam_minutes, adam_calls=adam_calls,
                sequences=len(gt), rows={r: {k: float(v.mean()) for k, v in e.items()}
                                         for r, e in (("gn", mine), ("adam", adam))},
                paired={k: paired(mine[k], adam[k]) for k in mine})
            d = {k: p["mean"] for k, p in entry["paired"].items()}
            entry["rule"] = bool(d["mpjpe"] < -0.3 or d["mpvpe"] < -0.5 or (
                d["mpjpe"] <= 0.1 and d["mpvpe"] <= 0.2 and 2 * calls <= adam_calls and minutes <= adam_minutes))
            print(f"  {setting}: {calls} calls, {minutes:.1f} min; MPJPE {entry['rows']['gn']['mpjpe']:.2f} "
                  f"MPVPE {entry['rows']['gn']['mpvpe']:.2f}; gn - adam " + "  ".join(
                      f"{k} {p['mean']:+.2f} [{p['lo']:+.2f}, {p['hi']:+.2f}]" for k, p in entry["paired"].items())
                  + f"; rule {'passed' if entry['rule'] else 'not passed'}", flush=True)
            file.write_text(json.dumps(dict(args=vars(args), report=report), indent=1))
    print("written", file)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
