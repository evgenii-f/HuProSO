"""D-Flow started at stored posterior samples (explore/hmr/posterior_starts.py): the body stage of DFlowFitter with the
settings of the D-Flow rows, but the latent is that of the sample (the ODE run from eps to 1, no noise mixed in) and the
root orientation is the sample's. One setting, one fit per stored draw; next to the stored D-Flow rows.

    PYTHONPATH=src python explore/hmr/posterior_dflow.py --samples ~/data/experiments/hmr/valid3dpw/posterior_sub66_y0.1.pt \
        --out ~/data/experiments/hmr/valid3dpw/posterior_sub66_y0.1_dflow.pt

Rule fixed before the run (2026-12-10): best of 3 at most 71.8 mm (D-Flow of the same model on the same images) -> the
other 264 images; otherwise the posterior starts are closed. Validation only: EHF is not read.
Result on the 66 images: 70.6 mm (D-Flow 71.8), so the other 264 (posterior_starts.py --rest, then this script).
Rule for the 264 (2026-12-10, before the run): best of 3 lower than that of D-Flow (seeds 0-2, the same images) ->
the procedure of the EHF test, run once; otherwise the posterior starts are closed.
"""
import argparse
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "explore" / "hmr")]

from evaluate_hmr import MEAN_PARAMS, make_prior  # noqa: E402
from hp.hmr.body import IGNORED, SMPLX  # noqa: E402
from hp.hmr.ehf import EHF, initial, load_valid, score  # noqa: E402
from hp.hmr.fit import DFlowFitter  # noqa: E402
from hp.hmr.results import load_row  # noqa: E402
from hp.models.dflow import ScorePrior  # noqa: E402
from posterior_starts import MODEL, STORED, VALID, line  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--samples", required=True)
    parser.add_argument("--limit", type=int, help="first n images only (a smoke test)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = Path(args.out).expanduser()
    if out.exists():
        raise SystemExit(f"exists: {out}")
    stored = torch.load(Path(args.samples).expanduser(), map_location="cpu", weights_only=True)
    keep = stored["images"][:args.limit]
    full = load_valid(VALID)
    data = EHF([full.names[i] for i in keep], full.keypoints[keep], full.height[keep], full.width[keep],
               joints=full.joints[keep], boxes=full.boxes[keep])
    body = SMPLX(device=args.device)
    model = make_prior("rsgm-dflow", MODEL, args.device)[0].model
    prior = ScorePrior(model, 100, invert=True, guess_weight=1.0)
    start = initial(data, body, "theirs", MEAN_PARAMS, None)
    k2d, conf = data.keypoints[..., :2].to(args.device), data.keypoints[..., 2].to(args.device).clone()
    conf[:, IGNORED] = 0.0
    fits = []
    for seed, raw in zip(stored["seeds"], stored["rows"]["posterior sample, raw"]):
        tic = time.time()
        root, pose, betas, transl = (raw[k][:len(keep)].to(args.device) for k in ("root", "body_pose", "betas", "transl"))
        fit = DFlowFitter(body, prior, seed=seed)._body_stage(k2d, conf, root, pose, betas, transl, start["focal"],
                                                              start["center"])
        fits.append({**{k: v.cpu() for k, v in fit.items()}, **{k: v.cpu() for k, v in score(body, fit, data).items()}})
        print(f"seed {seed}: {(time.time() - tic) / 60:.1f} min", flush=True)
    torch.save({"samples": args.samples, "settings": stored["settings"], "images": keep, "seeds": stored["seeds"],
                "rows": {"posterior sample + D-Flow": fits}}, out)
    print(f"\n{'PA-MPJPE (mm), 3DPW validation':34s} {'mean':>8s} {'best of K':>10s} {'oracle':>8s} {'> 150':>8s} "
          f"{'MPJPE':>8s} {'reproj':>9s}")
    for name, rows in {**stored["rows"], "posterior sample + D-Flow": fits}.items():
        line(name, *(torch.stack([f[k][:len(keep)] for f in rows]).double().numpy()
                     for k in ("pa_mpjpe", "reprojection", "mpjpe")))
    folder = Path("~/data/experiments/hmr/valid3dpw").expanduser()
    for name, names in STORED.items():
        if all((folder / f"{f}{end}").is_file() for f in names for end in (".json", ".pt")):
            row = load_row(folder, names)
            seeds = [row.seed_index(s) for s in stored["seeds"] if s in row.seeds]
            line(name, *(a[seeds][:, keep] for a in (row.metrics["pa_mpjpe"], row.reprojection, row.metrics["mpjpe"])))


if __name__ == "__main__":
    main()
