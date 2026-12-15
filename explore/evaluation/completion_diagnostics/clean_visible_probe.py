"""Can the trained network use visible joints that are given without noise?

A model with a diffusion time per joint would get the visible joints clean (time 0) and the hidden ones at the time
t of the reverse process. This is the version without training: the isotropic network of fact_RDW s10, which has only
seen all joints at one noise level, is called at t with the visible joints set to the observation itself at every
step (rsgm_inpaint with replacement, the noise of the replacement set to zero; no DPS guidance). RePaint's repeats
renoise the whole pose as before, and the visible joints are set back to the observation before every call.

Compared on the validation poses (1000, K = 10, the four occlusions, 400 steps, EDM) with the inpainting of the
protocol: DPS guidance 0.0493 without replacement at r = 5 (the cached row cache/valid/fact_RDW_s10) and at r = 2
(the completions of circulation_inpaint.py, if present). Network calls per hypothesis: 400 r, here without the
backward pass of the DPS term.

Reading, fixed before the run. The test is one-sided: if the clean visible joints at r = 1 give the centre and the
energy score of DPS at r = 5, the untrained network can already use clean observations, a strong argument for
training with a time per joint. If they are worse, nothing follows for a trained model: mixed noise levels are
outside what this network has seen.

The replacement noise is set to zero by wrapping hp.models.inpainting._noise for the calls on the visible joints (the
library is not changed); the numbers of both kinds of calls are printed as a check.

    PYTHONPATH=src python explore/evaluation/completion_diagnostics/clean_visible_probe.py
"""
import argparse
import json
import time
from pathlib import Path

import torch

import hp.models.inpainting as inpainting
from center_error import forward_kinematics
from circulation_inpaint import CACHED, OCC, RUN, interval, values
from hp.evaluation.completion import Body, run, valid_poses
from hp.models.io import load_model

SAVED_R2 = Path("~/data/experiments/completion/circulation_probe/r2_alpha0").expanduser()
CALLS = {"clean": 0, "renoise": 0}
_real_noise = inpainting._noise


def _clean_visible_noise(model, s, joints, n):
    """No noise on the visible joints (the replacement); the renoising of the whole pose stays."""
    if bool(joints.all()):
        CALLS["renoise"] += 1
        return _real_noise(model, s, joints, n)
    CALLS["clean"] += 1
    return torch.zeros(n, int(joints.sum()), 3, device=model.device, dtype=model.dtype)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--resamples", default="1,5")
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--poses", type=int, default=1000)
    parser.add_argument("--batch", type=int, default=500)
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    parser.add_argument("--out", default="~/data/experiments/completion/clean_visible_probe")
    args = parser.parse_args()

    out = Path(args.out).expanduser()
    gt = valid_poses()[: args.poses]
    model = load_model(Path(RUN).expanduser(), device=args.device, weights="weights_ema").eval()
    body = Body()
    rest = body(torch.eye(3).expand(1, 21, 3, 3))[1][0]
    parents = [int(p) for p in body.model.kintree_table[0][:22]]
    check = torch.linalg.qr(torch.randn(8, 21, 3, 3, generator=torch.Generator().manual_seed(0)))[0]
    check = check * torch.linalg.det(check)[..., None, None]
    assert (forward_kinematics(check.double(), rest, parents) - body(check)[1]).abs().max() < 1e-5

    def row(folder: Path) -> dict:
        per = [values(torch.load(folder / f"{o}.pt", weights_only=True)["pred"][: len(gt)], gt, o, body, rest, parents)
               for o in OCC]
        return {k: torch.cat([v[k] for v in per]).numpy() for k in per[0]}

    rows = {}
    for resample in [int(r) for r in args.resamples.split(",")]:
        name = f"clean_r{resample}"
        for occlusion in OCC:
            path = out / name / f"{occlusion}.pt"
            if path.is_file() and len(torch.load(path, weights_only=True)["pred"]) == len(gt):
                continue
            options = dict(steps=args.steps, schedule="edm", replace=True, guidance=0.0, resample=resample)
            start, before = time.time(), dict(CALLS)
            inpainting._noise = _clean_visible_noise
            try:
                pred = run(model, gt, occlusion, 10, batch=args.batch, together=True, progress=False, prior=options,
                           method="inpaint")
            finally:
                inpainting._noise = _real_noise
            path.parent.mkdir(parents=True, exist_ok=True)
            settings = options | {"visible": "clean (no replacement noise)", "poses": len(gt)}
            torch.save({"pred": pred.half(), "settings": json.dumps(settings)}, path)
            print(f"{name} / {occlusion}: {time.time() - start:.0f} s; calls with clean visible joints "
                  f"{CALLS['clean'] - before['clean']}, renoising {CALLS['renoise'] - before['renoise']}", flush=True)
        rows[f"clean visible, r {resample}"] = row(out / name)
    if all((SAVED_R2 / f"{o}.pt").is_file() for o in OCC) and len(gt) == 1000:
        rows["DPS, r 2 (circulation_inpaint.py)"] = row(SAVED_R2)
    reference = "DPS, r 5 (cached row)"
    rows[reference] = row(CACHED)

    print(f"\nvalidation, {len(gt)} poses x {len(OCC)} occlusions, K = 10, {args.steps} steps")
    print("\n| setting | MPVPE mean | best of 10 | APD | centre K | ES | rms centre | rms spread |\n|---|---|---|---|---|---|---|---|")
    for name, v in rows.items():
        print(f"| {name} | {v['mpvpe'].mean():.2f} | {v['mpvpe_best'].mean():.2f} | {v['apd'].mean():.2f} | "
              f"{v['centre'].mean():.2f} | {v['es'].mean():.2f} | {max(v['centre2'].mean(), 0) ** 0.5:.1f} | "
              f"{v['spread2'].mean() ** 0.5:.1f} |")
    print(f"\nPaired against {reference} (mm, 95% bootstrap over the poses and occlusions)\n")
    print("| setting | centre K | ES | best of 10 (MPVPE) | MPVPE mean |\n|---|---|---|---|---|")
    for name, v in rows.items():
        if name != reference:
            print(f"| {name} | " + " | ".join(interval(v[k] - rows[reference][k])
                                              for k in ("centre", "es", "mpvpe_best", "mpvpe")) + " |")
    n = len(gt)
    print(f"\ncentre K per occlusion, paired against {reference} (mm; its level in the first row)\n")
    print("| setting | " + " | ".join(OCC) + " |\n|---|" + "---|" * len(OCC))
    print(f"| {reference} | " + " | ".join(f"{rows[reference]['centre'][i * n:(i + 1) * n].mean():.2f}"
                                           for i in range(len(OCC))) + " |")
    for name, v in rows.items():
        if name != reference:
            print(f"| {name} | " + " | ".join(interval((v["centre"] - rows[reference]["centre"])[i * n:(i + 1) * n])
                                              for i in range(len(OCC))) + " |")
    summary = {name: {k: float(v[k].mean()) for k in v} for name, v in rows.items()}
    (out / f"summary_{len(gt)}.json").write_text(json.dumps(summary, indent=1))
    print(f"\nwritten {out / f'summary_{len(gt)}.json'}")


if __name__ == "__main__":
    main()
