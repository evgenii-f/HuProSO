"""Band diagnostic of the completion (README.md of this folder): inpainting (RePaint + DPS) at s10's points t14 and
t91r5, started at the first grid time t_g <= t_k of its 400-step EDM grid from the true pose noised to s(t_g), every
hypothesis with its own noise; VALIDATION, V4 (1000 poses), K = 10, the four occlusions. Chooses nothing.

The start from t = 1 is kx123's stored row of band_valid.sh (completion/cache/valid/<model>_V4_<point>); it is not
run again here.

    PYTHONPATH=src python explore/evaluation/band_oracle/completion.py --model kx123 --point t14 --device cuda:0
    PYTHONPATH=src python explore/evaluation/band_oracle/completion.py --model kx123 --point t14 --poses 4 --times 0.06 \\
        --device mps --out /tmp/band_smoke        # a smoke run

Output (new): <out>/completion/<model>_<point>_<t>/<occlusion>.pt (completions, half) and <occlusion>_metrics.pt, and
<out>/completion/results.jsonl (one line per model, point, start and occlusion). A finished occlusion is skipped.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OUT, T_STARTS, first_below, model_path, tag  # noqa: E402
import score_scale  # noqa: E402

from hp.evaluation.completion import (KEEP, OCCLUSIONS, TOES, Body, at_rest, metrics, summary,  # noqa: E402
                                      valid_poses)
from hp.evaluation.protocol_cli import point_specs  # noqa: E402
from hp.models.inpainting import _igso3_noise, rsgm_inpaint  # noqa: E402
from hp.models.io import load_model  # noqa: E402
from hp.models.rsgm import exp_frame  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
POINTS = ROOT / "config" / "completion_test_points.yaml"
POINT = "RDW b0 factorial/rsgm_posedflow_fact_RDW_s10, rsgm_inpaint_mean_apd_rdw_b0_wide t14"
T91R5 = dict(resample=5, guidance=0.03330060246460422)  # band_valid.sh: --set on top of t14
ROTATIONS = "~/data/AMASS_rotations_v4"


def prior_of(point: str) -> dict:
    """The options of rsgm_inpaint of a point (the spec of t14, with t91r5's two settings on top)."""
    prior = dict(point_specs(str(POINTS))[POINT]["prior"])
    return {**prior, **T91R5} if point == "t91r5" else prior


def complete(model, gt: torch.Tensor, occlusion: str, prior: dict, t: float, k: int, batch: int) -> tuple:
    """Completions [N, K, 21, 3, 3] of gt [N, 21, 3, 3], started at the first grid time t_g <= t from gt noised to
    s(t_g) (the K hypotheses of a batch in one GPU batch, torch.manual_seed(first pose of the batch)); and t_g."""
    joints = list(range(21)) if model.num_joints == 21 else KEEP
    visible = torch.ones(21, dtype=torch.bool)
    visible[list(OCCLUSIONS[occlusion])] = False
    times = model.sample_times(prior["steps"], prior.get("schedule"))
    t_g = float(times[first_below(times, t)])
    s_g = float(model.s(times[first_below(times, t)]))
    out = gt[:, None].repeat(1, k, 1, 1, 1)
    for start in range(0, len(gt), batch):
        observed = gt[start:start + batch][:, joints]
        b = len(observed)
        torch.manual_seed(start)
        truth = observed.repeat(k, 1, 1, 1).to(model.device, model.dtype)  # hypothesis-major
        init = exp_frame(truth, _igso3_noise(model, s_g, truth.shape[:2]))
        filled = rsgm_inpaint(model, truth, visible[joints], init=init, resume=t_g, **prior)
        out[start:start + b][:, :, joints] = filled.view(k, b, *filled.shape[1:]).transpose(0, 1).float().cpu()
        print(f"\r  {occlusion} {tag(t)}: poses {start + b} / {len(gt)}", end="", flush=True)
    print(flush=True)
    if len(joints) != 21:  # hidden toes at rest; visible ones stay observed
        hidden_toes = [j for j in TOES if not visible[j]]
        out = at_rest(out, hidden_toes) if hidden_toes else out
    return out, t_g


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="kx123", help="a name of common.MODELS or a folder")
    parser.add_argument("--name", default=None, help="the model's name in the output (default --model)")
    parser.add_argument("--point", choices=["t14", "t91r5"], required=True)
    parser.add_argument("--times", type=float, nargs="+", default=list(T_STARTS))
    parser.add_argument("--occlusions", nargs="+", default=list(OCCLUSIONS), choices=list(OCCLUSIONS))
    parser.add_argument("--poses", type=int, default=1000, help="of V4 (smoke runs: fewer)")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--batch", type=int, default=250, help="poses per batch (x K in one GPU batch); speed only")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--score-scale", default=None, help="a curve of score_scale.CURVES: the score times a(t); "
                                                              "named <model>_a<curve> by default")
    args = parser.parse_args()
    name = args.name or (args.model if args.score_scale is None else f"{args.model}_a{args.score_scale}")
    path = model_path(args.model)
    weights = "weights_ema" if (path / "weights_ema.pt").is_file() else "weights"
    model = load_model(path, device=args.device, weights=weights).eval()
    if args.score_scale is not None:
        score_scale.apply(model, args.score_scale)
    prior = prior_of(args.point)
    gt = valid_poses(ROTATIONS, 1000)[:args.poses]  # band_valid.sh's draw (--split valid --rotations V4)
    body = Body()
    root = args.out.expanduser() / "completion"
    for t in args.times:
        folder = root / f"{name}_{args.point}_{tag(t)}"
        folder.mkdir(parents=True, exist_ok=True)
        for occlusion in args.occlusions:
            file = folder / f"{occlusion}.pt"
            if file.is_file():
                print(f"{folder.name} / {occlusion}: there", flush=True)
                continue
            tic = time.perf_counter()
            pred, t_g = complete(model, gt, occlusion, prior, t, args.k, args.batch)
            minutes = (time.perf_counter() - tic) / 60
            settings = dict(model=str(path), weights=weights, point=args.point, prior=prior, t=t, t_grid=t_g,
                            poses=len(gt), rotations=ROTATIONS, k=args.k, minutes=minutes)
            plain = metrics(pred, gt, occlusion, body)
            torch.save({"settings": json.dumps(settings), "metrics": {k: torch.from_numpy(v) for k, v in plain.items()}},
                       folder / f"{occlusion}_metrics.pt")
            part = file.with_suffix(".part")  # written whole, then renamed: the file marks a finished occlusion
            torch.save({"pred": pred.half(), "settings": json.dumps(settings)}, part)
            part.replace(file)
            numbers = summary(plain)
            with open(root / "results.jsonl", "a") as f:
                f.write(json.dumps(dict(model=name, point=args.point, t=t, t_grid=t_g, occlusion=occlusion,
                                        poses=len(gt), k=args.k, minutes=minutes, **numbers)) + "\n")
            print(f"{folder.name} / {occlusion}: mean {numbers['mpvpe_mean']:.2f}, best of {args.k} "
                  f"{numbers['mpvpe_min']:.2f}, APD {numbers['apd']:.2f} | {minutes:.1f} min", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
