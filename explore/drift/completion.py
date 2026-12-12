"""Drift diagnostic of pose completion: the inpainting of fact_RDW (the reference setting of PoseD-Flow's protocol,
config/references/posedflow.yaml: rsgm_inpaint_mean_apd_rdw_b0 t91) with its trajectory recorded against the truth, on
held-out AMASS poses (the completion validation draw). Validation only.

    PYTHONPATH=src python explore/drift/completion.py --start usual --device cuda:0 \
        --out ~/data/experiments/drift/completion_usual.pt
    PYTHONPATH=src python explore/drift/completion.py --start truth --start-at 0.1 --device cuda:0 \
        --out ~/data/experiments/drift/completion_truth_0.1.pt
    PYTHONPATH=src python explore/drift/common.py ~/data/experiments/drift        # tables

The pass is run in pieces with stop / resume of rsgm_inpaint (the same pass as in one piece); at every recorded grid
time the one-step denoised estimate x0_hat = x_t exp(s score) of every hypothesis is kept: the error of the hidden
joints against the truth along t shows in which band the hypotheses approach the truth and where they leave it. The
start: "usual" (uniform rotations at t = 1, as the test) or "truth" (the true pose, all joints, noised to the grid
time of sqrt(s) = --start-at, and the pass from there: does the procedure keep a pose near the truth when it starts
there). The four occlusions of the protocol, K hypotheses of n poses each, hypothesis-major rows (k * n + i) per
occlusion, the occlusions one after another. metrics: those of the test (mean and best-of-K MPVPE of the hidden part,
mm; APD, cm), over the four occlusions.
"""
import argparse
import time

import roma
import torch
import yaml

from common import KEEP, ROOT, load, save, sqrt_s, t_of_sqrt_s, target
from hp.evaluation.completion import OCCLUSIONS, TOES, Body, at_rest, metrics, valid_poses
from hp.models.inpainting import _igso3_noise, rsgm_inpaint
from hp.models.rsgm import exp_frame
from hp.models.score_completion import rsgm_denoise


def reference() -> dict:
    sets = yaml.safe_load((ROOT / "config" / "references" / "posedflow.yaml").read_text())["sets"]
    return next(s for s in sets if s["method"] == "inpaint" and "fact_RDW" in s["run"])


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--start", choices=["usual", "truth"], required=True)
    parser.add_argument("--start-at", type=float, default=0.1, help="from the truth: sqrt(s) of the start")
    parser.add_argument("--poses", type=int, default=250, help="the first n of the 1000 validation poses")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--record", type=int, default=20, help="keep x0_hat every n grid steps")
    parser.add_argument("--steps", type=int, help="grid steps (smoke tests only; default the reference's)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = target(args.out)
    ref = reference()
    options = {k: v for k, v in ref["settings"].items()}
    if args.steps:
        options["steps"] = args.steps
    model = load(args.device, ref["run"])
    gt = valid_poses(n=1000)[:args.poses]  # [n, 21, 3, 3]
    times = model.sample_times(options["steps"], options["schedule"])
    first = 0
    if args.start == "truth":
        first = int((times - t_of_sqrt_s(model, args.start_at)).abs().argmin())
    marks = sorted(set(range(first, options["steps"], args.record)) | {first})
    print(f"completion, from the {args.start}: {ref['source']} {options}; {args.poses} poses x {args.k}, "
          f"from grid step {first} (sqrt(s) {sqrt_s(model, times[first]):.3f})", flush=True)
    poses, final, truth, mask = [], [], [], []
    tic = time.time()
    for occlusion, hidden in OCCLUSIONS.items():
        visible = torch.ones(21, dtype=torch.bool)
        visible[list(hidden)] = False
        observed = gt[:, KEEP].repeat(args.k, 1, 1, 1).float()  # [k * n, 19, 3, 3]
        torch.manual_seed(args.seed)
        if args.start == "truth":
            s = sqrt_s(model, times[first]) ** 2
            x = exp_frame(observed.to(args.device, model.dtype), _igso3_noise(model, s, observed.shape[:2]))
        else:  # the draw rsgm_inpaint makes without init: the same pass
            x = roma.random_rotmat(len(observed) * 19, device=model.device, dtype=model.dtype).reshape(-1, 19, 3, 3)
        trace = []
        for a, b in zip(marks, marks[1:] + [options["steps"]]):
            t = times[a].to(args.device, model.dtype).expand(len(observed))
            with torch.no_grad():
                trace.append(roma.rotmat_to_rotvec(rsgm_denoise(model, x, t).double()).float().cpu())
            x = rsgm_inpaint(model, observed, visible[KEEP], init=x, resume=float(times[a]),
                             stop=float(times[b]) if b < options["steps"] else None, **options).detach()
        poses.append(torch.stack(trace)), final.append(x.cpu())
        truth.append(observed.cpu()), mask.append((~visible[KEEP]).expand(len(observed), 19))
        print(f"  {occlusion}: {(time.time() - tic) / 60:.1f} min", flush=True)
    minutes = (time.time() - tic) / 60
    final_all = torch.cat(final)
    body = Body()
    numbers = {"mean": 0.0, "best": 0.0, "apd": 0.0}
    n = args.poses
    for j, occlusion in enumerate(OCCLUSIONS):
        pred = gt[:, None].repeat(1, args.k, 1, 1, 1).clone()  # [n, k, 21, 3, 3]
        rows = final_all[j * args.k * n:(j + 1) * args.k * n].view(args.k, n, 19, 3, 3).transpose(0, 1)
        pred[:, :, KEEP] = rows.float()
        hidden_toes = [t for t in TOES if t in OCCLUSIONS[occlusion]]
        pred = at_rest(pred, hidden_toes) if hidden_toes else pred
        m = metrics(pred, gt, occlusion, body)
        numbers["mean"] += float(m["mpvpe"].mean()) / 4
        numbers["best"] += float(m["mpvpe"].min(1).mean()) / 4
        numbers["apd"] += float(m["apd"].mean()) / 4
    print(f"{minutes:.1f} min; mean {numbers['mean']:.2f} mm, best of {args.k} {numbers['best']:.2f} mm, "
          f"APD {numbers['apd']:.2f} cm", flush=True)
    levels = [sqrt_s(model, times[a]) for a in marks]
    save(out, test="completion", procedure="inpaint", start=args.start if args.start == "usual" else
         f"truth at sqrt(s) {sqrt_s(model, times[first]):.3f}", settings={**options, "source": ref["source"]},
         minutes=minutes, metrics=numbers, steps=marks, sqrt_s=levels, poses=torch.cat(poses, 1),
         final=final_all, truth=torch.cat(truth), mask=torch.cat(mask), hypotheses=args.k,
         blocks=len(OCCLUSIONS), occlusions=list(OCCLUSIONS))


if __name__ == "__main__":
    main()
