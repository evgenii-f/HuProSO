"""Does a start from the Fisher model's completions help RSGM inpainting? The hidden joints are taken from exact Gibbs
draws of the conditional of the ML Fisher energy (D^{2,3}, 3000 sweeps; gibbs.py --inpaint, the first 200 poses of the
1000-pose validation draw, K = 10, 4 occlusions), noised to the first grid time <= t_start and finished by
rsgm_inpaint (start=t_start) with the settings of the test point rsgm_inpaint_mean_apd_rdw_b0_tc t34 (fact_RDW s10,
400 EDM steps, r 10 above t_c 0.005, guidance 0.0544, no replacement). Hypothesis k starts from Fisher draw k. The
baseline is the same sampler from uniform rotations at t = 1, same poses and seeds.

Grid announced before the run: t_start in {0.02, 0.1, 0.4} (s = 0.0015, 0.038, 0.60) and the baseline. Rule, fixed
before the run: a start passes if, averaged over the 4 occlusions, its mean MPVPE is lower than the baseline's at an
APD not lower, or its APD is higher at a mean at most 0.5 mm above. Validation only.

Control (--init mean): the same late starts from the observed pose with the hidden joints at the mean pose of the
training data (axis-angle mean, pose_statistics), the same for all K hypotheses: whether a late start from the Fisher
draws does better than one that carries no information about the hidden joints. From the root:

    python explore/ace_energy/fisher_start.py --device mps --out ~/data/experiments/ace/fisher_start/results.pt
    python explore/ace_energy/fisher_start.py --device mps --init mean --starts 0.1 0.4 \
        --out ~/data/experiments/ace/fisher_start/results_mean.pt
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import roma
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from diagnose import bootstrap  # noqa: E402
from hp.evaluation.completion import (KEEP, OCCLUSIONS, TOES, Body, at_rest, build, metrics,  # noqa: E402
                                      pose_statistics, summary, valid_poses)
from hp.models.inpainting import resample_calls, rsgm_inpaint  # noqa: E402

RUN = "~/data/experiments/factorial/rsgm_posedflow_fact_RDW_s10/run_0001"
T34 = dict(steps=400, schedule="edm", replace=False, resample=10, resample_above=0.005, guidance=0.05439383116478818)


def complete(model, gt: torch.Tensor, occlusion: str, k: int, init, start, seed: int) -> torch.Tensor:
    """Completions [N, K, 21, 3, 3] of gt [N, 21, 3, 3], all N * K hypotheses in one batch (hypothesis-major); init
    [N, K, 19, 3, 3] or None."""
    n = len(gt)
    visible = torch.ones(21, dtype=torch.bool)
    visible[list(OCCLUSIONS[occlusion])] = False
    observed = gt[:, KEEP].repeat(k, 1, 1, 1)
    if init is not None:
        init = init.transpose(0, 1).flatten(0, 1)  # [K * N], hypothesis-major as observed
    torch.manual_seed(seed)
    filled = rsgm_inpaint(model, observed, visible[KEEP], init=init, start=start, **T34)
    out = gt[:, None].repeat(1, k, 1, 1, 1)
    out[:, :, KEEP] = filled.view(k, n, 19, 3, 3).transpose(0, 1).float().cpu()
    hidden_toes = [t for t in TOES if not visible[t]]
    return at_rest(out, hidden_toes) if hidden_toes else out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gibbs", default="~/data/experiments/ace/pl/inpaint_bm_w123_long_3000.pt")
    parser.add_argument("--starts", type=float, nargs="+", default=[0.02, 0.1, 0.4])
    parser.add_argument("--device", default="mps")
    parser.add_argument("--init", choices=("fisher", "mean"), default="fisher",
                        help="the late start: the Fisher draws or the mean pose in the hidden joints (the control)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=None, help="a .pt file for the metrics per pose")
    args = parser.parse_args()
    gibbs = torch.load(Path(args.gibbs).expanduser(), weights_only=True)
    occ = gibbs["occlusions"]
    n, k = next(iter(occ.values()))["mpvpe"].shape
    gt = valid_poses(n=1000)[:n]
    model = build(dict(run=RUN), args.device)
    body = Body()
    mean_pose = roma.rotvec_to_rotmat(pose_statistics()[0])  # [19, 3, 3]
    source = "Fisher start" if args.init == "fisher" else "mean-pose start"
    rows = [("from noise (t = 1)", None)] + [(f"{source}, t_start {s:g}", s) for s in args.starts]
    print(f"{n} validation poses, K = {k}, fact_RDW s10 with the settings of t34; MPVPE in mm, APD in cm")
    results = {}
    times = model.sample_times(T34["steps"], T34["schedule"])
    for label, start in rows:
        calls = resample_calls(model, T34["steps"], T34["schedule"], T34["resample"], T34["resample_above"], start)
        t0 = 1.0 if start is None else float(times[int((times[:-1] > start).sum())])
        print(f"{label}: {calls} network calls per hypothesis, t_0 = {t0:.4g}, s(t_0) = "
              f"{float(model.s(torch.tensor(t0, dtype=torch.float64))):.4g}", flush=True)
        results[label] = {}
        for name in OCCLUSIONS:
            t0 = time.perf_counter()
            if start is None:
                init = None
            elif args.init == "fisher":
                init = occ[name]["poses"]
            else:
                hidden = torch.tensor([j in OCCLUSIONS[name] for j in KEEP])
                init = gt[:, KEEP].clone()
                init[:, hidden] = mean_pose[hidden]
                init = init[:, None].repeat(1, k, 1, 1, 1)
            pred = complete(model, gt, name, k, init, start, args.seed)
            m = metrics(pred, gt, name, body)
            results[label][name] = {**{key: torch.from_numpy(v) for key, v in m.items()},
                                    "minutes": (time.perf_counter() - t0) / 60}
            sm = summary(m)
            print(f"  {name}: mean {sm['mpvpe_mean']:.2f}, best of {k} {sm['mpvpe_min']:.2f}, APD {sm['apd']:.2f}, "
                  f"{results[label][name]['minutes']:.1f} min", flush=True)
    print("\n| start | mean | best of 10 | APD (cm) | mean against from noise (mm) | per occlusion: mean |")
    print("|---|---|---|---|---|---|")
    base = rows[0][0]
    for label, _ in rows:
        r = results[label]
        mean = np.mean([float(r[o]["mpvpe"].mean()) for o in OCCLUSIONS])
        best = np.mean([float(r[o]["mpvpe"].min(1).values.mean()) for o in OCCLUSIONS])
        apd = np.mean([float(r[o]["apd"].mean()) for o in OCCLUSIONS])
        diff = np.concatenate([(r[o]["mpvpe"].mean(1) - results[base][o]["mpvpe"].mean(1)).numpy() for o in OCCLUSIONS])
        per = ", ".join(f"{o} {float(r[o]['mpvpe'].mean()):.2f}" for o in OCCLUSIONS)
        print(f"| {label} | {mean:.2f} | {best:.2f} | {apd:.2f} | {bootstrap(diff) if label != base else ''} | {per} |")
    print("Fisher's own completions (the starts): " + ", ".join(
        f"{o} {occ[o]['mpvpe_mean']:.2f} / APD {occ[o]['apd_mean']:.2f}" for o in OCCLUSIONS))
    if args.out:
        out = Path(args.out).expanduser()
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"settings": dict(T34, run=RUN, starts=args.starts, seed=args.seed, init=args.init),
                    "results": results}, out)


if __name__ == "__main__":
    main()
