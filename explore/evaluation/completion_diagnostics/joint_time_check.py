"""Checks of an RSGM with a diffusion time per joint (time_per_joint) against fact_RDW, on validation poses.

The model is fact_RDW whose network gets the 19 times of the joints (scripts/train_rsgm_posedflow.py, config
fact_RDW_jt). Two questions, with the readings fixed before the run (docs/experiments/2026-12-14_time_per_joint.md):

  loss        Is the prior damaged? The denoising loss std(t)^2 |score - score of the kernel|^2 at equal times, per
              level of t, both models on the same noised poses (all validation poses of the split), paired. And does
              the new model use clean joints: the same loss on the hidden joints of each occlusion with the visible
              joints given clean (time 0), against all joints noised.
  generation  The rows of scripts/evaluate_factorial.py (--parts generation) of the new model, next to those of
              fact_RDW seeds 10 and 11 (run that script first; this part only prints the table).
  completion  The four occlusions on 1000 validation poses, K = 10, 400 steps on the EDM grid:
                clean_r1  the visible joints clean at time 0, the reverse process of the hidden joints, no guidance,
                          no repeats (400 network calls per hypothesis, no backward pass): the row of the criterion
                dps_r5    the inpainting of the protocol on the new model at equal times, with the settings of the
                          cached row of fact_RDW (DPS guidance 0.0493, no replacement, r = 5): a control, the same
                          sampler on both priors
                near_l50  clean_r1 with the hidden joints going down in noise one rank after the other, 50 steps
                far_l50   apart: the joints next to a visible one (or to the root) first, or last (the control). 400
                          calls as clean_r1, the grid of a joint has 400 - 50 * (ranks - 1) steps. Is the order in
                          which the hidden joints are decided a lever?
              against the cached row of fact_RDW (cache/valid/fact_RDW_s10), paired over the poses, with the metrics
              of circulation_inpaint.py (MPVPE mean and best of K, APD, centre K, energy score).

  bound       The likelihood bound of the hidden joints given the visible ones along the paths of the clean
              settings above (the times of the joints at every step, staggered_times), on the same 1000 poses. For
              Brownian motion per joint, log p(hidden | visible) >= C - 1/2 sum_j int |score_j - score of the kernel
              of joint j|^2 ds_j along the path, C the same for all paths with the same ends. Reported per pose as
              the gain over a zero score, 1/2 sum_j int (|kernel_j|^2 - |score_j - kernel_j|^2) ds_j in nats (larger
              is better); with the exact conditional scores it is the same on every path (de Bruijn's identity makes
              the integrand a total differential), so the differences between paths measure the errors of the
              network along them. This is the objective a learned noise schedule would be trained on: does it rank
              the paths as the completions do?

  schedule    For a model with a learned noise schedule (RSGM's time_schedule; --run) and its control with the
              path kept fixed (--control): the learned path (per joint, the position of log s between its ends at
              tau = 0.25, 0.5, 0.75 and its mean lead over the path of all joints together: positive = the joint
              keeps its noise longer in the reverse pass, so it is decided later), and the likelihood bound of the
              whole pose along the path of each model on all validation poses, 1/2 int sum_j s_j' |score_j - score
              of the kernel|^2 dtau in nats (lower is better; the paths have the same ends, so the constants are the
              same), --draws noise draws per pose, the same random numbers for both models. With such a model the
              completion and bound parts take the setting `learned` (the hidden joints along the learned path), and
              their files go to checks_<config> next to the run.

    PYTHONPATH=src python explore/evaluation/completion_diagnostics/joint_time_check.py --parts loss
    PYTHONPATH=src python scripts/evaluate_factorial.py --run <run> --parts generation --device mps \\
        --out ~/data/experiments/joint_time/responses.jsonl
    PYTHONPATH=src python explore/evaluation/completion_diagnostics/joint_time_check.py --parts generation completion
    R=~/data/experiments/joint_time
    PYTHONPATH=src python explore/evaluation/completion_diagnostics/joint_time_check.py --parts schedule completion \
        bound --run $R/rsgm_posedflow_fact_RDW_sched_s10/run_0001 \
        --control $R/rsgm_posedflow_fact_RDW_sched_fixed_s10/run_0001 --settings learned,clean_r1,dps_r5
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from center_error import forward_kinematics
from circulation_inpaint import CACHED, OCC, RUN, interval, values
from hp.evaluation.completion import KEEP, OCCLUSIONS, Body, run, valid_poses
from hp.evaluation.data import load_reference
from hp.models import igso3
from hp.models.inpainting import staggered_times
from hp.models.io import load_model
from hp.models.rsgm import exp_frame

NEW = "~/data/experiments/joint_time/rsgm_posedflow_fact_RDW_jt_s10/run_0001"
ROTATIONS = "~/data/AMASS_rotations_posedflow_c10"
LEVELS = (0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0)
GUIDANCE = 0.04934967328387599  # of the cached row
SETTINGS = {
    "clean_r1": dict(steps=400, schedule="edm", clean=True),
    "clean_r5": dict(steps=400, schedule="edm", clean=True, resample=5),
    "dps_r5": dict(steps=400, schedule="edm", guidance=GUIDANCE, replace=False, resample=5),
    # the hidden joints one rank after the other, 50 steps apart (staggered_times): next to the visible ones first / last
    "near_l50": dict(steps=400, schedule="edm", clean=True, order="near", lag=50),
    "far_l50": dict(steps=400, schedule="edm", clean=True, order="far", lag=50),
    # a model with a learned noise schedule: the hidden joints along its path (the control: all together)
    "learned": dict(steps=400, clean=True, path="learned"),
}
SMPL21 = ("left_hip right_hip spine1 left_knee right_knee spine2 left_ankle right_ankle spine3 left_foot right_foot "
          "neck left_collar right_collar head left_shoulder right_shoulder left_elbow right_elbow left_wrist "
          "right_wrist").split()
BASE_RESPONSES = "~/data/experiments/factorial/responses.jsonl"


def noised(model, x0: torch.Tensor, t: float, generator: torch.Generator):
    """x_t [N, J, 3, 3] with every joint at the time t, and the scaled target std(t) * score of the kernel [N, J, 3]."""
    n, joints = x0.shape[:2]
    s = model.s(torch.tensor(t, dtype=torch.float64))
    omega = model.angles.sample(s.expand(n, joints), generator)
    axis = igso3.random_axes((n, joints), generator)
    target = model.std(torch.tensor(t, dtype=torch.float64)) * igso3.d_log_density(omega, s)[..., None] * axis
    return exp_frame(x0.double(), omega[..., None] * axis).float(), target.float()


@torch.no_grad()
def joint_loss(model, xt: torch.Tensor, t: torch.Tensor, target: torch.Tensor, chunk: int = 4096) -> torch.Tensor:
    """std^2 |score - score of the kernel|^2 per pose and joint [N, J] (0 for a joint at time 0); t [N] or [N, J]."""
    out = []
    for i in range(0, len(xt), chunk):
        x, tt = xt[i:i + chunk].to(model.device), t[i:i + chunk].to(model.device)
        std = model.std(tt if tt.dim() == 2 else tt[:, None])
        out.append(((model.score(x, tt) * std[..., None] - target[i:i + chunk].to(model.device)) ** 2).sum(-1).cpu())
    return torch.cat(out)


def loss_part(base, new, device: str) -> dict:
    x0 = load_reference("valid", ROTATIONS, "posedflow")
    n = len(x0)
    print(f"\n## Denoising loss at equal times: validation, {n} poses, one noise draw per level, both models on the "
          f"same noised poses\n")
    print("| t | fact_RDW | time per joint | difference (95% bootstrap over the poses) | relative |\n|---|---|---|---|---|")
    out = {"equal": {}, "clean": {}}
    hidden = {o: torch.tensor([j in OCCLUSIONS[o] for j in KEEP]) for o in OCC}
    clean_rows = []
    for level in LEVELS:
        xt, target = noised(base, x0, level, torch.Generator().manual_seed(int(level * 1e6)))
        t = torch.full((n,), level)
        a, b = joint_loss(base, xt, t, target), joint_loss(new, xt, t, target)
        d = (b - a).sum(1).numpy()
        out["equal"][level] = dict(base=float(a.sum(1).mean()), new=float(b.sum(1).mean()), difference=float(d.mean()))
        print(f"| {level} | {a.sum(1).mean():.4f} | {b.sum(1).mean():.4f} | {interval(d)} | "
              f"{100 * d.mean() / a.sum(1).mean():+.1f}% |")
        row = []
        for o in OCC:  # the hidden joints noised as above, the visible ones clean, at time 0
            h = hidden[o]
            x_clean = torch.where(h[None, :, None, None], xt, x0)
            t_clean = torch.where(h[None], t[:, None], torch.zeros(()))
            c = joint_loss(new, x_clean, t_clean, target)[:, h].sum(1)
            row.append((float(a[:, h].sum(1).mean()), float(b[:, h].sum(1).mean()), float(c.mean())))
        out["clean"][level] = dict(zip(OCC, row))
        clean_rows.append(row)
    print("\n## The same loss on the hidden joints of an occlusion: all joints noised (fact_RDW / time per joint) and "
          "the visible joints clean (time per joint)\n")
    print("| t | " + " | ".join(OCC) + " |\n|---|" + "---|" * len(OCC))
    for level, row in zip(LEVELS, clean_rows):
        print(f"| {level} | " + " | ".join(f"{a:.3f} / {b:.3f} / {c:.3f}" for a, b, c in row) + " |")
    return out


@torch.no_grad()
def path_gain(model, x0: torch.Tensor, visible: torch.Tensor, times: torch.Tensor, seed: int = 0) -> torch.Tensor:
    """Per pose [N] (float64, nats): 1/2 sum over the steps and the hidden joints of
    (|kernel|^2 - |score - kernel|^2) (s_j before - s_j after), the joints noised to the geometric mean of the two
    Brownian times of the step (one draw per pose and step) and the visible joints clean."""
    generator = torch.Generator().manual_seed(seed)
    n, joints = x0.shape[:2]
    s = model.s(times)  # [steps + 1, J]
    total, x0 = torch.zeros(n, dtype=torch.float64), x0.double()
    for before, after in zip(s[:-1], s[1:]):
        moving = ~visible & (before > after)
        if not bool(moving.any()):
            continue
        level = torch.where(before > after, (before * after).sqrt(), before)  # [J]
        draw = torch.where(visible, level[~visible].max(), level)  # any valid level for the visible joints: dropped
        omega = model.angles.sample(draw.expand(n, joints).contiguous(), generator) * ~visible
        axis = igso3.random_axes((n, joints), generator)
        kernel = torch.where(~visible[None, :, None], igso3.d_log_density(omega, draw)[..., None] * axis, 0.0)
        t = torch.where(visible, 0.0, model.t_of_s(level)).float()
        xt = exp_frame(x0, omega[..., None] * axis).float()
        score = model.score(xt.to(model.device), t.expand(n, joints).to(model.device)).cpu().double()
        gain = (kernel ** 2).sum(-1) - ((score - kernel) ** 2).sum(-1)  # [N, J]
        total += 0.5 * (gain[:, moving] * (before - after)[moving]).sum(1)
    return total


def bound_part(new, names, poses: int) -> dict:
    x0 = valid_poses()[:poses][:, KEEP]
    names = [name for name in names if SETTINGS[name].get("clean") and SETTINGS[name].get("resample", 1) == 1]
    gains = {name: [] for name in names}
    for occlusion in OCC:
        visible = torch.tensor([j not in OCCLUSIONS[occlusion] for j in KEEP])
        for name in names:
            options = SETTINGS[name]
            if options.get("path") == "learned":
                times = new.schedule_times(options["steps"])
                times[:, visible] = 0.0
            else:
                times = staggered_times(new, options["steps"], options["schedule"], visible,
                                        options.get("order", "near"), options.get("lag", 0))
            gains[name].append(path_gain(new, x0, visible, times).numpy())
    n = len(x0)
    print(f"\n## Likelihood bound of the hidden joints along the path, as the gain over a zero score (nats; larger is "
          f"better): validation, {n} poses, one noise draw per pose and step\n")
    print("| path | " + " | ".join(OCC) + " | all |\n|---|" + "---|" * (len(OCC) + 1))
    for name in names:
        print(f"| {name} | " + " | ".join(f"{g.mean():.2f}" for g in gains[name]) + f" | {np.concatenate(gains[name]).mean():.2f} |")
    print(f"\nPaired against {names[0]} (nats, 95% bootstrap over the poses)\n")
    print("| path | " + " | ".join(OCC) + " | all |\n|---|" + "---|" * (len(OCC) + 1))
    for name in names[1:]:
        d = [a - b for a, b in zip(gains[name], gains[names[0]])]
        print(f"| {name} | " + " | ".join(interval(x) for x in d) + f" | {interval(np.concatenate(d))} |")
    return {name: dict(zip(OCC, (float(g.mean()) for g in gains[name]))) for name in names}


@torch.no_grad()
def schedule_part(models: dict, draws: int, chunk: int = 4096) -> dict:
    """models: {label: a model with a time_schedule}, the first the learned one."""
    learned = next(iter(models.values()))
    tau = torch.linspace(0, 1, 1001, dtype=torch.float64)[:, None].expand(-1, learned.num_joints)
    s = learned.noise_path(tau)[0].cpu()
    u = (s.log() - s[0].log()) / (s[-1].log() - s[0].log())  # [1001, J]: 0 at loss_t_min, 1 at t = 1
    lead = (u - tau).mean(0)
    names = [SMPL21[j] for j in KEEP]
    print("\n## The learned path: the position of log s of a joint between its ends (all joints together: tau), and "
          "its mean lead over tau (positive: decided later in the reverse pass)\n")
    print("| joint | tau 0.25 | tau 0.5 | tau 0.75 | mean lead |\n|---|---|---|---|---|")
    for j in torch.argsort(lead).tolist():
        print(f"| {names[j]} | {u[250, j]:.3f} | {u[500, j]:.3f} | {u[750, j]:.3f} | {lead[j]:+.3f} |")
    print(f"\nlogits: largest |value| {float(learned.schedule_logits.abs().max()):.3f}; mean lead between "
          f"{float(lead.min()):+.3f} and {float(lead.max()):+.3f}")

    poses = load_reference("valid", ROTATIONS, "posedflow")
    ends = torch.tensor([learned.loss_t_min, 1.0], dtype=torch.float64)
    nats = float(learned.s(ends).log().diff()) / 2  # the loss is the bound divided by this
    bounds = {}
    for label, model in models.items():
        mix, model.time_mix = model.time_mix, (1.0, 0.0, 0.0)  # every joint on the path, none clean
        total = torch.zeros(len(poses), dtype=torch.float64)
        for draw in range(draws):
            generator = torch.Generator().manual_seed(100 + draw)
            for start in range(0, len(poses), chunk):  # one stream of random numbers per draw, the same per model
                batch = poses[start:start + chunk].to(model.device)
                total[start:start + chunk] += model._schedule_loss(batch, generator, per_pose=True).cpu().double()
        model.time_mix = mix
        bounds[label] = (total / draws * nats).numpy()
    print(f"\n## Likelihood bound of the whole pose along the path of the model (nats, lower is better): validation, "
          f"{len(poses)} poses, {draws} noise draws per pose\n")
    print("| model | bound | paired against the first row |\n|---|---|---|")
    first = next(iter(bounds.values()))
    for label, b in bounds.items():
        print(f"| {label} | {b.mean():.2f} | {'' if b is first else interval(b - first)} |")
    return dict(lead=dict(zip(names, lead.tolist())), u_half=dict(zip(names, u[500].tolist())),
                bound={label: float(b.mean()) for label, b in bounds.items()})


def generation_part(responses: Path) -> None:
    def rows_of(path, cell):
        lines = Path(path).expanduser().read_text().splitlines() if Path(path).expanduser().is_file() else []
        rows = [json.loads(line) for line in lines if line.strip()]
        return [r for r in rows if r["cell"] == cell and r["part"] == "generation" and not r["smoke"]]

    rows = [("fact_RDW", r) for r in rows_of(BASE_RESPONSES, "fact_RDW")] + \
           [("time per joint", r) for r in rows_of(responses, "fact_RDW_jt")]
    print("\n## Generation (validation; the model's sampler: Euler-Maruyama, 100 uniform steps; 20 sets of 500 samples)\n")
    print("| model | seed | device | FID_val | FID own | APD | dNN | Wasserstein (deg) | recall (deg) | precision (deg) "
          "| log-likelihood (nats) |\n|---|---|---|---|---|---|---|---|---|---|---|")
    for name, r in rows:
        res, h = r["result"], r["result"]["harness"]
        ll = "-" if h["log_likelihood"] is None else f"{h['log_likelihood']:.2f}"
        print(f"| {name} | {r['seed']} | {r['device']} | " + " | ".join(
            f"{res[k]['mean']:.4f} +- {res[k]['ci95']:.4f}" for k in ("FID_val", "FID_own", "APD", "dNN"))
            + f" | {h['wasserstein_deg']:.2f} | {h['recall_deg']:.2f} | {h['precision_deg']:.2f} | {ll} |")
    if not rows_of(responses, "fact_RDW_jt"):
        print(f"\n(no row of the new model in {responses}: run scripts/evaluate_factorial.py first)")


def completion_part(new, names, out: Path, poses: int, batch: int) -> dict:
    gt = valid_poses()[:poses]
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
    for name in names:
        for occlusion in OCC:
            path = out / name / f"{occlusion}.pt"
            if path.is_file() and len(torch.load(path, weights_only=True)["pred"]) == len(gt):
                continue
            start = time.time()
            pred = run(new, gt, occlusion, 10, batch=batch, together=True, progress=False, prior=SETTINGS[name],
                       method="inpaint")
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"pred": pred.half(), "settings": json.dumps(SETTINGS[name] | {"poses": len(gt)})}, path)
            print(f"{name} / {occlusion}: {time.time() - start:.0f} s", flush=True)
        rows[f"time per joint, {name}"] = row(out / name)
    reference = "fact_RDW, DPS r 5 (cached row)"
    rows[reference] = row(CACHED)

    n = len(gt)
    print(f"\n## Completion: validation, {n} poses x {len(OCC)} occlusions, K = 10, 400 steps\n")
    print("| setting | MPVPE mean | best of 10 | APD | centre K | ES | rms centre | rms spread |\n|---|---|---|---|---|---|---|---|")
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
    for key, title in (("centre", "centre K"), ("mpvpe", "MPVPE mean"), ("apd", "APD (cm)")):
        print(f"\n{title} per occlusion: the level of {reference}, then the paired differences\n")
        print("| setting | " + " | ".join(OCC) + " |\n|---|" + "---|" * len(OCC))
        print(f"| {reference} | " + " | ".join(f"{rows[reference][key][i * n:(i + 1) * n].mean():.2f}"
                                               for i in range(len(OCC))) + " |")
        for name, v in rows.items():
            if name != reference:
                print(f"| {name} | " + " | ".join(interval((v[key] - rows[reference][key])[i * n:(i + 1) * n])
                                                  for i in range(len(OCC))) + " |")
    return {name: {k: float(v[k].mean()) for k in v} for name, v in rows.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--parts", nargs="+", choices=("loss", "generation", "completion", "bound", "schedule"),
                        default=["loss", "generation", "completion"])
    parser.add_argument("--run", default=NEW, help="the run of the model with a time per joint")
    parser.add_argument("--settings", default="clean_r1,dps_r5", help=f"of the completion part, among {', '.join(SETTINGS)}")
    parser.add_argument("--poses", type=int, default=1000)
    parser.add_argument("--batch", type=int, default=500)
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    parser.add_argument("--control", default=None, help="of the schedule part: the run with the path kept fixed")
    parser.add_argument("--draws", type=int, default=8, help="of the schedule part: noise draws per pose")
    parser.add_argument("--out", default=None, help="default: checks (the model of NEW) or checks_<config>, next to "
                                                    "the folder of the run")
    args = parser.parse_args()

    run_folder = Path(args.run).expanduser()
    config = run_folder.parent.name.removeprefix("rsgm_posedflow_").removesuffix("_s10")
    default = "checks" if run_folder == Path(NEW).expanduser() else f"checks_{config}"
    out = Path(args.out).expanduser() if args.out else run_folder.parents[1] / default
    out.mkdir(parents=True, exist_ok=True)
    new = load_model(Path(args.run).expanduser(), device=args.device, weights="weights_ema").eval()
    assert new.time_per_joint, f"{args.run} has no time per joint"
    summary = {}
    if "loss" in args.parts:
        base = load_model(Path(RUN).expanduser(), device=args.device, weights="weights_ema").eval()
        summary["loss"] = loss_part(base, new, args.device)
    if "generation" in args.parts:
        generation_part(Path(args.run).expanduser().parents[1] / "responses.jsonl")
    if "completion" in args.parts:
        summary["completion"] = completion_part(new, args.settings.split(","), out, args.poses, args.batch)
    if "bound" in args.parts:
        summary["bound"] = bound_part(new, args.settings.split(","), args.poses)
    if "schedule" in args.parts:
        models = {config: new}
        if args.control:
            control = Path(args.control).expanduser()
            models[control.parent.name.removeprefix("rsgm_posedflow_").removesuffix("_s10")] = load_model(
                control, device=args.device, weights="weights_ema").eval()
        summary["schedule"] = schedule_part(models, args.draws)
    name = "summary_" + "_".join(p for p in args.parts if p != "generation") + f"_{args.poses}.json"
    if summary:
        (out / name).write_text(json.dumps(summary, indent=1))
        print(f"\nwritten {out / name}")


if __name__ == "__main__":
    main()
