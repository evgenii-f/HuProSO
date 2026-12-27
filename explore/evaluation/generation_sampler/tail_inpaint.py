"""Does a shift of the prior towards far poses, made by guidance, help the inpainting of rare poses? VALIDATION (V4).

tail_guidance.py: a classifier of the radius bin, used as guidance, sets the radial mass of the samples; the metrics
of generation are saturated and cannot show more. The report of 2026-11-22 trained with rarity weights (beta 3.3):
inpainting got 4.4 mm better on the rarest fifth of the validation poses and 6.2 mm worse on the commonest (other
models and the c10 validation). Here the prior is kx123 as it is, and the shift is made by the guidance, so the fit
of the model does not change: a cost on common poses can only come from the shift itself.

Rows (kx123; inpainting at t14, the point of its cached validation row kx123_V4_t14: edm schedule, 400 steps,
resample 15, guidance 0.0599, no replacement; the 1000 poses of the V4 validation, four occlusions, K = 4 hypotheses
with the seeds of the protocol, so the rows are paired by pose and by noise):
    control    no guidance; computed here, not read from the cache, so that the pairs share machine, code and seeds
    profile    the radial profile of the beta 3.3 weights, w_b = (mass of bin b under beta 3.3) / (training share):
               0.4807, 0.6901, 0.9591, 1.4266, 2.4523, 2.6964, 2.1859 (it halves the nearest quarter)
    far        the near bins untouched: 1 below the 90% edge of the radius, 3.0433 above: the mass that the far tenth
               has under beta 3.3 (25.5% instead of 10.1%)
The weights are relative to the model's own prior (the deficit of this sampler is not known, nothing is compensated).
Two settings of one model, announced to the user with their cost before the run; nothing is chosen between them.

Classifier: that of tail_guidance.py trained again for t down to eps = 2e-4, where the inpainting goes (the
generation sampler stopped at 0.0102). Its term is added to the score, and its Jacobian enters the gradient of the
guidance of rsgm_inpaint (the score is differentiated there).

Numbers: per pose the MPVPE of the hidden part (mm), mean over K and over the four occlusions; differences to the
control paired by pose, mean +- 1.96 standard errors over the poses (they are frames of recordings: the interval
ignores that). By fifth of the pose's own rarity (RMS angle per joint to the 5th nearest of every tenth c10 training
pose, as in the report of 2026-11-22) and by fifth of its own radius; per occlusion; best of K; APD. Added after
the run: the radius of the completions against that of the truth (does the guidance move it, was there a bias).

Rule, the one of the report of 2026-11-22, written 2026-12-27 before the run; per row against the control:
    the rarest fifth is lower by 2 mm or more, and the mean over all poses is not higher by more than 0.5 mm.
The commonest fifth and the fifths of the radius are reported and enter no rule. If no row meets the rule, the
guidance is not developed further (said to the user before the run).

    python explore/evaluation/generation_sampler/tail_inpaint.py classifier --device cuda:0
    python explore/evaluation/generation_sampler/tail_inpaint.py run --rows control profile --device cuda:0
    python explore/evaluation/generation_sampler/tail_inpaint.py summary
    python explore/evaluation/generation_sampler/tail_inpaint.py profile     # the weights of the rows, from beta 3.3
    bash explore/evaluation/generation_sampler/tail_inpaint.sh 0 1      # all of it on GPUs 0 and 1
Output: ~/data/experiments/generation_sampler/tail_inpaint/ (new): classifier.pt, classifier.json,
valid/<row>/<occlusion>.pt and <occlusion>_metrics.pt, summary.md.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import roma
import torch

from hp.data.amass_cfg import AmassJoints4Learning
from hp.evaluation import completion as C
from hp.evaluation import generation as G
from hp.evaluation import pareto as P

import tail_guidance as TG
from tail_mass import KX123, SHARES, Radius, log

BASE = Path("~/data/experiments").expanduser()
OUT = BASE / "generation_sampler" / "tail_inpaint"
CACHED = BASE / "completion/cache/valid/kx123_V4_t14"  # the row of scripts/evaluate.py at the same point, K = 10
ROTATIONS = "~/data/AMASS_rotations_v4"
C10_TRAIN = Path("~/data/AMASS_rotations_posedflow_c10/PoseDFlow_train.pt").expanduser()
PRIOR = {"schedule": "edm", "replace": False, "steps": 400, "guidance": 0.059887721615271915, "resample": 15}
T_LO = 2e-4  # eps of the model: the last time of the inpainting
LEVELS = (0.0002, 0.001, 0.005, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0)
GAIN, COST = -2.0, 0.5
# the mass of the radius bins under weights_b3.3.pt over their training shares (Mac, 2026-12-27; 25.47% above the
# 90% edge against 10.10%, 3.0433 times the weight of the near bins)
ROWS = {
    "control": None,
    "profile": (0.4807, 0.6901, 0.9591, 1.4266, 2.4523, 2.6964, 2.1859),
    "far": (1.0, 1.0, 1.0, 1.0, 3.0433, 3.0433, 3.0433),
}
CFG = {"poses": 1000, "k": 4}


def setup() -> None:
    """tail_guidance's classifier, in this folder and for the times of the inpainting."""
    TG.OUT, TG.T_LO, TG.LEVELS = OUT, T_LO, LEVELS


def cmd_classifier(args):
    setup()
    arena = G.Arena("valid", args.device)
    TG.train_classifier(arena, Radius(arena), args.device)


def cmd_run(args):
    setup()
    if not (OUT / "classifier.pt").exists():
        raise SystemExit("no classifier.pt: run `classifier` first (one process, before the rows)")
    arena = G.Arena("valid", args.device)
    radius = Radius(arena)
    net = TG.train_classifier(arena, radius, args.device)
    model = P.load_model(P.run_folder(KX123), device=args.device, weights="weights_ema").eval()
    gt = C.valid_poses(ROTATIONS, n=CFG["poses"], seed=0)
    body, cache = C.Body(), OUT / "valid"
    for row in args.rows:
        guidance = None if ROWS[row] is None else TG.Guidance(net, model, ROWS[row])
        for occlusion in C.OCCLUSIONS:
            path = C.cache_path(cache, row, occlusion)
            if path.is_file():
                pred = torch.load(path, weights_only=True)["pred"].float()
                log(f"{row} / {occlusion}: there")
            else:
                start = time.perf_counter()
                with TG.guided(model, guidance):
                    pred = C.run(model, gt, occlusion, CFG["k"], prior=dict(PRIOR), method="inpaint")
                settings = {"run": str(P.run_folder(KX123)), "weights": "weights_ema", "prior": PRIOR,
                            "bin_weights": ROWS[row], "poses": len(gt), "rotations": ROTATIONS, "k": CFG["k"]}
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix(".tmp")
                torch.save({"pred": pred.half(), "settings": json.dumps(settings)}, tmp)
                tmp.replace(path)
                pred = pred.half().float()  # as it is read back
                log(f"{row} / {occlusion}: {(time.perf_counter() - start) / 60:.1f} min")
            plain, _ = C.cached_metrics(cache, row, occlusion, pred, gt, body)
            log(f"{row} / {occlusion}: MPVPE {plain['mpvpe'].mean():.2f} mm, APD {plain['apd'].mean():.2f} cm")


def cmd_profile(args):
    """The numbers behind ROWS: the mass of the radius bins under the beta 3.3 weights of the 2026-11-22 report
    (~/data/experiments/data_weighting/weights_b3.3.pt, in the order of the training poses)."""
    arena = G.Arena("valid", "cpu")
    radius = Radius(arena)
    w = torch.load(BASE / "data_weighting/weights_b3.3.pt", weights_only=True).double()
    rare = torch.load(BASE / "data_weighting/rarity.pt", weights_only=True).double()
    bins = radius.bins(arena.train)
    mass = torch.zeros(len(SHARES), dtype=torch.float64).index_add_(0, bins, w / w.sum())
    share = bins.bincount(minlength=len(SHARES)).double() / len(bins)
    far, near = mass[4:].sum() / share[4:].sum(), mass[:4].sum() / share[:4].sum()
    print("mass of the bins under beta 3.3 over their training shares:", [round(v, 4) for v in (mass / share).tolist()])
    print(f"above the 90% edge: {mass[4:].sum():.4f} of the mass, {share[4:].sum():.4f} of the poses; the weight of "
          f"the far bins over that of the near ones {far / near:.4f}")
    ranks = torch.stack([v.argsort().argsort().double() for v in (rare[::20], radius(arena.train[::20]))])
    print(f"Spearman of rarity and radius, every 20th training pose: {torch.corrcoef(ranks)[0, 1]:.2f}")


def rarity_of(x: torch.Tensor) -> np.ndarray:
    """RMS angle (deg) per joint of the poses x [N, 19, 3, 3] to the 5th nearest of every tenth c10 training pose
    (rarity_of and reference of explore/evaluation/data_weighting/hard_poses.py)."""
    q = torch.as_tensor(torch.load(C10_TRAIN, weights_only=True))[::10]
    ref = roma.unitquat_to_rotmat(q[:, [j.value for j in AmassJoints4Learning]].double()).float().reshape(len(q), -1)
    flat, joints, out = x.reshape(len(x), -1).float(), x.shape[1], []
    for part in flat.split(512):
        kth = (part @ ref.T).topk(5, 1).values[:, -1]
        chord2 = (6 * joints - 2 * kth).clamp_min(0) / joints
        out.append(torch.acos((1 - chord2 / 4).clamp(-1, 1)).rad2deg())
    return torch.cat(out).numpy()


def fifths(v: np.ndarray) -> np.ndarray:
    return np.searchsorted(np.quantile(v, [0.2, 0.4, 0.6, 0.8]), v)


def ci(x) -> str:
    x = np.asarray(x)
    return f"{x.mean():+.2f} ± {1.96 * x.std(ddof=1) / np.sqrt(len(x)):.2f}"


def cmd_summary(args):
    cache, occlusions = OUT / "valid", list(C.OCCLUSIONS)
    rows = [r for r in ROWS
            if all(C.cache_path(cache, r, o).with_name(f"{o}_metrics.pt").is_file() for o in occlusions)]
    if "control" not in rows:
        raise SystemExit("the control is not complete")
    m = {r: {o: torch.load(C.cache_path(cache, r, o).with_name(f"{o}_metrics.pt"), weights_only=True)["plain"]
             for o in occlusions} for r in rows}
    mean = {r: np.mean([m[r][o]["mpvpe"].numpy().mean(1) for o in occlusions], 0) for r in rows}  # [N]
    best = {r: np.mean([m[r][o]["mpvpe"].numpy().min(1) for o in occlusions], 0) for r in rows}
    apd = {r: np.mean([m[r][o]["apd"].numpy() for o in occlusions], 0) for r in rows}
    gt = C.valid_poses(ROTATIONS, n=CFG["poses"], seed=0)[:, list(C.KEEP)]
    rare = rarity_of(gt)
    radius = Radius(G.Arena("valid", "cpu"))
    far = radius(gt).numpy()
    shift = {}  # radius of the completions minus that of the truth, [N]
    for r in rows:
        preds = [torch.load(C.cache_path(cache, r, o), weights_only=True)["pred"].float()[:, :, list(C.KEEP)]
                 for o in occlusions]
        shift[r] = np.mean([radius(p.flatten(0, 1)).reshape(p.shape[:2]).mean(1).numpy() for p in preds], 0) - far
    lines = []

    def say(text=""):
        lines.append(text)

    say(f"Validation V4, {len(gt)} poses, kx123, inpainting at t14, K = {CFG['k']}; MPVPE of the hidden part in mm, "
        f"mean over K and the four occlusions; differences paired by pose, ± 1.96 standard errors.\n")
    say(f"Own rarity: median {np.median(rare):.1f} deg; own radius: median {np.median(far):.1f} cm; Spearman of the "
        f"two {np.corrcoef(np.argsort(np.argsort(rare)), np.argsort(np.argsort(far)))[0, 1]:.2f}.\n")
    for title, q in (("own rarity (common → rare)", fifths(rare)), ("own radius (near → far)", fifths(far))):
        say(f"## By fifth of the {title}\n")
        say("| row | 1 | 2 | 3 | 4 | 5 | all |")
        say("|---|---|---|---|---|---|---|")
        base = mean["control"]
        say("| control | " + " | ".join(f"{base[q == k].mean():.1f}" for k in range(5)) + f" | {base.mean():.1f} |")
        for r in rows[1:]:
            d = mean[r] - base
            say(f"| {r} − control | " + " | ".join(ci(d[q == k]) for k in range(5)) + f" | {ci(d)} |")
        say()
    say("## Per occlusion, best of K and APD (all poses)\n")
    say("| row | " + " | ".join(occlusions) + " | best of K | APD, cm |")
    say("|---|" + "---|" * (len(occlusions) + 2))
    per = {r: {o: m[r][o]["mpvpe"].numpy().mean(1) for o in occlusions} for r in rows}
    say("| control | " + " | ".join(f"{per['control'][o].mean():.1f}" for o in occlusions)
        + f" | {best['control'].mean():.1f} | {apd['control'].mean():.2f} |")
    for r in rows[1:]:
        say(f"| {r} − control | " + " | ".join(ci(per[r][o] - per["control"][o]) for o in occlusions)
            + f" | {ci(best[r] - best['control'])} | {ci(apd[r] - apd['control'])} |")
    if all((CACHED / f"{o}_metrics.pt").is_file() for o in occlusions):
        old = {o: torch.load(CACHED / f"{o}_metrics.pt", weights_only=True)["plain"]["mpvpe"].numpy()
               for o in occlusions}
        n = len(gt)
        say("\nThe control against the cached row kx123_V4_t14 (its first hypotheses, the same seeds): "
            + ", ".join(f"{o} {per['control'][o].mean():.2f} / {old[o][:n, :CFG['k']].mean():.2f}" for o in occlusions)
            + f" mm; all K = {old[occlusions[0]].shape[1]} of the cache: "
            + ", ".join(f"{old[o][:n].mean():.2f}" for o in occlusions) + ".")
    say("\n## Radius of the completions minus that of the truth, cm, by fifth of the own radius (near → far)\n")
    say("| row | 1 | 2 | 3 | 4 | 5 | all |")
    say("|---|---|---|---|---|---|---|")
    q = fifths(far)
    say("| radius of the truth | " + " | ".join(f"{far[q == k].mean():.2f}" for k in range(5))
        + f" | {far.mean():.2f} |")
    say("| control − truth | " + " | ".join(ci(shift["control"][q == k]) for k in range(5))
        + f" | {ci(shift['control'])} |")
    for r in rows[1:]:
        d = shift[r] - shift["control"]
        say(f"| {r} − control | " + " | ".join(ci(d[q == k]) for k in range(5)) + f" | {ci(d)} |")
    say("\n## Rule\n")
    q = fifths(rare)
    for r in rows[1:]:
        d = mean[r] - mean["control"]
        gain, cost = d[q == 4].mean(), d.mean()
        say(f"- {r}: the rarest fifth {ci(d[q == 4])} mm (needs {GAIN} or lower), all poses {ci(d)} mm (at most "
            f"+{COST}), the commonest fifth {ci(d[q == 0])} mm. "
            f"{'Met' if gain <= GAIN and cost <= COST else 'Not met'}.")
    missing = [r for r in ROWS if r not in rows]
    if missing:
        say(f"\nNot complete: {', '.join(missing)}.")
    text = "\n".join(lines)
    (OUT / "summary.md").write_text(text + "\n")
    print(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["classifier", "run", "summary", "profile"])
    parser.add_argument("--rows", nargs="+", choices=list(ROWS), default=list(ROWS))
    parser.add_argument("--device", default="mps")
    parser.add_argument("--smoke", action="store_true", help="20 poses, K = 2, 20 steps, folder tail_inpaint_smoke")
    args = parser.parse_args()
    if args.smoke:
        global OUT
        OUT = BASE / "generation_sampler" / "tail_inpaint_smoke"
        PRIOR["steps"] = 20
        CFG.update({"poses": 20, "k": 2})
        TG.CFG.update({"steps": 300, "batch": 1024, "hold": 4000})
    {"classifier": cmd_classifier, "run": cmd_run, "summary": cmd_summary, "profile": cmd_profile}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
