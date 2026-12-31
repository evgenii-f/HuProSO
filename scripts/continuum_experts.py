"""A continuum of experts (docs/noise_expert_plan.md, "A continuum of experts"; hp.models.continuum): s10 plus M offsets
of its parameters mixed smoothly in log t with a length l, trained on the times of kx123's experts, against kx123 on V4
at t14 (S against s10's V4 front, rule B's floor 0.087).

    # 1. train (configs ct1, ct16_l0.25, ct16_l0.5, ct16_l1.0 of scripts/train_rsgm_posedflow.py)
    python scripts/train_rsgm_posedflow.py --config ct1 ct16_l0.25 --seeds 10 --check 0 \\
        --run-root ~/data/experiments/noise_expert/continuum --device cuda:0
    # 2. V4 at t14 (1000 poses) of the trained rows
    python scripts/continuum_experts.py v4 --only ct1 ct16_l0.25 --device cuda:0
    # 3. on the Mac, after copying the caches back: the table and the rule
    python scripts/continuum_experts.py summary
    # 4. the test of the chosen row (t14, 5000 poses), once, if the rule says so
    python scripts/continuum_experts.py test --only ct16_l0.5 --device cuda:0

Post hoc ("A continuum from the trained experts" in the plan): the same weight mixing, but with offsets taken from
kx123's three trained experts (hp.models.continuum.from_cascade), no training; rows pc3_l0.5 and pc3_l1.0.

    python scripts/continuum_experts.py build                    # writes the two model folders (CPU, a minute)
    python scripts/continuum_experts.py v4 --only pc3_l0.5 pc3_l1.0 --device cuda:0

Joint against separate ("Trained jointly or apart" in the plan): the continuum of pc3 (M = 3, the same centres, the
step at 0.06) trained jointly as ct16 was, rows ct3_l0.5 and ct3_l1.0, compared with pc3 at the same length.

    python scripts/train_rsgm_posedflow.py --config ct3_l0.5 ct3_l1.0 --seeds 10 --check 0 \\
        --run-root ~/data/experiments/noise_expert/continuum --device cuda:0
    python scripts/continuum_experts.py v4 --only ct3_l0.5 ct3_l1.0 --device cuda:0
    python scripts/continuum_experts.py summary                  # on the Mac: adds their table and rule

Every command takes --runs (default ~/data/experiments/noise_expert/continuum: the trained rows and the post-hoc model
folders, as --run-root of the training) and --cache (default ~/data/experiments/completion/cache: the completion
results, written by scripts/evaluate.py --out and read by the summary).
"""
import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from expert_grid import POINT, V4 as V4_DATA, complete, evaluate_v4, use_folders, v4_fronts, v4_row  # noqa: E402
import expert_grid  # noqa: E402

RUNS = Path("~/data/experiments/noise_expert/continuum").expanduser()
STEP1 = ["ct1", "ct16_l0.25", "ct16_l0.5", "ct16_l1.0"]  # l infinite, then l = 0.25, 0.5, 1 in log t
STEP2 = ["ct32_l0.25", "ct32_l0.5", "ct32_l1.0"]  # the limit check: M = 32 at the chosen length only
POSTHOC = ["pc3_l0.5", "pc3_l1.0"]  # kx123's experts mixed in weights with these lengths, no training
JOINT3 = ["ct3_l0.5", "ct3_l1.0"]  # the same continuum (M = 3, kx123's centres, step at 0.06), trained jointly
KX123 = Path("~/data/experiments/noise_expert/band/kx123").expanduser()
FLOOR = 0.087  # rule B: |S(s10 seed) - S(s11 seed)| of the cascade recipe at t14


def run_of(config: str) -> Path:
    return RUNS / f"rsgm_posedflow_{config}_s10" / "run_0001"


def label(config: str) -> str:
    return f"{config} V4 t14"


def length_of(config: str) -> str:
    return "infinite (one offset)" if config == "ct1" else config.split("_l")[1]


def cmd_v4(args):
    for config in args.only or STEP1:
        run = run_of(config)
        if not (run / "weights_ema.pt").exists():
            print(f"{config}: no finished run at {run}, skipped", flush=True)
            continue
        evaluate_v4(label(config), run, [], args.device)


def cmd_build(args):
    """The post-hoc rows from kx123's experts, and a check that a short length gives kx123 back on V4 poses."""
    import torch
    from hp.evaluation.completion import KEEP
    from hp.models.continuum import from_cascade
    from hp.models.io import load_model, save_model
    import roma
    cascade = load_model(KX123, weights="weights_ema")
    q = torch.load(Path(V4_DATA).expanduser() / "PoseDFlow_valid.pt", weights_only=True)[:64]
    x = roma.unitquat_to_rotmat(q[:, 1:22].float())[:, KEEP]
    sharp = from_cascade(cascade, length=1e-3)
    with torch.no_grad():
        for t0 in (0.003, 0.0065, 0.015, 0.05, 0.1):
            t = torch.full((len(x),), t0)
            a, b = sharp.score(x, t), cascade.score(x, t)
            print(f"length 1e-3 against kx123 at t {t0}: max |difference| / max |score| "
                  f"{((a - b).abs().max() / b.abs().max()).item():.1e}", flush=True)
    for config in POSTHOC:
        model = from_cascade(cascade, length=float(config.split("_l")[1]))
        run = run_of(config)
        save_model(model, run, "weights")
        save_model(model, run, "weights_ema")
        print(f"{config}: written to {run} (centres {[round(c, 5) for c in model.centres.exp().tolist()]})",
              flush=True)


def cmd_test(args):
    for config in args.only:
        subprocess.run([sys.executable, "-u", str(ROOT / "scripts/evaluate.py"), "completion",
                        "--run", f"{config}_T_t14={run_of(config)}", "--like", POINT, "--split", "test",
                        "--together", "--batch", "250", "--device", args.device, "--out", str(expert_grid.CACHE)],
                       check=True, cwd=ROOT)


def cmd_summary(args):
    F, G = v4_fronts()
    sys.path.insert(0, str(ROOT / "explore/noise_expert"))
    from front_gap import at, per_pose

    base, kx = per_pose(v4_row("s10 V4 t14")), per_pose(v4_row("kx123 V4 t14"))
    a0, n = base[2].mean(), len(base[0])
    draws = np.random.default_rng(0).integers(0, n, (20000, n))

    def s_of(row):
        """S on all poses, and on every bootstrap draw (the same draws for every row)."""
        d = [v - b for v, b in zip(row, base)]

        def s(dm, db, da):
            return ((dm - (at(F, a0 + da) - at(F, a0))) + (db - (at(G, a0 + da) - at(G, a0)))) / 2

        return s(*(x.mean() for x in d)), s(*(x[draws].mean(1) for x in d))

    ref, ref_draws = s_of(kx)
    print(f"\nA continuum of experts on V4 at t14 (1000 poses; Δ against kx123, whose S is {ref:+.3f}; mm, cm; "
          f"paired 95% intervals; rule B's floor {FLOOR})\n")
    print("| row | M | length (log t) | Δ mean | Δ best10 | Δ APD | S | S − kx123 [95%] | against kx123 |")
    print("|---|---|---|---|---|---|---|---|---|")
    scores = {}
    for config in STEP1 + STEP2:
        if not complete(label(config)):
            if config in STEP1:
                print(f"| {config} | | {length_of(config)} | missing | | | | | |")
            continue
        row = per_pose(v4_row(label(config)))
        value, boot = s_of(row)
        lo, hi = np.quantile(boot - ref_draws, [0.025, 0.975])
        dm, db, da = ((x - y).mean() for x, y in zip(row, kx))
        gap = value - ref
        verdict = "better" if gap < -FLOOR else "worse" if gap > FLOOR else "level"
        scores[config] = value
        m = 1 if config == "ct1" else int(config[2:].split("_")[0])
        print(f"| {config} | {m} | {length_of(config)} | {dm:+.2f} | {db:+.2f} | {da:+.3f} | {value:+.3f} | "
              f"{gap:+.3f} [{lo:+.3f}, {hi:+.3f}] | {verdict} |")
    posthoc(s_of, ref, ref_draws, scores, per_pose)
    first = {c: s for c, s in scores.items() if c in STEP1}
    if len(first) < len(STEP1):
        print(f"\nRule: waits for all of step 1 ({len(first)} of {len(STEP1)} rows there).")
        return
    chosen = min(first, key=first.get)
    gap = first[chosen] - ref
    print(f"\nRule, step 1: the chosen row is {chosen} (S {first[chosen]:+.3f}); against kx123 {gap:+.3f}: "
          f"{'better' if gap < -FLOOR else 'worse' if gap > FLOOR else 'level'}.")
    if gap > FLOOR:
        print("Worse than kx123: no step 2 and no test.")
        return
    print(f"Test: {chosen} once on the test at t14 (5000 poses).")
    if chosen == "ct1":
        print("Step 2: none (one offset has no M).")
        return
    twin = chosen.replace("ct16", "ct32")
    if twin in scores:
        d = scores[twin] - first[chosen]
        print(f"Step 2: {twin} − {chosen} = {d:+.3f}: the limit in M is "
              f"{'reached at M = 16' if abs(d) <= FLOOR else 'not reached at M = 16'}.")
    else:
        print(f"Step 2: train and evaluate {twin}.")


def posthoc(s_of, ref, ref_draws, trained, per_pose):
    """The post-hoc rows: their S against kx123 (the rule) and against ct16 at the same length (descriptive)."""
    rows = {c: s_of(per_pose(v4_row(label(c)))) for c in POSTHOC if complete(label(c))}
    if not rows:
        return
    print("\nA continuum from kx123's trained experts (no training; weights mixed in log t; S − kx123 with paired "
          "95% intervals; ct16 at the same length for comparison)\n")
    print("| row | length (log t) | S | S − kx123 [95%] | against kx123 | S of ct16 at that length |")
    print("|---|---|---|---|---|---|")
    for config, (value, boot) in rows.items():
        lo, hi = np.quantile(boot - ref_draws, [0.025, 0.975])
        gap = value - ref
        verdict = "better" if gap < -FLOOR else "worse" if gap > FLOOR else "level"
        twin = trained.get("ct16_l" + config.split("_l")[1])
        print(f"| {config} | {config.split('_l')[1]} | {value:+.3f} | {gap:+.3f} [{lo:+.3f}, {hi:+.3f}] | {verdict} | "
              f"{'' if twin is None else f'{twin:+.3f}'} |")
    first = {c: v[0] - ref for c, v in rows.items() if c in POSTHOC[:2]}
    if len(first) == 2:
        if any(g < -FLOOR for g in first.values()):
            verdict = "a row better than kx123: smoothing helps with experts trained apart"
        elif all(abs(g) <= FLOOR for g in first.values()):
            verdict = "both level with kx123: ct16's loss comes from its training"
        else:
            verdict = "worse than kx123: smoothing costs even with experts trained apart"
        print(f"\nRule (post hoc, pc3_l0.5 and pc3_l1.0): {verdict}.")
    joint = {c: s_of(per_pose(v4_row(label(c)))) for c in JOINT3 if complete(label(c))}
    if not joint:
        return
    print("\nTrained jointly or apart: ct3 (M = 3, trained jointly) against pc3 (kx123's experts, mixed afterwards) at "
          "the same length (S, paired 95% intervals)\n")
    print("| length | S of ct3 | S of pc3 | ct3 − pc3 [95%] | against pc3 |")
    print("|---|---|---|---|---|")
    gaps = {}
    for c, (value, boot) in joint.items():
        twin = "pc3_l" + c.split("_l")[1]
        if twin not in rows:
            continue
        lo, hi = np.quantile(boot - rows[twin][1], [0.025, 0.975])
        gaps[c] = value - rows[twin][0]
        verdict = "better" if gaps[c] < -FLOOR else "worse" if gaps[c] > FLOOR else "level"
        print(f"| {c.split('_l')[1]} | {value:+.3f} | {rows[twin][0]:+.3f} | {gaps[c]:+.3f} [{lo:+.3f}, {hi:+.3f}] | "
              f"{verdict} |")
    if len(gaps) < len(JOINT3):
        print(f"\nRule (joint or apart): waits for both lengths ({len(gaps)} of {len(JOINT3)}).")
        return
    if all(g > FLOOR for g in gaps.values()):
        print("\nRule (joint or apart): ct3 worse than pc3 at both lengths: training the experts apart is better; the "
              "user's hypothesis holds.")
    elif all(abs(g) <= FLOOR for g in gaps.values()):
        print("\nRule (joint or apart): level at both lengths: how they are trained does not matter at M = 3; ct16's "
              "loss came from its 16 offsets.")
    elif all(g < -FLOOR for g in gaps.values()):
        print("\nRule (joint or apart): ct3 better than pc3 at both lengths: joint training is better at M = 3; ct16's "
              "loss came from its 16 offsets.")
    else:
        print("\nRule (joint or apart): the two lengths disagree: reported per length, no conclusion.")


def main():
    global RUNS
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--runs", default=str(RUNS), help="the folder of the rows (trained and post hoc)")
    common.add_argument("--cache", default=str(expert_grid.CACHE), help="the completion cache (written and read)")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("v4", parents=[common], help="V4 at t14 of the trained rows")
    v.add_argument("--only", nargs="+", default=None, choices=STEP1 + STEP2 + POSTHOC + JOINT3)
    v.add_argument("--device", default="cuda:0")
    sub.add_parser("summary", parents=[common], help="the table and the rule (on the Mac)")
    sub.add_parser("build", parents=[common], help="the post-hoc rows from kx123's experts (CPU)")
    t = sub.add_parser("test", parents=[common], help="the test row of the chosen setting (t14, 5000 poses)")
    t.add_argument("--only", nargs=1, required=True, choices=STEP1 + STEP2)
    t.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    RUNS = Path(args.runs).expanduser()
    use_folders(cache=args.cache)
    {"v4": cmd_v4, "summary": cmd_summary, "test": cmd_test, "build": cmd_build}[args.cmd](args)


if __name__ == "__main__":
    main()
