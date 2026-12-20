"""L-BFGS on SO(3)^J for RSGM's D-Flow (hp.models.dflow.lbfgs_dflow) against Adam, completion on V4. VALIDATION only.

The rows of Adam are the controls of the pairs re-check (explore/evaluation/pairs_v4/pairs_v4.py, branch
experimental/pairs-v4): fact_RDW s10 and s11 at D-Flow t53 (study rsgm_dflow_mean_apd_rdw_b0, trial 53: lr 0.0882,
running weight 0.00197, 200 steps, Heun with 25 EDM steps), V4, 1000 poses, K = 10, cache labels
"pairs_recheck control_s1{0,1} V4 t53". The L-BFGS rows change only the optimizer (--set optimizer=lbfgs): the same
starts, the same 200 passes through the ODE (each with its backward pass), lr the size of the first step (rms per
coordinate, that of Adam's first step), memory 10, Armijo backtracking per pose. On 16 PoseD-Flow validation poses
(Mac) it reached a lower objective than Adam at the same passes: 0.026 against 0.032 rad of visible error at 200
passes, 0.066 against 0.084 at 50.

Rule, written before the run (as for D-Flow in the pairs re-check), L-BFGS minus Adam of the same seed, both seeds
must agree: mean MPVPE lower by more than 1.0 mm and APD not lower by more than 0.2 cm. Then L-BFGS becomes the
optimizer of RSGM's D-Flow rows (a test row of it is a separate decision). Otherwise Adam stays; a lower mean with
lower APD is reported as a move along the front, not a gain.

    python explore/evaluation/rsgm_optimizers/lbfgs_dflow.py run --device cuda:0      # about 1 h per seed
    python explore/evaluation/rsgm_optimizers/lbfgs_dflow.py summary                  # on the Mac, after copying
"""
import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "explore/noise_expert"))
import expert_grid as E  # noqa: E402

EXP = Path("~/data/experiments").expanduser()
SEEDS = (10, 11)
DFLOW = "RDW b0 factorial/rsgm_posedflow_fact_RDW_s10, rsgm_dflow_mean_apd_rdw_b0 t53"


def model(seed):
    return EXP / "factorial" / f"rsgm_posedflow_fact_RDW_s{seed}" / "run_0001"


def label(seed, optimizer):
    return f"pairs_recheck control_s{seed} V4 t53" if optimizer == "adam" else f"rsgm_optim lbfgs s{seed} V4 t53"


def cmd_run(args):
    for seed in args.seeds:
        name = label(seed, "lbfgs")
        if E.complete(name):
            print(f"{name}: there", flush=True)
            continue
        subprocess.run([sys.executable, "-u", str(ROOT / "scripts/evaluate.py"), "completion", "--run",
                        f"{name}={model(seed)}", "--like", DFLOW, "--set", "optimizer=lbfgs", "--split", "valid",
                        "--rotations", E.V4, "--device", args.device], check=True, cwd=ROOT)


def interval(d, rng, n=2000):
    boot = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)]
    return "{:+.2f} [{:+.2f}, {:+.2f}]".format(d.mean(), *np.quantile(boot, [0.025, 0.975]))


def cmd_summary(args):
    from front_gap import per_pose

    rng = np.random.default_rng(0)
    print("Completion, validation V4, 1000 poses, K = 10, D-Flow t53 (MPVPE mm, APD cm)\n")
    print("| seed | optimizer | mean | best of 10 | APD | L-BFGS - Adam: mean [95%] | best of 10 [95%] | APD |")
    print("|---|---|---|---|---|---|---|---|")
    passed = []
    for seed in args.seeds:
        rows = {o: per_pose(E.v4_row(label(seed, o))) for o in ("adam", "lbfgs") if E.complete(label(seed, o))}
        for o, v in rows.items():
            pair = " | | "
            if o == "lbfgs" and "adam" in rows:
                a = rows["adam"]
                pair = " | ".join([interval(v[0] - a[0], rng), interval(v[1] - a[1], rng),
                                   f"{(v[2] - a[2]).mean():+.2f}"])
                passed.append((v[0] - a[0]).mean() < -1.0 and (v[2] - a[2]).mean() >= -0.2)
            print(f"| s{seed} | {o} | " + " | ".join(f"{x.mean():.2f}" for x in v) + f" | {pair} |")
    if len(passed) == len(args.seeds):
        print(f"\nrule (mean < -1.0 mm and APD >= -0.2 cm in every seed): {'PASSED' if all(passed) else 'not passed'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["run", "summary"])
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    {"run": cmd_run, "summary": cmd_summary}[args.command](args)


if __name__ == "__main__":
    main()
