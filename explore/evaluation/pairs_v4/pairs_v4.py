"""The joint pairs (inputs "local+pairs", l = 1) checked again on the validation we trust now. VALIDATION only.

The pairs were closed on 2026-11-25 (architecture report, sections 20 and 22) on PoseD-Flow's validation poses, 87%
HDM05, which later turned out to miss or invert gains the test shows (docs/noise_expert_plan.md, V4 calibration).
Here the same eight-cell models at beta 0 go through V4 and the other protocols at their current settings:

  control s10 / s11   factorial/rsgm_posedflow_fact_RDW_s{10,11}   (s10 is the RSGM row of the paper)
  pairs s10 / s11     pairs/rsgm_posedflow_fact_RDW_s{10,11}

  completion, V4, 1000 poses, K = 10   inpainting at t14 and t91r5 (rule B's points of s10's V4 front; s10's own rows
                                       are in the cache already) and D-Flow at t53 (all four models)
  denoising                            explore/evaluation/denoising_weights/pairs.py, branch
                                       experimental/riemannian-sds-denoise (the tuned settings live there)
  mesh recovery, 3DPW, 330 images      scripts/evaluate_hmr.py on feature/hmr, SDS trial 35 and the tuned D-Flow,
                                       seeds 0-2 (the commands are in the chain of the report; read here by summary)

Rules, written before any run (pairs minus the control of the same seed; both seeds must agree):
  inpainting   S (against s10's V4 front, as rule B) lower by more than 0.5 mm at t14, and not higher by more than
               0.25 mm at t91r5. 0.5 is twice the seed spread of plain fine-tunes in the body-loss runs (0.25).
  D-Flow       mean MPVPE lower by more than 1.0 mm, APD not lower by more than 0.2 cm.
  denoising    MPJPE lower by more than 0.3 mm or MPVPE by more than 0.5 mm at a noise level.
  HMR          PA-MPJPE (mean over seeds 0-2) lower by more than 1.0 mm, for SDS or for D-Flow.
V4 sees about 60-70% of the test's differences and does not separate effects of about 1 mm (2026-12-16); a change of
the size of November's (0.3-0.65 mm) reads as "not separable", not as "no effect".
Generation is not run again: its validation and these models are the ones of section 22.

    python explore/evaluation/pairs_v4/pairs_v4.py run --device cuda:0       # completion on V4 (about 3 h)
    python explore/evaluation/pairs_v4/pairs_v4.py summary                   # on the Mac, after copying back
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "explore/noise_expert"))

import expert_grid as E  # noqa: E402

EXP = Path("~/data/experiments").expanduser()
SEEDS = (10, 11)
MODELS = {f"{kind}_s{seed}": EXP / folder / f"rsgm_posedflow_fact_RDW_s{seed}" / "run_0001"
          for kind, folder in (("control", "factorial"), ("pairs", "pairs")) for seed in SEEDS}
DFLOW = "RDW b0 factorial/rsgm_posedflow_fact_RDW_s10, rsgm_dflow_mean_apd_rdw_b0 t53"
HMR = EXP / "hmr" / "valid3dpw"
DENOISING = EXP / "denoising" / "pairs_recheck" / "pairs.json"


def row(label: str, setting: str) -> str:
    """The cache label; control s10 at the inpainting points is the grid's row "s10"."""
    if label == "control_s10" and setting in E.SETTINGS:
        return f"s10 V4 {setting}"
    return f"pairs_recheck {label} V4 {setting}"


def cmd_run(args):
    missing = [str(p) for p in MODELS.values() if not (p / "weights_ema.pt").exists()]
    if missing:
        raise SystemExit(f"not on this host: {missing}")
    for setting in args.settings:
        for label, path in MODELS.items():
            name = row(label, setting)
            if setting in E.SETTINGS:
                if label == "control_s10":
                    print(f"{name}: in the cache of the Mac, skipped", flush=True)
                    continue
                E.evaluate_v4(name, path, E.SETTINGS[setting], args.device)
            elif E.complete(name):
                print(f"{name}: there", flush=True)
            else:
                subprocess.run([sys.executable, "-u", str(ROOT / "scripts/evaluate.py"), "completion", "--run",
                                f"{name}={path}", "--like", DFLOW, "--split", "valid", "--rotations", E.V4,
                                "--device", args.device], check=True, cwd=ROOT)


def interval(d, rng, n=2000):
    boot = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)]
    return "{:+.2f} [{:+.2f}, {:+.2f}]".format(d.mean(), *np.quantile(boot, [0.025, 0.975]))


def completion_summary(rng):
    from front_gap import at, front, per_pose

    def pp(name):
        return per_pose(E.v4_row(name))

    tags = {"fw14": "t14", "fb91": "t91r5"}
    points = [tuple(x.mean() for x in pp(f"s10 V4 {tags.get(p['tag'], p['tag'])}")) for p in E.front_points()]
    F, G = front(points, 0), front(points, 2)
    for setting in ("t14", "t91r5", "t53"):
        rows = {label: pp(row(label, setting)) for label in MODELS if E.complete(row(label, setting))}
        if not rows:
            continue
        print(f"\nCompletion, validation V4, 1000 poses, K = 10, {setting} (MPVPE mm, APD cm"
              + ("; S against s10's V4 front, lower is better)" if setting in E.SETTINGS else ")") + "\n")
        print("| model | mean | best of 10 | APD | S | pairs - control: mean [95%] | best of 10 [95%] | APD |")
        print("|---|---|---|---|---|---|---|---|")
        base = pp(f"s10 V4 {setting}") if setting in E.SETTINGS else None
        for label, v in rows.items():
            s = ""
            if base is not None:
                a0 = base[2].mean()
                dm, db, da = ((x - b).mean() for x, b in zip(v, base))
                s = f"{((dm - (at(F, a0 + da) - at(F, a0))) + (db - (at(G, a0 + da) - at(G, a0)))) / 2:+.3f}"
            control = rows.get(label.replace("pairs", "control")) if label.startswith("pairs") else None
            pair = " | | "
            if control is not None:
                pair = " | ".join([interval(v[0] - control[0], rng), interval(v[1] - control[1], rng),
                                   f"{(v[2] - control[2]).mean():+.2f}"])
            print(f"| {label} | " + " | ".join(f"{x.mean():.2f}" for x in v) + f" | {s} | {pair} |")


def denoising_summary():
    if not DENOISING.exists():
        return
    report = json.loads(DENOISING.read_text())["report"]
    print("\nDenoising, validation, 200 chunks, the tuned settings of s10 (MPJPE / MPVPE mm)\n")
    print("| noise | " + " | ".join(MODELS) + " | pairs - control s10 | pairs - control s11 |")
    print("|---" * (len(MODELS) + 3) + "|")
    for level, e in report.items():
        cells = [f"{e['rows'][m]['mpjpe']:.2f} / {e['rows'][m]['mpvpe']:.2f}" for m in MODELS]
        pairs = [" / ".join(f"{e['paired'][s][k]['mean']:+.2f}" for k in ("mpjpe", "mpvpe")) for s in ("s10", "s11")]
        print(f"| {level} | " + " | ".join(cells + pairs) + " |")


def hmr_summary(rng):
    print("\nMesh recovery, 3DPW validation, 330 images, seeds 0-2 (PA-MPJPE mm)\n")
    print("| procedure | model | mean over seeds | pairs - control, paired over images [95%] |")
    print("|---|---|---|---|")
    for proc in ("sds", "dflow"):
        per = {}
        for label in MODELS:
            file = HMR / f"v3_pairs_{proc}_{label}.json"
            if file.exists():
                seeds = json.loads(file.read_text())["seeds"].values()
                per[label] = np.mean([s["per_image"]["pa_mpjpe"] for s in seeds], axis=0)
        for label, v in per.items():
            control = per.get(label.replace("pairs", "control")) if label.startswith("pairs") else None
            pair = interval(v - control, rng) if control is not None else ""
            print(f"| {proc} | {label} | {v.mean():.2f} | {pair} |")


def cmd_summary(args):
    rng = np.random.default_rng(0)
    completion_summary(rng)
    denoising_summary()
    hmr_summary(rng)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="completion on V4")
    r.add_argument("--settings", nargs="+", default=["t14", "t91r5", "t53"], choices=["t14", "t91r5", "t53"])
    r.add_argument("--device", default="cuda:0")
    sub.add_parser("summary", help="the tables")
    args = p.parse_args()
    {"run": cmd_run, "summary": cmd_summary}[args.cmd](args)


if __name__ == "__main__":
    main()
