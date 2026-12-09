"""The body-weighted loss on two models, through the validation of every protocol (docs/kinematic_loss_plan.md).

Families, each with the plain loss (the control) and the body-weighted one, seeds 10 and 11:
  cascade   three experts below t = 0.06 fine-tuned from s10, s10 above (g3_1024x2_d01, the grid's copy of kx123); the
            controls are the grid's composites on this host
  single    s10 fine-tuned on all t for the same 10k steps (ft_full), one network

    python scripts/body_loss.py train --device cuda:0                       # 10 trainings of about 1-2 minutes
    python scripts/body_loss.py run --family cascade --device cuda:0        # join, then the protocols
    python scripts/body_loss.py run --family single --device cuda:0
    python scripts/body_loss.py summary                                     # on the Mac, after copying back

Protocols, validation only, one ready setting each: generation (--like own, with the log-likelihood), denoising
(--like ours, 40 and 100 mm), completion on the 1000 V4 poses at t14 and t91r5. A result that is there is not computed
again. Runs, composites, generation and denoising: ~/data/experiments/body_loss; completion: the usual cache.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import expert_grid as E  # noqa: E402
from hp.models.band import log_bands  # noqa: E402

OUT = Path("~/data/experiments/body_loss").expanduser()
CASCADE = "g3_1024x2_d01"
SEEDS = (10, 11)
PAIRS = {"cascade": (CASCADE, f"{CASCADE}_body"), "single": ("ft_full", "ft_full_body")}  # control, body-weighted
EXPERTS = [f"g3_{i}_1024x2_d01_body" for i in (1, 2, 3)]


def run_folder(config: str, seed: int) -> Path:
    return OUT / f"rsgm_posedflow_{config}_s{seed}" / "run_0001"


def folder(name: str, seed: int) -> Path:
    """The model folder of a row."""
    if name == CASCADE:
        return E.GRID / "composites" / f"{name}_s{seed}"
    if name == f"{CASCADE}_body":
        return OUT / "composites" / f"{name}_s{seed}"
    return run_folder(name, seed)


def join(seed: int) -> None:
    from hp.models.io import save_model
    from make_band_model import make_multi

    out, runs = folder(f"{CASCADE}_body", seed), [run_folder(c, seed) for c in EXPERTS]
    missing = [str(r) for r in runs if not E.finished(r)]
    if missing:
        raise SystemExit(f"not trained: {missing}")
    if not (out / "weights_ema.pt").exists():
        model = make_multi(E.S10, runs, log_bands(3)[0])
        for w in ("weights", "weights_ema"):
            save_model(model, out, weights=w)


def cmd_train(args):
    subprocess.run([sys.executable, "-u", str(ROOT / "scripts/train_rsgm_posedflow.py"), "--config", *EXPERTS,
                    *PAIRS["single"], "--seeds", *map(str, SEEDS), "--run-root", str(OUT), "--device", args.device,
                    *args.extra], check=True, cwd=ROOT)


def evaluate(protocol: str, runs: dict, like: str, device: str, *extra: str) -> None:
    subprocess.run([sys.executable, "-u", str(ROOT / "scripts/evaluate.py"), protocol, "--run",
                    *(f"{label}={path}" for label, path in runs.items()), "--like", like, "--split", "valid",
                    "--out", str(OUT / protocol), "--device", device, *extra], check=True, cwd=ROOT)


def cmd_run(args):
    if args.family == "cascade":
        for seed in SEEDS:
            join(seed)
    names = PAIRS[args.family]
    runs = {f"{name}_s{seed}": folder(name, seed) for seed in SEEDS for name in names}
    missing = [str(p) for p in runs.values() if not (p / "weights_ema.pt").exists()]
    if missing:
        raise SystemExit(f"not on this host: {missing}")
    short = ({"s10": E.S10} if args.family == "cascade" else {}) | runs
    if "generation" in args.protocols:
        evaluate("generation", short, "own", args.device)
    if "denoising" in args.protocols:
        evaluate("denoising", short, "ours", args.device)
    if "completion" in args.protocols:
        for setting in ("t14", "t91r5"):
            for label, path in runs.items():
                if label.startswith(CASCADE) and "body" not in label:
                    continue  # the grid's V4 rows
                E.evaluate_v4(f"{label} V4 {setting}", path, E.SETTINGS[setting], args.device)


def interval(d, rng, n=2000):
    """Mean and 95% bootstrap interval of paired differences."""
    boot = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)]
    return "{:+.2f} [{:+.2f}, {:+.2f}]".format(d.mean(), *np.quantile(boot, [0.025, 0.975]))


def completion_summary(rng):
    sys.path.insert(0, str(ROOT / "explore/noise_expert"))
    from front_gap import at, front, per_pose

    def pp(row):
        return per_pose(E.v4_row(row))

    tags = {"fw14": "t14", "fb91": "t91r5"}
    points = [tuple(x.mean() for x in pp(f"s10 V4 {tags.get(p['tag'], p['tag'])}")) for p in E.front_points()]
    F, G = front(points, 0), front(points, 2)
    for setting in ("t14", "t91r5"):
        base = pp(f"s10 V4 {setting}")
        a0 = base[2].mean()

        def s_of(v):
            dm, db, da = ((x - b).mean() for x, b in zip(v, base))
            return ((dm - (at(F, a0 + da) - at(F, a0))) + (db - (at(G, a0 + da) - at(G, a0)))) / 2

        print(f"\nCompletion, validation V4, 1000 poses, {setting} (mm, cm; S against s10's V4 front, lower is "
              "better)\n")
        print("| model | mean | best of 10 | APD | S | mean, body - plain [95%] | best of 10, body - plain [95%] |")
        print("|---|---|---|---|---|---|---|")
        for label in ("s10", "kx123"):
            v = pp(f"{label} V4 {setting}")
            print(f"| {label} | " + " | ".join(f"{x.mean():.2f}" for x in v) + f" | {s_of(v):+.3f} | | |")
        for plain, body in PAIRS.values():
            for seed in SEEDS:
                rows = {n: pp(f"{n}_s{seed} V4 {setting}") for n in (plain, body)
                        if E.complete(f"{n}_s{seed} V4 {setting}")}
                for name, v in rows.items():
                    pair = " | "
                    if name == body and plain in rows:
                        pair = " | ".join(interval(v[i] - rows[plain][i], rng) for i in (0, 1))
                    print(f"| {name}_s{seed} | " + " | ".join(f"{x.mean():.2f}" for x in v)
                          + f" | {s_of(v):+.3f} | {pair} |")


def labels():
    return ["s10"] + [f"{name}_s{seed}" for pair in PAIRS.values() for seed in SEEDS for name in pair]


def denoising_summary(rng):
    from hp.evaluation.denoising import cache_path

    print("\nDenoising, validation, 100 sequences, SDS at the settings \"ours\" (MPJPE / MPVPE, mm)\n")
    print("| model | 40 mm | 100 mm | 40 mm MPJPE, body - plain [95%] | 100 mm MPJPE, body - plain [95%] |")
    print("|---|---|---|---|---|")
    seen = {}
    for label in labels():
        files = [cache_path(OUT / "denoising", label, "valid", s) for s in (0.04, 0.1)]
        if not all(f.exists() for f in files):
            continue
        m = [torch.load(f, weights_only=True, map_location="cpu")["metrics"] for f in files]
        seen[label] = [np.nanmean(x["mpjpe"].double().numpy().reshape(len(x["mpjpe"]), -1), axis=1) for x in m]
        plain = seen.get(label.replace("_body", "")) if "_body" in label else None
        pair = [interval(a - b, rng) for a, b in zip(seen[label], plain)] if plain else ["", ""]
        print(f"| {label} | " + " | ".join(
            f"{np.nanmean(x['mpjpe'].numpy()):.2f} / {np.nanmean(x['mpvpe'].numpy()):.2f}" for x in m)
            + f" | {pair[0]} | {pair[1]} |")


def generation_summary():
    file = OUT / "generation" / "valid" / "results.jsonl"
    if not file.exists():
        return
    rows = {r["label"]: r for r in map(json.loads, file.read_text().splitlines())}
    keys = {"FID_val": "FID val", "FID_own": "FID own", "APD": "APD", "dNN": "dNN", "wasserstein": "W",
            "recall": "recall", "precision": "precision", "log_likelihood": "log-lik."}
    print("\nGeneration, validation, 8601 poses, own sampler (APD cm, dNN rad, W / recall / precision deg per joint)\n")
    print("| model | " + " | ".join(keys.values()) + " |\n" + "|---" * (len(keys) + 1) + "|")
    for label in labels():
        if label in rows:
            print(f"| {label} | " + " | ".join(
                f"{rows[label].get(k, float('nan')):.{4 if k[:3] in ('FID', 'dNN') else 2}f}" for k in keys) + " |")


def cmd_summary(args):
    rng = np.random.default_rng(0)
    completion_summary(rng)
    generation_summary()
    denoising_summary(rng)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train", help="the experts and fine-tunings; what follows goes to train_rsgm_posedflow.py")
    t.add_argument("--device", default="cuda:0")
    r = sub.add_parser("run", help="the protocols on validation")
    r.add_argument("--family", choices=list(PAIRS), required=True)
    r.add_argument("--protocols", nargs="+", default=["generation", "denoising", "completion"],
                   choices=["generation", "denoising", "completion"])
    r.add_argument("--device", default="cuda:0")
    sub.add_parser("summary", help="the tables")
    args, extra = p.parse_known_args()
    if extra and args.cmd != "train":
        p.error(f"unknown arguments {extra}")
    args.extra = extra
    {"train": cmd_train, "run": cmd_run, "summary": cmd_summary}[args.cmd](args)


if __name__ == "__main__":
    main()
