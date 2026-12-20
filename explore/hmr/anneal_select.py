"""Greedy selection and limb crossover in the anneal's search, against SMC weights, with the expert cascade kx123
(hp.hmr.anneal: select_top, select_every, crossover_every). Fixed on 2026-12-20, before any run:

    Choice, on the 66 choice images of the 3DPW validation set (every 5th) at seeds 0, 1, 2, all arms at t050 with
    kx123 (T 0.5, N 32 -> K 8, explore_until 0.5, sigma_y 0.1; the setting of trial 0 of anneal_study.py):
        smc          the control: SMC weights, lambda 1
        top8_r1      the 8 lowest F of the 32 kept (4 copies each) at every exploring step
        top8_r5      the same every 5th exploring step
        top2_r1      the 2 lowest (16 copies each) at every step
        top2_r5      the same every 5th step
        cross_r1     SMC with chain crossover at every exploring step
        cross_r5     SMC with chain crossover every 5th step
        ga_r5        top8_r5 with crossover at the same steps (a small genetic algorithm)
    The arm with the lowest PA-MPJPE of one fit (the mean over the 8 particles), averaged over the seeds, is chosen.
    If it is the control, nothing is confirmed.
    Check, on the other 264 images at seeds 0, 1, 2, the chosen arm against the control. It passes if its one fit is
    more than 1 mm lower at each seed and the 95% bootstrap interval of the paired difference over the images (each
    image: the mean of the seeds) lies below 0 (the rule of anneal_study.py --confirm). Karcher mean of the 8, MPJPE
    and minutes are recorded, not used to choose.
    No EHF test from this alone: a setting that passes is combined with the study's best before EHF.

    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTHONPATH=src python -u explore/hmr/anneal_select.py --device cuda:0
    PYTHONPATH=src python explore/hmr/anneal_select.py --summary
The results go to ~/data/experiments/hmr/select/ (arms.json, written after each arm: a rerun skips the arms in it;
confirm.pt), nothing is overwritten.
"""
import argparse
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "explore" / "hmr")]

from anneal_ehf import interval  # noqa: E402
from anneal_fit import VALID  # noqa: E402
from anneal_study import CURRENT, KX123, MARGIN, SEEDS, evaluate, settings_of  # noqa: E402
from hp.hmr.body import SMPLX  # noqa: E402
from hp.hmr.ehf import load_valid  # noqa: E402
from hp.models.io import load_model  # noqa: E402

OUT = Path("~/data/experiments/hmr/select").expanduser()
ARMS = {
    "smc": {},
    "top8_r1": dict(select_top=8, select_every=1),
    "top8_r5": dict(select_top=8, select_every=5),
    "top2_r1": dict(select_top=2, select_every=1),
    "top2_r5": dict(select_top=2, select_every=5),
    "cross_r1": dict(crossover_every=1),
    "cross_r5": dict(crossover_every=5),
    "ga_r5": dict(select_top=8, select_every=5, crossover_every=5),
}
KEYS = ("one", "karcher", "mpjpe")


def summary(out: Path):
    arms = json.loads((out / "arms.json").read_text())
    print(f"choice: 3DPW validation, {len(arms['smc']['images']) if 'smc' in arms else '?'} images, seeds 0-2, "
          "kx123 at t050; mm (PA-MPJPE unless named)\n")
    print(f"{'arm':10s} {'one fit':>8s} {'Karcher':>8s} {'MPJPE':>7s} {'min':>5s}   one fit - smc")
    for name, r in arms.items():
        diff = (interval(np.mean(r["one"], 0) - np.mean(arms["smc"]["one"], 0))
                if "smc" in arms and name != "smc" else "")
        print(f"{name:10s} {np.mean(r['one']):8.2f} {np.mean(r['karcher']):8.2f} {np.mean(r['mpjpe']):7.2f} "
              f"{r['minutes']:5.1f}   {diff}")
    confirm = out / "confirm.pt"
    if confirm.is_file():
        c = torch.load(confirm, weights_only=True)
        print(f"\ncheck: {c['arm']} against smc, other {len(c['images'])} images, seeds 0-2")
        for key in KEYS:
            print(f"  {key:8s} smc {c[f'smc_{key}'].mean(1).numpy().round(2)}  {c['arm']} "
                  f"{c[f'arm_{key}'].mean(1).numpy().round(2)}  difference "
                  f"{interval((c[f'arm_{key}'] - c[f'smc_{key}']).mean(0).numpy())}")
        print(f"  rule: {'passes' if c['passes'] else 'fails'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--summary", action="store_true")
    parser.add_argument("--out", default=str(OUT))
    parser.add_argument("--limit", type=int, help="first n images (smoke tests only)")
    parser.add_argument("--steps", type=int, help="anneal steps (smoke tests only)")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    out = Path(args.out).expanduser()
    if args.summary:
        return summary(out)
    out.mkdir(parents=True, exist_ok=True)
    data = load_valid(VALID)
    grid = set(range(0, len(data), 5))
    choice = [i for i in range(len(data)) if i in grid][:args.limit]
    check = [i for i in range(len(data)) if i not in grid][:args.limit]
    body = SMPLX(device=args.device)
    model = load_model(Path(KX123).expanduser(), device=args.device, weights="weights_ema")

    def settings(arm):
        chosen = settings_of({**CURRENT, **ARMS[arm]})
        return dataclasses.replace(chosen, steps=args.steps) if args.steps else chosen

    path = out / "arms.json"
    arms = json.loads(path.read_text()) if path.is_file() else {}
    for arm in ARMS:
        if arm in arms:
            print(f"skip {arm} (in {path})", flush=True)
            continue
        r = evaluate(model, body, data, choice, settings(arm), args.device, SEEDS)
        arms[arm] = {"images": choice, "seeds": list(SEEDS), "minutes": r["minutes"], **{k: r[k].tolist() for k in KEYS}}
        path.write_text(json.dumps(arms))
        print(f"{arm}: one fit {r['one'].mean():.2f}, Karcher {r['karcher'].mean():.2f}, MPJPE {r['mpjpe'].mean():.2f}"
              f" mm, {r['minutes']:.1f} min", flush=True)
    best = min(arms, key=lambda a: np.mean(arms[a]["one"]))
    print(f"chosen on the {len(choice)} images: {best}", flush=True)
    if best == "smc":
        print("the control is best: nothing to check")
        return summary(out)
    confirm = out / "confirm.pt"
    if confirm.exists():
        raise SystemExit(f"exists: {confirm}")
    rows = {"smc": evaluate(model, body, data, check, settings("smc"), args.device, SEEDS),
            "arm": evaluate(model, body, data, check, settings(best), args.device, SEEDS)}
    diff = rows["arm"]["one"] - rows["smc"]["one"]  # [seeds, N]
    draws = np.random.default_rng(0).integers(0, diff.shape[1], (10000, diff.shape[1]))
    high = np.percentile(diff.mean(0)[draws].mean(1), 97.5)
    passes = bool((diff.mean(1) < -MARGIN).all() and high < 0)
    torch.save({"images": check, "seeds": list(SEEDS), "arm": best, "params": ARMS[best], "passes": passes,
                "minutes": {row: v["minutes"] for row, v in rows.items()},
                **{f"{row}_{key}": torch.from_numpy(v[key]) for row, v in rows.items() for key in KEYS}}, confirm)
    summary(out)


if __name__ == "__main__":
    main()
