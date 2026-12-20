"""EDM2's training for RSGM (Karras et al. 2024): magnitude-preserving network (every row of weights on a sphere),
Adam (0.9, 0.99) without weight decay or clipping, inverse square root decay of the lr, post-hoc EMA. VALIDATION only.

Phase 1, training and choice (2026-12-20). Runs under ~/data/experiments/edm2 (configs of
scripts/train_rsgm_posedflow.py, 30k steps x 4096, PoseD-Flow's c10):
  fact_RDW_phema s10        fact_RDW as it is (AdamW, step decay, clipping, EMA 0.999) plus post-hoc EMA snapshots:
                            separates what the post-hoc EMA alone gives
  edm2_RDW_lr{3e-3,1e-2,3e-2,1e-1} s10   the full recipe at four learning rates (1e-1 added after 3e-2, the edge
                            of the first grid, came out best)
After each: scripts/reconstruct_phema.py --stds STDS --valid: the denoising loss of the reconstructed EMAs, of the
run's own EMA and of the raw weights on PoseD-Flow's validation poses, with common random numbers.
Choice, written before the runs: the lr of E is the one whose best reconstructed EMA has the lowest validation loss;
sigma_rel is the one with the lowest loss in that run.

Phase 2, E in the expert cascade. From 2026-12-20 the cascade kx123 (s10 above t 0.06, three experts fine-tuned from
s10 below, edges 0.006 / 0.02 / 0.06) is the model every change is compared with. Folders under edm2/:
  E             the chosen post-hoc EMA of the chosen run (seed 10), with chosen.json
  composites/Ebase_kx123   kx123 with its base replaced by E, its experts unchanged                 pair s10
  composites/Ebase_g3s11   the same for g3_1024x2_d01_s11, kx123's recipe with experts of seed 11 pair s11
  composites/Ecasc_s10     E and three experts fine-tuned from E as kx123's were from s10, on kx123's bands and
                           edges (configs edm2_E<lr>_kx_e<i>, runs under edm2/experts)              pair s10
  composites/Ecasc_s11     the same with experts of seed 11 on the bands and edges of g3_1024x2_d01_s11
                           (edm2_E<lr>_g3_<i>)                                                      pair s11
Each is measured against the control of its pair, kx123 (s10) or g3_1024x2_d01_s11 (s11):
  - Completion on V4 (1000 poses, K = 10), inpainting t14 and t91r5. S is the change beyond s10's V4 front at the
    same APD, the mean of its mean and best-of-10 parts (rule B of scripts/expert_grid.py), new minus control.
  - Denoising, Ecasc only: 200 validation chunks, 40 and 100 mm, the tuned settings of s10, filter sigma 2. Those
    settings use t in [0.023, 0.06], where only the third expert answers, so an Ebase composite denoises exactly as
    its control.
Rule, written before the runs (the user's choice of the milder rule of phase 2 over a gate of 1.0 mm at both
settings), for Ebase and Ecasc each on its own:
  - adopted if, in both pairs, S is lower by more than 0.5 mm at t14 and not higher by more than 0.25 mm at t91r5;
  - or, for Ecasc, if denoising is better by more than 0.3 mm MPJPE or 0.5 mm MPVPE at a noise level in both pairs.
Adopted means one test row is proposed. Otherwise E stays out of the cascade, and the result is reported as
measured. V4 resolves cascades only to about 1 mm (on 2026-12-16 a gate of 1 mm at one setting let a loser through),
so a pass by S alone is a weak signal.

    python explore/evaluation/rsgm_optimizers/edm2.py choose                  # the table of phase 1
    python explore/evaluation/rsgm_optimizers/edm2.py chain --part 0 --device cuda:0   # workstation, GPU a
    python explore/evaluation/rsgm_optimizers/edm2.py chain --part 1 --device cuda:0   # workstation, GPU b
    python explore/evaluation/rsgm_optimizers/edm2.py chain --part 2 --device cuda:0   # phase 3, seed 10
    python explore/evaluation/rsgm_optimizers/edm2.py chain --part 3 --device cuda:0   # phase 3, seed 11
    python explore/evaluation/rsgm_optimizers/edm2.py summary                 # on the Mac, after copying
Part 0: the lr 1e-1 run and its reconstruction, E, Ebase_kx123, the experts of seed 10, Ecasc_s10, their V4 and the
denoising of pair s10. Part 1: the denoising of g3_1024x2_d01_s11, then (once E is there) Ebase_g3s11, the experts of
seed 11, Ecasc_s11, their V4 and the denoising of pair s11. Every step is skipped when its output is there.

Phase 3, a lower lr for the experts. Ecasc lost to its controls by 1.3-1.4 mm in S, and every expert of phase 2 got
worse on its own band while it trained (validation loss up 0.5-1.0% from step 1k to 10k, training loss down). Ecasc_lo
repeats Ecasc with the experts fine-tuned at a tenth of the lr (configs edm2_E<lr>lo_*). Part 2: experts of seed 10,
Ecasc_lo_s10 and its V4; part 3: the same for seed 11. No denoising (only the third expert answers there, and Ecasc was
level with its controls). Rule as for Ebase (S at both seeds); the user decides after looking at every protocol.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "explore/noise_expert"))

EXP = Path("~/data/experiments").expanduser()
EDM2 = EXP / "edm2"
E_DIR, COMPOSITES, EXPERTS = EDM2 / "E", EDM2 / "composites", EDM2 / "experts"
STDS = (0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.1, 0.13, 0.16, 0.2)
RUNS = ["fact_RDW_phema", "edm2_RDW_lr3e-3", "edm2_RDW_lr1e-2", "edm2_RDW_lr3e-2", "edm2_RDW_lr1e-1"]
SETTINGS = ("t14", "t91r5")
CONTROLS = {10: ("kx123", EXP / "noise_expert/band/kx123"),
            11: ("g3_1024x2_d01_s11", EXP / "noise_expert/grid/composites/g3_1024x2_d01_s11")}
BANDS = {10: "kx_e", 11: "g3_"}  # the experts' bands of each pair, as its control's
DENOISING = EXP / "denoising" / "edm2"
CANDIDATES = {"Ebase": {10: "Ebase_kx123", 11: "Ebase_g3s11"}, "Ecasc": {10: "Ecasc_s10", 11: "Ecasc_s11"},
              "Ecasc_lo": {10: "Ecasc_lo_s10", 11: "Ecasc_lo_s11"}}


def run_dir(config, seed, root=EDM2):
    return root / f"rsgm_posedflow_{config}_s{seed}" / "run_0001"


def finished(run):
    status = run / "status.json"
    return status.is_file() and json.loads(status.read_text()).get("finished", False) and (run / "weights.pt").is_file()


def report(config, seed=10):
    path = run_dir(config, seed) / "phema_valid.json"
    return json.loads(path.read_text()) if path.exists() else None


def chosen_config():
    """The lr of E: the edm2 run of s10 whose best post-hoc EMA has the lowest validation loss."""
    best = {c: r["rows"][r["best"]]["loss"] for c in RUNS[1:] if (r := report(c)) is not None}
    return min(best, key=best.get)


def chosen_path(config=None):
    config = config or chosen_config()
    r = report(config)
    if r is None:
        raise SystemExit(f"no phema_valid.json for {config} s10")
    return run_dir(config, 10) / f"phema_{float(r['best'].split()[-1]):.3f}"


def wait_for(ready, minutes, what):
    deadline = time.time() + 60 * minutes
    while not ready():
        if time.time() > deadline:
            raise SystemExit(f"{what}: not there after {minutes} minutes")
        time.sleep(60)


def call(*args):
    print("$", " ".join(str(a) for a in args), flush=True)
    subprocess.run([sys.executable, "-u", *map(str, args)], check=True, cwd=ROOT)


# ---- phase 1 -------------------------------------------------------------------------------------------------------

def cmd_choose(args):
    print("Validation denoising loss, s10 (common random numbers; lower is better)\n")
    print("| run | raw weights | own EMA | best post-hoc EMA | its sigma_rel |")
    print("|---|---|---|---|---|")
    for config in RUNS:
        r = report(config)
        if r is None:
            print(f"| {config} | not there | | | |")
            continue
        rows, b = r["rows"], r["best"]
        print(f"| {config} | {rows['raw weights']['loss']:.4f} | {rows['ema (weights_ema)']['loss']:.4f} | "
              f"{rows[b]['loss']:.4f} | {b.split()[-1]} |")
    print(f"\nchosen E: {chosen_config()}, {chosen_path().name}")


def lr1e1(device):
    """The lr 1e-1 run of phase 1 and its reconstruction."""
    config = "edm2_RDW_lr1e-1"
    if not finished(run_dir(config, 10)):
        call(ROOT / "scripts/train_rsgm_posedflow.py", "--config", config, "--seeds", 10, "--run-root", EDM2,
             "--check", 0, "--device", device)
    if report(config) is None:
        call(ROOT / "scripts/reconstruct_phema.py", "--run", run_dir(config, 10), "--stds", *STDS, "--valid",
             "--device", device)


# ---- phase 2 -------------------------------------------------------------------------------------------------------

def base(wait):
    """edm2/E: a copy of the chosen post-hoc EMA, written once the choice is final (all edm2 runs reported)."""
    if (E_DIR / "chosen.json").exists():
        return json.loads((E_DIR / "chosen.json").read_text())
    wait_for(lambda: all(report(c) for c in RUNS[1:]) or (E_DIR / "chosen.json").exists(), wait, "the choice of E")
    if (E_DIR / "chosen.json").exists():  # written by the other part meanwhile
        return json.loads((E_DIR / "chosen.json").read_text())
    config, source = chosen_config(), chosen_path()
    tmp = EDM2 / f"E.tmp{os.getpid()}"
    shutil.copytree(source, tmp)
    chosen = dict(config=config, lr=config.split("lr")[-1], source=str(source), sigma_rel=float(source.name[6:]))
    (tmp / "chosen.json").write_text(json.dumps(chosen, indent=1))
    try:
        tmp.rename(E_DIR)
    except OSError:  # the other part was faster
        shutil.rmtree(tmp)
    return json.loads((E_DIR / "chosen.json").read_text())


def expert_configs(seed, tag=""):
    return [f"edm2_E{base(0)['lr']}{tag}_{BANDS[seed]}{i}" for i in (1, 2, 3)]


def expert_runs(seed, tag=""):
    return [run_dir(c, seed, EXPERTS) for c in expert_configs(seed, tag)]


def experts(seed, device, tag=""):
    configs = expert_configs(seed, tag)
    if not all(finished(r) for r in expert_runs(seed, tag)):
        call(ROOT / "scripts/train_rsgm_posedflow.py", "--config", *configs, "--seeds", seed, "--run-root", EXPERTS,
             "--check", 0, "--device", device)


def compose(name):
    from make_band_model import make_multi, make_with_base
    from hp.models.io import save_model

    folder = COMPOSITES / name
    if (folder / "weights_ema.pt").exists():
        return folder
    seed = 10 if name.endswith(("kx123", "s10")) else 11
    control = CONTROLS[seed][1]
    if name.startswith("Ebase"):
        model = make_with_base(control, E_DIR)
    else:
        edges = json.loads((control / "model.json").read_text())["build_args"]["edges"]
        model = make_multi(E_DIR, expert_runs(seed, "lo" if name.startswith("Ecasc_lo") else ""), edges)
    for w in ("weights", "weights_ema"):
        save_model(model, folder, weights=w)
    print(f"{name}: written to {folder}", flush=True)
    return folder


def label(name, setting):
    return f"edm2 {name} V4 {setting}"


def v4(names, device):
    import expert_grid as E

    for name in names:
        for setting in SETTINGS:
            E.evaluate_v4(label(name, setting), COMPOSITES / name, E.SETTINGS[setting], device)


def denoise(seed, device, with_new=True):
    control, path = CONTROLS[seed]
    models = [f"{control}={path}"]
    pairs = []
    if with_new:
        new = CANDIDATES["Ecasc"][seed]
        models.append(f"{new}={COMPOSITES / new}")
        pairs.append(f"{new}={control}")
    call(ROOT / "explore/evaluation/denoising_weights/models_tuned.py", "--models", *models, "--pairs", *pairs,
         "--out", DENOISING / f"s{seed}", "--device", device)


def cmd_chain(args):
    d = args.device
    if args.part == 0:
        lr1e1(d)
        print("E:", base(0), flush=True)
        compose("Ebase_kx123")
        experts(10, d)
        compose("Ecasc_s10")
        v4(["Ebase_kx123", "Ecasc_s10"], d)
        denoise(10, d)
    elif args.part in (2, 3):
        seed = 10 if args.part == 2 else 11
        experts(seed, d, "lo")
        compose(f"Ecasc_lo_s{seed}")
        v4([f"Ecasc_lo_s{seed}"], d)
    else:
        denoise(11, d, with_new=False)  # the control first, while part 0 trains
        print("E:", base(args.wait), flush=True)
        compose("Ebase_g3s11")
        experts(11, d)
        compose("Ecasc_s11")
        v4(["Ebase_g3s11", "Ecasc_s11"], d)
        denoise(11, d)
    print(f"edm2 phase 2 part {args.part} done", flush=True)


# ---- summary (on the Mac) ------------------------------------------------------------------------------------------

def interval(d, rng, n=2000):
    boot = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)]
    return "{:+.2f} [{:+.2f}, {:+.2f}]".format(d.mean(), *np.quantile(boot, [0.025, 0.975]))


def occlusion_mpvpe(row, occlusion):
    """MPVPE (mm) per pose and hypothesis of one occlusion of a V4 row."""
    import torch
    import expert_grid as E

    file = E.CACHE / E.v4_row(row) / f"{occlusion}_metrics.pt"
    return np.asarray(torch.load(file, weights_only=True)["plain"]["mpvpe"])


def cmd_summary(args):
    import expert_grid as E
    from front_gap import at, front, per_pose

    rng = np.random.default_rng(0)
    pp = lambda name: per_pose(E.v4_row(name))  # noqa: E731
    tags = {"fw14": "t14", "fb91": "t91r5"}
    points = [tuple(x.mean() for x in pp(f"s10 V4 {tags.get(p['tag'], p['tag'])}")) for p in E.front_points()]
    F, G = front(points, 0), front(points, 2)
    if (E_DIR / "chosen.json").exists():
        print("E:", json.loads((E_DIR / "chosen.json").read_text()), "\n")
    print("Completion, validation V4, 1000 poses, K = 10 (MPVPE mm, APD cm). S: new minus control beyond s10's V4\n"
          "front at the same APD, mean of the mean and best-of-10 parts (lower is better)\n")
    print("| variant | pair | setting | new: mean | best of 10 | APD | new - control: mean [95%] | best of 10 [95%] "
          "| APD | S |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    S = {}
    for variant, names in CANDIDATES.items():
        for seed, name in names.items():
            for setting in SETTINGS:
                new, old = label(name, setting), f"{CONTROLS[seed][0]} V4 {setting}"
                if not (E.complete(new) and E.complete(old)):
                    continue
                v, c = pp(new), pp(old)
                a0 = c[2].mean()
                dm, db, da = ((x - b).mean() for x, b in zip(v, c))
                s = S[variant, seed, setting] = ((dm - (at(F, a0 + da) - at(F, a0)))
                                                 + (db - (at(G, a0 + da) - at(G, a0)))) / 2
                print(f"| {variant} | s{seed} | {setting} | " + " | ".join(f"{x.mean():.2f}" for x in v) + " | "
                      + " | ".join([interval(v[0] - c[0], rng), interval(v[1] - c[1], rng), f"{da:+.2f}",
                                    f"{s:+.2f}"]) + " |")
    print("\nPer occlusion, new minus control, mean / best of 10 (mm)\n")
    print("| variant | pair | setting | " + " | ".join(E.OCCS) + " |")
    print("|---|---|---|" + "---|" * len(E.OCCS))
    for variant, names in CANDIDATES.items():
        for seed, name in names.items():
            for setting in SETTINGS:
                new, old = label(name, setting), f"{CONTROLS[seed][0]} V4 {setting}"
                if E.complete(new) and E.complete(old):
                    cells = []
                    for o in E.OCCS:
                        a, b = (occlusion_mpvpe(r, o) for r in (new, old))
                        cells.append(f"{(a.mean(1) - b.mean(1)).mean():+.2f} / {(a.min(1) - b.min(1)).mean():+.2f}")
                    print(f"| {variant} | s{seed} | {setting} | " + " | ".join(cells) + " |")
    print("\nExperts: validation loss on their own band, at 1k and 10k steps of fine-tuning\n")
    print("| expert | lr | 1k | 10k | change |")
    print("|---|---|---|---|---|")
    for seed in (10, 11):
        for tag in ("", "lo"):
            for config, run in zip(expert_configs(seed, tag), expert_runs(seed, tag)):
                file = run / "history.json"
                if file.exists():
                    h = json.loads(file.read_text())
                    v, lr = h["valid_loss"], "E's final / 20" if tag else "E's final / 2"
                    print(f"| {config} s{seed} | {lr} | {v[0]:.4f} | {v[-1]:.4f} | {100 * (v[-1] / v[0] - 1):+.2f}% |")
    D = {}
    print("\nDenoising, validation, 200 chunks, the tuned settings of s10, filter sigma 2 (MPJPE / MPVPE mm)\n")
    print("| pair | noise | new | control | new - control: MPJPE [95%] | MPVPE [95%] |")
    print("|---|---|---|---|---|---|")
    for seed in (10, 11):
        file = DENOISING / f"s{seed}" / "models_tuned.json"
        if not file.exists():
            continue
        for level, e in json.loads(file.read_text())["report"].items():
            for pair, p in e["paired"].items():
                new, old = pair.split(" - ")
                r = e["rows"]
                D[seed, level] = p
                print(f"| s{seed} | {level} | {r[new]['mpjpe']:.2f} / {r[new]['mpvpe']:.2f} | "
                      f"{r[old]['mpjpe']:.2f} / {r[old]['mpvpe']:.2f} | " + " | ".join(
                          f"{p[k]['mean']:+.2f} [{p[k]['lo']:+.2f}, {p[k]['hi']:+.2f}]" for k in ("mpjpe", "mpvpe"))
                      + " |")
    print()
    for variant in CANDIDATES:
        keys = [(variant, seed, s) for seed in (10, 11) for s in SETTINGS]
        if not all(k in S for k in keys):
            print(f"{variant}: incomplete")
            continue
        by_s = all(S[variant, seed, "t14"] < -0.5 and S[variant, seed, "t91r5"] <= 0.25 for seed in (10, 11))
        by_d = variant == "Ecasc" and any(
            all((seed, level) in D and (D[seed, level]["mpjpe"]["mean"] < -0.3 or D[seed, level]["mpvpe"]["mean"]
                                        < -0.5) for seed in (10, 11)) for level in ("40mm", "100mm"))
        print(f"{variant}: rule {'met' if by_s or by_d else 'not met'} (S {'met' if by_s else 'not met'}"
              + (f", denoising {'met' if by_d else 'not met'})" if variant == "Ecasc" else ")"))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["choose", "chain", "summary"])
    parser.add_argument("--part", type=int, choices=[0, 1, 2, 3], default=0)
    parser.add_argument("--wait", type=float, default=180.0, help="chain --part 1: minutes to wait for E")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    {"choose": cmd_choose, "chain": cmd_chain, "summary": cmd_summary}[args.command](args)


if __name__ == "__main__":
    main()
