"""Is an earlier checkpoint of the base RSGM 1536x6, chosen by validation loss, better than its final weights inside
the cascade kx123_b1536? VALIDATION only, one setting (no grid, no training).

Why: in the Joint FM + score run the EMA at 20k beat the one at 30k on validation, and the samples of the cascades
sit nearer to the training poses than validation poses do (docs/experiments/2026-12-26_tail_mass.md on
experimental/tail-guidance). The validation loss of the EMA of 1536x6 (rsgm_posedflow_s10, no dropout) has its
minimum at 20k (5.861) and rises to 5.900 at 30k, right after the step of the learning rate at 21k. s10 (kx123's base,
dropout 0.1) has its minimum at 27k, 0.002 below 30k, so it is not checked. The experts E1-E3 have their lowest
validation loss at their first point (1k of 10k steps) and rise to the end; the rule below would choose (almost) no
fine-tuning for them, which completion contradicts, so they are not part of this check.

Rows (own sampler, 100 steps, EMA weights):
    kx123_b1536        the cascade as it is: kx123's experts over 1536x6 at 30k (the final weights); the control
    kx123_b1536_c20k   the same experts over 1536x6 at checkpoint_020000 (rebase_cascade.py; `build`)

Rule, written 2026-12-29 before any run, agreed with the user:
    Choice.      The kept checkpoint with the lowest validation loss of the EMA weights: 20k (`losses` prints it).
    Generation.  c20k is better if FID_val is lower by more than 0.0025 or Wasserstein lower by more than 0.10 deg;
                 also better (a move towards real poses) if at once the share above the 99% edge of the training
                 radius rises with disjoint Wilson intervals, APD rises by more than 0.17 cm (its interval), and W is
                 not worse by more than 0.10 deg. Worse if FID_val is higher by more than 0.0025 or W by more than 0.10.
    Completion.  V4 (1000 poses, K = 10), t14 and t91r5 (expert_grid.py's recipe): h = (d mean + d best of 10) / 2,
                 paired over the poses; better or worse at a point if |h| > 1 mm.
    Decision.    c20k is accepted if at least one procedure is better and none worse. Then the test once, after the
                 user's yes. Otherwise the final weights stay. dNN, far recall, FID of 50k and log-likelihood are
                 reported and choose nothing.
What it cannot show: FID_val is saturated (the control 0.0328, real training poses 0.0339), so a gain must show in
APD, the mass above the edges and W; V4 resolves about 1 mm; one training seed.

Samples: one pool of 100k per row, drawn with seed 14 (the seed of the pool kx123_b1536 sde100 of tail_mass.py,
which is reused as the control), so both rows start from the same noise. Slices: generation 0-10k, harness 10-30k,
far recall 40-100k, mass all 100k, FID of 50k 0-50k.

    python explore/evaluation/generation_sampler/early_checkpoint.py losses
    python explore/evaluation/generation_sampler/early_checkpoint.py build             # Mac, and on the server
    python explore/evaluation/generation_sampler/early_checkpoint.py run --device mps  # Mac, about 20 min
    python explore/evaluation/generation_sampler/early_checkpoint.py v4 --device cuda:0  # server, about 40 min
    python explore/evaluation/generation_sampler/early_checkpoint.py summary
Outputs (new): ~/data/experiments/noise_expert/band/kx123_b1536_c20k; ~/data/experiments/early_checkpoint/
(pools/, valid/<row>/<stage>.json, mass.json, far.json, fid50k.json, summary.md); completion rows
completion/cache/valid/kx123_b1536_c20k_V4_{t14,t91r5}. A finished step is skipped on a restart.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(ROOT / "explore/noise_expert")]

import tail_mass as T  # noqa: E402
from hp.evaluation import generation as G  # noqa: E402
from hp.evaluation import pareto as P  # noqa: E402
from hp.evaluation.neighbours import nearest_distances  # noqa: E402
from hp.evaluation.posedflow_protocol import fid  # noqa: E402

EXP = Path("~/data/experiments").expanduser()
OUT = EXP / "early_checkpoint"
BASE_RUN = EXP / "rsgm_posedflow_s10/run_0001"
CASCADE = EXP / "noise_expert/band/kx123"
CONTROL = EXP / "noise_expert/band/kx123_b1536"
C20K = EXP / "noise_expert/band/kx123_b1536_c20k"
ROWS = {"kx123_b1536": CONTROL, "kx123_b1536_c20k": C20K}
SEED, N, BATCH = 14, 100_000, 2000
SLICES = {"generation": (0, 10_000), "harness": (10_000, 30_000), "far": (40_000, 100_000)}
FID_BAND, W_BAND, APD_BAND, H_BAND = 0.0025, 0.10, 0.17, 1.0
V4 = "~/data/AMASS_rotations_v4"
POINT = "RDW b0 factorial/rsgm_posedflow_fact_RDW_s10, rsgm_inpaint_mean_apd_rdw_b0_wide t14"
SETTINGS = {"t14": [], "t91r5": ["--set", "resample=5", "guidance=0.03330060246460422"]}  # = expert_grid.py
OCCS = ("left_leg", "legs", "arms", "trunk")
CACHE = EXP / "completion/cache"


def log(*args):
    print(time.strftime("%H:%M:%S"), *args, flush=True)


def history(run: Path):
    h = json.loads((run / "history.json").read_text())
    return h["valid_iteration"], h["valid_loss"]


def cmd_losses(args):
    runs = {"1536x6 (kx123_b1536's base)": BASE_RUN,
            "s10 (kx123's base)": EXP / "factorial/rsgm_posedflow_fact_RDW_s10/run_0001",
            **{f"E{e}": EXP / f"noise_expert/rsgm_posedflow_kx_e{e}_s10/run_0001" for e in (1, 2, 3)}}
    for name, run in runs.items():
        if not (run / "history.json").is_file():
            print(f"{name}: no history.json in {run}")
            continue
        it, v = history(run)
        i = int(np.argmin(v))
        print(f"{name}: lowest validation loss {v[i]:.4f} at {it[i]}, final {v[-1]:.4f} at {it[-1]}")
        print("   " + " ".join(f"{a // 1000}k {b:.3f}" for a, b in zip(it, v)))
    kept = sorted(BASE_RUN.glob("checkpoint_*"))
    scores = {p.name: json.loads((p / "metric.json").read_text())["value"] for p in kept}
    best = min(scores, key=scores.get)
    print("\n1536x6, kept checkpoints: " + ", ".join(f"{k} {v:.4f}" for k, v in scores.items()))
    print(f"chosen by the rule: {best}")


def cmd_build(args):
    if C20K.exists():
        print(f"{C20K}: there")
        return
    from rebase_cascade import check, rebase
    from hp.models.io import save_model
    base = BASE_RUN / "checkpoint_020000"
    model = rebase(CASCADE, base)
    tmp = C20K.with_name(C20K.name + ".tmp")
    for name in ("weights", "weights_ema"):
        save_model(model, tmp, weights=name)
    os.replace(tmp, C20K)
    print(f"{C20K}: experts of {CASCADE}, base {base}")
    check(C20K, CASCADE, base)


def pool_path(name):
    return OUT / "pools" / f"{name}.npy"


@torch.no_grad()
def make_pool(name, device):
    path = pool_path(name)
    if path.exists():
        return
    if name == "kx123_b1536":  # the pool of tail_mass.py, same run, sampler, steps, seed and size
        old = T.pool_path("kx123_b1536 sde100")
        if old.exists() and T.POOLS["kx123_b1536 sde100"] == (T.B1536, 1.0, 1.0, 100, N, SEED):
            path.parent.mkdir(parents=True, exist_ok=True)
            os.symlink(old, path)
            log(f"pool {name}: linked to {old}")
            return
    model = P.load_model(ROWS[name], device=device, weights="weights_ema").eval()
    model.sample_steps = 100
    torch.manual_seed(SEED)
    start, parts = time.perf_counter(), []
    for i in range(N // BATCH):
        parts.append(T.sample_lam(model, BATCH, 1.0, 1.0).float().cpu())
        if (i + 1) % 10 == 0:
            log(f"  {name}: {(i + 1) * BATCH}/{N} samples, {time.perf_counter() - start:.0f} s")
    x = torch.cat(parts).numpy()
    if not np.isfinite(x).all():
        raise ValueError(f"{name}: non-finite samples")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.npy")
    np.save(tmp, x)
    os.replace(tmp, path)


def identity(name):
    return {"kind": "pool", "run": str(ROWS[name]), "weights": "weights_ema", "steps": 100, "seed": SEED, "pool": N,
            "sampler": {"family": "lam", "above": 1.0, "below": 1.0}, "slices": SLICES}


def write_json(path, value):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=1))
    os.replace(tmp, path)


def cmd_run(args):
    for name in ROWS:
        log(f"pool {name}")
        make_pool(name, args.device)
    pools = {name: torch.from_numpy(np.load(pool_path(name))) for name in ROWS}
    arena = G.Arena("valid", args.device)
    radius, cache = T.Radius(arena), OUT / "valid"
    arena.real(cache, log=log)
    for name, pool in pools.items():
        lo, hi = SLICES["generation"]
        sets = pool[lo:hi]
        P.cached(name, "generation", {"model": identity(name), **arena.settings("generation")},
                 lambda: arena.protocol(lambda k: sets[k * P.SET_SIZE:(k + 1) * P.SET_SIZE]), cache=cache, log=log)

        def build(name=name):
            model = P.load_model(CONTROL, device="cpu", weights="weights_ema")
            it = iter(pools[name][slice(*SLICES["harness"])].split(BATCH))
            model.sample = lambda n, cond=None: next(it)
            return model
        G.run_stage(arena, name, "harness", build, identity(name), cache, log=log)
    if not (OUT / "mass.json").exists():
        mass = {"edges_cm": radius.edges.tolist(), "rows": {}}
        for name, poses in {"real train": radius.control, "real valid": arena.poses, **pools}.items():
            counts = radius.bins(poses).bincount(minlength=len(T.SHARES)).tolist()
            n, k95, k99 = len(poses), counts[5] + counts[6], counts[6]
            mass["rows"][name] = {"n": n, "counts": counts, "above95": k95 / n, "above95_ci": T.wilson(k95, n),
                                  "above99": k99 / n, "above99_ci": T.wilson(k99, n)}
            log(f"mass {name}: above 95% {k95 / n:.4f}, above 99% {k99 / n:.4f}")
        write_json(OUT / "mass.json", mass)
    if not (OUT / "far.json").exists():
        far = arena.poses[radius(arena.poses) > radius.edges[4]]
        out = {"queries": len(far), "candidates": 20_000, "rows": {}}
        for name, pool in pools.items():
            d = [np.rad2deg(nearest_distances(far, part, chunk=5000).numpy())
                 for part in pool[slice(*SLICES["far"])].split(20_000)]
            out["rows"][name] = {"by_pose_deg": np.mean(d, axis=0).tolist(), "by_set_deg": [float(v.mean()) for v in d]}
            log(f"far recall {name}: {np.mean(d):.3f} deg")
        write_json(OUT / "far.json", out)
    if not (OUT / "fid50k.json").exists():
        skeleton, mu, cov = arena.protocol.data()[:3]
        out = {name: fid(skeleton.joints(pool[:50_000]), mu, cov) for name, pool in pools.items()}
        log(f"FID_val 50k: {out}")
        write_json(OUT / "fid50k.json", out)
    cmd_summary(args)


def v4_label(name, point):
    return f"{name} V4 {point}"


def v4_folder(name, point):
    return CACHE / "valid" / v4_label(name, point).replace(" ", "_")


def cmd_v4(args):
    for point, extra in SETTINGS.items():
        label = v4_label("kx123_b1536_c20k", point)
        if all((v4_folder("kx123_b1536_c20k", point) / f"{o}_metrics.pt").exists() for o in OCCS):
            log(f"{label}: there")
            continue
        log(f"{label}: computing")
        subprocess.run([sys.executable, "-u", str(ROOT / "scripts/evaluate.py"), "completion", "--run",
                        f"{label}={C20K}", "--like", POINT, *extra, "--split", "valid", "--rotations", V4,
                        "--device", args.device], check=True, cwd=ROOT)


def cmd_summary(args):
    from front_gap import per_pose
    lines = []

    def say(text=""):
        print(text)
        lines.append(text)

    verdicts = {}
    say("All numbers VALIDATION. c20k = the same experts over 1536x6 at 20k; control = kx123_b1536 (30k).\n")
    cache = OUT / "valid"
    if all((cache / name / "generation.json").exists() for name in ROWS):
        rows = {name: T.stage_numbers(cache / name) for name in ROWS}
        real = T.stage_numbers(cache / "real_train_poses")
        mass = json.loads((OUT / "mass.json").read_text())["rows"]
        far = json.loads((OUT / "far.json").read_text())["rows"]
        big = json.loads((OUT / "fid50k.json").read_text())
        say("| row | FID_val | APD (cm) | dNN (rad) | W (deg) | precision | recall | above 95% | above 99% | "
            "far recall (deg) | FID_val 50k |")
        say("|---|---|---|---|---|---|---|---|---|---|---|")
        for name, r in {**rows, "real train poses": real}.items():
            m = mass.get(name if name != "real train poses" else "real train", {})
            cell = (lambda k: f"{m[k] * 100:.2f}% [{m[k + '_ci'][0] * 100:.2f}, {m[k + '_ci'][1] * 100:.2f}]"
                    if k + "_ci" in m else "")
            say(f"| {name} | {r['FID_val']:.4f} ± {r['FID_val_ci']:.4f} | {r['APD']:.2f} ± {r['APD_ci']:.2f} | "
                f"{r.get('dNN', float('nan')):.4f} | {r.get('wasserstein', float('nan')):.2f} | "
                f"{r.get('precision', float('nan')):.2f} | {r.get('recall', float('nan')):.2f} | {cell('above95')} | "
                f"{cell('above99')} | {np.mean(far[name]['by_pose_deg']) if name in far else float('nan'):.3f} | "
                f"{big.get(name, float('nan')):.4f} |")
        c, n = rows["kx123_b1536"], rows["kx123_b1536_c20k"]
        dfid, dw, dapd = n["FID_val"] - c["FID_val"], n["wasserstein"] - c["wasserstein"], n["APD"] - c["APD"]
        disjoint = mass["kx123_b1536_c20k"]["above99_ci"][0] > mass["kx123_b1536"]["above99_ci"][1]
        better = dfid < -FID_BAND or dw < -W_BAND or (disjoint and dapd > APD_BAND and dw <= W_BAND)
        worse = dfid > FID_BAND or dw > W_BAND
        verdicts["generation"] = "worse" if worse else "better" if better else "level"
        say(f"\nGeneration, c20k - control: FID_val {dfid:+.4f}, W {dw:+.2f} deg, APD {dapd:+.2f} cm, above 99% "
            f"intervals disjoint upwards: {disjoint} -> {verdicts['generation']}")
    say("\nCompletion V4 (1000 poses, K = 10; mean / best of 10 in mm, APD in cm; h paired over poses, bootstrap 95%)\n")
    say("| point | control | c20k | d mean | d best of 10 | h [95%] | verdict |")
    say("|---|---|---|---|---|---|---|")
    rng = np.random.default_rng(0)
    for point in SETTINGS:
        rows = [f"valid/{v4_label(name, point).replace(' ', '_')}" for name in ROWS]
        if not all((CACHE / r / f"{o}_metrics.pt").exists() for r in rows for o in OCCS):
            say(f"| {point} | not there | | | | | |")
            continue
        (cm, cb, ca), (nm, nb, na) = (per_pose(r) for r in rows)
        h = ((nm - cm) + (nb - cb)) / 2
        boot = [h[rng.integers(0, len(h), len(h))].mean() for _ in range(2000)]
        v = "better" if h.mean() < -H_BAND else "worse" if h.mean() > H_BAND else "level"
        verdicts[f"V4 {point}"] = v
        say(f"| {point} | {cm.mean():.2f} / {cb.mean():.2f} / {ca.mean():.2f} | {nm.mean():.2f} / {nb.mean():.2f} / "
            f"{na.mean():.2f} | {(nm - cm).mean():+.2f} | {(nb - cb).mean():+.2f} | {h.mean():+.2f} "
            f"[{np.quantile(boot, 0.025):+.2f}, {np.quantile(boot, 0.975):+.2f}] | {v} |")
    if len(verdicts) == 3:
        ok = "better" in verdicts.values() and "worse" not in verdicts.values()
        say(f"\nRule: {verdicts} -> c20k {'ACCEPTED (test once after the user yes)' if ok else 'not accepted'}")
    else:
        say(f"\nRule: incomplete, {verdicts}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["losses", "build", "run", "v4", "summary"])
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()
    {"losses": cmd_losses, "build": cmd_build, "run": cmd_run, "v4": cmd_v4, "summary": cmd_summary}[args.command](args)


if __name__ == "__main__":
    main()
