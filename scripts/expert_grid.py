"""The expert grid of docs/noise_expert_plan.md ("The expert grid"): experts of three sizes (512x2, 512x5, 1024x2,
each fine-tuned from the factorial run of its size), dropout 0 or 0.1, on k = 2, 3, 5, 7 log-spaced bands of
[0.002, 0.06], joined with s10 (fact_RDW s10) as the base: 24 composites, and the seed control (1024x2, k = 3, both
dropouts, seed 11). The configs of the experts are in scripts/train_rsgm_posedflow.py (g{k}_{i}_{size}_{d}).

    # 1. the experts of a shard (0 = ws1, which has the 512x5 init; 1 = ws2), then train them
    python scripts/expert_grid.py plan
    python scripts/train_rsgm_posedflow.py --config $(python scripts/expert_grid.py configs --shard 0) \\
        --seeds 10 --run-root ~/data/experiments/noise_expert/grid
    python scripts/train_rsgm_posedflow.py --config $(python scripts/expert_grid.py configs --shard 0 --control) \\
        --seeds 11 --run-root ~/data/experiments/noise_expert/grid
    # 2. join and evaluate (completion on the first 500 validation poses at t91r5, log-likelihood of 3000)
    python scripts/expert_grid.py run --shard 0 --device cuda:0
    # 3. on the Mac, after copying the caches back: the table and the rule (log-likelihood gate, then S)
    python scripts/expert_grid.py summary

V4 (docs/noise_expert_plan.md, "Validation for the grid"): the composites on all 1000 V4 poses at t91r5 and t14,
s10's front on V4 (the points of config/noise_expert/v4_front.json), then S against that front:

    python scripts/expert_grid.py v4 --shard 0 --settings t91r5 --device cuda:0   # composites of a shard
    python scripts/expert_grid.py front --device cuda:0                           # s10 at the front points
    python scripts/expert_grid.py summary-v4                                       # on the Mac

After the grid (docs/noise_expert_plan.md, "After the grid"): three more composites on V4 (width 2048, depth 3 at
width 2048, and kx123 with E3 used up to 0.1), and five grid composites on the test at t14 to check V4's ranking:

    python scripts/train_rsgm_posedflow.py --config $(python scripts/expert_grid.py extra-configs) \
        --seeds 10 --run-root ~/data/experiments/noise_expert/grid
    python scripts/train_rsgm_posedflow.py --config kx_e3w --seeds 10 --run-root ~/data/experiments/noise_expert
    python scripts/expert_grid.py extra --device cuda:0                            # join, V4 at t91r5 and t14
    python scripts/expert_grid.py test --only g3_1024x2_d01_s11 --device cuda:0  # test rows, t14, 5000 poses

The edges of kx123 (docs/noise_expert_plan.md, "The edges of kx123"): one edge moved at a time inside the experts'
training ranges, so nothing is trained; six composites made from band/kx123, on V4 at t91r5:

    python scripts/expert_grid.py edges --device cuda:0
    python scripts/expert_grid.py summary-edges                                    # on the Mac: the table and the rule

The experts of a composite train and are joined on one host: a shard holds whole composites, the 512x5 ones on
shard 0, the rest spread so that both shards train about as many experts. A composite is skipped when its result is there; one that lacks an expert is reported and skipped.
Every command takes --grid (default ~/data/experiments/noise_expert/grid: the experts, composites/, loglik/) and
--cache (default ~/data/experiments/completion/cache: the completion results, written by scripts/evaluate.py --out).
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

from hp.models.band import log_bands  # noqa: E402

GRID = Path("~/data/experiments/noise_expert/grid").expanduser()
CACHE = Path("~/data/experiments/completion/cache").expanduser()
VALID = f"valid_first{500}"  # where evaluate.py puts --poses 500
S10 = Path("~/data/experiments/factorial/rsgm_posedflow_fact_RDW_s10/run_0001").expanduser()
SIZES, DROPOUTS, KS = ("512x2", "512x5", "1024x2"), ("d0", "d01"), (2, 3, 5, 7)
CONTROL = [(3, "1024x2", "d0"), (3, "1024x2", "d01")]  # trained again with seed 11
POINT = "RDW b0 factorial/rsgm_posedflow_fact_RDW_s10, rsgm_inpaint_mean_apd_rdw_b0_wide t14"
T91R5 = ["resample=5", "guidance=0.03330060246460422"]
POSES, LL_POSES = 500, 3000
GATE = 1.0  # log-likelihood above s10 (nats per pose) to pass


def composites():
    """(name, k, size, dropout, seed) of every composite, the grid first."""
    out = [(f"g{k}_{size}_{d}_s10", k, size, d, 10) for k in KS for size in SIZES for d in DROPOUTS]
    return out + [(f"g{k}_{size}_{d}_s11", k, size, d, 11) for k, size, d in CONTROL]


def expert_run(k, i, size, d, seed) -> Path:
    return GRID / f"rsgm_posedflow_g{k}_{i}_{size}_{d}_s{seed}" / "run_0001"


def finished(run: Path) -> bool:
    status = run / "status.json"
    return status.is_file() and json.loads(status.read_text()).get("finished", False) and (run / "weights.pt").is_file()


def assign(n=2):
    """composite name -> shard: the 512x5 composites on shard 0, the rest to the shard with the fewest experts."""
    load, out = [0] * n, {}
    first = sorted(composites(), key=lambda c: (c[2] != "512x5", -c[1], c[0]))
    for name, k, size, d, seed in first:
        i = 0 if size == "512x5" else min(range(n), key=lambda j: load[j])
        out[name], load[i] = i, load[i] + k
    return out


def mine(shard):
    where = assign()
    return [c for c in composites() if shard is None or where[c[0]] == shard]


def label(name):
    return f"{name} G t91r5"


def row_of(name):
    return f"{VALID}/{label(name).replace(' ', '_')}"


def cmd_plan(args):
    where = assign()
    for j in (0, 1):
        cs = [c for c in composites() if where[c[0]] == j]
        print(f"shard {j}: {len(cs)} composites, {sum(c[1] for c in cs)} experts "
              f"({sum(c[1] for c in cs if c[4] == 11)} of them seed 11): {', '.join(c[0] for c in cs)}")


def cmd_configs(args):
    seed = 11 if args.control else 10
    print(" ".join(f"g{k}_{i}_{size}_{d}" for _, k, size, d, s in mine(args.shard) if s == seed
                   for i in range(1, k + 1)))


def valid_ll_poses():
    from hp.evaluation import pareto as P
    from hp.evaluation.data import load_reference

    poses = torch.as_tensor(load_reference("valid", P.ROTATIONS, "posedflow")).float()
    return poses[np.random.default_rng(0).choice(len(poses), LL_POSES, replace=False)]


def log_likelihood(path: Path, poses, device, batch=250):
    from hp.models.io import load_model

    model = load_model(path, device=device, weights="weights")
    with torch.no_grad():
        return torch.cat([model.log_prob(poses[i: i + batch].to(device)).float().cpu()
                          for i in range(0, len(poses), batch)])


def cmd_run(args):
    sys.path.insert(0, str(ROOT / "scripts"))
    from make_band_model import make_multi
    from hp.models.io import save_model

    (GRID / "composites").mkdir(parents=True, exist_ok=True)
    (GRID / "loglik").mkdir(parents=True, exist_ok=True)
    poses = valid_ll_poses()
    if not (GRID / "loglik" / "s10.pt").exists():
        torch.save(log_likelihood(S10, poses, args.device), GRID / "loglik" / "s10.pt")
    for name, k, size, d, seed in mine(args.shard):
        runs = [expert_run(k, i, size, d, seed) for i in range(1, k + 1)]
        missing = [r for r in runs if not finished(r)]
        if missing:
            print(f"{name}: skipped, missing {', '.join(str(m) for m in missing)}", flush=True)
            continue
        folder = GRID / "composites" / name
        if not (folder / "weights.pt").exists():
            model = make_multi(S10, runs, log_bands(k)[0])
            for w in ("weights", "weights_ema"):
                save_model(model, folder, weights=w)
        row = CACHE / row_of(name)
        if not all((row / f"{o}_metrics.pt").exists() for o in ("left_leg", "legs", "arms", "trunk")):
            subprocess.run([sys.executable, "-u", str(ROOT / "scripts/evaluate.py"), "completion",
                            "--run", f"{label(name)}={folder}", "--like", POINT, "--set", *T91R5,
                            "--split", "valid", "--poses", str(POSES), "--device", args.device, "--out", str(CACHE)],
                           check=True, cwd=ROOT)
        ll = GRID / "loglik" / f"{name}.pt"
        if not ll.exists():
            torch.save(log_likelihood(folder, poses, args.device), ll)
        print(f"{name}: done", flush=True)


def cmd_summary(args):
    sys.path.insert(0, str(ROOT / "explore/noise_expert"))
    from front_gap import ANCHOR, at, front, per_pose, trials

    tr = trials()
    F, G = front(tr.values(), 0), front(tr.values(), 2)
    a0 = tr[ANCHOR["t91r5"]][1]
    base = [x[:POSES] for x in per_pose("valid/s10_S1_t91r5")]
    ll0 = torch.load(GRID / "loglik" / "s10.pt", weights_only=True).double().numpy()
    rng = np.random.default_rng(0)
    rows = []
    for name, k, size, d, seed in composites():
        row = row_of(name)
        ll = GRID / "loglik" / f"{name}.pt"
        if not (CACHE / row).exists() or not ll.exists():
            continue
        diff = [x - b for x, b in zip(per_pose(row), base)]
        n = len(diff[0])

        def s_of(idx):
            dm, db, da = (x[idx].mean() for x in diff)
            return ((dm - (at(F, a0 + da) - at(F, a0))) + (db - (at(G, a0 + da) - at(G, a0)))) / 2

        boot = [s_of(rng.integers(0, n, n)) for _ in range(2000)]
        dll = torch.load(ll, weights_only=True).double().numpy() - ll0
        m, b, a = (x.mean() for x in per_pose(row))
        rows.append(dict(name=name, k=k, size=size, d=d, seed=seed, mean=m, best=b, apd=a, s=s_of(np.arange(n)),
                         lo=np.quantile(boot, 0.025), hi=np.quantile(boot, 0.975), dll=dll.mean(),
                         gate=bool(dll.mean() > GATE)))
    rows.sort(key=lambda r: (not r["gate"], r["s"]))
    ref = [x[:POSES] for x in per_pose("valid/kx123_S1_t91r5")]
    d = [x - b for x, b in zip(ref, base)]
    dm, db, da = (x.mean() for x in d)
    s_ref = ((dm - (at(F, a0 + da) - at(F, a0))) + (db - (at(G, a0 + da) - at(G, a0)))) / 2
    print(f"reference, composite 2 (kx123) on the same {POSES} poses: S {s_ref:+.2f} (rule 6: the winner must be lower)")
    print(f"validation: completion on {POSES} poses at t91r5 (mm, cm), S against s10's front; log-likelihood of "
          f"{LL_POSES} poses, Δ against s10 (gate: > {GATE}). Ranked: through the gate by S, then the rest.\n")
    print("| composite | k | size | dropout | seed | mean | best10 | APD | S [95%] | Δ log-lik | gate |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['name']} | {r['k']} | {r['size']} | {r['d']} | {r['seed']} | {r['mean']:.2f} | {r['best']:.2f} | "
              f"{r['apd']:.2f} | {r['s']:+.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}] | {r['dll']:+.2f} | "
              f"{'pass' if r['gate'] else 'fail'} |")
    out = GRID / "summary.jsonl"
    out.write_text("".join(json.dumps({k: (float(v) if isinstance(v, np.floating) else v) for k, v in r.items()})
                           + "\n" for r in rows))
    print(f"\n{len(rows)} composites; {out}")


V4 = "~/data/AMASS_rotations_v4"
FRONT = ROOT / "config/noise_expert/v4_front.json"
SETTINGS = {"t91r5": ["--set", *T91R5], "t14": []}  # both from POINT (wide t14); t91r5 = study rdw_b0 trial 91
KNOWN = [("s10", "t91r5"), ("ft_t0.03", "t91r5"), ("kx12", "t91r5"), ("kx123", "t91r5"), ("kx123b", "t91r5"),
         ("kx1234", "t91r5"), ("kxp", "t91r5"), ("s10", "t14"), ("ft_t0.03", "t14"), ("kx123", "t14")]
OCCS = ("left_leg", "legs", "arms", "trunk")


def v4_row(label):
    return f"valid/{label.replace(' ', '_')}"


def complete(label):
    return all((CACHE / v4_row(label) / f"{o}_metrics.pt").exists() for o in OCCS)


def evaluate_v4(label, run, extra, device):
    if complete(label):
        print(f"{label}: there", flush=True)
        return
    subprocess.run([sys.executable, "-u", str(ROOT / "scripts/evaluate.py"), "completion", "--run", f"{label}={run}",
                    "--like", POINT, *extra, "--split", "valid", "--rotations", V4, "--device", device,
                    "--out", str(CACHE)],
                   check=True, cwd=ROOT)


def cmd_v4(args):
    for name, *_ in mine(args.shard):
        if args.only and name not in args.only:
            continue
        folder = GRID / "composites" / name
        if not (folder / "weights.pt").exists():
            print(f"{name}: no composite on this host, skipped", flush=True)
            continue
        for s in args.settings:
            evaluate_v4(f"{name} V4 {s}", folder, SETTINGS[s], args.device)


def front_points():
    return json.loads(FRONT.read_text())["points"]


def cmd_front(args):
    for p in front_points():
        if p["tag"] in ("fw14", "fb91"):  # = s10 V4 t14 and s10 V4 t91r5
            continue
        sets = [f"{k}={v}" for k, v in p["params"].items()]
        evaluate_v4(f"s10 V4 {p['tag']}", S10, ["--set", *sets], args.device)


NOISE_EXPERT = Path("~/data/experiments/noise_expert").expanduser()
# the five grid composites put on the test (V4 ranks 1-3 at t14, and ranks 8, 9 drawn from 4-10 with seed 0)
TEST_CHECK = ["g3_1024x2_d01_s11", "g7_1024x2_d01_s10", "g3_1024x2_d01_s10", "g5_512x5_d01_s10", "g3_512x2_d01_s10"]


def extra():
    """name -> (expert runs, lowest first; their upper edges) of the composites after the grid."""
    out = {f"g3_{size}_d01_s10": ([expert_run(3, i, size, "d01", 10) for i in (1, 2, 3)], log_bands(3)[0])
           for size in ("2048x2", "2048x3")}
    out["kx123w"] = ([NOISE_EXPERT / f"rsgm_posedflow_kx_e{e}_s10/run_0001" for e in ("1", "2", "3w")],
                     [0.006, 0.02, 0.1])
    return out


def cmd_extra_configs(args):
    print(" ".join(f"g3_{i}_{size}_d01" for size in ("2048x2", "2048x3") for i in (1, 2, 3)))


def cmd_extra(args):
    sys.path.insert(0, str(ROOT / "scripts"))
    from make_band_model import make_multi
    from hp.models.io import save_model

    for name, (runs, edges) in extra().items():
        if args.only and name not in args.only:
            continue
        missing = [r for r in runs if not finished(r)]
        if missing:
            print(f"{name}: skipped, missing {', '.join(str(m) for m in missing)}", flush=True)
            continue
        folder = GRID / "composites" / name
        if not (folder / "weights.pt").exists():
            model = make_multi(S10, runs, edges)
            for w in ("weights", "weights_ema"):
                save_model(model, folder, weights=w)
        for s in args.settings:
            evaluate_v4(f"{name} V4 {s}", folder, SETTINGS[s], args.device)


def cmd_test(args):
    for name in args.only or TEST_CHECK:
        folder = GRID / "composites" / name
        label = f"{name} T {args.setting}"
        if all((CACHE / label.replace(" ", "_") / f"{o}_metrics.pt").exists() for o in OCCS):
            print(f"{label}: there", flush=True)
            continue
        if not (folder / "weights.pt").exists():
            print(f"{name}: no composite on this host, skipped", flush=True)
            continue
        subprocess.run([sys.executable, "-u", str(ROOT / "scripts/evaluate.py"), "completion",
                        "--run", f"{label}={folder}", "--like", POINT, *SETTINGS[args.setting], "--split", "test",
                        "--together", "--batch", "250", "--device", args.device, "--out", str(CACHE)],
                       check=True, cwd=ROOT)


KX_EDGES = {"t1": 0.006, "t2": 0.02, "t3": 0.06}  # kx123; its experts were trained on [0.002, 0.009], [0.004, 0.03]
EDGE_MOVES = {"t1": (0.004, 0.009), "t2": (0.013, 0.03), "t3": (0.04, 0.09)}  # and [0.013, 0.09]


def edge_grid():
    """name -> the three edges: kx123 with one edge moved to an end of what its experts were trained for."""
    return {f"kx123_{k}_{v}": list((KX_EDGES | {k: v}).values()) for k, vs in EDGE_MOVES.items() for v in vs}


def with_edges(source: Path, edges, folder: Path):
    """The composite of `source` with other edges (the same networks), written into `folder`."""
    from hp.models.io import save_model
    from hp.models.registry import build_model

    build_args = json.loads((source / "model.json").read_text())["build_args"] | {"edges": edges}
    for w in ("weights_ema", "weights"):  # weights last: its file marks the composite as written
        model = build_model(**build_args)
        model.load_state_dict(torch.load(source / f"{w}.pt", map_location="cpu", weights_only=True))
        save_model(model, folder, weights=w)


def cmd_edges(args):
    for name, edges in edge_grid().items():
        if args.only and name not in args.only:
            continue
        folder = GRID / "composites" / name
        if not (folder / "weights.pt").exists():
            with_edges(NOISE_EXPERT / "band/kx123", edges, folder)
        evaluate_v4(f"{name} V4 t91r5", folder, SETTINGS["t91r5"], args.device)


def v4_fronts():
    """s10's fronts on V4: (mean, APD) and (best of 10, APD)."""
    sys.path.insert(0, str(ROOT / "explore/noise_expert"))
    from front_gap import front, per_pose

    rows = {"fw14": "s10 V4 t14", "fb91": "s10 V4 t91r5"}
    rows |= {p["tag"]: f"s10 V4 {p['tag']}" for p in front_points() if p["tag"] not in rows}
    pts = [tuple(x.mean() for x in per_pose(v4_row(r))) for r in rows.values() if complete(r)]
    print(f"s10's front on V4: {len(pts)} of {len(rows)} points")
    return front(pts, 0), front(pts, 2)


def cmd_summary_edges(args):
    F, G = v4_fronts()
    from front_gap import at, per_pose

    base, kx = per_pose(v4_row("s10 V4 t91r5")), per_pose(v4_row("kx123 V4 t91r5"))
    a0, n, level = base[2].mean(), len(base[0]), 1 - 0.05 / len(edge_grid())
    draws = np.random.default_rng(0).integers(0, n, (20000, n))

    def s_of(row):
        """S on all poses, and on every bootstrap draw (the same draws for every row)."""
        d = [v - b for v, b in zip(row, base)]

        def s(dm, db, da):
            return ((dm - (at(F, a0 + da) - at(F, a0))) + (db - (at(G, a0 + da) - at(G, a0)))) / 2

        return s(*(x.mean() for x in d)), s(*(x[draws].mean(1) for x in d))

    ref, ref_draws = s_of(kx)
    print(f"\nEdges of kx123 on V4 at t91r5 (1000 poses; differences against kx123, S {ref:+.3f}; mm, cm; paired "
          f"{100 * level:.1f}% intervals, 5% over the {len(edge_grid())} rows)\n")
    print("| composite | edges | Δ mean | Δ best10 | Δ APD | S − kx123 [interval] | better |")
    print("|---|---|---|---|---|---|---|")
    for name, edges in edge_grid().items():
        if not complete(f"{name} V4 t91r5"):
            print(f"| {name} | {edges} | missing | | | | |")
            continue
        row = per_pose(v4_row(f"{name} V4 t91r5"))
        value, boot = s_of(row)
        lo, hi = np.quantile(boot - ref_draws, [(1 - level) / 2, (1 + level) / 2])
        dm, db, da = ((x - y).mean() for x, y in zip(row, kx))
        print(f"| {name} | {edges} | {dm:+.2f} | {db:+.2f} | {da:+.3f} | {value - ref:+.3f} [{lo:+.3f}, {hi:+.3f}] | "
              f"{'yes' if hi < 0 else 'no'} |")


def cmd_summary_v4(args):
    F, G = v4_fronts()
    from front_gap import at, per_pose

    def pp(row):
        return per_pose(v4_row(row))

    rng = np.random.default_rng(0)

    def score(row, s):
        base, v = pp(f"s10 V4 {s}"), pp(row)
        a0 = base[2].mean()
        d = [x - b for x, b in zip(v, base)]
        n = len(d[0])

        def s_of(idx):
            dm, db, da = (x[idx].mean() for x in d)
            return ((dm - (at(F, a0 + da) - at(F, a0))) + (db - (at(G, a0 + da) - at(G, a0)))) / 2

        boot = [s_of(rng.integers(0, n, n)) for _ in range(2000)]
        return dict(dm=d[0].mean(), db=d[1].mean(), da=d[2].mean(), s=s_of(np.arange(n)),
                    lo=np.quantile(boot, 0.025), hi=np.quantile(boot, 0.975))

    print("\nRule B check on the rows with known test results (V4 S against the test; information on the rule):\n")
    print("| row | V4 Δ mean | V4 Δ best10 | V4 Δ APD | V4 S [95%] | test Δ mean | test Δ best10 | test Δ APD |")
    print("|---|---|---|---|---|---|---|---|")
    known, test_pose = {}, {}
    for r, s in KNOWN + [(n, "t14") for n in TEST_CHECK]:
        on_test = all((CACHE / f"{r}_T_{s}" / f"{o}_metrics.pt").exists() for o in OCCS)
        if r == "s10" or not complete(f"{r} V4 {s}") or not on_test:
            continue
        x = score(f"{r} V4 {s}", s)
        tp = [a - b for a, b in zip(per_pose(f"{r}_T_{s}"), per_pose(f"s10_T_{s}"))]
        t = [v.mean() for v in tp]
        known[r, s], test_pose[r, s] = (x["s"], (t[0] + t[1]) / 2), (tp[0] + tp[1]) / 2
        print(f"| {r} {s} | {x['dm']:+.2f} | {x['db']:+.2f} | {x['da']:+.3f} | {x['s']:+.2f} [{x['lo']:+.2f}, "
              f"{x['hi']:+.2f}] | {t[0]:+.2f} | {t[1]:+.2f} | {t[2]:+.3f} |")
    if len(known) > 2:
        from scipy.stats import kendalltau
        ks = list(known)
        print(f"Kendall tau, V4 S against the test's (Δ mean + Δ best10) / 2: "
              f"{kendalltau([known[k][0] for k in ks], [known[k][1] for k in ks])[0]:+.2f} ({len(ks)} rows)")
        agree = total = 0
        for i, a in enumerate(ks):  # pairs at one setting whose test difference has a 95% interval without 0
            for b in ks[i + 1:]:
                if a[1] != b[1]:
                    continue
                d = test_pose[a] - test_pose[b]
                boot = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(1000)]
                lo, hi = np.quantile(boot, [0.025, 0.975])
                if lo > 0 or hi < 0:
                    total += 1
                    agree += np.sign(known[a][0] - known[b][0]) == np.sign(d.mean())
        print(f"Pairs at one setting that the test separates (95%): V4 S orders {agree} of {total} the same way")
    for s in ("t14", "t91r5"):
        out = []
        for name in [c[0] for c in composites()] + list(extra()):
            row = f"{name} V4 {s}"
            if complete(row):
                out.append(dict(name=name, **score(row, s)))
        if not out:
            continue
        ref = score(f"kx123 V4 {s}", s)
        print(f"\nGrid on V4 at {s} (1000 poses; Δ against s10 at {s}; S against s10's V4 front; mm, cm); "
              f"kx123: S {ref['s']:+.2f} [{ref['lo']:+.2f}, {ref['hi']:+.2f}]\n")
        print("| composite | Δ mean | Δ best10 | Δ APD | S [95%] |")
        print("|---|---|---|---|---|")
        for r in sorted(out, key=lambda r: r["s"]):
            print(f"| {r['name']} | {r['dm']:+.2f} | {r['db']:+.2f} | {r['da']:+.3f} | {r['s']:+.2f} "
                  f"[{r['lo']:+.2f}, {r['hi']:+.2f}] |")


def use_folders(grid=None, cache=None):
    """--grid and --cache: the grid's folder and the completion cache (written and read), here and in front_gap."""
    global GRID, CACHE
    if grid is not None:
        GRID = Path(grid).expanduser()
    if cache is not None and Path(cache).expanduser() != CACHE:
        CACHE = Path(cache).expanduser()
        sys.path.insert(0, str(ROOT / "explore/noise_expert"))
        import front_gap
        front_gap.CACHE = CACHE


def main():
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--grid", default=str(GRID), help="the grid's folder (experts, composites/, loglik/)")
    common.add_argument("--cache", default=str(CACHE), help="the completion cache (written and read)")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("configs", parents=[common], help="the expert configs to train")
    c.add_argument("--shard", type=int, choices=(0, 1), default=None, help="0 (ws1) or 1 (ws2); none: all")
    c.add_argument("--control", action="store_true", help="the configs of the seed control (train with --seeds 11)")
    sub.add_parser("plan", parents=[common], help="which composites and experts each shard has")
    r = sub.add_parser("run", parents=[common], help="join and evaluate the composites")
    r.add_argument("--shard", type=int, choices=(0, 1), default=None)
    r.add_argument("--device", default="cuda:0")
    sub.add_parser("summary", parents=[common], help="the table and the rule")
    v = sub.add_parser("v4", parents=[common], help="the composites of a shard on V4")
    v.add_argument("--shard", type=int, choices=(0, 1), default=None)
    v.add_argument("--settings", nargs="+", choices=list(SETTINGS), default=list(SETTINGS))
    v.add_argument("--only", nargs="*", default=None, help="these composites only")
    v.add_argument("--device", default="cuda:0")
    f = sub.add_parser("front", parents=[common],
                       help="s10 on V4 at the front points of config/noise_expert/v4_front.json")
    f.add_argument("--device", default="cuda:0")
    sub.add_parser("summary-v4", parents=[common], help="S on V4: the check on the known rows and the grid")
    sub.add_parser("extra-configs", parents=[common], help="the expert configs of the width and depth composites")
    e = sub.add_parser("extra", parents=[common], help="join the composites after the grid and evaluate them on V4")
    e.add_argument("--settings", nargs="+", choices=list(SETTINGS), default=list(SETTINGS))
    e.add_argument("--only", nargs="*", default=None, help="these composites only")
    e.add_argument("--device", default="cuda:0")
    t = sub.add_parser("test", parents=[common], help="grid composites on the test (5000 poses), to check V4's ranking")
    t.add_argument("--only", nargs="*", default=None, help="these composites only (default: all of TEST_CHECK)")
    t.add_argument("--setting", choices=list(SETTINGS), default="t14")
    t.add_argument("--device", default="cuda:0")
    g = sub.add_parser("edges", parents=[common],
                       help="kx123 with one edge moved at a time, on V4 at t91r5 (six composites)")
    g.add_argument("--only", nargs="*", default=None, help="these composites only")
    g.add_argument("--device", default="cuda:0")
    sub.add_parser("summary-edges", parents=[common], help="S of the moved edges against kx123, and the rule")
    args = p.parse_args()
    use_folders(args.grid, args.cache)
    {"configs": cmd_configs, "plan": cmd_plan, "run": cmd_run, "summary": cmd_summary, "v4": cmd_v4,
     "front": cmd_front, "summary-v4": cmd_summary_v4, "extra-configs": cmd_extra_configs, "extra": cmd_extra,
     "test": cmd_test, "edges": cmd_edges, "summary-edges": cmd_summary_edges}[args.cmd](args)


if __name__ == "__main__":
    main()
