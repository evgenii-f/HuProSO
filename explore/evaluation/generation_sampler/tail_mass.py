"""Is the missing mass of far poses a reason to select training pairs? One table on the VALIDATION, no training.

kx123's own sampler puts 364 of 10000 samples above the 95th percentile of the training poses' radius (500 expected,
-27%; .context/generation_audit.py). Before any map of signals (committee disagreement, score matching error) the
table asks whether (1) the metrics that decide have room above the best rows that exist, (2) a perfect correction of
the radial mass moves them, (3) the deficit stays when only the sampler or the base network changes.

Radius of a pose: the mean over the 22 SMPL joints of the distance (cm) to the mean position of that joint over 100k
training poses; bins at the 25, 50, 75, 90, 95 and 99% quantiles of those 100k poses (the draw and the edges of
generation_audit.py, seed 1276).

Rows (100 steps, uniform grid, EMA weights, unless the row says otherwise):
    real train                 real training poses in place of the samples: the control of the mass (another 100k
                               poses than those of the edges) and the yardstick of every metric
    kx123 sde100               the own sampler (lam = 1); the paired control of the quotas
    kx123 sde1000              the own sampler at 1000 steps: what the time grid adds
    kx123 ode_sde              lam = 0 above sqrt(s) = 0.5 rad, 1 below (lambda_sampler.py's chosen row)
    kx123_b1536 sde100         the same experts over the base RSGM 1536x6 (rebase_cascade.py)
    kx123_b1536 ode_sde        added to the agreed rows: the lowest FID_val in the cache (mass and far recall only)
    kx123 sde100 + quotas      samples of kx123 sde100 drawn without repeats so that every set has exactly the
                               training shares of the seven bins (the pilot of generation_audit.py): the oracle of
                               a correction of the radial mass

Numbers:
    mass          shares of 100k samples above the 95% and 99% edges, Wilson 95% intervals (samples are independent;
                  the validation shares have no interval: its poses are frames of recordings)
    generation    FID_val, FID own, APD, dNN over 20 sets of 500 (the validation stage of hp.evaluation.generation)
    harness       Wasserstein, recall, precision against the validation poses; its "contrast" (real training poses
                  in place of the generator) is the real train row
    far recall    for the validation poses above the 95% edge: the distance (deg per joint) to the nearest of 20000
                  samples, mean over the poses, three disjoint sets of samples; differences are paired by pose,
                  bootstrap over the poses (which ignores that validation poses are frames of recordings)
    FID_val 50k   one FID of 50000 samples against the validation statistics: less noise than 20 sets of 500;
                  reported, enters no rule
The rows sde100 (as lam1), ode_sde and both kx123_b1536 rows have their generation and harness stages in
~/data/experiments/generation_sampler/valid (lambda_sampler.py); they are read from there. kx123 sde100, sde1000 and
the quotas are computed here from the pools (samples 0-10k generation, 10-30k harness, 40-100k far recall and the
50k FID; the quotas from a stream with exact shares in every set of 500 and every batch of 2000).

Rules, written 2026-12-26 before the run (agreed with the user in the chat); the line goes on to the signal maps and
to active selection only if all three hold:
    1. Room.   Real training poses are better than the best existing model row by more than the noise:
               FID_val lower by more than 0.0025, or Wasserstein lower by more than 0.10 deg.
    2. Aim.    The quotas, against kx123 sde100 from the same pool, lower FID_val by more than 0.0025 with a
               Wasserstein at most 0.10 deg higher, or lower the far recall with a 95% interval below zero.
    3. Lever.  The deficit above the 95% edge keeps its sign and at least half of its size (at most -13.5%, half of
               -27%) in every model row (sde100, sde1000, ode_sde, kx123_b1536 sde100; the added row is reported).
Rule 1 could be read from the cache before the run, and was: real training poses have FID_val 0.0339 (generation_b1536)
and Wasserstein 14.75 (the contrast of every harness), the rows in the cache reach 0.0311-0.0339 and 14.55-14.66. It
is not met. The run is done all the same, at the user's word, for rules 2 and 3: they say why.

    python explore/evaluation/generation_sampler/tail_mass.py run        # every step, cached; about half an hour (mps)
    python explore/evaluation/generation_sampler/tail_mass.py summary    # the tables and the rules
Output: ~/data/experiments/generation_sampler/tail_mass/ (new): pools/*.npy, valid/<row>/<stage>.json, mass.json,
far_recall.json, fid50k.json, summary.md.
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

from hp.evaluation import generation as G
from hp.evaluation import pareto as P
from hp.evaluation.neighbours import nearest_distances
from hp.evaluation.posedflow_protocol import fid

from lambda_sampler import sample_lam

BASE = Path("~/data/experiments/generation_sampler").expanduser()
OUT = BASE / "tail_mass"
KX123 = "~/data/experiments/noise_expert/band/kx123"
B1536 = "~/data/experiments/noise_expert/band/kx123_b1536"
QUANTILES = (0.25, 0.5, 0.75, 0.9, 0.95, 0.99)
SHARES = (0.25, 0.25, 0.25, 0.15, 0.05, 0.04, 0.01)
AUDIT_EDGES = (7.4144, 9.5977, 12.6798, 16.6712, 21.1292, 31.6960)  # .context/tmp/gen_review/audit.log
N_MASS, BATCH = 100_000, 2000
FID_TIE, W_GUARD, DEFICIT = 0.0025, 0.10, -0.135

# pool -> (run, lam above the switch, lam below, steps, samples, seed)
POOLS = {
    "kx123 sde100": (KX123, 1.0, 1.0, 100, 200_000, 11),  # 200k: the far bins of the quotas need them
    "kx123 sde1000": (KX123, 1.0, 1.0, 1000, 100_000, 12),
    "kx123 ode_sde": (KX123, 0.0, 1.0, 100, 100_000, 13),
    "kx123_b1536 sde100": (B1536, 1.0, 1.0, 100, 100_000, 14),
    "kx123_b1536 ode_sde": (B1536, 0.0, 1.0, 100, 100_000, 15),
}
QUOTAS = "kx123 sde100 + quotas"
COMPUTED = ("kx123 sde100", "kx123 sde1000", QUOTAS)  # generation and harness from the pools, here
CACHED = {"kx123 sde100": "lam1", "kx123 ode_sde": "ode_sde", "kx123_b1536 sde100": "kx123_b1536_lam1",
          "kx123_b1536 ode_sde": "kx123_b1536_ode_sde"}  # folders of lambda_sampler.py's cache
RULE3 = ("kx123 sde100", "kx123 sde1000", "kx123 ode_sde", "kx123_b1536 sde100")
SLICES = {"generation": (0, 10_000), "harness": (10_000, 30_000), "far": (40_000, 100_000)}
QUOTA_SLICES = {"generation": (0, 10_000), "harness": (10_000, 30_000), "far": (30_000, 90_000)}


def log(*args):
    print(time.strftime("%H:%M:%S"), *args, flush=True)


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=1))
    os.replace(tmp, path)


def pool_path(name: str) -> Path:
    return OUT / "pools" / f"{P.slug(name)}.npy"


@torch.no_grad()
def make_pool(name: str, device: str) -> None:
    path = pool_path(name)
    if path.exists():
        return
    run, above, below, steps, n, seed = POOLS[name]
    model = P.load_model(P.run_folder(run), device=device, weights="weights_ema").eval()
    model.sample_steps = steps
    torch.manual_seed(seed)
    start, parts = time.perf_counter(), []
    for i in range(n // BATCH):
        parts.append(sample_lam(model, BATCH, above, below).float().cpu())
        if (i + 1) % 10 == 0:
            log(f"  {name}: {(i + 1) * BATCH}/{n} samples, {time.perf_counter() - start:.0f} s")
    x = torch.cat(parts).numpy()
    if not np.isfinite(x).all():
        raise ValueError(f"{name}: non-finite samples")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.npy")
    np.save(tmp, x)
    os.replace(tmp, path)


def load_pool(name: str) -> torch.Tensor:
    return torch.from_numpy(np.load(pool_path(name)))


class Radius:
    """The radius of generation_audit.py and its bins (the same 100k training poses, seed 1276)."""

    def __init__(self, arena: G.Arena):
        self.skeleton = arena.protocol.data()[0]
        torch.manual_seed(1276)
        order = torch.randperm(len(arena.train))
        ref = self.skeleton.joints(arena.train[order[:100_000]]) * 100
        self.mu = ref.mean(0)
        self.edges = (ref - self.mu).norm(dim=-1).mean(1).quantile(torch.tensor(QUANTILES, dtype=torch.float64))
        self.control = arena.train[order[100_000:200_000]]  # other training poses than those of the edges
        gap = (self.edges - torch.tensor(AUDIT_EDGES, dtype=torch.float64)).abs().max().item()
        log(f"edges (cm) {[round(e, 4) for e in self.edges.tolist()]}; largest difference to the audit {gap:.4f}")
        if gap > 0.01:
            log("WARNING: the edges are not those of generation_audit.py")

    def __call__(self, poses: torch.Tensor) -> torch.Tensor:
        out = [(self.skeleton.joints(p) * 100 - self.mu).norm(dim=-1).mean(1) for p in poses.split(20_000)]
        return torch.cat(out)

    def bins(self, poses: torch.Tensor) -> torch.Tensor:
        return torch.bucketize(self(poses), self.edges)


def wilson(k: int, n: int, z: float = 1.96):
    p, d = k / n, 1 + z * z / n
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [(p + z * z / (2 * n)) / d - half, (p + z * z / (2 * n)) / d + half]


def quota_counts(n: int):
    exact = [n * s for s in SHARES]
    counts = [int(math.floor(e + 1e-9)) for e in exact]
    for k in sorted(range(len(counts)), key=lambda k: exact[k] - counts[k], reverse=True)[:n - sum(counts)]:
        counts[k] += 1
    return counts


def quota_stream(pool: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """90k samples of the pool, none twice, in the order of use: 20 sets of 500 and 40 batches of 2000, each with
    exactly the training shares of the bins (the first samples of each bin in the order of the pool)."""
    queues = [torch.nonzero(labels == k).flatten() for k in range(len(SHARES))]
    used, gen, pieces = [0] * len(SHARES), torch.Generator().manual_seed(7), []
    for n in [500] * 20 + [BATCH] * 40:
        index = []
        for k, c in enumerate(quota_counts(n)):
            if used[k] + c > len(queues[k]):
                raise RuntimeError(f"bin {k} of the pool is used up ({len(queues[k])} samples)")
            index.append(queues[k][used[k]:used[k] + c])
            used[k] += c
        index = torch.cat(index)
        pieces.append(pool[index[torch.randperm(len(index), generator=gen)]])
    log(f"quotas: used per bin {used} of {[len(q) for q in queues]}")
    return torch.cat(pieces)


def samples(name: str, part: str, radius: Radius, memo: dict) -> torch.Tensor:
    """The samples of a row for a part ("generation", "harness", "far")."""
    if name == QUOTAS:
        if QUOTAS not in memo:
            pool = load_pool("kx123 sde100")
            memo[QUOTAS] = quota_stream(pool, radius.bins(pool))
        lo, hi = QUOTA_SLICES[part]
        return memo[QUOTAS][lo:hi]
    if name not in memo:
        memo[name] = load_pool(name)
    lo, hi = SLICES[part]
    return memo[name][lo:hi]


def identity(name: str) -> dict:
    run, above, below, steps, n, seed = POOLS["kx123 sde100" if name == QUOTAS else name]
    return {"kind": "pool", "run": str(P.run_folder(run)), "weights": "weights_ema", "steps": steps, "seed": seed,
            "pool": n, "sampler": {"family": "lam", "above": above, "below": below}, "quotas": name == QUOTAS,
            "slices": QUOTA_SLICES if name == QUOTAS else SLICES}


def cmd_run(args):
    for name in POOLS:
        log(f"pool {name}")
        make_pool(name, args.device)
    arena = G.Arena("valid", args.device)
    radius, memo, cache = Radius(arena), {}, OUT / "valid"

    # mass
    if not (OUT / "mass.json").exists():
        mass = {"edges_cm": radius.edges.tolist(), "rows": {}}
        rows = {"real train": radius.control, "real valid": arena.poses}
        rows.update({name: load_pool(name)[:N_MASS] for name in POOLS})
        for name, poses in rows.items():
            counts = radius.bins(poses).bincount(minlength=len(SHARES)).tolist()
            n, k95, k99 = len(poses), counts[5] + counts[6], counts[6]
            mass["rows"][name] = {"n": n, "counts": counts, "above95": k95 / n, "above95_ci": wilson(k95, n),
                                  "above99": k99 / n, "above99_ci": wilson(k99, n)}
            log(f"mass {name}: above 95% {k95 / n:.4f}, above 99% {k99 / n:.4f}, counts {counts}")
        write_json(OUT / "mass.json", mass)

    # generation and harness of the rows computed here, and the real rows
    arena.real(cache, log=log)
    for name in COMPUTED:
        settings = {"model": identity(name), **arena.settings("generation")}
        sets = samples(name, "generation", radius, memo)
        P.cached(name, "generation", settings, lambda: arena.protocol(lambda k: sets[k * P.SET_SIZE:(k + 1) * P.SET_SIZE]),
                 cache=cache, log=log)

        def build(name=name):
            model = P.load_model(P.run_folder(KX123), device="cpu", weights="weights_ema")
            it = iter(samples(name, "harness", radius, memo).split(BATCH))
            model.sample = lambda n, cond=None: next(it)
            return model
        G.run_stage(arena, name, "harness", build, identity(name), cache, log=log)

    # far recall and the FID of 50k samples
    far = arena.poses[radius(arena.poses) > radius.edges[4]]
    contrast = arena.contrast()
    rows = {"real train": contrast[:60_000]}
    rows.update({name: samples(name, "far", radius, memo) for name in [*POOLS, QUOTAS]})
    if not (OUT / "far_recall.json").exists():
        out = {"queries": len(far), "candidates": 20_000, "rows": {}}
        for name, poses in rows.items():
            d = [np.rad2deg(nearest_distances(far, part, chunk=5000).numpy()) for part in poses.split(20_000)]
            out["rows"][name] = {"by_pose_deg": np.mean(d, axis=0).tolist(), "by_set_deg": [float(v.mean()) for v in d]}
            log(f"far recall {name}: {np.mean(d):.3f} deg, sets {[round(float(v.mean()), 3) for v in d]}")
        write_json(OUT / "far_recall.json", out)
    if not (OUT / "fid50k.json").exists():
        skeleton, mu, cov = arena.protocol.data()[:3]
        rows["real train"] = radius.control[:50_000]
        out = {name: fid(skeleton.joints(poses[:50_000]), mu, cov) for name, poses in rows.items()}
        for name, value in out.items():
            log(f"FID_val 50k {name}: {value:.4f}")
        write_json(OUT / "fid50k.json", out)
    cmd_summary(args)


def stage_numbers(folder: Path) -> dict:
    results = {}
    for stage in ("generation", "harness"):
        path = folder / f"{stage}.json"
        if path.is_file():
            results[stage] = json.loads(path.read_text())["result"]
    return G.numbers(results)


def cmd_summary(args):
    mass = json.loads((OUT / "mass.json").read_text())
    far = json.loads((OUT / "far_recall.json").read_text())
    big = json.loads((OUT / "fid50k.json").read_text())
    lines = []

    def say(text=""):
        lines.append(text)

    # the numbers of every row: computed here, or of lambda_sampler.py's cache
    rows = {name: stage_numbers(OUT / "valid" / P.slug(name)) for name in COMPUTED}
    cached = {name: stage_numbers(BASE / "valid" / folder) for name, folder in CACHED.items()}
    real = stage_numbers(OUT / "valid" / P.slug("real train poses"))
    any_harness = rows["kx123 sde100"]
    real.update({k: any_harness[k + "_contrast"] for k in ("wasserstein", "recall", "precision")})

    say("## Mass above the edges of the training radius (100k samples; Wilson 95%)\n")
    say("| row | above 95% | deficit | above 99% | deficit |")
    say("|---|---|---|---|---|")
    for name, m in mass["rows"].items():
        ci95 = "" if name == "real valid" else f" [{m['above95_ci'][0] * 100:.2f}, {m['above95_ci'][1] * 100:.2f}]"
        ci99 = "" if name == "real valid" else f" [{m['above99_ci'][0] * 100:.2f}, {m['above99_ci'][1] * 100:.2f}]"
        say(f"| {name} | {m['above95'] * 100:.2f}%{ci95} | {(m['above95'] / 0.05 - 1) * 100:+.1f}% | "
            f"{m['above99'] * 100:.2f}%{ci99} | {(m['above99'] / 0.01 - 1) * 100:+.1f}% |")

    say("\n## Metrics on the validation\n")
    say("| row | source | FID_val | FID_val 50k | APD | W | recall | precision | far recall |")
    say("|---|---|---|---|---|---|---|---|---|")

    def line(name, source, n):
        fr = far["rows"].get(name)
        cells = [f"{n['FID_val']:.4f} ± {n['FID_val_ci']:.4f}" if "FID_val" in n else "-",
                 f"{big[name]:.4f}" if name in big else "-", f"{n['APD']:.2f}" if "APD" in n else "-",
                 *[f"{n[k]:.2f}" if k in n else "-" for k in ("wasserstein", "recall", "precision")],
                 f"{np.mean(fr['by_set_deg']):.2f} ± {np.std(fr['by_set_deg']):.2f}" if fr else "-"]
        say(f"| {name} | {source} | " + " | ".join(cells) + " |")

    line("real train", "here; harness contrast", real)
    for name in [*POOLS, QUOTAS]:
        if name in rows:
            line(name, "here (pool)", rows[name])
        if name in cached:
            line(name, "cache (lambda_sampler)", cached[name])

    def paired(a: str, b: str):
        d = np.array(far["rows"][a]["by_pose_deg"]) - np.array(far["rows"][b]["by_pose_deg"])
        rng = np.random.default_rng(0)
        boot = d[rng.integers(0, len(d), (10_000, len(d)))].mean(1)
        return float(d.mean()), [float(v) for v in np.percentile(boot, [2.5, 97.5])]

    say(f"\n## Far recall, paired by pose ({far['queries']} validation poses above the 95% edge; deg per joint)\n")
    say("| difference | mean | 95% interval |")
    say("|---|---|---|")
    for a, b in [(QUOTAS, "kx123 sde100"), ("kx123 sde100", "real train"), (QUOTAS, "real train"),
                 ("kx123 ode_sde", "kx123 sde100"), ("kx123_b1536 sde100", "kx123 sde100"),
                 ("kx123 sde1000", "kx123 sde100")]:
        mean, ci = paired(a, b)
        say(f"| {a} - {b} | {mean:+.3f} | [{ci[0]:+.3f}, {ci[1]:+.3f}] |")

    say("\n## Rules\n")
    existing = {**cached, **{k: v for k, v in rows.items() if k != QUOTAS and k not in cached}}
    best_fid = min(existing, key=lambda k: existing[k]["FID_val"])
    best_w = min(existing, key=lambda k: existing[k]["wasserstein"])
    room = (real["FID_val"] < existing[best_fid]["FID_val"] - FID_TIE
            or real["wasserstein"] < existing[best_w]["wasserstein"] - W_GUARD)
    say(f"1. Room: real train FID_val {real['FID_val']:.4f} against the best row {existing[best_fid]['FID_val']:.4f} "
        f"({best_fid}); W {real['wasserstein']:.2f} against {existing[best_w]['wasserstein']:.2f} ({best_w}). "
        f"{'Met' if room else 'Not met'}.")
    q, b = rows[QUOTAS], rows["kx123 sde100"]
    mean, ci = paired(QUOTAS, "kx123 sde100")
    by_fid = q["FID_val"] < b["FID_val"] - FID_TIE and q["wasserstein"] <= b["wasserstein"] + W_GUARD
    aim = by_fid or ci[1] < 0
    say(f"2. Aim: quotas FID_val {q['FID_val']:.4f} against {b['FID_val']:.4f}, W {q['wasserstein']:.2f} against "
        f"{b['wasserstein']:.2f} (real train {real['wasserstein']:.2f}), precision {q['precision']:.2f} against "
        f"{b['precision']:.2f}, recall {q['recall']:.2f} against {b['recall']:.2f}; far recall {mean:+.3f} "
        f"[{ci[0]:+.3f}, {ci[1]:+.3f}]. {'Met' if aim else 'Not met'}"
        f"{' (by FID_val)' if by_fid else ''}{' (by far recall)' if ci[1] < 0 else ''}.")
    deficits = {name: mass["rows"][name]["above95"] / 0.05 - 1 for name in POOLS}
    lever = all(deficits[name] <= DEFICIT for name in RULE3)
    say("3. Lever: deficit above the 95% edge " + ", ".join(f"{name} {d * 100:+.1f}%" for name, d in deficits.items())
        + f"; the limit is {DEFICIT * 100:.1f}% in {', '.join(RULE3)}. {'Met' if lever else 'Not met'}.")
    say(f"\nAll three: {'met' if room and aim and lever else 'not met'}.")
    text = "\n".join(lines)
    (OUT / "summary.md").write_text(text + "\n")
    print(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["run", "summary"])
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()
    {"run": cmd_run, "summary": cmd_summary}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
