"""Does the density of the model tell the hypotheses of a completion apart? VALIDATION (V4: 1000 poses, K = 10).

The selections tried so far use the samples only (their clusters, their centrality) and trade the mean for best of
K. A weight in an SMC is useful beyond that only if it knows something the samples do not. The natural weight is the
density of the model at the whole pose: the visible joints of a hypothesis are those of the truth, so the differences
of log p(pose) between the hypotheses of a pose and the truth are those of the posterior log p(hidden | visible).

`run` computes log p_t(pose), relative to the uniform distribution on SO(3)^19, for the truth and its K hypotheses at
several noise levels t (the probability-flow ODE of the model from t to 1, as RSGM.log_prob does from eps): at eps
the exact density of the model, at larger t the density smoothed by the noise of that level, which ignores what is
finer than sqrt(s(t)). The truth goes through the half precision of the cache like the hypotheses. The model is the
cascade kx123 with the weights that drew the samples (weights_ema); the row is kx123 V4 t91r5 k30, of which the first K
are the hypotheses of kx123 V4 t91r5.

`summary` reads, per level:
    rank of the truth     the number of hypotheses with a lower log p than the truth (0 ... K). Uniform if the samples
                          come from the posterior of the model and the truth looks like one of them; at 0 the samples
                          sit in denser places than the truth, at K in thinner ones.
    log p and the error   Spearman's correlation, within a pose, of log p with the MPVPE of the hypothesis, and with
                          its centrality (mean distance to the other hypotheses).
    selection             the 1 and the 5 hypotheses of highest log p against 5 at random and the 5 most central.

Rule, written before the run: the density knows more than the samples if the 5 of highest log p (at any one of the
levels) have a lower mean than 5 at random and a best of 5 that is not worse than that of 5 at random (interval), which
the 5 most central do not have (mean -7.9 mm, best of 5 +5.0 mm on this row).

    python explore/evaluation/smc_modes/density_rank.py run --device cuda:0     # started again: continues, or "there"
    python explore/evaluation/smc_modes/density_rank.py summary
    python explore/evaluation/smc_modes/density_rank.py front      # the selection against the dial at the same APD

`front` places the selection on the front: the 5 of highest log p (and the 5 most central) have a lower APD than 5
at random, so they are compared with the first 5 hypotheses (5 at random) moved towards their Karcher mean until the
APD is the same (the dial of reduce.py).

`select` is the protocol's K = 10 at the calls of RePaint's repeats: the exact density of all 30 samples of the row
(run --k 30 --levels 0), and of the first N samples the 10 of highest log p are the hypotheses (N = 20: 4000 calls
of the sampler per hypothesis, N = 30: 6000, as kx123 V4 t14 with r = 15; the calls of the density itself are not
counted). The selection lowers the APD, so kx123 V4 t14 and the first 10 samples are moved towards their Karcher mean
until their APD is that of the selection (the dial of reduce.py).

Rule of `select`, written before the run: the selection by density goes on if 30 -> 10 against kx123 V4 t14 at the
same APD gains in one of the mean and best of 10 (interval excluding 0) and does not lose in the other (interval). The
row "30 -> 20 by log p, then 10 centres" (the clusters of reduce.py on the 20 kept) is read next to it, not by the rule.

    python explore/evaluation/smc_modes/density_rank.py run --k 30 --levels 0 --device cuda:0
    python explore/evaluation/smc_modes/density_rank.py select
Output: ~/data/experiments/completion/smc_modes/density_<row>.pt (K = 10), density_<row>_n<K>.pt (other K).

--split test --poses 1000 (2026-12-23): `run --k 30 --levels 0` and `select` on the row kx123 T t91r5 k30 of
reduce.py (the first 1000 test poses), once, to see how the differences found on V4 carry over to the test; nothing
is chosen by it. Rule, written before the run: what V4 showed holds on the test if "30 -> 20 by log p, then 10
centres" against kx123_T_t14 on the same poses has a lower best of 10 (interval excluding 0) and a mean that is not
worse (interval), the comparison at the same APD when the row's APD is inside the taus, else against the row itself.
The row "30 -> 10 by log p" is read by the rule of `select` above.
"""
import argparse
import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(Path(__file__).resolve().parent), str(ROOT / "explore/evaluation/completion_diagnostics")]

from cluster_dial import OUT, interval, source  # noqa: E402

MODEL = Path("~/data/experiments/noise_expert/band/kx123").expanduser()
LEVELS = (0.0, 0.01, 0.03)  # 0: the eps of the model


def density_file(row: str, k: int) -> Path:
    return OUT / f"density_{row}{'' if k == 10 else f'_n{k}'}.pt"


def log_density(model, x: torch.Tensor, start: float, steps: int = 100) -> torch.Tensor:
    """log p_start(x) [n] of poses x [n, J, 3, 3] relative to the uniform distribution: midpoint steps of the ODE
    from `start` to 1 with p_1 taken as uniform (RSGM.log_prob, which starts at model.eps)."""
    from hp.models.rsgm import exp_frame, move

    x = move(x, model.device, model.dtype)
    n = x.shape[0]
    with torch.no_grad():
        f = model.cond_features(None, n)
        times = torch.linspace(start, 1.0, steps + 1, device=model.device, dtype=model.dtype)
        log_p = torch.zeros(n, device=model.device, dtype=model.dtype)
        for t, t_next in zip(times[:-1], times[1:]):
            h = t_next - t
            x_mid = exp_frame(x, 0.5 * h * model.velocity(x, t.expand(n), f))
            v_mid, div_mid = model.velocity_and_divergence(x_mid, (t + 0.5 * h).expand(n), f)
            x = exp_frame(x, h * v_mid)
            log_p = log_p + h * div_mid
    return log_p.double().cpu()


def cmd_run(args):
    from hp.evaluation.completion import KEEP, OCCLUSIONS
    from hp.models.io import load_model
    from spread_dial import clean

    model = load_model(MODEL, device=args.device, weights="weights_ema").eval()
    levels = [model.eps if t == 0 else t for t in args.levels]
    truth = clean(args.gt.half())[:, KEEP]

    def density(x, start):
        return torch.cat([log_density(model, x[i:i + args.batch], start) for i in range(0, len(x), args.batch)])

    path = density_file(args.name, args.k)
    out = {"levels": levels, "k": args.k, "truth": {}, "hypotheses": {}}
    if path.exists() and not args.force:  # a second start continues, and does nothing if all is there
        old = torch.load(path, weights_only=True)
        poses = all(len(v) == len(truth) for v in old["truth"].values())
        if not (old["k"] == args.k and old["levels"] == levels and poses):
            raise SystemExit(f"{path} was made with other settings (--force computes it again)")
        out = old
        if all(o in out["hypotheses"].get(t, {}) for t in levels for o in OCCLUSIONS):
            print(f"{path}: there (--force computes it again)", flush=True)
            return

    def save():  # never a half-written file in the place of a whole one
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(out, path.with_suffix(".tmp"))
        path.with_suffix(".tmp").replace(path)

    for t in levels:
        if t in out["truth"]:
            continue
        out["truth"][t] = density(truth, t)
        if t == model.eps:
            own = model.log_prob(truth[:8]).double().cpu()
            print(f"check: log_density at eps is off RSGM.log_prob by {(own - out['truth'][t][:8]).abs().max():.2e}")
        print(f"t = {t:g}: truth, log p {out['truth'][t].mean():.2f} nats", flush=True)
    for occlusion in OCCLUSIONS:
        pred = torch.load(args.rows / args.row / f"{occlusion}.pt", weights_only=True)["pred"][:args.poses, :args.k]
        x = clean(pred)[:, :, KEEP].flatten(0, 1)
        for t in levels:
            if occlusion in out["hypotheses"].get(t, {}):
                print(f"t = {t:g}: {occlusion}, there", flush=True)
                continue
            out["hypotheses"].setdefault(t, {})[occlusion] = density(x, t).view(len(pred), args.k)
            print(f"t = {t:g}: {occlusion}, log p {out['hypotheses'][t][occlusion].mean():.2f} nats", flush=True)
        save()
    print(f"written {path}", flush=True)


def spearman(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Spearman's correlation [n] of the rows of a and b [n, K] (no ties expected)."""
    ra, rb = a.argsort(1).argsort(1).double(), b.argsort(1).argsort(1).double()
    ra, rb = ra - ra.mean(1, keepdim=True), rb - rb.mean(1, keepdim=True)
    return (ra * rb).sum(1) / (ra.norm(dim=1) * rb.norm(dim=1))


def cmd_summary(args):
    from hp.evaluation.completion import OCCLUSIONS, Body
    from spread_dial import clean, hidden_positions

    data = torch.load(density_file(args.name, args.k), weights_only=True)
    k, levels, body = data["k"], data["levels"], Body()
    n = len(data["truth"][levels[0]])
    half = k // 2
    error, far = {}, {}
    for occlusion in OCCLUSIONS:
        cached = torch.load(args.rows / args.row / f"{occlusion}_metrics.pt", weights_only=True)["plain"]["mpvpe"]
        e = torch.as_tensor(cached).double()[:n, :k]
        error[occlusion] = e * 1000 if e.mean() < 10 else e
        pred = torch.load(args.rows / args.row / f"{occlusion}.pt", weights_only=True)["pred"][:n, :k]
        _, j = hidden_positions(clean(pred), occlusion, body)
        far[occlusion] = (j[:, :, None] - j[:, None]).norm(dim=-1).mean(-1).sum(2).double()
    chance = torch.tensor([math.comb(k - r - 1, half - 1) / math.comb(k, half) for r in range(k)], dtype=torch.float64)

    def chosen(score):  # the `half` hypotheses of lowest score, per occlusion: mean, best, the first one [n]
        rows = []
        for occlusion in OCCLUSIONS:
            e = error[occlusion].gather(1, score[occlusion].argsort(1))
            rows.append(torch.stack([e[:, :half].mean(1), e[:, :half].min(1).values, e[:, 0]]))
        return torch.stack(rows).mean(0).numpy()

    random = torch.stack([torch.stack([error[o].mean(1), (error[o].sort(1).values * chance).sum(1), error[o].mean(1)])
                          for o in OCCLUSIONS]).mean(0).numpy()
    central = chosen(far)
    print(f"{args.row}, the first {k} hypotheses: {args.title}, {n} poses x {len(OCCLUSIONS)} occlusions (MPVPE mm; "
          "log p in nats, relative to the uniform distribution)\n")
    print(f"| level t | truth, log p | hypotheses, log p | truth minus the median hypothesis, by occlusion ("
          + " / ".join(OCCLUSIONS) + ") | mean rank of the truth / K (0.5 if uniform) |\n|---|---|---|---|---|")
    ranks = {}
    for t in levels:
        truth, hyp = data["truth"][t], data["hypotheses"][t]
        ranks[t] = torch.stack([(hyp[o] < truth[:, None]).sum(1) for o in OCCLUSIONS])  # [occlusions, n]
        gaps = " / ".join(f"{(truth - hyp[o].median(1).values).mean():+.2f}" for o in OCCLUSIONS)
        print(f"| {t:g} | {truth.mean():.2f} | {torch.stack([hyp[o] for o in OCCLUSIONS]).mean():.2f} | {gaps} | "
              f"{ranks[t].double().mean() / k:.3f} |")
    print(f"\nRank of the truth among its {k} hypotheses (% of the cases; uniform: {100 / (k + 1):.1f} each)\n\n"
          "| level t | " + " | ".join(str(r) for r in range(k + 1)) + " |\n|---|" + "---|" * (k + 1))
    for t in levels:
        share = torch.bincount(ranks[t].flatten(), minlength=k + 1).double() / ranks[t].numel()
        print(f"| {t:g} | " + " | ".join(f"{100 * s:.1f}" for s in share) + " |")
    print("\nWithin a pose: Spearman's correlation of log p with the error of the hypothesis and with its distance to "
          "the others (mean over the cases)\n\n| level t | log p and MPVPE | log p and distance to the others |\n"
          "|---|---|---|")
    for t in levels:
        hyp = data["hypotheses"][t]
        a = torch.stack([spearman(hyp[o], error[o]) for o in OCCLUSIONS]).mean(0).numpy()
        b = torch.stack([spearman(hyp[o], far[o]) for o in OCCLUSIONS]).mean(0).numpy()
        print(f"| {t:g} | {interval(a)} | {interval(b)} |")
    print(f"\nSelection of {half} of the {k} (MPVPE mm): mean / best of {half} / the first one alone; differences "
          f"paired over the poses\n\n| chosen | mean | best of {half} | first | Δ mean against random [95%] | Δ best "
          "against random [95%] | Δ mean against the most central [95%] | Δ best against the most central [95%] |\n"
          "|---|---|---|---|---|---|---|---|")
    print(f"| {half} at random (expected) | {random[0].mean():.2f} | {random[1].mean():.2f} | {random[2].mean():.2f} "
          "| | | | |")
    print(f"| the {half} most central | {central[0].mean():.2f} | {central[1].mean():.2f} | {central[2].mean():.2f} | "
          f"{interval(central[0] - random[0])} | {interval(central[1] - random[1])} | | |")
    for t in levels:
        s = chosen({o: -data["hypotheses"][t][o] for o in OCCLUSIONS})
        print(f"| highest log p, t = {t:g} | {s[0].mean():.2f} | {s[1].mean():.2f} | {s[2].mean():.2f} | "
              f"{interval(s[0] - random[0])} | {interval(s[1] - random[1])} | {interval(s[0] - central[0])} | "
              f"{interval(s[1] - central[1])} |")


def cmd_front(args):
    from hp.evaluation.completion import OCCLUSIONS, Body
    from reduce import TAUS, at_apd, dialled, measure
    from spread_dial import clean, hidden_positions

    data = torch.load(density_file(args.name, args.k), weights_only=True)
    k, levels, body = data["k"], data["levels"], Body()
    n, half = len(data["truth"][levels[0]]), data["k"] // 2
    gt = args.gt[:n]
    names = ["most central"] + [f"highest log p, t = {t:g}" for t in levels]
    chosen, plain = {name: [] for name in names}, []  # per occlusion: [3, n] and [taus, 3, n]
    for occlusion in OCCLUSIONS:
        pred = torch.load(args.rows / args.row / f"{occlusion}.pt", weights_only=True)["pred"][:n, :k]
        parts, dial = {name: [] for name in names}, []
        for i in range(0, n, args.batch):
            x = clean(pred[i:i + args.batch])
            v_gt, _ = hidden_positions(gt[i:i + args.batch], occlusion, body)
            v, j = hidden_positions(x, occlusion, body)
            far = (j[:, :, None] - j[:, None]).norm(dim=-1).mean(-1).sum(2)
            scores = {names[0]: far} | {name: -data["hypotheses"][t][occlusion][i:i + args.batch]
                                        for name, t in zip(names[1:], levels)}
            everything = torch.ones(len(x), half, dtype=torch.bool)
            for name, score in scores.items():
                pick = score.argsort(1)[:, :half]
                index = pick[:, :, None, None]
                parts[name].append(measure(v.gather(1, index.expand(-1, -1, *v.shape[2:])),
                                           j.gather(1, index.expand(-1, -1, *j.shape[2:])), v_gt, everything))
            dial.append(torch.stack([measure(*hidden_positions(moved, occlusion, body), v_gt, everything)
                                     for moved in dialled(x[:, :half], everything, TAUS)]))
        for name in names:
            chosen[name].append(torch.cat(parts[name], -1))
        plain.append(torch.cat(dial, -1))
        print(f"{occlusion}: done", file=sys.stderr, flush=True)
    plain = torch.stack(plain).mean(0).numpy()  # [taus, 3, n]
    apd = plain[:, 2].mean(1)
    print(f"{args.row}, {half} of the first {k} hypotheses: {args.title}, {n} poses x {len(OCCLUSIONS)} occlusions "
          f"(MPVPE mm, APD cm). The first {half}: " + " / ".join(f"{z.mean():.2f}" for z in plain[-1])
          + f"\n\n| chosen | mean | best of {half} | APD | the first {half} at that APD: tau | mean | best | Δ mean "
          "[95%] | Δ best [95%] |\n|---|---|---|---|---|---|---|---|---|")
    for name in names:
        z = torch.stack(chosen[name]).mean(0).numpy()
        i, w = at_apd(apd, z[2].mean())
        same = (1 - w) * plain[i] + w * plain[i + 1]
        tau = (1 - w) * TAUS[i] + w * TAUS[i + 1]
        print(f"| {name} | " + " | ".join(f"{q.mean():.2f}" for q in z) + f" | {tau:.2f} | {same[0].mean():.2f} | "
              f"{same[1].mean():.2f} | {interval(z[0] - same[0])} | {interval(z[1] - same[1])} |")


def cmd_select(args):
    from cluster_dial import kmeans
    from hp.evaluation.completion import OCCLUSIONS, Body
    from reduce import CALLS, TAUS, at_apd, centres_of, dialled, measure
    from spread_dial import clean, hidden_positions

    data = torch.load(density_file(args.name, args.samples), weights_only=True)
    level, body, k = data["levels"][0], Body(), args.keep
    n = len(data["truth"][level])
    gt = args.gt[:n]
    counts = [c for c in args.counts if k < c <= data["k"]]
    names = [f"{c} -> {k} by log p" for c in counts] + [f"{max(counts)} -> {2 * k} by log p, then {k} centres"]
    refs = {"first": f"first {k} of the row"} | {r: r for r in args.references}
    chosen, moved = {name: [] for name in names}, {r: [] for r in refs}  # per occlusion: [3, n] and [taus, 3, n]
    everything = None
    for occlusion in OCCLUSIONS:
        pred = torch.load(args.rows / args.row / f"{occlusion}.pt", weights_only=True)["pred"][:n]
        others = {r: torch.load(args.others / r / f"{occlusion}.pt", weights_only=True)["pred"][:n, :k]
                  for r in args.references}
        log_p = data["hypotheses"][level][occlusion]
        parts, dial = {name: [] for name in names}, {r: [] for r in refs}
        for i in range(0, n, args.batch):
            x = clean(pred[i:i + args.batch])
            v_gt, _ = hidden_positions(gt[i:i + args.batch], occlusion, body)
            everything = torch.ones(len(x), k, dtype=torch.bool)

            def best(count, keep):  # the `keep` samples of highest log p among the first `count`
                pick = (-log_p[i:i + args.batch, :count]).argsort(1)[:, :keep]
                return x.gather(1, pick[:, :, None, None, None].expand(-1, -1, *x.shape[2:]))

            for name, count in zip(names, counts):
                parts[name].append(measure(*hidden_positions(best(count, k), occlusion, body), v_gt, everything))
            kept = best(max(counts), 2 * k)
            _, j = hidden_positions(kept, occlusion, body)
            centres, used = centres_of(kept, kmeans(j.flatten(2).double(), k), k)
            parts[names[-1]].append(measure(*hidden_positions(centres, occlusion, body), v_gt, used))
            for r in refs:
                poses = x[:, :k] if r == "first" else clean(others[r][i:i + args.batch])
                dial[r].append(torch.stack([measure(*hidden_positions(z, occlusion, body), v_gt, everything)
                                            for z in dialled(poses, everything, TAUS)]))
        for name in names:
            chosen[name].append(torch.cat(parts[name], -1))
        for r in refs:
            moved[r].append(torch.cat(dial[r], -1))
        print(f"{occlusion}: done", file=sys.stderr, flush=True)
    chosen = {name: torch.stack(z).mean(0).numpy() for name, z in chosen.items()}  # over the occlusions
    moved = {r: torch.stack(z).mean(0).numpy() for r, z in moved.items()}
    calls = dict(zip(names, [CALLS * c // k for c in counts] + [CALLS * max(counts) // k]))
    print(f"{args.row}: {args.title}, {n} poses x {len(OCCLUSIONS)} occlusions, K = {k} hypotheses (MPVPE mm, APD "
          f"cm); log p at t = {level:g}. Calls: those of the sampler per hypothesis.\n\n| hypotheses | calls | mean | "
          f"best of {k} | APD |\n|---|---|---|---|---|")
    for r, label in refs.items():
        print(f"| {label} | {CALLS if r == 'first' else ''} | " + " | ".join(f"{z.mean():.2f}" for z in moved[r][-1])
              + " |")
    for name in names:
        print(f"| {name} | {calls[name]} | " + " | ".join(f"{z.mean():.2f}" for z in chosen[name]) + " |")
    for r, label in refs.items():
        apd = moved[r][:, 2].mean(1)
        print(f"\nAgainst {label} moved to the same APD, paired over the poses\n\n| hypotheses | calls | APD | tau of "
              f"{label} | its mean | its best of {k} | Δ mean [95%] | Δ best [95%] |\n"
              "|---|---|---|---|---|---|---|---|")
        for name in names:
            z = chosen[name]
            i, w = at_apd(apd, z[2].mean())
            same = (1 - w) * moved[r][i] + w * moved[r][i + 1]
            tau = (1 - w) * TAUS[i] + w * TAUS[i + 1]
            note = "" if apd[0] <= z[2].mean() <= apd[-1] else " (outside the taus)"
            print(f"| {name} | {calls[name]} | {z[2].mean():.2f} | {tau:.2f}{note} | {same[0].mean():.2f} | "
                  f"{same[1].mean():.2f} | {interval(z[0] - same[0])} | {interval(z[1] - same[1])} |")
    torch.save({"chosen": {name: torch.from_numpy(z) for name, z in chosen.items()},
                "moved": {r: torch.from_numpy(z) for r, z in moved.items()}, "taus": TAUS},
               OUT / f"select_{args.name}.pt")
    print(f"\nwritten {OUT / f'select_{args.name}.pt'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["run", "summary", "front", "select"])
    parser.add_argument("--row", help="the row of samples (default: kx123 at t91r5 with 30 samples, of the split)")
    parser.add_argument("--k", type=int, default=10, help="the first K hypotheses of the row")
    parser.add_argument("--samples", type=int, default=30, help="select: the K of the density file to read")
    parser.add_argument("--keep", type=int, default=10, help="select: hypotheses kept")
    parser.add_argument("--counts", type=int, nargs="+", default=[20, 30], help="select: among the first n samples")
    parser.add_argument("--references", nargs="*", help="select: rows to compare with (default: kx123 at t14)")
    parser.add_argument("--levels", type=float, nargs="+", default=list(LEVELS), help="noise levels t; 0: model.eps")
    parser.add_argument("--split", choices=["valid", "test"], default="valid")
    parser.add_argument("--poses", type=int, default=1000, help="the first n poses (test: 5000 is all of them)")
    parser.add_argument("--batch", type=int, default=1000)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--force", action="store_true", help="run: compute again what is already in the file")
    args = parser.parse_args()
    args.rows, args.others, args.gt, args.title, tag, suffix = source(args.split, args.poses)
    args.row = args.row or f"kx123_{tag}_t91r5_k30"
    args.name = args.row + suffix  # in the names of the output files
    args.references = args.references if args.references is not None else [f"kx123_{tag}_t14"]
    commands = {"run": cmd_run, "summary": cmd_summary, "front": cmd_front, "select": cmd_select}
    commands[args.command](args)


if __name__ == "__main__":
    main()
