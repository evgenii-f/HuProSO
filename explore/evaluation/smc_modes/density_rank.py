"""Does the density of the model tell the hypotheses of a completion apart? VALIDATION only (V4: 1000 poses, K = 10).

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

    python explore/evaluation/smc_modes/density_rank.py run --device cuda:0
    python explore/evaluation/smc_modes/density_rank.py summary
Output: ~/data/experiments/completion/smc_modes/density_<row>.pt.
"""
import argparse
import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(Path(__file__).resolve().parent), str(ROOT / "explore/evaluation/completion_diagnostics")]

from cluster_dial import CACHE, OUT, V4, interval  # noqa: E402

MODEL = Path("~/data/experiments/noise_expert/band/kx123").expanduser()
ROW = "kx123_V4_t91r5_k30"
LEVELS = (0.0, 0.01, 0.03)  # 0: the eps of the model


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
    from hp.evaluation.completion import KEEP, OCCLUSIONS, valid_poses
    from hp.models.io import load_model
    from spread_dial import clean

    model = load_model(MODEL, device=args.device, weights="weights_ema").eval()
    levels = [model.eps if t == 0 else t for t in args.levels]
    truth = clean(valid_poses(V4)[:args.poses].half())[:, KEEP]

    def density(x, start):
        return torch.cat([log_density(model, x[i:i + args.batch], start) for i in range(0, len(x), args.batch)])

    out = {"levels": levels, "k": args.k, "truth": {}, "hypotheses": {}}
    for t in levels:
        out["truth"][t] = density(truth, t)
        if t == model.eps:
            own = model.log_prob(truth[:8]).double().cpu()
            print(f"check: log_density at eps is off RSGM.log_prob by {(own - out['truth'][t][:8]).abs().max():.2e}")
        print(f"t = {t:g}: truth, log p {out['truth'][t].mean():.2f} nats", flush=True)
    for occlusion in OCCLUSIONS:
        pred = torch.load(CACHE / args.row / f"{occlusion}.pt", weights_only=True)["pred"][:args.poses, :args.k]
        x = clean(pred)[:, :, KEEP].flatten(0, 1)
        for t in levels:
            out["hypotheses"].setdefault(t, {})[occlusion] = density(x, t).view(len(pred), args.k)
            print(f"t = {t:g}: {occlusion}, log p {out['hypotheses'][t][occlusion].mean():.2f} nats", flush=True)
        OUT.mkdir(parents=True, exist_ok=True)
        torch.save(out, OUT / f"density_{args.row}.pt")
    print(f"written {OUT / f'density_{args.row}.pt'}", flush=True)


def spearman(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Spearman's correlation [n] of the rows of a and b [n, K] (no ties expected)."""
    ra, rb = a.argsort(1).argsort(1).double(), b.argsort(1).argsort(1).double()
    ra, rb = ra - ra.mean(1, keepdim=True), rb - rb.mean(1, keepdim=True)
    return (ra * rb).sum(1) / (ra.norm(dim=1) * rb.norm(dim=1))


def cmd_summary(args):
    from hp.evaluation.completion import OCCLUSIONS, Body
    from spread_dial import clean, hidden_positions

    data = torch.load(OUT / f"density_{args.row}.pt", weights_only=True)
    k, levels, body = data["k"], data["levels"], Body()
    n = len(data["truth"][levels[0]])
    half = k // 2
    error, far = {}, {}
    for occlusion in OCCLUSIONS:
        cached = torch.load(CACHE / args.row / f"{occlusion}_metrics.pt", weights_only=True)["plain"]["mpvpe"]
        e = torch.as_tensor(cached).double()[:n, :k]
        error[occlusion] = e * 1000 if e.mean() < 10 else e
        pred = torch.load(CACHE / args.row / f"{occlusion}.pt", weights_only=True)["pred"][:n, :k]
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
    print(f"{args.row}, the first {k} hypotheses: validation V4, {n} poses x {len(OCCLUSIONS)} occlusions (MPVPE mm; "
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


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["run", "summary"])
    parser.add_argument("--row", default=ROW)
    parser.add_argument("--k", type=int, default=10, help="the first K hypotheses of the row")
    parser.add_argument("--levels", type=float, nargs="+", default=list(LEVELS), help="noise levels t; 0: model.eps")
    parser.add_argument("--poses", type=int, default=1000)
    parser.add_argument("--batch", type=int, default=1000)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    {"run": cmd_run, "summary": cmd_summary}[args.command](args)


if __name__ == "__main__":
    main()
