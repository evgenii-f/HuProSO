"""Are the parts of a completion independent given the visible joints? VALIDATION (V4: 1000 poses, K = 10).

A block resampling (a crossover by body parts inside an SMC: the left limb of one particle with the right limb of
another) is sound only if the hidden parts are close to independent given the visible joints. A hybrid of two
samples of one pose tests that without a new sampler: part A of sample k with part B of sample k + s (all other
joints are visible and the same in every sample). The MPVPE cannot test it, being a sum over the parts; the density
of the model can. If the samples come from p(A, B | visible), then

    E log p(hybrid) - E log p(sample) = -(I(A; B) + KL(p_A p_B || p_AB)) <= 0,

zero only for independent parts. `run` computes log p at the model's eps (density_rank.log_density) of K hybrids per
pose and shift s; the log p of the samples themselves is in the density file of density_rank.py.

Splits: legs and arms into left and right; trunk into the spine and the two shoulders (parts of one chain, expected
to depend on each other: the contrast). Row: kx123_V4_t91r5_k30, its first K samples.

`summary` reads, per split: the log p of the hybrids minus the mean of their two parents (paired over the poses),
next to the spread of log p among the samples of a pose and to the truth; how often a hybrid is below all K samples
(1 / (K + 1) if it looked like one more sample); and the mean, best of K and APD of the K hybrids of a shift against
the K samples.

Rule, written before the run: block resampling by limb is built next if, for legs and for arms, the hybrids are
below their parents by less than half of the spread (standard deviation) of log p among the samples of a pose, the
interval included. trunk is read next to it, not by the rule.

    python explore/evaluation/smc_modes/hybrids.py run --device cuda:0      # started again: continues, or "there"
    python explore/evaluation/smc_modes/hybrids.py summary

Output: ~/data/experiments/completion/smc_modes/hybrids_<row>.pt.
"""
import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(Path(__file__).resolve().parent), str(ROOT / "explore/evaluation/completion_diagnostics")]

from cluster_dial import CACHE, OUT, V4, interval  # noqa: E402
from density_rank import MODEL, density_file, log_density  # noqa: E402

SPLITS = {  # part A, part B: joints among the 21, 0-based (hp.evaluation.completion.OCCLUSIONS)
    "legs": ((0, 3, 6, 9), (1, 4, 7, 10)),
    "arms": ((12, 15, 17, 19), (13, 16, 18, 20)),
    "trunk": ((2, 5, 8), (15, 16)),
}
SHIFTS = (1, 3, 7)


def hybrids(x: torch.Tensor, part, shift: int) -> torch.Tensor:
    """x [n, K, 21, 3, 3] with the joints of `part` taken from the sample `shift` places further (cyclic)."""
    out = x.clone()
    out[:, :, list(part)] = x.roll(-shift, 1)[:, :, list(part)]
    return out


def samples(row: str, occlusion: str, poses: int, k: int) -> torch.Tensor:
    from spread_dial import clean

    return clean(torch.load(CACHE / row / f"{occlusion}.pt", weights_only=True)["pred"][:poses, :k])


def cmd_run(args):
    from hp.evaluation.completion import KEEP, OCCLUSIONS
    from hp.models.io import load_model

    assert all(sorted(a + b) == sorted(OCCLUSIONS[o]) for o, (a, b) in SPLITS.items())
    path = OUT / f"hybrids_{args.row}.pt"
    out = {"k": args.k, "shifts": list(SHIFTS), "poses": args.poses, "log_p": {}}
    if path.exists() and not args.force:  # a second start continues, and does nothing if all is there
        old = torch.load(path, weights_only=True)
        if (old["k"], old["shifts"], old["poses"]) != (out["k"], out["shifts"], out["poses"]):
            raise SystemExit(f"{path} was made with other settings (--force computes it again)")
        out = old
        if all(o in out["log_p"] for o in SPLITS):
            print(f"{path}: there (--force computes it again)", flush=True)
            return
    model = load_model(MODEL, device=args.device, weights="weights_ema").eval()
    for occlusion, (_, part) in SPLITS.items():
        if occlusion in out["log_p"]:
            print(f"{occlusion}: there", flush=True)
            continue
        x = samples(args.row, occlusion, args.poses, args.k)
        values = []
        for shift in SHIFTS:
            h = hybrids(x, part, shift)[:, :, KEEP].flatten(0, 1)
            values.append(torch.cat([log_density(model, h[i:i + args.batch], model.eps)
                                     for i in range(0, len(h), args.batch)]).view(len(x), args.k))
        out["log_p"][occlusion] = torch.stack(values)  # [shifts, n, K]
        print(f"{occlusion}: hybrids, log p {out['log_p'][occlusion].mean():.2f} nats", flush=True)
        OUT.mkdir(parents=True, exist_ok=True)
        torch.save(out, path.with_suffix(".tmp"))  # never a half-written file in the place of a whole one
        path.with_suffix(".tmp").replace(path)
    print(f"written {path}", flush=True)


def cmd_summary(args):
    from hp.evaluation.completion import OCCLUSIONS, Body, valid_poses
    from reduce import measure
    from spread_dial import hidden_positions

    data = torch.load(OUT / f"hybrids_{args.row}.pt", weights_only=True)
    k, n, body = data["k"], data["poses"], Body()
    own = next(torch.load(density_file(args.row, c), weights_only=True) for c in (30, 10)
               if density_file(args.row, c).exists())
    level = own["levels"][0]
    gt, everything = valid_poses(V4)[:n], torch.ones(n, k, dtype=torch.bool)
    print(f"{args.row}, hybrids of the first {k} samples (shifts {', '.join(map(str, data['shifts']))}): validation "
          f"V4, {n} poses; log p at t = {level:g} in nats, MPVPE mm, APD cm\n")
    density, errors = [], []
    for occlusion, (_, part) in SPLITS.items():
        log_p = own["hypotheses"][level][occlusion][:n, :k].double()  # [n, K]
        hybrid = data["log_p"][occlusion].double()  # [shifts, n, K]
        parents = torch.stack([(log_p + log_p.roll(-s, 1)) / 2 for s in data["shifts"]])
        drop = (hybrid - parents).mean((0, 2)).numpy()
        spread = log_p.std(1).mean()
        truth = (own["truth"][level][:n].double() - log_p.mean(1)).mean()
        below = (hybrid < log_p.min(1).values[None, :, None]).double().mean()
        above = (hybrid > log_p.max(1).values[None, :, None]).double().mean()
        density.append(f"| {occlusion} | {log_p.mean():.2f} | {hybrid.mean():.2f} | {interval(drop)} | {spread:.2f} | "
                       f"{drop.mean() / spread:+.2f} | {truth:+.2f} | {100 * below:.1f} | {100 * above:.1f} |")
        x = samples(args.row, occlusion, n, k)
        v_gt, _ = hidden_positions(gt, occlusion, body)
        plain = measure(*hidden_positions(x, occlusion, body), v_gt, everything).numpy()  # [3, n]
        mixed = torch.stack([measure(*hidden_positions(hybrids(x, part, s), occlusion, body), v_gt, everything)
                             for s in data["shifts"]]).mean(0).numpy()
        errors.append(f"| {occlusion} | " + " / ".join(f"{z.mean():.2f}" for z in plain) + " | "
                      + " / ".join(f"{z.mean():.2f}" for z in mixed) + " | "
                      + " | ".join(interval(mixed[i] - plain[i]) for i in range(3)) + " |")
        print(f"{occlusion}: done", file=sys.stderr, flush=True)
    print("| split | log p, samples | log p, hybrids | hybrid minus the mean of its parents [95%] | spread of log p "
          "among the samples of a pose (sd) | drop / spread | truth minus the mean sample | hybrid below all "
          f"{k} samples (%; {100 / (k + 1):.1f} if one more sample) | above all (%) |\n" + "|---" * 9 + "|")
    print("\n".join(density))
    print(f"\n| split | samples: mean / best of {k} / APD | hybrids | Δ mean [95%] | Δ best of {k} [95%] | Δ APD "
          "[95%] |\n|---|---|---|---|---|---|")
    print("\n".join(errors))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["run", "summary"])
    parser.add_argument("--row", default="kx123_V4_t91r5_k30")
    parser.add_argument("--k", type=int, default=10, help="the first K samples of the row")
    parser.add_argument("--poses", type=int, default=1000)
    parser.add_argument("--batch", type=int, default=1000)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--force", action="store_true", help="run: compute again what is already in the file")
    args = parser.parse_args()
    {"run": cmd_run, "summary": cmd_summary}[args.command](args)


if __name__ == "__main__":
    main()
