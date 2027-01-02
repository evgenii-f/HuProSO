"""N samples of inpainting + DPS reduced to K hypotheses by the centres of their clusters, against RePaint's repeats
at the same network calls. VALIDATION (V4: 1000 poses, MPVPE mm, APD cm); --split test: see the end.

cluster_dial.py (part quantize) found on cached rows that m centres of the clusters of 10 hypotheses beat m of the 10
at random in the mean and in best of m at the same APD. That costs 10 / m times the calls. Here the protocol's K = 10:
the cascade kx123 at t91r5 (r = 5 repeats, 2000 calls per sample) draws N = 30 samples per pose and occlusion, which
are reduced to 10 poses:

    clusters     k-means with K clusters on the positions of the hidden joints of the N samples (farthest-point start);
    centres      the Karcher mean of each cluster, per joint on SO(3): the K hypotheses;
    dial         the centres moved along the geodesics towards their own Karcher mean, x_k(tau) = c exp(tau log(c^-1
                 x_k)); tau = 1 leaves them. It sets the APD, so that rows are compared at the same APD.

Rows of the comparison, all on the same poses:
    kx123 V4 t14            r = 15, 6000 calls per hypothesis: the same calls as 30 samples at t91r5 for 10 hypotheses;
    first 10 of the 30      t91r5 itself (2000 calls), with the same dial: what the dial alone gives;
    20 -> 10, 30 -> 10      the centres, from the first 20 (4000 calls per hypothesis) and from all 30 (6000).

Rule, written before the run: the reduction goes on (to a reduction at a middle noise level) if 30 -> 10 at the APD of
kx123 V4 t14 has a mean that is not worse than t14's and a lower best of 10, the interval of best of 10 excluding 0.
The mean decides, best of 10 and APD follow (the mean first, as in the choice of the completion settings).

    python explore/evaluation/smc_modes/reduce.py run --device cuda:0       # one setting, about 45 min on a 4090
    python explore/evaluation/smc_modes/reduce.py summary                   # CPU, minutes

Row: "kx123 V4 t91r5 k30" in the completion cache (valid/). Output of the summary:
~/data/experiments/completion/smc_modes/reduce_<row>.pt (per pose values of every variant and tau).

--split test --poses 1000 (2026-12-23): the same on the first 1000 test poses, once, to see how the differences found
on V4 carry over to the test; nothing is chosen by it. Row "kx123 T t91r5 k30" in test_first1000/, against the first
1000 poses of kx123_T_t14. Read by the same rule as above; the rule of the density is in density_rank.py.

    python explore/evaluation/smc_modes/reduce.py run --split test --poses 1000 --device cuda:0
    python explore/evaluation/smc_modes/reduce.py summary --split test --poses 1000
"""
import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import roma
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(Path(__file__).resolve().parent), str(ROOT / "scripts"), str(ROOT / "explore/noise_expert"),
                str(ROOT / "explore/evaluation/completion_diagnostics")]

from cluster_dial import OUT, at_apd, interval, kmeans, source  # noqa: E402

MODEL = Path("~/data/experiments/noise_expert/band/kx123").expanduser()
TAUS = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
CALLS = 2000  # network calls per sample at t91r5 (400 steps, r = 5)


def row_name(samples: int, split: str = "valid") -> str:
    return f"kx123 {'V4' if split == 'valid' else 'T'} t91r5 k{samples}"


def cmd_run(args):
    import expert_grid as E
    from hp.evaluation.completion import test_poses

    row = row_name(args.samples, args.split)
    if args.split == "valid":
        where = ["--split", "valid", "--rotations", E.V4]
    else:  # as the test rows of expert_grid.py; the first --poses test poses unless that is all of them
        where = ["--split", "test", "--together", "--batch", "250"]
        where += ["--poses", str(args.poses)] if args.poses < len(test_poses()) else []
    subprocess.run([sys.executable, "-u", str(ROOT / "scripts/evaluate.py"), "completion", "--run", f"{row}={MODEL}",
                    "--like", E.POINT, "--set", *E.T91R5, *where, "--k", str(args.samples), "--device", args.device],
                   check=True, cwd=ROOT)
    print(f"{row} done", flush=True)


def centres_of(x: torch.Tensor, labels: torch.Tensor, m: int, iterations: int = 30):
    """(centres [n, m, J, 3, 3], used [n, m]): the Karcher mean of every cluster of x [n, N, J, 3, 3] per joint, and
    whether the cluster has members (the centre of an empty one is not used)."""
    out, used = [], []
    for c in range(m):
        w = (labels == c).to(x.dtype)  # [n, N]
        total = w.sum(1).clamp(min=1)[:, None, None]
        centre = roma.special_procrustes((w[:, :, None, None, None] * x).sum(1) + 1e-9 * torch.eye(3, dtype=x.dtype))
        for _ in range(iterations):
            log = roma.rotmat_to_rotvec(centre.transpose(-1, -2)[:, None] @ x)  # [n, N, J, 3]
            centre = centre @ roma.rotvec_to_rotmat((w[:, :, None, None] * log).sum(1) / total)
        out.append(centre)
        used.append(w.sum(1) > 0)
    return torch.stack(out, 1), torch.stack(used, 1)


def dialled(x: torch.Tensor, used: torch.Tensor, taus, iterations: int = 30):
    """The poses x [n, K, J, 3, 3] moved towards the Karcher mean of the used ones, for every tau."""
    w = used.to(x.dtype) / used.sum(1, keepdim=True)
    middle = roma.special_procrustes((w[:, :, None, None, None] * x).sum(1))
    for _ in range(iterations):
        log = roma.rotmat_to_rotvec(middle.transpose(-1, -2)[:, None] @ x)
        middle = middle @ roma.rotvec_to_rotmat((w[:, :, None, None] * log).sum(1))
    log = roma.rotmat_to_rotvec(middle.transpose(-1, -2)[:, None] @ x)
    return [x if tau == 1 else middle[:, None] @ roma.rotvec_to_rotmat(tau * log) for tau in taus]


def measure(v, j, v_gt, used):
    """[3, n]: MPVPE mean and best (mm) and APD (cm) over the used hypotheses of v [n, K, V, 3], j [n, K, H, 3]."""
    count = used.sum(1).double()
    error = (v - v_gt[:, None]).norm(dim=-1).mean(-1).double()
    pairs = (j[:, :, None] - j[:, None]).norm(dim=-1).mean(-1).double() * (used[:, :, None] & used[:, None])
    return torch.stack([(error * used).sum(1) / count, error.masked_fill(~used, float("inf")).min(1).values,
                        pairs.sum((1, 2)) / (count * (count - 1)) / 10])


def cmd_summary(args):
    from hp.evaluation.completion import OCCLUSIONS, Body
    from spread_dial import clean, hidden_positions

    row = args.row or row_name(args.samples, args.split).replace(" ", "_")
    rows, others, gt, title, tag, suffix = source(args.split, args.poses)
    args.references = args.references if args.references is not None else [f"kx123_{tag}_t14"]
    body, k = Body(), args.k
    counts = [n for n in args.counts if n > k]
    names = [f"first {k}"] + [f"{n} -> {k}" for n in counts]
    values = {name: [] for name in names + args.references}  # per occlusion: [taus, 3, n] or [3, n] of a reference
    empty = {name: 0.0 for name in names}
    for occlusion in OCCLUSIONS:
        pred = torch.load(rows / row / f"{occlusion}.pt", weights_only=True)["pred"][:args.poses]
        assert pred.shape[1] >= max(counts + [k]), f"{row} has {pred.shape[1]} samples"
        refs = {r: torch.load(others / r / f"{occlusion}.pt", weights_only=True)["pred"][:args.poses, :k]
                for r in args.references}
        parts = {name: [] for name in values}
        for i in range(0, len(pred), args.chunk):
            x = clean(pred[i:i + args.chunk])
            v_gt, _ = hidden_positions(gt[i:i + args.chunk], occlusion, body)
            everything = torch.ones(len(x), k, dtype=torch.bool)
            sets = {names[0]: (x[:, :k], everything)}
            _, j = hidden_positions(x[:, :max(counts)], occlusion, body) if counts else (None, None)
            for n in counts:
                labels = kmeans(j[:, :n].flatten(2).double(), k)
                sets[f"{n} -> {k}"] = centres_of(x[:, :n], labels, k)
            for name, (poses, used) in sets.items():
                empty[name] += float((~used).any(1).sum())
                parts[name].append(torch.stack([measure(*hidden_positions(moved, occlusion, body), v_gt, used)
                                                for moved in dialled(poses, used, TAUS)]))
            for r, p in refs.items():
                parts[r].append(measure(*hidden_positions(clean(p[i:i + args.chunk]), occlusion, body), v_gt,
                                        everything))
        for name in values:
            values[name].append(torch.cat(parts[name], -1))
        print(f"{row} / {occlusion}: done", file=sys.stderr, flush=True)
    values = {name: torch.stack(z).mean(0).numpy() for name, z in values.items()}  # over the occlusions
    poses = values[names[0]].shape[-1]
    calls = {names[0]: CALLS} | {f"{n} -> {k}": CALLS * n // k for n in counts}
    print(f"\n## {row}: {title}, {poses} poses x {len(OCCLUSIONS)} occlusions, K = {k} hypotheses (MPVPE mm, APD "
          f"cm)\n\n| hypotheses | calls per hypothesis | tau | mean | best of {k} | APD |\n|---|---|---|---|---|---|")
    for r in args.references:
        print(f"| {r} | | | " + " | ".join(f"{z.mean():.2f}" for z in values[r]) + " |")
    for name in names:
        for t, tau in enumerate(TAUS):
            print(f"| {name} | {calls[name]} | {tau:g} | " + " | ".join(f"{z.mean():.2f}" for z in values[name][t])
                  + " |")
    for name in names[1:]:
        print(f"\n{name}: {100 * empty[name] / (poses * len(OCCLUSIONS)):.2f}% of the cases have an empty cluster "
              f"(fewer than {k} hypotheses there)")
    targets = {r: values[r] for r in args.references} | {f"{names[0]} (tau 1)": values[names[0]][-1]}
    for target, ref in targets.items():
        print(f"\nAt the APD of {target} ({ref[2].mean():.2f} cm; mean {ref[0].mean():.2f}, best {ref[1].mean():.2f}), "
              f"paired over the poses, minus that row\n\n| hypotheses | calls per hypothesis | tau | mean | best of "
              f"{k} | Δ mean [95%] | Δ best [95%] |\n|---|---|---|---|---|---|---|")
        for name in names:
            apd = values[name][:, 2].mean(1)
            i, w = at_apd(apd, ref[2].mean())
            same = (1 - w) * values[name][i] + w * values[name][i + 1]
            note = "" if apd[0] <= ref[2].mean() <= apd[-1] else " (outside the taus)"
            tau = (1 - w) * TAUS[i] + w * TAUS[i + 1]
            print(f"| {name} | {calls[name]} | {tau:.2f}{note} | {same[0].mean():.2f} | "
                  f"{same[1].mean():.2f} | {interval(same[0] - ref[0])} | {interval(same[1] - ref[1])} |")
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"reduce_{row}{suffix}.pt"
    torch.save({name: torch.from_numpy(z) for name, z in values.items()} | {"taus": TAUS}, out)
    print(f"\nwritten {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["run", "summary"])
    parser.add_argument("--samples", type=int, default=30, help="N samples per pose and occlusion of the row")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--row", help="summary: the folder of the row of samples (default: that of --samples)")
    parser.add_argument("--k", type=int, default=10, help="hypotheses after the reduction")
    parser.add_argument("--counts", type=int, nargs="+", default=[20, 30], help="reduce the first n samples")
    parser.add_argument("--references", nargs="*", help="rows to compare with, first K (default: kx123 at t14)")
    parser.add_argument("--split", choices=["valid", "test"], default="valid")
    parser.add_argument("--poses", type=int, default=1000, help="the first n poses (test: 5000 is all of them)")
    parser.add_argument("--chunk", type=int, default=250)
    args = parser.parse_args()
    {"run": cmd_run, "summary": cmd_summary}[args.command](args)


if __name__ == "__main__":
    main()
