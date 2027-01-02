"""Is there noise within the modes of the K hypotheses of a completion? A dial towards the centre of a cluster.

The spread dial (completion_diagnostics/spread_dial.py) moves every hypothesis towards the Karcher mean of all K: the
mean error falls and best of K rises, along the front. If the spread has two parts, between modes (the ambiguity of
the hidden part) and noise within a mode, then a procedure that removes only the second part should lower the mean
and best of K together. Here that procedure is imitated on cached rows, with no network call: the K hypotheses of a
pose and occlusion are split into m clusters (k-means on the positions of the hidden joints, farthest-point start),
and each hypothesis moves along the geodesic towards the Karcher mean c of its own cluster,

    x_k(tau) = c exp(tau log(c^-1 x_k))      tau = 0: at the centre of its cluster, 1: unchanged.

m = 1 is the spread dial. Read (VALIDATION, V4: 1000 poses, K = 10, MPVPE mm, APD cm):
    the table of a row         mean / best of K / APD of every (m, tau);
    against the dial           each cluster variant against the spread dial (m = 1) of the same row at the same APD
                               (tau of the dial interpolated), paired over the poses: the same hypotheses with the same
                               spread left, so a lower best of K means that what the clusters keep is worth more than
                               a uniform spread;
    S                          the change beyond s10's V4 front at the same APD against the row itself (tau = 1), as
                               explore/evaluation/tds/v4.py.
k-means splits any cloud, also one without modes: then the clusters keep the direction of the largest spread. The
part `synthetic` shows what the comparison gives for known cases (Euclidean, the same code): modes with noise, one
isotropic cloud, one cloud with a few long directions.

    PYTHONPATH=src python explore/evaluation/smc_modes/cluster_dial.py synthetic
    PYTHONPATH=src python explore/evaluation/smc_modes/cluster_dial.py rows --rows kx123_V4_t91r5 kx123_V4_t14
    PYTHONPATH=src python explore/evaluation/smc_modes/cluster_dial.py rows --rows kx123_V4_t91r5 --clusters 2 3 4 6 8
The part `centrality` asks what a selection could use, on the same rows: the K hypotheses of a pose are ranked by
their mean distance to the other K - 1 (hidden joints; rank 1 = the most central, a stand-in for a selection by the
density of the samples), and it prints the MPVPE by rank, how often each rank is the best of K, the shape of the
cloud (the share of the variance of the hidden joints in its largest directions) and the part of the squared error
of the centre that lies in the span of the hypotheses.

    PYTHONPATH=src python explore/evaluation/smc_modes/cluster_dial.py centrality --rows kx123_V4_t91r5 kx123_V4_t14
The part `quantize` asks whether a population can be used to cover the cloud instead of collapsing it: the K
hypotheses of a pose are replaced by the m < K centres of their clusters (the Karcher mean of each), and these m
poses are compared with m of the K drawn at random (the mean of the row, the expected best of m, the APD of the row).

    PYTHONPATH=src python explore/evaluation/smc_modes/cluster_dial.py quantize --rows kx123_V4_t91r5 kx123_V4_t14
Output: ~/data/experiments/completion/smc_modes/cluster_dial_<row>.pt (per pose values of every variant).
"""
import argparse
import math
import sys
from pathlib import Path

import numpy as np
import roma
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "explore/noise_expert"),
                str(ROOT / "explore/evaluation/completion_diagnostics")]

CACHE = Path("~/data/experiments/completion/cache/valid").expanduser()
OUT = Path("~/data/experiments/completion/smc_modes").expanduser()
V4 = "~/data/AMASS_rotations_v4"


def source(split: str, poses: int):
    """(folder of a row of samples, folder of the rows compared with, true poses [n, 21, 3, 3], name of the split in
    the titles, its tag in the names of rows, suffix of the output files). valid: V4. test: the first `poses` test poses; a row of
    fewer than all of them is in test_first<n>, the rows compared with are whole test rows, read up to n."""
    from hp.evaluation.completion import test_poses, valid_poses

    if split == "valid":
        return CACHE, CACHE, valid_poses(V4)[:poses], "validation V4", "V4", ""
    whole = len(test_poses())
    if poses >= whole:
        return CACHE.parent, CACHE.parent, test_poses(), f"TEST, all {whole} poses", "T", ""
    return (CACHE.parent / f"test_first{poses}", CACHE.parent, test_poses(n=poses), f"TEST, the first {poses} poses",
            "T", f"_first{poses}")
TAUS = (0.0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
CLUSTERS, CLUSTER_TAUS = (2, 3, 4), (0.0, 0.5)


def kmeans(f: torch.Tensor, m: int, iterations: int = 20) -> torch.Tensor:
    """Labels [n, K] of k-means with m clusters on the features f [n, K, D], per row of the batch; the first centre
    is the point nearest the mean, each next one the point farthest from the centres so far."""
    n, k, _ = f.shape
    rows = torch.arange(n)
    first = (f - f.mean(1, keepdim=True)).norm(dim=-1).argmin(1)
    centres = [f[rows, first]]
    for _ in range(m - 1):
        d = torch.stack([(f - c[:, None]).norm(dim=-1) for c in centres]).min(0).values
        centres.append(f[rows, d.argmax(1)])
    centres = torch.stack(centres, 1)  # [n, m, D]
    for _ in range(iterations):
        labels = torch.cdist(f, centres).argmin(2)  # [n, K]
        onehot = torch.nn.functional.one_hot(labels, m).to(f.dtype)  # [n, K, m]
        count = onehot.sum(1)  # [n, m]
        mean = torch.einsum("nkm,nkd->nmd", onehot, f) / count.clamp(min=1)[..., None]
        centres = torch.where(count[..., None] > 0, mean, centres)
    return labels


def cluster_centres(x: torch.Tensor, labels: torch.Tensor, m: int, iterations: int = 30) -> torch.Tensor:
    """For every hypothesis the Karcher mean [n, K, J, 3, 3] of the hypotheses x [n, K, J, 3, 3] of its cluster."""
    out = torch.zeros_like(x)
    for c in range(m):
        w = (labels == c).to(x.dtype)  # [n, K]
        total = w.sum(1).clamp(min=1)[:, None, None]
        centre = roma.special_procrustes((w[:, :, None, None, None] * x).sum(1) + 1e-9 * torch.eye(3, dtype=x.dtype))
        for _ in range(iterations):
            log = roma.rotmat_to_rotvec(centre.transpose(-1, -2)[:, None] @ x)  # [n, K, J, 3]
            centre = centre @ roma.rotvec_to_rotmat((w[:, :, None, None] * log).sum(1) / total)
        out = torch.where((labels == c)[:, :, None, None, None], centre[:, None], out)
    return out


def at_apd(apd: np.ndarray, target: float):
    """(lower index, weight of the upper one) of the dial values, sorted by rising APD, at the APD `target`."""
    i = int(np.clip(np.searchsorted(apd, target) - 1, 0, len(apd) - 2))
    return i, float(np.clip((target - apd[i]) / (apd[i + 1] - apd[i]), 0, 1))


def interval(d: np.ndarray) -> str:
    draws = np.random.default_rng(0).integers(0, len(d), (2000, len(d)))
    lo, hi = np.quantile(d[draws].mean(1), [0.025, 0.975])
    return f"{d.mean():+.2f} [{lo:+.2f}, {hi:+.2f}]"


def report(values: dict, front=None) -> None:
    """values[(m, tau)] = (mean, best, APD) per pose [n]."""
    dial = sorted((key for key in values if key[0] == 1), key=lambda key: values[key][2].mean())
    apd = np.array([values[key][2].mean() for key in dial])
    print("| clusters | tau | mean | best of K | APD |\n|---|---|---|---|---|")
    for key in sorted(values):
        print(f"| {key[0]} | {key[1]:g} | " + " | ".join(f"{x.mean():.2f}" for x in values[key]) + " |")
    print("\nCluster variants against the spread dial (1 cluster) of the same row at the same APD, paired over the "
          "poses\n\n| clusters | tau | APD | dial's tau there | Δ mean [95%] | Δ best of K [95%] |"
          + (" S against the row | S of the dial there |" if front else "") + "\n|---|---|---|---|---|---|"
          + ("---|---|" if front else ""))
    for key in sorted(k for k in values if k[0] > 1):
        v = values[key]
        i, w = at_apd(apd, v[2].mean())
        same = [(1 - w) * a + w * b for a, b in zip(values[dial[i]], values[dial[i + 1]])]
        tau = (1 - w) * dial[i][1] + w * dial[i + 1][1]
        line = (f"| {key[0]} | {key[1]:g} | {v[2].mean():.2f} | {tau:.2f} | {interval(v[0] - same[0])} | "
                f"{interval(v[1] - same[1])} |")
        if front:
            line += f" {front(v, values[1, 1.0]):+.2f} | {front(same, values[1, 1.0]):+.2f} |"
        print(line)


def cmd_synthetic(args):
    """Euclidean stand-ins of D dimensions, K hypotheses and the truth from the same distribution; the error is the
    distance divided by sqrt(D), APD the mean pairwise distance likewise."""
    g = torch.Generator().manual_seed(0)
    n, k, d = 2000, 10, 57
    randn = lambda *shape: torch.randn(*shape, generator=g, dtype=torch.float64)  # noqa: E731

    def modes(sep, noise, count=3):  # `count` modes per pose, the truth and each hypothesis in a random one
        centres = sep * randn(n, count, d)
        pick = torch.randint(count, (n, k + 1), generator=g)
        return centres[torch.arange(n)[:, None], pick] + noise * randn(n, k + 1, d)

    def cloud(scales):  # one Gaussian with the given standard deviation per direction
        return randn(n, k + 1, d) * scales

    long = torch.ones(d, dtype=torch.float64) * 0.5
    long[:3] = 3.0
    def parts(noise):  # two halves of the dimensions with 3 modes each, chosen independently: 9 combinations
        half = [modes(1.0, noise)[..., :d // 2], modes(1.0, noise)[..., :d - d // 2]]
        return torch.cat(half, -1)

    cases = {"3 modes (centres sd 1) with noise sd 0.5": modes(1.0, 0.5), "3 modes, noise sd 0.2": modes(1.0, 0.2),
             "two independent parts with 3 modes each, noise sd 0.2": parts(0.2),
             "one isotropic cloud": cloud(torch.ones(d, dtype=torch.float64)),
             "one cloud, 3 long directions (sd 3 against 0.5)": cloud(long)}
    for name, sample in cases.items():
        x, truth = sample[:, :k], sample[:, k]
        values = {}
        for m in (1,) + tuple(args.clusters):
            labels = kmeans(x, m)
            onehot = torch.nn.functional.one_hot(labels, m).double()
            centre = torch.einsum("nkm,nmd->nkd", onehot, torch.einsum("nkm,nkd->nmd", onehot, x)
                                  / onehot.sum(1).clamp(min=1)[..., None])
            for tau in (TAUS if m == 1 else CLUSTER_TAUS):
                y = centre + tau * (x - centre)
                error = (y - truth[:, None]).norm(dim=-1) / d ** 0.5
                apd = torch.cdist(y, y).sum((1, 2)) / (k * (k - 1)) / d ** 0.5
                values[m, tau] = (error.mean(1).numpy(), error.min(1).values.numpy(), apd.numpy())
        print(f"\n## {name} ({n} draws, K = {k}, D = {d})\n")
        report(values)


def cmd_rows(args):
    import expert_grid as E
    from front_gap import at, front, per_pose
    from hp.evaluation.completion import OCCLUSIONS, Body, valid_poses
    from spread_dial import clean, hidden_positions, scores

    tags = {"fw14": "t14", "fb91": "t91r5"}
    points = [tuple(x.mean() for x in per_pose(E.v4_row(f"s10 V4 {tags.get(p['tag'], p['tag'])}")))
              for p in E.front_points()]
    points = [(m, a, b) for m, b, a in points]  # per_pose gives (mean, best, APD); front wants (mean, APD, best)
    F, G = front(points, 0), front(points, 2)

    def gain(v, c):  # S of v against c
        a0 = c[2].mean()
        dm, db, da = ((x - b).mean() for x, b in zip(v, c))
        return ((dm - (at(F, a0 + da) - at(F, a0))) + (db - (at(G, a0 + da) - at(G, a0)))) / 2

    gt, body = valid_poses(V4), Body()
    variants = [(1, tau) for tau in TAUS] + [(m, tau) for m in args.clusters for tau in CLUSTER_TAUS]
    print(f"s10's V4 front: {len(F)} points for the mean, APD {F[0, 0]:.2f} to {F[-1, 0]:.2f} cm; {len(G)} for best "
          f"of K, APD {G[0, 0]:.2f} to {G[-1, 0]:.2f} cm (constant outside: S there is not a comparison with a front)")
    OUT.mkdir(parents=True, exist_ok=True)
    for row in args.rows:
        per = {key: [] for key in variants}  # per occlusion: (mean, best, APD) [n]
        sizes, off = [], 0.0
        for occlusion in OCCLUSIONS:
            pred = torch.load(CACHE / row / f"{occlusion}.pt", weights_only=True)["pred"][:args.poses]
            parts = {key: [] for key in variants}
            for i in range(0, len(pred), args.chunk):
                x = clean(pred[i:i + args.chunk])
                v_gt, j_gt = hidden_positions(gt[i:i + args.chunk], occlusion, body)
                v, j = hidden_positions(x, occlusion, body)
                for m in (1,) + tuple(args.clusters):
                    labels = kmeans(j.flatten(2).double(), m)
                    if m > 1:
                        sizes.append(torch.nn.functional.one_hot(labels, m).sum(1).sort(1, descending=True).values)
                    centre = cluster_centres(x, labels, m)
                    log = roma.rotmat_to_rotvec(centre.transpose(-1, -2) @ x)
                    for tau in (TAUS if m == 1 else CLUSTER_TAUS):
                        moved = (v, j) if tau == 1 else hidden_positions(centre @ roma.rotvec_to_rotmat(tau * log),
                                                                         occlusion, body)
                        s = scores(*moved, v_gt, j_gt)
                        parts[m, tau].append((s["mpvpe"], s["best"], s["apd"]))
            for key in variants:
                per[key].append([torch.cat(z) for z in zip(*parts[key])])
            cached = torch.load(CACHE / row / f"{occlusion}_metrics.pt", weights_only=True)["plain"]
            e = cached["mpvpe"].double()[:args.poses]
            off = max(off, abs(per[1, 1.0][-1][0].mean().item() - (e * 1000 if e.mean() < 10 else e).mean().item()))
            print(f"{row} / {occlusion}: done", flush=True)
        values = {key: tuple(torch.stack(z).mean(0).numpy() for z in zip(*per[key])) for key in variants}
        print(f"\n## {row}: validation V4, {len(values[1, 1.0][0])} poses x {len(OCCLUSIONS)} occlusions, K = 10 "
              f"(MPVPE mm, APD cm); tau = 1 is off the cached mean by {off:.4f} mm at most\n")
        report(values, gain)
        print("\nPer occlusion: the clusters at tau = 0 against the dial of that occlusion at the same APD, Δ mean / "
              "Δ best of K (mm)\n\n| clusters | " + " | ".join(OCCLUSIONS) + " |\n|---|" + "---|" * len(OCCLUSIONS))
        for m in args.clusters:
            cells = []
            for o in range(len(OCCLUSIONS)):
                one = {key: tuple(z.numpy() for z in per[key][o]) for key in variants}
                dial = sorted((key for key in one if key[0] == 1), key=lambda key: one[key][2].mean())
                apd = np.array([one[key][2].mean() for key in dial])
                i, w = at_apd(apd, one[m, 0.0][2].mean())
                same = [(1 - w) * a + w * b for a, b in zip(one[dial[i]], one[dial[i + 1]])]
                cells.append(f"{(one[m, 0.0][0] - same[0]).mean():+.2f} / {(one[m, 0.0][1] - same[1]).mean():+.2f}")
            print(f"| {m} | " + " | ".join(cells) + " |")
        counts = {m: torch.cat([s for s in sizes if s.shape[1] == m]).double().mean(0) for m in args.clusters}
        print("\nmean sizes of the clusters, largest first: " + "; ".join(
            f"{m}: " + " / ".join(f"{c:.1f}" for c in counts[m]) for m in args.clusters))
        tag = "" if tuple(args.clusters) == CLUSTERS else "_m" + "-".join(map(str, args.clusters))
        out = OUT / f"cluster_dial_{row}{tag}.pt"
        torch.save({f"{m}_{tau:g}": [torch.from_numpy(z) for z in v] for (m, tau), v in values.items()}, out)
        print(f"written {out}")


def cmd_quantize(args):
    from hp.evaluation.completion import OCCLUSIONS, Body, valid_poses
    from spread_dial import clean, hidden_positions

    gt, body = valid_poses(V4), Body()
    counts = [m for m in args.clusters if m > 1]
    taus = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0)  # of the dial on the centres, towards the Karcher mean of the centres
    print("m centres of the clusters of the K = 10 hypotheses against m of the 10 at random; validation V4, "
          f"{args.poses} poses x {len(OCCLUSIONS)} occlusions (MPVPE mm, APD cm). 'Same APD': the centres moved "
          "towards their own Karcher mean until their APD is that of the row.\n")
    print("| row | m | m at random: mean / best of m / APD | centres: mean / best of m / APD | centres at the same "
          "APD: mean / best of m | tau | Δ mean [95%] | Δ best of m [95%] |\n|---|---|---|---|---|---|---|---|")
    for row in args.rows:
        out = {m: [] for m in counts}  # per occlusion: [taus + 1, 3, n], the last one m at random
        for occlusion in OCCLUSIONS:
            pred = torch.load(CACHE / row / f"{occlusion}.pt", weights_only=True)["pred"][:args.poses]
            parts = {m: [] for m in counts}
            for i in range(0, len(pred), args.chunk):
                x = clean(pred[i:i + args.chunk])
                k = x.shape[1]
                v_gt, _ = hidden_positions(gt[i:i + args.chunk], occlusion, body)
                v, j = hidden_positions(x, occlusion, body)
                error = (v - v_gt[:, None]).norm(dim=-1).mean(-1).double()  # [n, K]
                apd = (j[:, :, None] - j[:, None]).norm(dim=-1).mean(-1).sum((1, 2)).double() / (k * (k - 1)) / 10
                ranked = error.sort(1).values
                for m in counts:
                    labels = kmeans(j.flatten(2).double(), m)
                    onehot = torch.nn.functional.one_hot(labels, m).double()
                    size = onehot.sum(1)  # [n, m]
                    used = (size > 0).double().sum(1)  # clusters that are not empty
                    w = (onehot / size.clamp(min=1)[:, None]).sum(2) / used[:, None]  # [n, K], each cluster 1 / used
                    centres = cluster_centres(x, labels, m)  # [n, K, J, 3, 3], the centre of each hypothesis' cluster
                    middle = roma.special_procrustes((w[:, :, None, None, None] * centres).sum(1))
                    for _ in range(30):
                        log = roma.rotmat_to_rotvec(middle.transpose(-1, -2)[:, None] @ centres)
                        middle = middle @ roma.rotvec_to_rotmat((w[:, :, None, None] * log).sum(1))
                    log = roma.rotmat_to_rotvec(middle.transpose(-1, -2)[:, None] @ centres)
                    rows = []
                    for tau in taus:
                        moved = centres if tau == 1 else middle[:, None] @ roma.rotvec_to_rotmat(tau * log)
                        cv, cj = hidden_positions(moved, occlusion, body)
                        cerror = (cv - v_gt[:, None]).norm(dim=-1).mean(-1).double()
                        pairs = (cj[:, :, None] - cj[:, None]).norm(dim=-1).mean(-1).double()
                        capd = torch.einsum("ni,nj,nij->n", w, w, pairs) * used / (used - 1).clamp(min=1) / 10
                        rows.append(torch.stack([(w * cerror).sum(1), cerror.min(1).values, capd]))
                    chance = torch.tensor([math.comb(k - r - 1, m - 1) / math.comb(k, m) for r in range(k)],
                                          dtype=error.dtype)
                    rows.append(torch.stack([error.mean(1), (ranked * chance).sum(1), apd]))
                    parts[m].append(torch.stack(rows))
            for m in counts:
                out[m].append(torch.cat(parts[m], 2))
            print(f"{row} / {occlusion}: done", file=sys.stderr, flush=True)
        for m in counts:
            z = torch.stack(out[m]).mean(0).numpy()  # [taus + 1, 3, n] over the occlusions
            plain, full = z[-1], z[len(taus) - 1]
            apd = z[:-1, 2].mean(1)  # rising with tau
            i, w = at_apd(apd, plain[2].mean())
            same = (1 - w) * z[i] + w * z[i + 1]
            tau = (1 - w) * taus[i] + w * taus[i + 1]
            note = "" if apd[0] <= plain[2].mean() <= apd[-1] else " (outside the taus)"
            print(f"| {row} | {m} | " + " / ".join(f"{x.mean():.2f}" for x in plain) + " | "
                  + " / ".join(f"{x.mean():.2f}" for x in full) + f" | {same[0].mean():.2f} / {same[1].mean():.2f} | "
                  f"{tau:.2f}{note} | {interval(same[0] - plain[0])} | {interval(same[1] - plain[1])} |")
        torch.save({m: torch.stack(out[m]) for m in counts}, OUT / f"quantize_{row}.pt")


def cmd_centrality(args):
    from hp.evaluation.completion import OCCLUSIONS, Body, valid_poses
    from spread_dial import clean, hidden_positions

    gt, body = valid_poses(V4), Body()
    for row in args.rows:
        by_rank, best_rank, shares = [], [], []
        for occlusion in OCCLUSIONS:
            pred = torch.load(CACHE / row / f"{occlusion}.pt", weights_only=True)["pred"][:args.poses]
            e, r, sh = [], [], []
            for i in range(0, len(pred), args.chunk):
                v_gt, _ = hidden_positions(gt[i:i + args.chunk], occlusion, body)
                v, j = hidden_positions(clean(pred[i:i + args.chunk]), occlusion, body)
                error = (v - v_gt[:, None]).norm(dim=-1).mean(-1)  # [n, K]
                order = (j[:, :, None] - j[:, None]).norm(dim=-1).mean(-1).sum(2).argsort(1)
                e.append(error.gather(1, order))
                r.append((order == error.argmin(1, keepdim=True)).double())
                f = j.flatten(2).double()
                var = torch.linalg.svdvals(f - f.mean(1, keepdim=True)) ** 2
                sh.append(var.cumsum(1) / var.sum(1, keepdim=True))
            by_rank.append(torch.cat(e))
            best_rank.append(torch.cat(r))
            shares.append(torch.cat(sh).mean(0)[:3])
        error, first = torch.stack(by_rank), torch.stack(best_rank)  # [occlusions, n, K], by rank
        k, half = error.shape[2], error.shape[2] // 2
        print(f"\n## {row}: validation V4, {error.shape[1]} poses x {len(OCCLUSIONS)} occlusions, K = {k} (MPVPE mm)\n")
        print("| rank by centrality | " + " | ".join(str(i + 1) for i in range(k)) + " |\n|---|" + "---|" * k)
        print("| MPVPE | " + " | ".join(f"{x:.1f}" for x in error.mean((0, 1))) + " |")
        print("| is the best of K (%) | " + " | ".join(f"{100 * x:.1f}" for x in first.mean((0, 1))) + " |")
        print("\n| hypotheses | mean | best |\n|---|---|---|")
        for name, part in (("all", error), (f"the {half} most central", error[..., :half]),
                           (f"the {k - half} least central", error[..., half:]),
                           (f"{half} at random (expected)", None)):
            if part is None:  # the expected minimum of `half` of the K drawn without replacement
                ranked = error.sort(2).values
                weight = torch.tensor([math.comb(k - i - 1, half - 1) / math.comb(k, half) for i in range(k)],
                                      dtype=error.dtype)
                print(f"| {name} | {error.mean():.2f} | {(ranked * weight).sum(2).mean():.2f} |")
            else:
                print(f"| {name} | {part.mean():.2f} | {part.min(2).values.mean():.2f} |")
        print("\nmost central minus least central hypothesis: "
              + interval((error[..., 0] - error[..., -1]).mean(0).numpy()))
        print("\n| occlusion | share of the variance of the hidden joints in the largest 1 / 2 / 3 directions |\n"
              "|---|---|")
        for o, name in enumerate(OCCLUSIONS):
            print(f"| {name} | " + " / ".join(f"{x:.2f}" for x in shares[o]) + " |")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=["synthetic", "rows", "centrality", "quantize"])
    parser.add_argument("--rows", nargs="+", default=["kx123_V4_t91r5", "kx123_V4_t14"])
    parser.add_argument("--clusters", type=int, nargs="+", default=list(CLUSTERS))
    parser.add_argument("--poses", type=int, default=1000)
    parser.add_argument("--chunk", type=int, default=250)
    args = parser.parse_args()
    commands = {"synthetic": cmd_synthetic, "rows": cmd_rows, "centrality": cmd_centrality, "quantize": cmd_quantize}
    commands[args.command](args)


if __name__ == "__main__":
    main()
