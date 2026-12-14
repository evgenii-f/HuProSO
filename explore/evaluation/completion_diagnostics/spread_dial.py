"""A spread dial after sampling: does the centre of the K hypotheses survive in the space of rotations?

center_error.py splits the error of a completion row into the error of the centre of its K hypotheses and their
spread, with the centre taken as the mean of the joint positions (or of the meshes). That mean is not a pose. A
procedure has to return poses, so here the centre is the Karcher mean m of the K hypotheses per joint on SO(3), and
the hypotheses are moved along the geodesics through it:

    x_k(tau) = m exp(tau log(m^-1 x_k))      tau = 0: all at the centre, 1: unchanged, > 1: wider.

For every tau the table of the protocol (MPVPE mean and best of K over the hidden part, APD on the hidden joints, the
energy score MPJPE mean - APD / 2) is computed twice:

    geodesic     the dial above (poses; what a procedure can return);
    Euclidean    the same dial on the positions, v_k(tau) = mean_k v_k + tau (v_k - mean_k v_k): no poses, but the
                 limit that the split of center_error.py describes.

The question: is the geodesic dial close to the Euclidean one, first of all at tau = 0 (the Karcher mean pose against
the mean mesh)? Reads cached completions (default: validation, 1000 poses); nothing is sampled. tau = 1 is checked
against the cached metrics of the row. --points FILE (validation only) compares the dial with the validation numbers
of the test points of config/completion_test_points.yaml: at the APD of every point (the dial interpolated linearly
between the values of tau) and by the band mean of hp.evaluation.fronts. Run from the root:

    PYTHONPATH=src python explore/evaluation/completion_diagnostics/spread_dial.py --row fact_RDW_s10 \\
        --points config/completion_test_points.yaml
"""
import argparse
import json
from pathlib import Path

import numpy as np
import roma
import torch

from hp.evaluation.completion import OCCLUSIONS, Body, test_poses, valid_poses

CACHE = Path("~/data/experiments/completion/cache").expanduser()
OCC = list(OCCLUSIONS)


def clean(pred: torch.Tensor) -> torch.Tensor:
    """Rotations again after the half precision of the cache."""
    return roma.rotvec_to_rotmat(roma.rotmat_to_rotvec(pred.float())).double()


def karcher_mean(x: torch.Tensor, iterations: int = 30) -> torch.Tensor:
    """The Karcher mean [N, J, 3, 3] of the K rotations x [N, K, J, 3, 3] per joint, from the chordal mean."""
    m = roma.special_procrustes(x.sum(1))
    for _ in range(iterations):
        step = roma.rotmat_to_rotvec(m.transpose(-1, -2)[:, None] @ x).mean(1)
        m = m @ roma.rotvec_to_rotmat(step)
    return m


def hidden_positions(poses: torch.Tensor, occlusion: str, body: Body):
    """(v [..., V, 3], j [..., H, 3]) in mm: the vertices of the hidden part and the hidden joints of poses
    [..., 21, 3, 3]."""
    shape = poses.shape[:-3]
    v, j = body(poses.reshape(-1, 21, 3, 3).float())
    vidx, jidx = body.vertices[occlusion], [i + 1 for i in OCCLUSIONS[occlusion]]
    return v[:, vidx].view(*shape, len(vidx), 3) * 1000, j[:, jidx].view(*shape, len(jidx), 3) * 1000


def scores(v: torch.Tensor, j: torch.Tensor, v_gt: torch.Tensor, j_gt: torch.Tensor) -> dict:
    """Per pose [n]: the MPVPE of the K hypotheses (mean and best), their mean MPJPE (mm) and APD (cm), as
    hp.evaluation.completion.metrics."""
    k = v.shape[1]
    mpvpe = (v - v_gt[:, None]).norm(dim=-1).mean(-1)
    mpjpe = (j - j_gt[:, None]).norm(dim=-1).mean(-1)
    pairs = (j[:, :, None] - j[:, None]).norm(dim=-1).mean(-1)
    return {"mpvpe": mpvpe.mean(1), "best": mpvpe.min(1).values, "mpjpe": mpjpe.mean(1),
            "apd": pairs.sum((1, 2)) / (k * (k - 1)) / 10}


def interval(d: np.ndarray) -> str:
    draws = np.random.default_rng(0).integers(0, len(d), (2000, len(d)))
    lo, hi = np.quantile(d[draws].mean(1), [0.025, 0.975])
    return f"{d.mean():+.2f} [{lo:+.2f}, {hi:+.2f}]"


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--row", default="fact_RDW_s10", help="the folder of the row in the cache")
    parser.add_argument("--split", default="valid", choices=["valid", "test"])
    parser.add_argument("--taus", default="0,0.33,0.5,0.66,0.8,1,1.2,1.4")
    parser.add_argument("--chunk", type=int, default=250)
    parser.add_argument("--points", default=None, help="config/completion_test_points.yaml: compare with its fronts")
    parser.add_argument("--families", default="RDW b0 inpaint,RDW b0 dflow,RDW b0 dposer,DPoser dposer,DPoser inpaint,"
                                              "PoseD-Flow dflow")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    taus = [float(t) for t in args.taus.split(",")]
    cache = CACHE / "valid" if args.split == "valid" else CACHE
    gt = valid_poses() if args.split == "valid" else test_poses()
    body = Body()
    kinds = ("geodesic", "euclidean")
    values = {kind: {t: {} for t in taus} for kind in kinds}  # [kind][tau][metric] -> list of [n] over the occlusions
    angles, off = [], 0.0
    for occlusion in OCC:
        pred = torch.load(cache / args.row / f"{occlusion}.pt", weights_only=True)["pred"]
        assert len(pred) == len(gt), f"{len(pred)} completions for {len(gt)} poses"
        parts = {kind: {t: [] for t in taus} for kind in kinds}
        for i in range(0, len(gt), args.chunk):
            x = clean(pred[i:i + args.chunk])
            v_gt, j_gt = hidden_positions(gt[i:i + args.chunk], occlusion, body)
            v, j = hidden_positions(x, occlusion, body)
            m = karcher_mean(x)
            log = roma.rotmat_to_rotvec(m.transpose(-1, -2)[:, None] @ x)  # [n, K, 21, 3]
            angles.append(log.norm(dim=-1).flatten())
            for t in taus:
                parts["euclidean"][t].append(scores(v.mean(1, keepdim=True) + t * (v - v.mean(1, keepdim=True)),
                                                    j.mean(1, keepdim=True) + t * (j - j.mean(1, keepdim=True)),
                                                    v_gt, j_gt))
                moved = (v, j) if t == 1 else hidden_positions(m[:, None] @ roma.rotvec_to_rotmat(t * log), occlusion,
                                                               body)
                parts["geodesic"][t].append(scores(*moved, v_gt, j_gt))
        for kind in kinds:
            for t in taus:
                for key in ("mpvpe", "best", "mpjpe", "apd"):
                    values[kind][t].setdefault(key, []).append(torch.cat([p[key] for p in parts[kind][t]]))
        saved = cache / args.row / f"{occlusion}_metrics.pt"
        if 1.0 in taus and saved.is_file():
            plain = torch.load(saved, weights_only=True)["plain"]
            mine = values["geodesic"][1.0]
            off = max(off, abs(mine["mpvpe"][-1].mean().item() - torch.as_tensor(plain["mpvpe"]).double().mean().item()),
                      abs(mine["apd"][-1].mean().item() - torch.as_tensor(plain["apd"]).double().mean().item()) * 10)
        print(f"{occlusion}: done", flush=True)
    angles = torch.cat(angles) * 180 / torch.pi
    print(f"\n{args.row} ({args.split}, {len(gt)} poses x {len(OCC)} occlusions); tau = 1 is off the cached metrics by "
          f"{off:.4f} mm at most")
    print(f"angle between a hypothesis and the Karcher mean, per joint: mean {angles.mean():.1f} deg, 99% "
          f"{angles.quantile(0.99):.1f} deg, max {angles.max():.1f} deg")

    flat = {kind: {t: {k: torch.cat(v).numpy() for k, v in values[kind][t].items()} for t in taus} for kind in kinds}
    table = {}
    print("\n| tau | geodesic: MPVPE mean | best | APD | MPJPE mean | ES | Euclidean: MPVPE mean | best | APD | ES "
          "| geodesic - Euclidean, MPVPE mean |\n|---|---|---|---|---|---|---|---|---|---|---|")
    for t in taus:
        g, e = flat["geodesic"][t], flat["euclidean"][t]
        row = {f"{kind}_{k}": float(flat[kind][t][k].mean()) for kind in kinds for k in ("mpvpe", "best", "mpjpe", "apd")}
        for kind in kinds:
            row[f"{kind}_es"] = row[f"{kind}_mpjpe"] - 5 * row[f"{kind}_apd"]
        table[t] = row
        print(f"| {t:g} | {row['geodesic_mpvpe']:.2f} | {row['geodesic_best']:.2f} | {row['geodesic_apd']:.2f} | "
              f"{row['geodesic_mpjpe']:.2f} | {row['geodesic_es']:.2f} | {row['euclidean_mpvpe']:.2f} | "
              f"{row['euclidean_best']:.2f} | {row['euclidean_apd']:.2f} | {row['euclidean_es']:.2f} | "
              f"{interval(g['mpvpe'] - e['mpvpe'])} |")
    n = len(gt)
    print("\nMPVPE mean per occlusion, geodesic (Euclidean)\n\n| tau | " + " | ".join(OCC) + " |\n|---|" + "---|" * len(OCC))
    for t in taus:
        cells = [f"{flat['geodesic'][t]['mpvpe'][i * n:(i + 1) * n].mean():.2f} "
                 f"({flat['euclidean'][t]['mpvpe'][i * n:(i + 1) * n].mean():.2f})" for i in range(len(OCC))]
        print(f"| {t:g} | " + " | ".join(cells) + " |")
    if args.points and args.split == "valid":
        import yaml

        from hp.evaluation.fronts import APD_RANGE, HV_REFERENCE, hypervolume

        def band(rows, metric="mean"):
            return HV_REFERENCE[metric] - hypervolume(rows, metric) / (APD_RANGE[1] - APD_RANGE[0])

        points = yaml.safe_load(Path(args.points).read_text())
        order = sorted(taus, key=lambda t: table[t]["geodesic_apd"])
        apd = np.array([table[t]["geodesic_apd"] for t in order])
        mean = np.array([table[t]["geodesic_mpvpe"] for t in order])
        best = np.array([table[t]["geodesic_best"] for t in order])
        bands = []
        for family in args.families.split(","):
            rows = sorted((p["validation"] | {"label": p["label"]} for p in points[family]), key=lambda r: r["apd"])
            print(f"\n{family}: validation points against the dial at the same APD (MPVPE mean / best of K, mm)\n")
            print("| point | APD | point | dial | dial - point, mean |\n|---|---|---|---|---|")
            for r in rows:
                m, b = np.interp(r["apd"], apd, mean), np.interp(r["apd"], apd, best)
                inside = "" if apd[0] <= r["apd"] <= apd[-1] else " (outside the dial)"
                print(f"| {r['label'].split(', ')[-1]} | {r['apd']:.2f} | {r['mean']:.2f} / {r['best_of_k']:.2f} | "
                      f"{m:.2f} / {b:.2f} | {m - r['mean']:+.2f}{inside} |")
            bands.append((f"{family}, {len(rows)} points", rows))
        grid = [dict(apd=float(a), mean=float(m), best_of_k=float(b)) for a, m, b in zip(apd, mean, best)]
        thresholds = np.arange(APD_RANGE[0], APD_RANGE[1] + 1e-9, 0.5)
        at = [dict(apd=float(a) + 1e-9, mean=float(np.interp(a, apd, mean)), best_of_k=float(np.interp(a, apd, best)))
              for a in thresholds]
        bands += [(f"{args.row} + dial, the {len(grid)} values of tau", grid),
                  (f"{args.row} + dial, at the {len(at)} thresholds (interpolated)", at)]
        print(f"\nBand mean over APD {APD_RANGE[0]}-{APD_RANGE[1]} cm (mm; MPVPE mean / best of K), validation\n")
        print("| front | band mean | band best of K |\n|---|---|---|")
        for name, rows in bands:
            print(f"| {name} | {band(rows):.2f} | {band(rows, 'best_of_k'):.2f} |")
    out = Path(args.out or f"~/data/experiments/completion/center_error/spread_dial_{args.split}_{args.row}.json")
    out = out.expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"row": args.row, "split": args.split, "poses": len(gt), "taus": table}, indent=1))
    torch.save({kind: {t: {k: torch.from_numpy(v) for k, v in flat[kind][t].items()} for t in taus} for kind in kinds},
               out.with_suffix(".pt"))
    print(f"\nwritten {out} and {out.with_suffix('.pt')}")


if __name__ == "__main__":
    main()
