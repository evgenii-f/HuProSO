"""Where is the centre of the K hypotheses of a completion row, and how wide are they around it?

The table of the protocol gives the mean error of the K hypotheses and their APD. Both move together when a sampler
only spreads its hypotheses more or less, so they do not say whether a row has moved the front or moved along it. For
the positions of the hidden joints (Euclidean, per joint) and K hypotheses X_k of a pose with the truth y,

    mean_k |X_k - y|^2  -  1/2 mean_{k != l} |X_k - X_l|^2   estimates   |E X - y|^2   without bias,

so the squared error splits into the error of the centre and the spread:  rms_error^2 = rms_centre^2 + rms_spread^2
(rms_spread^2 = 1/2 mean_{k != l} |X_k - X_l|^2, the trace of the covariance). For hypotheses drawn from the true
posterior the two are equal (y is one more draw), so rms_spread / rms_centre is 1 when the spread is calibrated in
the second moment and below 1 when the hypotheses are too narrow.

Per row, over the poses and the four occlusions (all on the hidden joints; mm, APD in cm):

    mean, best   MPJPE of the K hypotheses: their mean and their best (the cached MPVPE mean and best are printed too)
    APD          the mean distance between two hypotheses (the cached one, checked)
    centre K     MPJPE of the mean of the K hypotheses (a point estimate; biased up by the spread / K)
    ES           the energy score, mean - APD / 2 (as explore/noise_expert/energy_score.py)
    rms centre, rms spread, ratio   the split above

--vertices adds, for the rows named, "centre K (verts)": MPVPE over the hidden part of the mean mesh of the K
hypotheses, in the units of the protocol's mean (slow: the body model for every hypothesis).

Reads the cached completions of the test (~/data/experiments/completion/cache/<row>/<occlusion>.pt); nothing is run
and nothing chosen. --against ROW adds paired differences to that row with 95% bootstrap intervals over the poses;
--occlusions REGEX the centre and the ratio per occlusion for the rows named.
--split valid reads rows of the validation poses instead (valid_poses, the fixed draw of 1000; --poses 500 for rows
of the first 500), from cache/valid or from the folder of rows given by --cache.
Writes the table (json) and the per-pose values (.pt). Run from the root:

    PYTHONPATH=src python explore/evaluation/completion_diagnostics/center_error.py \\
        --out ~/data/experiments/completion/center_error/test.json
"""
import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import roma
import torch

from hp.evaluation.completion import OCCLUSIONS, Body, test_poses, valid_poses

CACHE = Path("~/data/experiments/completion/cache").expanduser()
OCC = list(OCCLUSIONS)


def forward_kinematics(poses: torch.Tensor, rest: torch.Tensor, parents) -> torch.Tensor:
    """Positions [..., 22, 3] of the 22 body joints for the rotations poses [..., 21, 3, 3] of joints 1 ... 21, the
    pelvis at rest[0] with the identity rotation; rest [22, 3] the joints of the body at rest."""
    shape = poses.shape[:-3]
    eye = torch.eye(3, dtype=poses.dtype).expand(*shape, 3, 3)
    world, position = [eye], [rest[0].expand(*shape, 3)]
    for j in range(1, 22):
        p = parents[j]
        position.append(position[p] + (world[p] @ (rest[j] - rest[p])[..., None])[..., 0])
        world.append(world[p] @ poses[..., j - 1, :, :])
    return torch.stack(position, -2)


def clean(pred: torch.Tensor) -> torch.Tensor:
    """The completions as the body model sees them: rotations again after the half precision of the cache."""
    return roma.rotvec_to_rotmat(roma.rotmat_to_rotvec(pred.float())).double()


def pair_mean(x: torch.Tensor, power: int) -> torch.Tensor:
    """[N]: the mean over the K (K - 1) ordered pairs of hypotheses and over the joints of |x_k - x_l|^power, x
    [N, K, H, 3]."""
    k = x.shape[1]
    d = (x[:, :, None] - x[:, None]).norm(dim=-1) ** power  # [N, K, K, H]
    return d.mean(-1).sum((1, 2)) / (k * (k - 1))


def joint_values(pred: torch.Tensor, gt: torch.Tensor, occlusion: str, rest, parents) -> dict:
    """Per pose [N], in mm (apd in cm), on the positions of the hidden joints."""
    jidx = [j + 1 for j in OCCLUSIONS[occlusion]]
    x = forward_kinematics(clean(pred), rest, parents)[:, :, jidx] * 1000  # [N, K, H, 3]
    y = forward_kinematics(gt.double(), rest, parents)[:, jidx] * 1000  # [N, H, 3]
    error = (x - y[:, None]).norm(dim=-1)  # [N, K, H]
    mpjpe = error.mean(-1)  # [N, K]
    square = (error ** 2).mean((1, 2))
    half_pairs = pair_mean(x, 2) / 2
    return {"mean": mpjpe.mean(1), "best": mpjpe.min(1).values, "apd": pair_mean(x, 1) / 10,
            "centre": (x.mean(1) - y).norm(dim=-1).mean(-1), "square": square, "spread2": half_pairs,
            "centre2": square - half_pairs}


def vertex_values(pred: torch.Tensor, gt: torch.Tensor, occlusion: str, body: Body, chunk: int = 100) -> dict:
    """Per pose [N], in mm: the MPVPE over the hidden part of the mean mesh of the K hypotheses, and their mean MPVPE."""
    vidx = body.vertices[occlusion]
    centre, mean = [], []
    for i in range(0, len(pred), chunk):
        p = pred[i:i + chunk].float()
        n, k = p.shape[:2]
        v = body(p.reshape(n * k, 21, 3, 3))[0].view(n, k, -1, 3)[:, :, vidx]
        v_gt = body(gt[i:i + chunk])[0][:, vidx]
        centre.append((v.mean(1) - v_gt).norm(dim=-1).mean(-1) * 1000)
        mean.append((v - v_gt[:, None]).norm(dim=-1).mean((1, 2)) * 1000)
    return {"centre_v": torch.cat(centre), "mean_v": torch.cat(mean)}


def cached(row: Path, occlusion: str) -> dict:
    m = torch.load(row / f"{occlusion}_metrics.pt", weights_only=True)["plain"]
    return {k: torch.as_tensor(np.asarray(v)).double() for k, v in m.items()}


def interval(d: np.ndarray) -> str:
    draws = np.random.default_rng(0).integers(0, len(d), (2000, len(d)))
    lo, hi = np.quantile(d[draws].mean(1), [0.025, 0.975])
    return f"{d.mean():+.2f} [{lo:+.2f}, {hi:+.2f}]"


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--rows", default=".", help="a regular expression: the rows (folders of the cache) to read")
    parser.add_argument("--vertices", default=None, help="a regular expression: the rows that also get the mean mesh")
    parser.add_argument("--against", default=None, help="a row: paired differences of the other rows to it")
    parser.add_argument("--occlusions", default=None, help="a regular expression: rows with a table per occlusion")
    parser.add_argument("--poses", type=int, default=None, help="only the first n poses of the split")
    parser.add_argument("--split", default="test", choices=("test", "valid"), help="the poses the rows were made on")
    parser.add_argument("--cache", default=None, help="the folder of the rows (default: the cache; cache/valid "
                                                      "with --split valid)")
    parser.add_argument("--out", default="~/data/experiments/completion/center_error/test.json")
    args = parser.parse_args()

    gt = test_poses(n=args.poses) if args.split == "test" else valid_poses()[: args.poses]
    cache = Path(args.cache).expanduser() if args.cache else (CACHE if args.split == "test" else CACHE / "valid")
    body = Body()
    rest = body(torch.eye(3).expand(1, 21, 3, 3))[1][0]  # [22, 3]
    parents = [int(p) for p in body.model.kintree_table[0][:22]]
    check = torch.randn(64, 21, 3, generator=torch.Generator().manual_seed(0)) * 0.5
    check = roma.rotvec_to_rotmat(check)
    off = (forward_kinematics(check.double(), rest, parents) - body(check)[1]).abs().max().item() * 1000
    print(f"forward kinematics against the body model: {off:.4f} mm at most", flush=True)
    assert off < 0.01, "the joints of forward_kinematics are not those of the body model"

    rows = sorted(p for p in cache.iterdir() if p.is_dir() and not (cache == CACHE and p.name.startswith("valid"))
                  and re.search(args.rows, p.name) and all((p / f"{o}.pt").is_file() for o in OCC))
    table, per_pose = {}, {}
    for row in rows:
        start, values, worst = time.time(), {}, 0.0
        for occlusion in OCC:
            pred = torch.load(row / f"{occlusion}.pt", weights_only=True)["pred"]
            if len(pred) < len(gt):
                break
            pred = pred[: len(gt)]
            v = joint_values(pred, gt, occlusion, rest, parents)
            if (row / f"{occlusion}_metrics.pt").is_file():
                m = cached(row, occlusion)
                if len(m["apd"]) >= len(gt):
                    v["mpvpe_mean"], v["mpvpe_best"] = m["mpvpe"][: len(gt)].mean(1), m["mpvpe"][: len(gt)].min(1).values
                    worst = max(worst, abs((v["mean"].mean() - m["mpjpe"][: len(gt)].mean()).item()),
                                abs((v["apd"].mean() - m["apd"][: len(gt)].mean()).item()) * 10)
            if args.vertices and re.search(args.vertices, row.name):
                v.update(vertex_values(pred, gt, occlusion, body))
            for key, value in v.items():
                values.setdefault(key, []).append(value)
        else:
            values = {k: torch.cat(v).numpy() for k, v in values.items() if len(v) == len(OCC)}  # [4 N]
            values["es"] = values["mean"] - 5 * values["apd"]
            out = {k: float(v.mean()) for k, v in values.items()}
            out["rms_error"], out["rms_centre"] = out["square"] ** 0.5, max(out["centre2"], 0.0) ** 0.5
            out["rms_spread"] = out["spread2"] ** 0.5
            out["ratio"] = out["rms_spread"] / out["rms_centre"]
            out["check"] = worst
            table[row.name], per_pose[row.name] = out, values
            print(f"{row.name}: centre {out['centre']:.2f}, ES {out['es']:.2f}, rms centre {out['rms_centre']:.2f}, "
                  f"ratio {out['ratio']:.2f} (off the cache by {worst:.3f} mm, {time.time() - start:.0f} s)", flush=True)
            continue
        print(f"{row.name}: fewer than {len(gt)} poses, skipped", flush=True)

    print("\n| row | MPVPE mean | MPVPE best | MPJPE mean | MPJPE best | APD | centre K | ES | rms centre | rms spread "
          "| ratio |" + (" centre K (verts) |" if args.vertices else ""))
    print("|---|" + "---|" * (11 if args.vertices else 10))
    for name, o in sorted(table.items(), key=lambda kv: kv[1]["rms_centre"]):
        extra = (f" {o['centre_v']:.2f} |" if "centre_v" in o else " |") if args.vertices else ""
        print(f"| {name} | {o.get('mpvpe_mean', float('nan')):.2f} | {o.get('mpvpe_best', float('nan')):.2f} | "
              f"{o['mean']:.2f} | {o['best']:.2f} | {o['apd']:.2f} | {o['centre']:.2f} | {o['es']:.2f} | "
              f"{o['rms_centre']:.2f} | {o['rms_spread']:.2f} | {o['ratio']:.2f} |{extra}")
    if args.against:
        base = per_pose[args.against]
        print(f"\nPaired against {args.against} (mm, 95% bootstrap over the poses and occlusions)\n")
        print("| row | d centre K | d ES | d centre^2 (mm^2) |\n|---|---|---|---|")
        for name, v in per_pose.items():
            if name != args.against:
                print(f"| {name} | {interval(v['centre'] - base['centre'])} | {interval(v['es'] - base['es'])} | "
                      f"{interval(v['centre2'] - base['centre2'])} |")
    if args.occlusions:
        n = len(gt)
        print("\ncentre K (mm) / rms spread : rms centre, per occlusion\n")
        print("| row | " + " | ".join(OCC) + " |\n|---|" + "---|" * len(OCC))
        for name, v in per_pose.items():
            if re.search(args.occlusions, name):
                parts = [slice(i * n, (i + 1) * n) for i in range(len(OCC))]
                cells = [f"{v['centre'][p].mean():.2f} / {(v['spread2'][p].mean() / v['centre2'][p].mean()) ** 0.5:.2f}"
                         for p in parts]
                print(f"| {name} | " + " | ".join(cells) + " |")
    out = Path(args.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(table, indent=1))
    torch.save({k: {m: torch.from_numpy(a) for m, a in v.items()} for k, v in per_pose.items()}, out.with_suffix(".pt"))
    print(f"\nwritten {out} and {out.with_suffix('.pt')}")


if __name__ == "__main__":
    main()
