"""How well the training poses cover held-out poses: nearest training pose of every validation and test pose.

The question: is the c10 training set (every 10th pose of PoseD-Flow's train split) missing poses that the full split
has, and are the hard poses of completion far from the training data? For every query pose the nearest training pose
is found in the chordal metric on SO(3)^21 (sum over joints of ||R - R'||_F^2 = sum_j 4 (1 - cos theta_j), so the
nearest pose is the largest inner product of the flattened matrices), once for the whole pose and once for the joints
hidden by each occlusion (is that configuration of the part in the data at all). The distance reported is the RMS
geodesic angle over the joints of the nearest pose, sqrt(mean_j theta_j^2), in degrees.

Training sets: full (18.6M poses), c10 (every 10th, 1.86M, the set of our c10 runs) and c100 (every 100th) for the
slope. Queries: 1000 validation poses (valid_poses, seed 0) and the 5000 test poses of the completion protocol.
Hard poses (test): the hardest 5% per occlusion by the mean rank over all cached completion rows with 5000 poses
(hard_poses of hp.visualization.completion_figure); descriptive only, nothing is chosen on them.

    python explore/evaluation/data_coverage/coverage.py --device mps    # about 9.5 hours on the Mac
    python explore/evaluation/data_coverage/coverage.py --device mps --report-only   # tables from the saved file
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import roma
import torch

from hp.evaluation.completion import OCCLUSIONS, test_poses, valid_poses
from hp.visualization.completion_figure import hard_poses, load_errors

FULL = Path("~/data/AMASS_rotations_posedflow/PoseDFlow_train.pt").expanduser()
CACHE = Path("~/data/experiments/completion/cache").expanduser()
OUT = Path("~/data/experiments/data_coverage/coverage.pt").expanduser()
PARTS = {"pose": tuple(range(21)), **OCCLUSIONS}
STRIDES = {"full": 1, "c10": 10, "c100": 100}


def features(rot: torch.Tensor, joints) -> torch.Tensor:
    """[N, 21, 3, 3] -> [N, 9 len(joints)] flattened matrices of the joints."""
    return rot[:, list(joints)].reshape(len(rot), -1)


def nearest(queries: torch.Tensor, device: str, chunk: int = 1_000_000):
    """For queries [Q, 21, 3, 3]: per part and training set the index [Q] of the nearest training pose (in the full
    split). One pass over the full split; c10 and c100 are its rows with index % stride == 0."""
    q = torch.load(FULL, weights_only=True, mmap=True)
    n = len(q)
    feats = {p: features(queries, j).to(device) for p, j in PARTS.items()}
    best = {(p, s): (torch.full((len(queries),), -1e9, device=device), torch.zeros(len(queries), dtype=torch.long,
                                                                                   device=device))
            for p in PARTS for s in STRIDES}
    t0 = time.time()
    for start in range(0, n, chunk):
        rot = roma.unitquat_to_rotmat(torch.as_tensor(q[start:start + chunk, 1:22]).double()).float()
        index = torch.arange(start, start + len(rot), device=device)
        for p, j in PARTS.items():
            dots = feats[p] @ features(rot, j).to(device).T  # [Q, chunk]
            for s, stride in STRIDES.items():
                keep = (index % stride) == 0
                d = dots[:, keep] if stride > 1 else dots
                value, arg = d.max(1)
                arg = index[keep][arg] if stride > 1 else index[arg]
                old_value, old_arg = best[(p, s)]
                better = value > old_value
                best[(p, s)] = (torch.where(better, value, old_value), torch.where(better, arg, old_arg))
        done = start + len(rot)
        print(f"  {done:,} / {n:,} poses, {time.time() - t0:.0f} s", flush=True)
    return {k: v[1].cpu() for k, v in best.items()}


def rms_angle(queries: torch.Tensor, index: torch.Tensor, joints) -> torch.Tensor:
    """RMS geodesic angle (deg) over `joints` between each query and its training pose [Q]."""
    q = torch.load(FULL, weights_only=True, mmap=True)
    order = torch.argsort(index)
    ref = torch.empty(len(index), 21, 4)
    ref[order] = torch.as_tensor(q[index[order].numpy(), 1:22])  # sorted reads of the memory-mapped file
    ref = roma.unitquat_to_rotmat(ref.double())
    theta = roma.rotmat_geodesic_distance(queries.double()[:, list(joints)], ref[:, list(joints)])
    return theta.pow(2).mean(1).sqrt().rad2deg().float()


def test_hard_sets():
    """Per occlusion: (indices of the hardest 5% of the 5000 test poses, mean rank [5000], number of rows used)."""
    labels = sorted(p.name for p in CACHE.iterdir() if p.is_dir())
    out = {}
    for occ in OCCLUSIONS:
        errors = [e for e in (load_errors(CACHE, label, occ) for label in labels) if e is not None and len(e) == 5000]
        top, rank = hard_poses(errors, 0.05)
        out[occ] = (torch.as_tensor(top), torch.as_tensor(rank), len(errors))
    return out


def compute(device: str):
    queries = {"valid": valid_poses(n=1000, seed=0), "test": test_poses()}
    result = {"queries": {k: len(v) for k, v in queries.items()}, "angle": {}}
    for split, poses in queries.items():
        print(f"{split}: {len(poses)} poses", flush=True)
        index = nearest(poses, device)
        for (p, s), idx in index.items():
            result["angle"][(split, p, s)] = rms_angle(poses, idx, PARTS[p])
    result["hard"] = test_hard_sets()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    torch.save(result, OUT)
    return result


def q(x: torch.Tensor, p: float) -> float:
    return float(torch.quantile(x, p))


def report(result):
    a = result["angle"]
    print("\nRMS geodesic angle (deg) to the nearest training pose: median / 90% / 99%")
    print("| queries | part | full | c10 | c100 | c10 / full (median) |")
    print("|---|---|---|---|---|---|")
    for split in ("valid", "test"):
        for p in PARTS:
            cells = [f"{q(a[(split, p, s)], .5):.2f} / {q(a[(split, p, s)], .9):.2f} / {q(a[(split, p, s)], .99):.2f}"
                     for s in STRIDES]
            ratio = q(a[(split, p, "c10")], .5) / q(a[(split, p, "full")], .5)
            print(f"| {split} {result['queries'][split]} | {p} | {' | '.join(cells)} | {ratio:.2f} |")
    print("\nTest, hidden part: hard 5% against the rest, median angle (deg), and Spearman of angle and mean rank")
    print("| occlusion | rows | hard full | rest full | hard c10 | rest c10 | Spearman c10 |")
    print("|---|---|---|---|---|---|---|")
    for occ, (top, rank, rows) in result["hard"].items():
        hard = torch.zeros(len(rank), dtype=torch.bool)
        hard[top] = True
        cells = []
        for s in ("full", "c10"):
            x = a[("test", occ, s)]
            cells += [f"{x[hard].median():.2f}", f"{x[~hard].median():.2f}"]
        x = a[("test", occ, "c10")].numpy()
        rx, rr = np.argsort(np.argsort(x)), np.argsort(np.argsort(rank.numpy()))
        rho = np.corrcoef(rx, rr)[0, 1]
        print(f"| {occ} | {rows} | {cells[0]} | {cells[1]} | {cells[2]} | {cells[3]} | {rho:.2f} |")


def main():
    global OUT
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--report-only", action="store_true", help="print the tables of the saved result")
    parser.add_argument("--out", default=str(OUT), help="the result file (written, or read with --report-only)")
    args = parser.parse_args()
    OUT = Path(args.out).expanduser()
    result = torch.load(OUT, weights_only=False) if args.report_only else compute(args.device)
    report(result)


if __name__ == "__main__":
    main()
