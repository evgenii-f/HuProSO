"""Gate (2026-11-29, validation only): do completed poses break the ranges of PAIRS of joints, and would a barrier there
pay? The extension of range_hypotheses.py (single joints, docs/experiments/ace/2026-11-27_compact_fisher_basis.md) to
pairs. No training; the completion files of complete.py --out with the poses saved (inpainting t81, 200 validation
poses, K = 10, four occlusions). On the CPU, from the root of the repository:

    python explore/ace_energy/pair_ranges.py
    python explore/ace_energy/pair_ranges.py --rows P+L=diag2/inpaint_products.pt

Hypothesis (the user's, 2026-11-29): the energies of ACE put hidden legs into splits and side kicks because nothing
limits how joints move relative to each other; a penalty beyond the ranges of the training data would remove these
outliers. The single-joint ranges are already in P+L (soft joint densities), and dropping the hypotheses outside them
gains at most 1.45 mm for P+L; the joints outside are mostly shoulders, spine and wrists, rarely the legs.

Pairs: the 16 parent-child pairs of the 19 joints and the 11 pairs of so3_harmonics.WIGNER_PAIRS (left-right,
the siblings at the root and at Spine2), 27 in all. Two measures of a pair (i, j), both from the training poses of c10:

  box   the relative rotation log(x_i^T x_j) in the principal axes of its training values; outside if a coordinate
        is outside its 0.05%..99.95% quantiles (as joint_ranges.Ranges for one joint);
  knn   the chordal distance of (x_i, x_j) in SO(3)^2 to its nearest neighbour among 100,000 training poses; outside if
        above the 99.95% quantile of the same distance of 20,000 other training poses.

A hypothesis is outside if any pair is outside. Also reported, not part of the rule (added after the first run, before
any barrier): "knn+joint", outside by knn or by a single joint (joint_ranges.Ranges), the bound of both barriers. Printed per prior, measure and occlusion: the share of hypotheses
outside, their mean error and that of the rest, the mean after dropping them without the ground truth (all K where
none is inside), the mean of all; the pairs most often outside; the share of validation poses outside (the false
alarms of the measure); the worst-pose check (pose 189, a crouch with hidden legs, and the worst 5% of hypotheses).

Rule, fixed before the run: if dropping by pairs (box or knn, whichever is larger) gains at least 3.0 mm for P+L
(twice the single-joint 1.45) and the pairs flag most of the worst hypotheses, a pair barrier in the energy at
s < 0.04 is built next; below 1.5 mm the idea is closed (the outliers are not outside the pair ranges, the problem is
the shape of the energy inside them); in between, discussed. The network row is reported only (a barrier on the
network is a product with it, deferred).

Generation (--generated, added 2026-11-29 after the completion part, the user's question): the 1000 unconditional
samples of each prior saved by generate.py --out (generate_mlp/, the run of 2026-11-26_mlp_embedding.md). Printed per
prior and measure: the share of samples outside, against the same share of the validation poses (the false alarms);
the part outside by a pair only (no single joint outside); the pairs most often outside; the dNN (chordal distance in
SO(3)^19 to the nearest of the 100,000 training poses) of the samples outside and inside. Rule, fixed before the run,
by knn: if P+L or MLP P+L has at least 3x the validation share of samples outside (and at least 2x by a pair only),
the pairs are a defect of generation and a pair barrier for generation (judged by the harness of generate.py) is
discussed next; at most 1.5x, generation has no pair defect either, closed; in between, discussed.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fit import ROTATIONS, SPLIT  # noqa: E402
from hp.evaluation.data import load_reference  # noqa: E402
from hp.models.ace_features import LEARNED, AceFeatures, AmassJoints4Learning  # noqa: E402
from hp.models.so3_harmonics import PAIR_INDEX  # noqa: E402
from joint_ranges import Ranges  # noqa: E402

FOLDER = Path("~/data/experiments/ace").expanduser()
ROWS = ["network=diag2/inpaint_network_rank.pt", "P+L=diag2/inpaint_products.pt", "MLP P+L=diag5/inpaint_mlp_pl_k8.pt"]
QUANTILES = (0.0005, 0.9995)
N_BOX, N_REF, N_CAL = 400_000, 100_000, 20_000
NAMES = [j.name for j in AmassJoints4Learning]


def pairs():
    parents = list(AceFeatures().parents)
    tree = [(LEARNED.index(parents[j]), LEARNED.index(j)) for j in LEARNED if parents[j] in LEARNED]
    return tree + list(PAIR_INDEX)


def log_rotvec(r: torch.Tensor) -> torch.Tensor:
    """Rotation vectors of rotation matrices [..., 3, 3] (angle < pi)."""
    import roma
    return roma.rotmat_to_rotvec(r)


class PairRanges:
    def __init__(self, train: torch.Tensor, joints=None):
        self.pairs, self.joints = pairs(), joints
        g = torch.Generator().manual_seed(0)
        perm = torch.randperm(len(train), generator=g)
        box = train[perm[:N_BOX]].double()
        self.ref = train[perm[:N_REF]].double()
        cal = train[perm[N_REF:N_REF + N_CAL]].double()
        rel = self.relative(box)  # [N, P, 3]
        self.axes = []
        for p in range(len(self.pairs)):
            c = rel[:50_000, p]
            self.axes.append(torch.linalg.svd(c - c.mean(0), full_matrices=False)[2])
        self.axes = torch.stack(self.axes)  # [P, 3, 3]
        coords = self.box_coordinates(box)
        self.low, self.high = (torch.tensor(np.quantile(coords.numpy(), q, axis=0)) for q in QUANTILES)
        self.threshold = torch.tensor(np.quantile(self.knn(cal).numpy(), QUANTILES[1], axis=0))  # [P]

    def relative(self, x):
        i = torch.tensor([a for a, _ in self.pairs])
        j = torch.tensor([b for _, b in self.pairs])
        return log_rotvec(x[:, i].transpose(-1, -2) @ x[:, j])

    def box_coordinates(self, x):
        return torch.einsum("npk,pak->npa", self.relative(x), self.axes)

    def knn(self, x, chunk=2000):
        """[N, P] the chordal distance of every pair to its nearest training pair."""
        out = []
        for p, (i, j) in enumerate(self.pairs):
            ref = torch.cat([self.ref[:, i].flatten(1), self.ref[:, j].flatten(1)], 1).float()
            q = torch.cat([x[:, i].flatten(1), x[:, j].flatten(1)], 1).float()
            d = torch.cat([torch.cdist(q[s:s + chunk], ref).min(1).values for s in range(0, len(q), chunk)])
            out.append(d.double())
        return torch.stack(out, 1)

    def outside(self, x):
        """{measure: [N, P] bool}; "knn+joint": knn or a single joint outside joint_ranges.Ranges (both barriers)."""
        c = self.box_coordinates(x)
        knn = self.knn(x) > self.threshold
        joint = self.joints.outside(self.joints.coordinates(x)) if self.joints is not None else None
        out = {"box": ((c < self.low) | (c > self.high)).any(-1), "knn": knn}
        if joint is not None:
            out["knn+joint"] = torch.cat([knn, joint[:, None]], 1)
        return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rows", nargs="+", default=ROWS, help="name=file, the file relative to " + str(FOLDER))
    parser.add_argument("--pose", type=int, default=189, help="the worst-pose check")
    parser.add_argument("--generated", default=None, help="a folder of generate.py --out: the generation check instead")
    args = parser.parse_args()
    torch.set_num_threads(max(1, torch.get_num_threads()))
    train = load_reference("train", ROTATIONS, SPLIT)
    ranges = PairRanges(train, Ranges(train))
    names = [f"{NAMES[i]}-{NAMES[j]}" for i, j in ranges.pairs] + ["a single joint"]
    valid = load_reference("valid", ROTATIONS, SPLIT).double()
    vflag = ranges.outside(valid)
    print(f"{len(ranges.pairs)} pairs; validation poses ({len(valid)}) with a pair outside: "
          + ", ".join(f"{m} {100 * float(f.any(1).double().mean()):.1f}%" for m, f in vflag.items()))
    if args.generated:
        return generation(ranges, valid, vflag, Path(args.generated).expanduser(), names)
    print("\n| prior | measure | occlusion | outside (% of hyp.) | mean inside | mean outside | mean, outside dropped "
          "| mean all |\n|---|---|---|---|---|---|---|---|")
    summary = {}
    for row in args.rows:
        label, f = row.split("=", 1)
        occlusions = torch.load(FOLDER / f, weights_only=True)["occlusions"]
        flags = {name: ranges.outside(o["poses"].double().reshape(-1, 19, 3, 3)) for name, o in occlusions.items()}
        for measure in ("box", "knn", "knn+joint"):
            per_pair, dropped_all, all_all, worst_hit, pose_line = torch.zeros(len(names)), [], [], [], []
            for name, o in occlusions.items():
                e = torch.as_tensor(o["mpvpe"]).double()
                pair_out = flags[name][measure]
                per_pair[:pair_out.shape[1]] += pair_out.double().sum(0)
                out = pair_out.any(1).reshape(e.shape)
                keep = (~out).double()
                dropped = torch.where(keep.sum(1) > 0, (e * keep).sum(1) / keep.sum(1).clamp(min=1), e.mean(1))
                worst = e >= torch.quantile(e.flatten(), 0.95)
                worst_hit.append(float(out[worst].double().mean()))
                pose_line.append(f"{name} {int(out[args.pose].sum())}/10 (err {float(e[args.pose].mean()):.0f})")
                outside = f"{float(e[out].mean()):.1f}" if out.any() else "–"
                print(f"| {label} | {measure} | {name} | {100 * float(out.double().mean()):.1f} | "
                      f"{float(e[~out].mean()):.1f} | {outside} | {float(dropped.mean()):.2f} | {float(e.mean()):.2f} |")
                dropped_all.append(float(dropped.mean()))
                all_all.append(float(e.mean()))
            gain = np.mean(dropped_all) - np.mean(all_all)
            summary[label, measure] = (np.mean(all_all), np.mean(dropped_all), gain, np.mean(worst_hit))
            print(f"| {label} | {measure} | **all** | | | | {np.mean(dropped_all):.2f} ({gain:+.2f}) | "
                  f"{np.mean(all_all):.2f} |")
            top = per_pair.argsort(descending=True)[:6]
            print(f"|  | | pairs most often outside | {', '.join(f'{names[p]}: {int(per_pair[p])}' for p in top)} "
                  f"| | | | |")
            print(f"|  | | worst 5% of hyp. flagged {100 * np.mean(worst_hit):.0f}%; pose {args.pose}: "
                  f"{'; '.join(pose_line)} | | | | |")
    print("\nsummary (mean over occlusions): prior, measure: mean all -> dropped (gain), worst 5% flagged")
    for (label, measure), (a, d, g, w) in summary.items():
        print(f"  {label:8s} {measure}: {a:.2f} -> {d:.2f} ({g:+.2f} mm), worst 5% flagged {100 * w:.0f}%")


GENERATED = {"network": "network.pt", "P+L": "energy_b_rich_products_jd_r0.001.pt", "MLP P+L": "energy_mlp_pl_k8.pt"}


def generation(ranges, valid, vflag, folder, names):
    ref = ranges.ref.flatten(1).float()

    def dnn(x, chunk=1000):
        q = x.flatten(1).float()
        return torch.cat([torch.cdist(q[s:s + chunk], ref).min(1).values for s in range(0, len(q), chunk)])

    vrate = {m: float(f.any(1).double().mean()) for m, f in vflag.items()}
    vpair = float((vflag["knn"].any(1) & ~vflag["knn+joint"][:, -1]).double().mean())
    v = valid[torch.randperm(len(valid), generator=torch.Generator().manual_seed(1))[:1000]]
    print(f"validation: pair-only by knn {100 * vpair:.1f}%; mean dNN of 1000 validation poses "
          f"{float(dnn(v).mean()):.3f}")
    print("\n| prior | measure | samples outside (%) | x validation | mean dNN outside | mean dNN inside |\n"
          "|---|---|---|---|---|---|")
    for label, f in GENERATED.items():
        x = torch.load(folder / f, weights_only=True).double()
        flags, d = ranges.outside(x), dnn(x)
        for measure, fl in flags.items():
            out = fl.any(1)
            o = f"{float(d[out].mean()):.3f}" if out.any() else "–"
            print(f"| {label} | {measure} | {100 * float(out.double().mean()):.1f} | "
                  f"{float(out.double().mean()) / vrate[measure]:.1f} | {o} | {float(d[~out].mean()):.3f} |")
        pair_only = flags["knn"].any(1) & ~flags["knn+joint"][:, -1]
        counts = flags["knn+joint"].double().sum(0)
        top = counts.argsort(descending=True)[:6]
        print(f"|  | knn, pair only | {100 * float(pair_only.double().mean()):.1f} | "
              f"{float(pair_only.double().mean()) / vpair:.1f} | | |")
        print(f"|  | most often outside | "
              f"{', '.join(f'{names[p]}: {int(counts[p])}' for p in top)} | | | |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
