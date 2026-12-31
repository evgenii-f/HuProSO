"""A test set no part of the noise-expert line has seen: the body poses of 3DPW's test split (docs/noise_expert_plan.md,
"Check on 3DPW"). Every person and frame of the 24 test sequences whose camera pose is valid, in file order, written
as PoseDFlow_test.pt [n, 22, 4] ([x, y, z, w], root the identity, joints 1-21 of SMPL = those of SMPL+H) into
~/data/AMASS_rotations_3dpw. evaluate.py then reads it with --rotations ~/data/AMASS_rotations_3dpw --split test and
applies PoseD-Flow's protocol unchanged: every 10th pose, whole batches of 500. labels.json has the sequence of every
pose in file order.

The sequence files are Python pickles. They are read by an unpickler that allows only the four numpy globals they use
(checked with pickletools), so loading them cannot run other code.

    PYTHONPATH=src python explore/noise_expert/fresh_3dpw.py            # build
    PYTHONPATH=src python explore/noise_expert/fresh_3dpw.py --check    # distance to the training poses
    PYTHONPATH=src python explore/noise_expert/fresh_3dpw.py --summary  # the rows (cache_3dpw) and the rule
    PYTHONPATH=src python explore/noise_expert/fresh_3dpw.py --detail   # kx123 - s10 per occlusion, pose, sequence

The rows are evaluated into their own cache, ~/data/experiments/completion/cache_3dpw (commands in the plan).

--split validation does the same for 3DPW's 12 validation sequences: ~/data/AMASS_rotations_3dpw_valid (still read
as --split test by evaluate.py), cache ~/data/experiments/completion/cache_3dpw_valid, and its own rows (the
continuum of experts against s10 and kx123, "A continuum of experts" in the plan). It reports and chooses nothing.

    PYTHONPATH=src python explore/noise_expert/fresh_3dpw.py --split validation [--check | --summary]

--out <folder> writes (and reads) the rotation file and labels.json there instead.
"""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import roma
import torch

CACHE = Path("~/data/experiments/completion/cache_3dpw").expanduser()
OCC = ["left_leg", "legs", "arms", "trunk"]
ROWS_VALID = {name: f"{name}_3V_t14" for name in ("s10", "kx123", "ct1", "ct16_l0.25", "ct16_l0.5", "ct16_l1.0")}
ROWS = {"s10": "s10_T_t14", "kx123": "kx123_T_t14", "g3_1024x2_d01_s11": "g3_1024x2_d01_s11_T_t14",
        "DPoser full, authors' settings": "DPoser:_their_full,_DPoser_method", "DPoser full, t3": "DPoser_t3",
        "PoseD-Flow, authors' checkpoint and settings": "PoseD-Flow:_their_checkpoint"}
SRC = Path("~/data/3dpw/sequenceFiles/test").expanduser()
PDF = Path("~/data/AMASS_rotations_posedflow_c10").expanduser()
OUT = Path("~/data/AMASS_rotations_3dpw").expanduser()
SPLIT = "test"


def use_validation():
    global SRC, OUT, CACHE, ROWS, SPLIT
    SRC = Path("~/data/3dpw/sequenceFiles/validation").expanduser()
    OUT = Path("~/data/AMASS_rotations_3dpw_valid").expanduser()
    CACHE = Path("~/data/experiments/completion/cache_3dpw_valid").expanduser()
    ROWS, SPLIT = ROWS_VALID, "validation"
ALLOWED = {("numpy.core.multiarray", "_reconstruct"), ("numpy", "ndarray"), ("numpy", "dtype"),
           ("numpy.core.multiarray", "scalar")}


class NumpyOnly(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) not in ALLOWED:
            raise pickle.UnpicklingError(f"{module}.{name} is not allowed")
        return super().find_class(module, name)


def sequence(path: Path) -> dict:
    with open(path, "rb") as f:
        return NumpyOnly(f, encoding="latin1").load()


def build():
    quats, labels = [], []
    for path in sorted(SRC.glob("*.pkl")):
        seq = sequence(path)
        for person, (poses, valid) in enumerate(zip(seq["poses"], seq["campose_valid"])):
            poses, valid = np.asarray(poses), np.asarray(valid, dtype=bool)
            body = torch.as_tensor(poses[valid, 3:66]).reshape(-1, 21, 3).double()
            q = torch.zeros(len(body), 22, 4)
            q[:, 0, 3] = 1.0
            q[:, 1:] = roma.rotvec_to_unitquat(body).float()
            quats.append(q)
            labels += [f"{path.stem}/{person}"] * len(body)
            print(f"{path.stem} person {person}: {len(poses)} frames, {int(valid.sum())} valid")
    OUT.mkdir(parents=True, exist_ok=True)
    q = torch.cat(quats)
    torch.save(q, OUT / "PoseDFlow_test.pt")
    (OUT / "labels.json").write_text(json.dumps(labels))
    every = len(q[::10])
    print(f"{OUT / 'PoseDFlow_test.pt'}: {len(q)} poses; the protocol takes every 10th ({every}) in whole batches of "
          f"500: {every // 500 * 500}")


def check():
    """Median angle of a pose to its nearest training pose (c10), as for V4 and WEIZMANN."""
    dev = "mps" if torch.backends.mps.is_available() else "cpu"

    def mats(x):
        return roma.unitquat_to_rotmat(torch.as_tensor(x).float()).reshape(len(x), -1).to(dev)

    train = mats(torch.load(PDF / "PoseDFlow_train.pt", weights_only=True)[:, 1:22])

    def nn_deg(Q):
        best = torch.full((len(Q),), -1e9, device=dev)
        for i in range(0, len(train), 200_000):
            best = torch.maximum(best, (Q @ train[i:i + 200_000].T).max(1).values)
        return np.degrees(np.arccos(np.clip(((best / 21 - 1) / 2).cpu().numpy(), -1, 1)))

    q = torch.load(OUT / "PoseDFlow_test.pt", weights_only=True)[::10, 1:22]
    q = q[: len(q) // 500 * 500]
    t = torch.load(PDF / "PoseDFlow_test.pt", weights_only=True)[::10, 1:22][:5000]
    d = np.concatenate([nn_deg(mats(q[i:i + 1000])) for i in range(0, len(q), 1000)])
    e = np.concatenate([nn_deg(mats(t[i:i + 1000])) for i in range(0, len(t), 1000)])
    print(f"median angle to the nearest training pose: 3DPW {SPLIT} {np.median(d):.2f} deg ({len(d)} poses), "
          f"AMASS test {np.median(e):.2f} deg ({len(e)} poses)")
    print(f"quartiles: 3DPW {np.percentile(d, [25, 75]).round(2)}, AMASS test {np.percentile(e, [25, 75]).round(2)}")


def per_pose(row):
    """[poses] mean over hypotheses and occlusions, best of 10, APD (cm); None while a row is incomplete."""
    if not all((CACHE / row / f"{o}_metrics.pt").exists() for o in OCC):
        return None
    m, b, a = [], [], []
    for o in OCC:
        v = torch.load(CACHE / row / f"{o}_metrics.pt", weights_only=True)["plain"]
        e = v["mpvpe"].double()
        e = e * 1000 if e.mean() < 10 else e
        m.append(e.mean(1))
        b.append(e.min(1).values)
        a.append(v["apd"].double())
    return [torch.stack(x).mean(0).numpy() for x in (m, b, a)]


def summary():
    rows = {name: per_pose(row) for name, row in ROWS.items()}
    if all(r is None for r in rows.values()):
        print(f"no finished row in {CACHE}")
        return
    n = next(len(r[0]) for r in rows.values() if r is not None)
    draws = np.random.default_rng(0).integers(0, n, (2000, n))

    def ci(d):
        q = np.quantile(d[draws].mean(1), [0.025, 0.975])
        return f"{d.mean():+.2f} [{q[0]:+.2f}, {q[1]:+.2f}]"

    def half(r):
        return (r[0] + r[1]) / 2

    print(f"3DPW {SPLIT} ({n} poses, t14 for RSGM; mm, APD cm; paired 95% intervals)\n")
    print("| row | mean | best of 10 | APD | (Δ mean + Δ best10) / 2 vs s10 | vs kx123 |")
    print("|---|---|---|---|---|---|")
    for name, r in rows.items():
        if r is None:
            print(f"| {name} | missing | | | | |")
            continue
        vs = [ci(half(r) - half(rows[ref])) if rows[ref] is not None and ref != name else "0" if ref == name else ""
              for ref in ("s10", "kx123")]
        print(f"| {name} | {r[0].mean():.2f} | {r[1].mean():.2f} | {r[2].mean():.2f} | {vs[0]} | {vs[1]} |")
    if SPLIT == "test" and rows["s10"] is not None and rows["kx123"] is not None:
        d = half(rows["kx123"]) - half(rows["s10"])
        hi = np.quantile(d[draws].mean(1), 0.975)
        print(f"\nRule: kx123 better than s10 if the upper end is below 0: {hi:+.2f} -> "
              f"{'confirmed' if hi < 0 else 'not confirmed'}")


def detail():
    """kx123 against s10 on 3DPW: per occlusion (with DPoser), per pose, per sequence."""
    rows = {name: ROWS[name] for name in ("s10", "kx123", "DPoser full, authors' settings")}
    print("Mean / best of 10 per occlusion (mm)\n")
    print("| occlusion | " + " | ".join(rows) + " |")
    print("|---" * (len(rows) + 1) + "|")
    for o in OCC:
        cells = []
        for row in rows.values():
            e = torch.load(CACHE / row / f"{o}_metrics.pt", weights_only=True)["plain"]["mpvpe"].double()
            e = e * 1000 if e.mean() < 10 else e
            cells.append(f"{e.mean(1).mean():.1f} / {e.min(1).values.mean():.1f}")
        print(f"| {o} | " + " | ".join(cells) + " |")
    s, k = per_pose(ROWS["s10"]), per_pose(ROWS["kx123"])
    d = (k[0] + k[1] - s[0] - s[1]) / 2  # [poses], averaged over the occlusions
    print(f"\nkx123 - s10, (d mean + d best10) / 2 per pose: worse in {(d > 0).mean():.1%} of {len(d)} poses, "
          f"median {np.median(d):+.2f} mm")
    labels = np.array([x.split("/")[0] for x in json.loads((OUT / "labels.json").read_text())[::10][:len(d)]])
    per_seq = {q: d[labels == q].mean() for q in dict.fromkeys(labels)}
    worse = sum(v > 0 for v in per_seq.values())
    print(f"per sequence: worse in {worse} of {len(per_seq)}, from {min(per_seq.values()):+.1f} to "
          f"{max(per_seq.values()):+.1f} mm")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--check", action="store_true")
    a.add_argument("--summary", action="store_true")
    a.add_argument("--detail", action="store_true")
    a.add_argument("--split", choices=["test", "validation"], default="test")
    a.add_argument("--out", default=None, help="the folder of the rotation file (default ~/data/AMASS_rotations_3dpw, "
                   "with --split validation ~/data/AMASS_rotations_3dpw_valid)")
    args = a.parse_args()
    if args.split == "validation":
        if args.detail:
            a.error("--detail is for the test split")
        use_validation()
    if args.out:
        OUT = Path(args.out).expanduser()
    check() if args.check else summary() if args.summary else detail() if args.detail else build()
