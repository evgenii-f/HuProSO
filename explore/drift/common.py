"""Shared parts of the drift diagnostics (explore/drift): the model, the joint groups, angle errors, the run files and
their summary.

A run file (torch.save of a dict) holds the trajectory of one procedure against the truth:
    test, procedure, start, settings, minutes, metrics (name -> float, the usual numbers of the test)
    steps [T] (int), sqrt_s [T] (float64, NaN where the step has no noise level), poses [T, M, 19, 3] (axis-angle,
    the estimate at each recorded step), final [M, 19, 3] (the result), truth [M, 19, 3], mask [M, 19] (bool, the
    joints in the error, e.g. the hidden ones in completion), hypotheses (K: rows k * n + i, i the pose; 1 if none),
    blocks (B: rows b * K * n + k * n + i, e.g. the four occlusions; 1 if none)
Errors are geodesic angles (deg) between local joint rotations over the 19 joints of the model, by group.
"""
import sys
from pathlib import Path

import numpy as np
import roma
import torch

ROOT = Path(__file__).resolve().parents[2]
for extra in (ROOT / "src", ROOT / "scripts", ROOT / "explore" / "hmr"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from hp.models.io import load_model  # noqa: E402
from hp.models.posedflow import KEEP  # noqa: E402

MODEL = "~/data/experiments/factorial/rsgm_posedflow_fact_RDW_s10/run_0001"
BANDS = (0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0)  # sqrt(s), rad
_BODY = {"hips": [0, 1], "knees": [3, 4], "ankles": [6, 7], "spine": [2, 5, 8], "neck, head": [11, 14],
         "collars": [12, 13], "shoulders": [15, 16], "elbows": [17, 18], "wrists": [19, 20]}  # body_pose indices
GROUPS = {g: [KEEP.index(j) for j in js] for g, js in _BODY.items()}  # indices among the model's 19 joints


def load(device="cpu", run=MODEL):
    path = Path(run).expanduser()
    return load_model(path, device=device, weights="weights_ema" if (path / "weights_ema.pt").is_file() else "weights")


def own(body_pose) -> torch.Tensor:
    """body_pose [..., 63] (axis-angle) -> rotation matrices [..., 19, 3, 3] of the model's joints."""
    return roma.rotvec_to_rotmat(body_pose.reshape(*body_pose.shape[:-1], 21, 3)[..., KEEP, :].double())


def angle(a, b) -> torch.Tensor:
    """Geodesic angles (deg) between rotation matrices [..., 3, 3]."""
    return roma.rotmat_to_rotvec(a.transpose(-1, -2) @ b).norm(dim=-1) * 180 / np.pi


def by_group(err, mask=None) -> list:
    """err [..., 19] -> the mean of each group and of all joints, over the entries of mask (NaN where a group has
    none)."""
    err = err.double()
    mask = torch.ones_like(err, dtype=torch.bool) if mask is None else mask.expand_as(err)
    out = []
    for idx in list(GROUPS.values()) + [list(range(19))]:
        m = mask[..., idx]
        out.append(float(err[..., idx][m].mean()) if m.any() else float("nan"))
    return out


def header(first: str, width: int = 30) -> str:
    return f"{first:{width}s}" + "".join(f"{g:>11s}" for g in GROUPS) + f"{'all':>8s}"


def row(label: str, values, width: int = 30, fmt: str = "{:11.2f}") -> str:
    return f"{label:{width}s}" + "".join(fmt.format(v) for v in values[:-1]) + f"{values[-1]:8.2f}"


def sqrt_s(model, t) -> float:
    return float(model.s(torch.as_tensor(t, dtype=torch.float64).reshape(1))[0]) ** 0.5


def t_of_sqrt_s(model, r: float) -> float:
    return float(model.t_of_s(torch.tensor([r ** 2], dtype=torch.float64))[0])


def target(path) -> Path:
    out = Path(path).expanduser()
    if out.exists():
        raise SystemExit(f"exists: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    return out


def save(out: Path, **fields):
    for key in ("poses", "final", "truth"):  # rotation matrices [..., 19, 3, 3] or axis-angle [..., 19, 3]
        x = fields[key].detach().double().cpu()
        fields[key] = (roma.rotmat_to_rotvec(x) if x.shape[-2:] == (3, 3) else x).float()
    fields["sqrt_s"] = torch.as_tensor(fields["sqrt_s"], dtype=torch.float64)
    fields["mask"] = fields["mask"].bool().expand(fields["truth"].shape[:2]).clone()
    torch.save(fields, out)
    print("written", out, flush=True)


def spread(x, k: int, blocks: int = 1) -> torch.Tensor:
    """Mean pairwise angle (deg) between the K hypotheses, per pose and joint: x [blocks * k * n, 19, 3, 3] (rows
    block-major, then hypothesis-major) -> [blocks * n, 19]."""
    x = x.reshape(blocks, k, -1, *x.shape[1:])
    pairs = [angle(x[:, a], x[:, b]) for a in range(k) for b in range(a + 1, k)]
    return torch.stack(pairs).mean(0).flatten(0, 1)


def karcher(x, iters: int = 8) -> torch.Tensor:
    """The Karcher mean on SO(3) over the first dimension, per joint: x [k, ..., 3, 3] -> [..., 3, 3]."""
    m = x[0]
    for _ in range(iters):
        m = m @ roma.rotvec_to_rotmat(roma.rotmat_to_rotvec(m.transpose(-1, -2)[None] @ x).mean(0))
    return m


def summarize(file: Path, rows: int = 9):
    """The table of a run file: the error by group at `rows` recorded steps and at the end; with K hypotheses also
    the spread between them and the error of their Karcher mean (the last column of the steps: of all joints)."""
    d = torch.load(file, map_location="cpu", weights_only=True)
    truth = roma.rotvec_to_rotmat(d["truth"].double())
    mask, k, blocks = d["mask"], d.get("hypotheses", 1), d.get("blocks", 1)
    poses = roma.rotvec_to_rotmat(d["poses"].double())  # [T, M, 19, 3, 3]
    err = angle(poses, truth)  # [T, M, 19]
    final = roma.rotvec_to_rotmat(d["final"].double())
    one = lambda x: x.reshape(blocks, k, -1, *x.shape[1:])[:, 0].flatten(0, 1)  # noqa: E731 (first hypothesis rows)
    mean_of = lambda x: karcher(x.reshape(blocks, k, -1, 19, 3, 3).transpose(0, 1)).flatten(0, 1)  # noqa: E731
    numbers = ", ".join(f"{key} {v:.2f}" for key, v in d["metrics"].items())
    print(f"\n{file.stem}: {d['test']}, {d['procedure']} from the {d['start']}, {d['settings']}; {numbers}; "
          f"{d['minutes']:.1f} min")
    print(header("  step (sqrt(s))") + (f"{'mean of K':>11s}" if k > 1 else ""))
    for i in np.unique(np.linspace(0, len(err) - 1, rows).round().astype(int)):
        r = float(d["sqrt_s"][i])
        label = f"  {d['steps'][i]:4d}" + ("" if np.isnan(r) else f" ({r:5.3f})")
        extra = f"{by_group(angle(mean_of(poses[i]), one(truth)), one(mask))[-1]:11.2f}" if k > 1 else ""
        print(row(label, by_group(err[i], mask)) + extra)
    print(row("  final", by_group(angle(final, truth), mask)))
    if k > 1:
        print(row(f"  spread of the {k} hypotheses", by_group(spread(final, k, blocks), one(mask))))
        print(row(f"  Karcher mean of the {k}", by_group(angle(mean_of(final), one(truth)), one(mask))))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="tables of the run files in a folder (or of single files)")
    parser.add_argument("paths", nargs="+")
    parser.add_argument("--rows", type=int, default=9)
    args = parser.parse_args()
    for p in args.paths:
        p = Path(p).expanduser()
        for file in sorted(p.glob("*.pt")) if p.is_dir() else [p]:
            summarize(file, args.rows)
