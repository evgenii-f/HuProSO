"""The results of mesh recovery (scripts/evaluate_hmr.py): a row is one or more result files (<name>.json, per-image
metrics of every seed; <name>.pt, the fits of every seed) whose seeds are merged; the best of K starts per image; the
failed fits and what tells them apart.

    from hp.hmr.results import load_row, best_of, failures
    row = load_row("~/data/experiments/hmr", ["posedflow", "posedflow_s3_8"])
    best = best_of(row)          # K = 3 starts per image, groups of seeds (0, 1, 2), (3, 4, 5), ...
    failures(row)["failed"]      # fits with PA-MPJPE > 150 mm
"""
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

K = 3  # starts per image of the best-of rule (fixed on 3DPW validation, 2026-12-08)
FAILURE = 150.0  # mm of PA-MPJPE: a failed fit
METRICS = ("pa_mpjpe", "pa_mpvpe", "pck50", "mpjpe")

# Published EHF numbers from scratch ("theirs" start), {label: {metric: value}} in mm and %: PoseD-Flow Tab. 5 (96
# images; PoseRFM is their method) and the two versions of the DPoser paper (Tab. 2; v2 is the number PoseD-Flow quotes)
PUBLISHED = {
    "PoseRFM (PoseD-Flow Tab. 5)": {"pa_mpjpe": 54.85, "pa_mpvpe": 53.16, "pck50": 65.29},
    "DPoser (PoseD-Flow Tab. 5, = v2)": {"pa_mpjpe": 56.05, "pa_mpvpe": 53.67, "pck50": 61.60},
    "DPoser v1 (Tab. 2)": {"pa_mpjpe": 57.28},
}


@dataclass
class Row:
    """The seeds of one setting on one data set. metrics: {metric: [S, N]} per seed (sorted) and image;
    reprojection [S, N] the final reprojection loss; fits {root, body_pose, betas, transl: [S, N, ...]}."""
    label: str
    files: List[str]
    images: List[str]
    seeds: List[int]
    metrics: Dict[str, np.ndarray]
    reprojection: np.ndarray
    fits: Dict[str, torch.Tensor]
    settings: Dict = field(default_factory=dict)

    def seed_index(self, seed: int) -> int:
        return self.seeds.index(seed)


def load_row(folder, names: Sequence[str], label: Optional[str] = None) -> Row:
    """Merge the seeds of the result files <folder>/<name>.json and .pt (same images, no seed twice)."""
    folder = Path(folder).expanduser()
    metrics, reprojection, fits, images, settings = {}, {}, {}, None, {}
    for name in names:
        record = json.loads((folder / f"{name}.json").read_text())
        saved = torch.load(folder / f"{name}.pt", map_location="cpu", weights_only=True)
        images = images or record["names"]
        if record["names"] != images:
            raise ValueError(f"{name}: other images than {names[0]}")
        settings = settings or {k: v for k, v in record.items() if k not in ("seeds", "names", "over_seeds")}
        for seed, entry in record["seeds"].items():
            seed = int(seed)
            if seed in metrics:
                raise ValueError(f"{name}: seed {seed} twice")
            metrics[seed] = {k: np.asarray(v, dtype=float) for k, v in entry["per_image"].items()}
            reprojection[seed] = saved[seed]["reprojection"].double().numpy()
            fits[seed] = {k: v.float() for k, v in saved[seed].items() if k in ("root", "body_pose", "betas", "transl")}
    seeds = sorted(metrics)
    keys = [k for k in METRICS if k in metrics[seeds[0]]]
    return Row(label=label or ",".join(names), files=list(names), images=list(images), seeds=seeds,
               metrics={k: np.stack([metrics[s][k] for s in seeds]) for k in keys},
               reprojection=np.stack([reprojection[s] for s in seeds]),
               fits={k: torch.stack([fits[s][k] for s in seeds]) for k in fits[seeds[0]]}, settings=settings)


def summary(row: Row) -> Dict[str, tuple]:
    """{metric: (mean, std over seeds, number of seeds)} of the per-seed means over the images."""
    out = {}
    for k, v in row.metrics.items():
        means = v.mean(1)
        out[k] = (float(means.mean()), float(means.std(ddof=1)) if len(means) > 1 else float("nan"), len(means))
    return out


def best_of(row: Row, k: int = K) -> Dict:
    """Best of k starts: per image, of the seeds (k g, ..., k g + k - 1) of group g keep the fit with the smallest
    final reprojection (no ground truth in the choice). Returns groups (their seeds), pick [G, N] (the kept seed),
    metrics {metric: [G, N]} of the kept fits, and summary {metric: (mean, std over groups, groups)}."""
    groups = [[k * g + i for i in range(k)] for g in sorted({s // k for s in row.seeds})]
    groups = [g for g in groups if all(s in row.seeds for s in g)]
    if not groups:
        raise ValueError(f"{row.label}: no complete group of {k} seeds in {row.seeds}")
    n = len(row.images)
    picks, kept = [], {m: [] for m in row.metrics}
    for g in groups:
        index = [row.seed_index(s) for s in g]
        choice = row.reprojection[index].argmin(0)
        picks.append(np.asarray(g)[choice])
        for m, v in row.metrics.items():
            kept[m].append(v[index][choice, np.arange(n)])
    kept = {m: np.stack(v) for m, v in kept.items()}
    out = {}
    for m, v in kept.items():
        means = v.mean(1)
        out[m] = (float(means.mean()), float(means.std(ddof=1)) if len(means) > 1 else float("nan"), len(means))
    return {"groups": groups, "pick": np.stack(picks), "metrics": kept, "summary": out}


def failures(row: Row, threshold: float = FAILURE) -> Dict:
    """The failed fits (PA-MPJPE > threshold) of a row and what sets them apart from the good ones: failed [S, N];
    per image the number of failed seeds; root_angle [S, N] (deg) between the root of a fit and that of the most
    accurate fit of the same image (a flipped body: near 180); reprojection_ratio [S, N], the final reprojection over
    that of the most accurate fit (near 1: the 2D cannot tell the two apart); joint_angle [S, N] (rad), the mean
    rotation angle of the 21 body joints."""
    import roma

    error = row.metrics["pa_mpjpe"]
    failed = error > threshold
    n = error.shape[1]
    best = error.argmin(0)
    rot = roma.rotvec_to_rotmat(row.fits["root"].double())
    rot_best = rot[best, np.arange(n)]
    root_angle = (roma.rotmat_geodesic_distance(rot, rot_best[None].expand_as(rot)) * 180 / np.pi).numpy()
    ratio = row.reprojection / row.reprojection[best, np.arange(n)]
    joint_angle = row.fits["body_pose"].reshape(*error.shape, 21, 3).double().norm(dim=-1).mean(-1).numpy()
    return {"failed": failed, "per_image": failed.sum(0), "root_angle": root_angle, "reprojection_ratio": ratio,
            "joint_angle": joint_angle, "threshold": threshold}


def failure_table(rows: Dict[str, Row], threshold: float = FAILURE) -> List[Dict]:
    """One line per row: failed fits, images with a failure and failing in every seed, median root angle to the best
    fit (failed), failed fits whose reprojection is within 10% of the best fit's, mean joint angle (failed / good)."""
    lines = []
    for label, row in rows.items():
        f = failures(row, threshold)
        bad, good = f["failed"], ~f["failed"]
        lines.append({
            "row": label, "fits": bad.size, "failed": int(bad.sum()), "images_any": int((f["per_image"] > 0).sum()),
            "images_all": int((f["per_image"] == len(row.seeds)).sum()),
            "root_angle_failed": float(np.median(f["root_angle"][bad])) if bad.any() else float("nan"),
            "flipped_failed": int((f["root_angle"][bad] > 120).sum()),
            "ambiguous_failed": int((f["reprojection_ratio"][bad] < 1.1).sum()),
            "joint_angle_failed": float(f["joint_angle"][bad].mean()) if bad.any() else float("nan"),
            "joint_angle_good": float(f["joint_angle"][good].mean()),
        })
    return lines
