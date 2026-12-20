"""Three cheap probes on cached unfiltered denoising predictions: VALIDATION sequences only, no model is run.

- posedflow (first 100 chunks): the filter that PoseD-Flow's own checkpoint would have chosen. Gaussian sigma 1, 1.5,
  2, 2.5, 3 and Huber 1.5 with sigma 2, 2.5, 3 (window 3), 8 settings per noise level. Rule: the Gaussian with the
  lowest MPJPE; Huber only if it is more than 0.3 mm better (as robust_filter.py). RSGM and DPoser with their chosen
  filters on the same chunks beside it.
- leaf (200 chunks, RSGM and DPoser): the head and the wrists, whose rotations move no observed joint, get a wider
  average over the chunk (chordal, of the unfiltered rotations): Gaussian sigma 4, 8 frames without a window, or the
  mean of the chunk. The other joints keep the row's filter. Beside MPVPE: the geodesic error of the three joints per
  frame and of their chunk means (if the second is not much smaller, the estimates are biased and not only noisy).
- nonlocal (200 chunks, RSGM and DPoser): every frame averaged (chordal, unfiltered rotations) with its k = 1, 2, 3
  most similar frames of the same chunk more than 6 frames away, then the row's filter; with "mirror" the left-right
  mirrored chunk gives candidates too. Similarity: RMS distance d of the 22 joints of the filtered poses; weight of a
  match exp(-d^2 / 2 h^2) against 1 for the frame itself, h = 15 mm at 40 mm and 28 mm at 100 mm (the rows' MPJPE, not
  tuned). The rest skeleton of SMPL-X is not symmetric: a mirrored pose is off by 16 mm on average, which lowers the
  weights of mirrored matches. Also the gain in the quarter of the chunks with the largest match weights (chosen
  without the ground truth).

Rule for leaf and nonlocal, fixed before the run: a stage of its own only if a setting gains more than 0.3 mm MPJPE
or more than 0.5 mm MPVPE for RSGM; a smaller gain is reported as measured. Differences are paired per chunk, 95%
bootstrap over chunks. 52 settings in all. Run from the root (cuda: minutes):

    PYTHONPATH=src python explore/evaluation/denoising_weights/filter_probes.py --device cuda:0 \\
        --out ~/data/experiments/denoising/filter_probes
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import roma
import torch

from hp.evaluation.denoising import Body, gt_joints, metrics, noisy_joints, sequences
from hp.evaluation.denoising_results import paired

sys.path.insert(0, str(Path(__file__).resolve().parent))
from robust_filter import apply  # noqa: E402

DATA = Path("~/data/experiments/denoising").expanduser()
POSEDFLOW = "cache/PoseD-Flow:_their_checkpoint/valid_{}mm.pt"
PREDS = {"RSGM": "smooth_edge/rsgm_rdw_weights_{}mm.pt", "DPoser": "smooth_edge_dposer/dposer_weights_{}mm.pt"}
CHOSEN = {"RSGM": {40: ("gauss", 2.0), 100: ("gauss", 2.0)},
          "DPoser": {40: ("gauss", 1.5), 100: ("huber", 1.5, 3.0)}}  # robust_filter.py
GAUSS = [("gauss", s) for s in (1.0, 1.5, 2.0, 2.5, 3.0)]
HUBER = [("huber", 1.5, s) for s in (2.0, 2.5, 3.0)]
LEAF = {"head": 14, "l_wrist": 19, "r_wrist": 20}  # body pose indices (SMPL-X joint - 1)
H = {40: 0.015, 100: 0.028}  # m
EXCLUDE = 6  # frames
SWAP = [0, 2, 1, 3, 5, 4, 6, 8, 7, 9, 11, 10, 12, 14, 13, 15, 17, 16, 19, 18, 21, 20]  # left <-> right, joints 0 ... 21


def filtered(rot, filt):
    """rot [S, T, 21, 3, 3] (float64) with a filter of robust_filter.py."""
    return roma.rotvec_to_rotmat(apply(roma.rotmat_to_rotvec(rot), filt)[0])


def wide_average(rot, sigma):
    """rot [S, T, J, 3, 3] averaged over the whole chunk (chordal) with a Gaussian of sigma frames (inf: the mean)."""
    i = torch.arange(rot.shape[1], dtype=rot.dtype)
    w = torch.exp(-0.5 * ((i[:, None] - i[None]) / sigma) ** 2)
    return roma.special_procrustes(torch.einsum("ts,nsjab->ntjab", w, rot))


def mirrored(rot):
    """Poses [S, T, 21, 3, 3] mirrored left-right (x -> -x)."""
    s = torch.diag(torch.tensor([-1.0, 1.0, 1.0], dtype=rot.dtype))
    return s @ rot[:, :, [j - 1 for j in SWAP[1:]]] @ s


def nonlocal_average(rot, joints, k, h, mirror):
    """Every frame of rot [S, T, 21, 3, 3] averaged with its k nearest frames by joints [S, T, 22, 3]; returns the
    rotations and the mean summed match weight per chunk [S]."""
    n, t = rot.shape[:2]
    banks, distances = [rot], [torch.cdist(joints.flatten(2), joints.flatten(2)) / 22 ** 0.5]
    if mirror:
        flipped = joints[:, :, SWAP] * torch.tensor([-1.0, 1.0, 1.0], dtype=joints.dtype)
        banks.append(mirrored(rot))
        distances.append(torch.cdist(joints.flatten(2), flipped.flatten(2)) / 22 ** 0.5)
    i = torch.arange(t)
    near = (i[:, None] - i[None]).abs() <= EXCLUDE
    d = torch.cat([x.masked_fill(near, float("inf")) for x in distances], dim=2)  # [S, T, T or 2 T]
    d, idx = d.topk(k, dim=2, largest=False)
    w = torch.exp(-0.5 * (d / h) ** 2)  # [S, T, k]
    bank = torch.cat(banks, dim=1)
    matches = bank[torch.arange(n)[:, None, None], idx]  # [S, T, k, 21, 3, 3]
    mean = rot + (w[..., None, None, None] * matches).sum(2)
    return roma.special_procrustes(mean), w.sum(2).mean(1).numpy()


def degrees(a, b):
    return roma.rotmat_geodesic_distance(a, b) * 180 / torch.pi


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--probes", nargs="+", default=["posedflow", "leaf", "nonlocal"])
    parser.add_argument("--sigmas", type=int, nargs="+", default=[40, 100], help="mm")
    parser.add_argument("--sequences", type=int, default=200, help="the first n chunks (fewer: a smoke test)")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    body = Body(device=args.device)
    gt_all, names = sequences("valid", n_valid=200)
    gt_all = gt_all[:args.sequences]
    report = {}

    def errors(pred, gt, noisy):
        m = metrics(pred.float(), gt, noisy, body)
        return {k: m[k].mean(1) for k in ("mpjpe", "mpvpe")}  # per chunk [N]

    def show(label, e, base=None, extra=""):
        row = {k: float(v.mean()) for k, v in e.items()}
        text = f"  {label:28s} MPJPE {row['mpjpe']:6.2f}  MPVPE {row['mpvpe']:6.2f}"
        if base is not None:
            row["paired"] = {k: paired(e[k], base[k]) for k in e}
            text += "".join(f"  {k} {p['mean']:+.2f} [{p['lo']:+.2f}, {p['hi']:+.2f}]"
                            for k, p in row["paired"].items())
        print(text + extra, flush=True)
        return row

    for mm in args.sigmas:
        noisy_all = noisy_joints(gt_joints(gt_all, body), mm / 1000)
        raw = {m: torch.load(DATA / f.format(mm), weights_only=True)[:len(gt_all)].double() for m, f in PREDS.items()}
        base = {m: filtered(raw[m], CHOSEN[m][mm]) for m in PREDS}
        base_errors = {m: errors(base[m], gt_all, noisy_all) for m in PREDS}

        if "posedflow" in args.probes:
            saved = torch.load(DATA / POSEDFLOW.format(mm), weights_only=True)
            n = min(100, len(gt_all))
            if json.loads(saved["key"])["names"][:n] != list(names[:n]):
                raise ValueError("the cached PoseD-Flow chunks are not the first validation chunks.")
            gt, noisy, pred = gt_all[:n], noisy_all[:n], saved["pred"][:n].double()
            print(f"== posedflow, {mm} mm (validation, {n} chunks) ==")
            rows = {"no filter": errors(pred, gt, noisy)}
            rows.update({" ".join(map(str, f)): errors(filtered(pred, f), gt, noisy) for f in GAUSS + HUBER})
            mean = {r: e["mpjpe"].mean() for r, e in rows.items()}
            gauss = min((" ".join(map(str, f)) for f in GAUSS), key=mean.get)
            huber = min((" ".join(map(str, f)) for f in HUBER), key=mean.get)
            chosen = huber if mean[gauss] - mean[huber] > 0.3 else gauss
            entry = {"chosen": chosen, "rows": {r: show(r, e) for r, e in rows.items()}}
            print(f"  chosen: {chosen}; the others minus it, same chunks:")
            for m in PREDS:
                entry["rows"][m] = show(m, {k: v[:n] for k, v in base_errors[m].items()}, rows[chosen])
            report[f"posedflow_{mm}mm"] = entry

        for m in PREDS:
            if "leaf" in args.probes:
                idx = list(LEAF.values())
                gt_leaf = gt_all[:, :, idx].double()
                gt_mean = wide_average(gt_leaf, float("inf"))

                def leaf_error(pred):
                    leaf = pred[:, :, idx]
                    frame = degrees(leaf, gt_leaf).mean((0, 1)).tolist()
                    chunk = degrees(wide_average(leaf, float("inf"))[:, :1], gt_mean[:, :1]).mean((0, 1)).tolist()
                    return {"frame_deg": dict(zip(LEAF, frame)), "chunk_mean_deg": dict(zip(LEAF, chunk))}

                print(f"== leaf, {m}, {mm} mm (validation, {len(gt_all)} chunks; minus the row's filter) ==")
                entry = {}
                widths = {"row's filter": None, "sigma 4": 4.0, "sigma 8": 8.0, "chunk mean": float("inf")}
                for label, sigma in widths.items():
                    pred = base[m].clone()
                    if sigma is not None:
                        pred[:, :, idx] = wide_average(raw[m][:, :, idx], sigma)
                    deg = leaf_error(pred)
                    text = "  deg " + " ".join(f"{j} {v:.1f}" for j, v in deg["frame_deg"].items())
                    if sigma is None:
                        text += " | chunk means " + " ".join(f"{j} {v:.1f}" for j, v in deg["chunk_mean_deg"].items())
                    e = base_errors[m] if sigma is None else errors(pred, gt_all, noisy_all)
                    entry[label] = {**show(label, e, None if sigma is None else base_errors[m], text), **deg}
                report[f"leaf_{m}_{mm}mm"] = entry

            if "nonlocal" in args.probes:
                print(f"== nonlocal, {m}, {mm} mm (validation, {len(gt_all)} chunks; minus the row's filter) ==")
                entry = {"row's filter": show("row's filter", base_errors[m])}
                joints = gt_joints(base[m].float(), body).double()
                for mirror in (False, True):
                    for k in (1, 2, 3):
                        averaged, weight = nonlocal_average(raw[m], joints, k, H[mm], mirror)
                        e = errors(filtered(averaged, CHOSEN[m][mm]), gt_all, noisy_all)
                        top = np.argsort(-weight)[:max(1, len(weight) // 4)]
                        gain = float((e["mpjpe"] - base_errors[m]["mpjpe"])[top].mean())
                        label = f"k {k}" + (" mirror" if mirror else "")
                        entry[label] = show(label, e, base_errors[m],
                                            f"  | weight {weight.mean():.2f}, top quarter {gain:+.2f} mm MPJPE")
                        entry[label].update(match_weight=weight.tolist(), top_quarter_mpjpe=gain, per_chunk_mpjpe=(
                            e["mpjpe"] - base_errors[m]["mpjpe"]).tolist())
                report[f"nonlocal_{m}_{mm}mm"] = entry
        (out / "filter_probes.json").write_text(json.dumps(dict(args=vars(args), report=report), indent=1))
    print(f"written {out / 'filter_probes.json'} ({(time.perf_counter() - start) / 60:.1f} min)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
