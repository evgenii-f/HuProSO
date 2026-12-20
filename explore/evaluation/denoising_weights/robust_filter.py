"""Robust and adaptive post-filters instead of the plain Gaussian (smooth_poses), on VALIDATION predictions cached
without the filter by smooth_edge.py (the best trials of the weight studies, 200 chunks). Nothing is re-optimized:
every filter is applied to the same unfiltered poses, so the rows differ only by the filter.

Why: before the filter, the error of the tuned RSGM is heavy-tailed (excess kurtosis of its high-frequency part 2.9
at 40 mm, 7.8 at 100 mm), and the best Gaussian width varies a lot between chunks (choosing it per chunk with the
ground truth would gain 0.8 / 1.0 mm). Filters, all on the axis-angle vectors as smooth_poses (window truncated at
the chunk ends and renormalized):

- gauss s: smooth_poses, window 3 (the studies' filter; their sigma 2 for RSGM, 1.5 for DPoser);
- median h + gauss s: a running componentwise median over +-h frames, then the Gaussian;
- hampel h k + gauss s: a frame of a joint whose distance to the running median (+-h) exceeds k times the joint's
  robust spread in the chunk (1.4826 MAD) is replaced by that median, then the Gaussian;
- huber c s: the Gaussian re-weighted 3 times by Huber weights min(1, delta / r), r the distance of a frame to the
  current estimate, delta = c * 1.4826 * median r of the joint in the chunk;
- gcv chunk / gcv joint: the Gaussian width of every chunk (or every joint of every chunk) chosen by generalized
  cross-validation, |y - S y|^2 / (1 - tr S / T)^2, among sigma 1, 1.5, 2, 2.5, 3, 4 and a box (window 3); no ground
  truth involved.

Selection rule, written before the run: per prior and noise level, the filter with the lowest validation MPJPE
replaces the study's Gaussian only if it is better by more than 0.3 mm; the same family then goes to the test once
per row. Run from the root (CPU, about 15 minutes per prior):

    PYTHONPATH=src python explore/evaluation/denoising_weights/robust_filter.py \\
        --preds ~/data/experiments/denoising/smooth_edge/rsgm_rdw_weights_40mm.pt:0.04:2.0 \\
                ~/data/experiments/denoising/smooth_edge/rsgm_rdw_weights_100mm.pt:0.1:2.0 \\
        --out ~/data/experiments/denoising/robust_filter/rsgm.json
"""
import argparse
import json
import time
from pathlib import Path

import roma
import torch

from hp.evaluation.denoising import Body, gt_joints, metrics, noisy_joints, sequences

WINDOW = 3
GCV_SIGMAS = [1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 1e6]


def weights(t, sigma, window=WINDOW):
    """The smoother matrix [T, T] of smooth_poses (truncated Gaussian, rows renormalized)."""
    i = torch.arange(t, dtype=torch.float64)
    d = i[:, None] - i[None, :]
    w = torch.exp(-0.5 * (d / sigma) ** 2) * (d.abs() <= window)
    return w / w.sum(1, keepdim=True)


def gauss(rv, sigma, frame_weights=None):
    """rv [S, T, J, 3]; frame_weights [S, T, J] or None."""
    w = weights(rv.shape[1], sigma)
    if frame_weights is None:
        return torch.einsum("ts,nsjc->ntjc", w, rv)
    num = torch.einsum("ts,nsjc->ntjc", w, rv * frame_weights[..., None])
    return num / torch.einsum("ts,nsj->ntj", w, frame_weights)[..., None]


def running_median(rv, h):
    t = rv.shape[1]
    return torch.stack([rv[:, max(0, i - h):min(t, i + h + 1)].median(dim=1).values for i in range(t)], dim=1)


def hampel(rv, h, k):
    med = running_median(rv, h)
    d = (rv - med).norm(dim=-1)  # [S, T, J]
    spread = 1.4826 * d.median(dim=1, keepdim=True).values.clamp_min(1e-9)
    out = rv.clone()
    bad = d > k * spread
    out[bad] = med[bad]
    return out, float(bad.double().mean())


def huber(rv, c, sigma, iterations=3):
    x = gauss(rv, sigma)
    for _ in range(iterations):
        r = (rv - x).norm(dim=-1)
        delta = c * 1.4826 * r.median(dim=1, keepdim=True).values.clamp_min(1e-9)
        x = gauss(rv, sigma, (delta / r.clamp_min(1e-12)).clamp(max=1.0))
    return x


def gcv(rv, per_joint):
    """The Gaussian of the GCV-best sigma per chunk (or per joint of a chunk)."""
    t = rv.shape[1]
    scores, fits = [], []
    for sigma in GCV_SIGMAS:
        w = weights(t, sigma)
        fit = torch.einsum("ts,nsjc->ntjc", w, rv)
        rss = (rv - fit).pow(2).sum(-1).sum(1)  # [S, J]
        if not per_joint:
            rss = rss.sum(1, keepdim=True)
        scores.append(rss / (1 - torch.trace(w) / t) ** 2)
        fits.append(fit)
    best = torch.stack(scores).argmin(0)  # [S, J] or [S, 1]
    fits = torch.stack(fits)  # [K, S, T, J, 3]
    idx = best.expand(rv.shape[0], rv.shape[2])[None, :, None, :, None].expand(1, *rv.shape)
    chosen = torch.bincount(best.flatten(), minlength=len(GCV_SIGMAS)).tolist()
    return fits.gather(0, idx)[0], chosen


def filters():
    out = [(f"gauss {s}", ("gauss", s)) for s in (1.0, 1.5, 2.0, 2.5, 3.0)]
    out += [(f"median {h} + gauss {s}", ("median", h, s)) for h in (1, 2) for s in (1.5, 2.0, 2.5)]
    out += [(f"hampel {h} {k} + gauss {s}", ("hampel", h, k, s)) for h in (2, 3) for k in (2.0, 3.0)
            for s in (1.5, 2.0, 2.5)]
    out += [(f"huber {c} {s}", ("huber", c, s)) for c in (1.5, 3.0) for s in (2.0, 2.5, 3.0)]
    out += [("gcv chunk", ("gcv", False)), ("gcv joint", ("gcv", True))]
    return out


def apply(rv, spec):
    kind, extra = spec[0], {}
    if kind == "gauss":
        x = gauss(rv, spec[1])
    elif kind == "median":
        x = gauss(running_median(rv, spec[1]), spec[2])
    elif kind == "hampel":
        y, extra["replaced"] = hampel(rv, spec[1], spec[2])
        x = gauss(y, spec[3])
    elif kind == "huber":
        x = huber(rv, spec[1], spec[2])
    else:
        x, extra["gcv_sigmas"] = gcv(rv, spec[1])
    return x, extra


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--preds", nargs="+", required=True, help="file:sigma:study_filter_sigma")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = Path(args.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    body = Body(device="cpu")
    gt, _ = sequences("valid", n_valid=200)
    gt = gt.double()
    j_gt = gt_joints(gt, body)
    report = {}
    for item in args.preds:
        file, sigma, study_sigma = item.rsplit(":", 2)
        sigma, study_sigma = float(sigma), float(study_sigma)
        pred = torch.load(Path(file).expanduser(), weights_only=True).double()[:len(gt)]
        rv = roma.rotmat_to_rotvec(pred)
        noisy = noisy_joints(j_gt, sigma)
        rows = {}
        start = time.perf_counter()
        for label, spec in filters():
            x, extra = apply(rv, spec)
            m = metrics(roma.rotvec_to_rotmat(x), gt, noisy, body)
            rows[label] = dict(mpjpe=float(m["mpjpe"].mean()), mpvpe=float(m["mpvpe"].mean()), **extra)
        ref = rows[f"gauss {study_sigma}"]
        name = Path(file).stem
        print(f"== {name} (validation, {len(gt)} chunks; study filter gauss {study_sigma}: "
              f"{ref['mpjpe']:.2f} / {ref['mpvpe']:.2f}; {(time.perf_counter() - start) / 60:.1f} min) ==")
        for label, r in sorted(rows.items(), key=lambda kv: kv[1]["mpjpe"]):
            more = {k: v for k, v in r.items() if k not in ("mpjpe", "mpvpe")}
            print(f"  {label:26s} MPJPE {r['mpjpe']:6.2f} ({r['mpjpe'] - ref['mpjpe']:+.2f})  "
                  f"MPVPE {r['mpvpe']:6.2f} ({r['mpvpe'] - ref['mpvpe']:+.2f})  {more if more else ''}", flush=True)
        report[name] = dict(sigma=sigma, study_filter=study_sigma, rows=rows)
        out.write_text(json.dumps(dict(args=vars(args), report=report), indent=1))
    print("written", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
