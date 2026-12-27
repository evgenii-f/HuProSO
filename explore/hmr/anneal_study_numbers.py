"""Numbers of the anneal study with the expert cascade kx123 (section 10 of docs/experiments/2026-12-08_hmr_ehf.md)
that --summary of anneal_study.py does not print: the N grid at the settings of #17 and the two checks on the other
264 3DPW validation images (#17, and #17 with sigma_y 0.1), split into the images where #17 fails and the rest.
Reads only stored files; no model runs.

    PYTHONPATH=src python explore/hmr/anneal_study_numbers.py
"""
import json
from pathlib import Path

import numpy as np
import torch

HMR = Path("~/data/experiments/hmr").expanduser()
TAIL = 20.0  # mm: an image is in the tail if #17 is worse than t050 by more than this (mean over the seeds)


def interval(d: np.ndarray, draws: int = 10000) -> str:
    """Mean and 95% bootstrap interval over the images (each image: the mean of the seeds)."""
    m = d[np.random.default_rng(0).integers(0, len(d), (draws, len(d)))].mean(1)
    return f"{d.mean():+.2f} [{np.percentile(m, 2.5):+.2f}, {np.percentile(m, 97.5):+.2f}]"


def grid():
    g = json.loads((HMR / "optuna" / "anneal_kx123_grid_n_like17.json").read_text())
    ns = sorted(int(n) for n in g)
    print("N grid at the settings of #17; 66 choice images, seeds 0-2; PA-MPJPE mm")
    print(f"{'N':>4s} {'one fit':>8s} {'by seed':>22s} {'Karcher':>8s} {'min':>5s}  one fit - N 64")
    ref = np.array(g["64"]["one"])
    for n in ns:
        one = np.array(g[str(n)]["one"])
        d = "" if n == 64 else interval((one - ref).mean(0))
        print(f"{n:4d} {one.mean():8.2f} {' / '.join(f'{v:.1f}' for v in one.mean(1)):>22s} "
              f"{np.mean(g[str(n)]['karcher']):8.2f} {g[str(n)]['minutes']:5.1f}  {d}")
    for n in (16, 32):
        d = np.array(g[str(n)]["one"]) - ref  # [seeds, images]
        i = int(np.abs(d).max(0).argmax())
        rest = np.delete(d.mean(0), i)
        print(f"N {n} - N 64: largest image {i} of the 66, {d[:, i].round(0)} mm by seed; without it {interval(rest)}")


def confirm():
    a = torch.load(HMR / "valid3dpw" / "anneal_kx123_confirm_like17.pt", weights_only=True)
    b = torch.load(HMR / "valid3dpw" / "anneal_kx123_confirm_like17_sigma_y0.1.pt", weights_only=True)
    assert a["images"] == b["images"] and a["seeds"] == b["seeds"]
    same = float((a["current_one"] - b["current_one"]).abs().max())
    print(f"\nThe other {len(a['images'])} images, seeds {a['seeds']}; t050 reproduced to {same} mm")
    rows = {"t050": {k: a[f"current_{k}"].numpy() for k in ("one", "karcher", "mpjpe")},
            "#17": {k: a[f"best_{k}"].numpy() for k in ("one", "karcher", "mpjpe")},
            "#17, sigma_y 0.1": {k: b[f"best_{k}"].numpy() for k in ("one", "karcher", "mpjpe")}}
    tail = (rows["#17"]["one"] - rows["t050"]["one"]).mean(0) > TAIL
    print(f"tail: {tail.sum()} images where #17 is worse than t050 by more than {TAIL:.0f} mm")
    print(f"{'':18s} {'one fit':>8s} {'by seed':>22s} {'Karcher':>8s} {'MPJPE':>7s} {'tail':>6s} {'rest':>6s}  "
          f"one fit - t050; images worse / better by > {TAIL:.0f}")
    for name, r in rows.items():
        one = r["one"]
        d = (one - rows["t050"]["one"]).mean(0)
        extra = "" if name == "t050" else f"  {interval(d)}; {(d > TAIL).sum()} / {(d < -TAIL).sum()}"
        print(f"{name:18s} {one.mean():8.2f} {' / '.join(f'{v:.2f}' for v in one.mean(1)):>22s} "
              f"{r['karcher'].mean():8.2f} {r['mpjpe'].mean():7.2f} {one.mean(0)[tail].mean():6.1f} "
              f"{one.mean(0)[~tail].mean():6.2f}{extra}")
    d = (rows["#17"]["one"] - rows["t050"]["one"]).mean(0)
    n = len(d)
    print(f"#17 - t050 split: tail {d[tail].sum() / n:+.2f}, rest {d[~tail].sum() / n:+.2f} mm of the mean")
    print(f"sigma_y 0.1 - #17, one fit: {interval((rows['#17, sigma_y 0.1']['one'] - rows['#17']['one']).mean(0))}")


if __name__ == "__main__":
    grid()
    confirm()
