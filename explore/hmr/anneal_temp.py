"""What is left to gain in the standard protocol (camera translation frozen after the camera stage): the temperature
of the exploring noise, MidHip in or out of the data term, and weights of the particles by the prior, on the 66
images of the 3DPW validation set (runs of explore/hmr/anneal_temp.sh: SMC with 32 explorers, 8 particles, seed 0;
t...: MidHip in, n...: MidHip out; temperatures 1, 0.7, 0.5, 0.3, 0), next to the run without SMC
(anneal_free/base.pt, same GPU, seed 0) and the stored D-Flow and PoseD-Flow rows (3 starts, same protocol).

    PYTHONPATH=src python explore/hmr/anneal_temp.py ~/data/experiments/hmr/valid3dpw/anneal_temp_frozen

The rule, fixed before the runs:
    1. Of the ten runs, the one with the lowest PA-MPJPE of the plain Karcher mean of its particles is chosen. It runs
       on the other 264 images at seeds 0, 1 and 2, with base (no SMC, temperature 1, MidHip in) at seeds 1 and 2
       (base_s0 exists, anneal_rest264/), and counts if its Karcher mean is more than 1 mm below that of base at each
       seed.
    2. For the chosen run, the weights softmax(log p / T_w) over the particles of an image, T_w in 3, 10, 30, are
       chosen on these 66 by the Karcher mean; T_w counts if, on the same 264 runs, the weighted mean is below the
       plain one at each seed and the 95% interval of the paired difference (mean over the seeds per image) lies
       below 0.
One fit (a particle at random) and the particle chosen by -log p are shown, not judged. Validation only.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "explore" / "hmr")]

from anneal_ehf import FIT, interval, mean_fit, take  # noqa: E402
from anneal_fit import STORED, VALID  # noqa: E402
from anneal_free import ROWS  # noqa: E402
from hp.hmr.body import SMPLX  # noqa: E402
from hp.hmr.ehf import load_valid, score  # noqa: E402
from hp.hmr.results import load_row  # noqa: E402

TEMPERATURES = ("100", "070", "050", "030", "000")
RUNS = tuple(f"{m}{t}" for m in "tn" for t in TEMPERATURES)
BASE = STORED / "anneal_free" / "base.pt"  # no SMC, MidHip in, camera frozen, same GPU, seed 0
WEIGHTS = (3.0, 10.0, 30.0)
MARGIN = 1.0  # mm, rule 1


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("folder")
    parser.add_argument("--base", default=str(BASE), help="the run without SMC ('none': left out)")
    args = parser.parse_args()
    folder, base = Path(args.folder).expanduser(), Path(args.base).expanduser()
    body, full = SMPLX(device="cpu"), load_valid(VALID)
    load = lambda path: torch.load(path, map_location="cpu", weights_only=True)
    runs = {name: load(folder / f"{name}.pt") for name in RUNS if (folder / f"{name}.pt").is_file()}
    if args.base != "none" and base.is_file():
        runs = {"base (no SMC)": load(base), **runs}
    images = next(iter(runs.values()))["images"]
    assert all(r["images"] == images for r in runs.values()), "other images"
    for name, r in runs.items():
        s = r["settings"]
        ignored = tuple(s.get("ignored", ()))  # runs older than the option have neither key
        assert not s.get("free_transl", False), f"{name}: camera free"
        assert ignored == ((8,) if name.startswith("n") else ()), f"{name}: MidHip {ignored}"
    data = take(full, images)
    fits = {name: {key: r["fitted"][key].reshape(r["particles"], len(images), -1).float() for key in FIT}
            for name, r in runs.items()}
    for label, names in ROWS.items():
        row = load_row(STORED, names)
        fits[label] = {key: torch.as_tensor(row.fits[key])[:, images].float() for key in FIT}

    pa = lambda fit: score(body, fit, data)["pa_mpjpe"].double().numpy()
    print(f"3DPW validation, {len(images)} images (every 5th), camera frozen; PA-MPJPE in mm\n")
    head = "".join(f"{'w ' + format(w, 'g'):>8s}" for w in WEIGHTS)
    print(f"{'':16s} {'fits':>4s} {'one fit':>8s} {'by -log p':>10s} {'Karcher':>8s}{head} {'MPJPE':>7s} "
          f"{'minutes':>8s}")
    error, one_fit, weighted = {}, {}, {}
    for name, fit in fits.items():
        count = len(fit["root"])
        single = np.stack([pa({key: fit[key][i] for key in FIT}) for i in range(count)])
        mean = score(body, mean_fit(fit), data)
        error[name], one_fit[name] = mean["pa_mpjpe"].double().numpy(), single.mean(0)
        by_prior, minutes, cells = float("nan"), float("nan"), ""
        if name in runs:
            log_p = runs[name]["log_p"].double()
            by_prior = single[(-log_p.numpy()).argmin(0), np.arange(len(images))].mean()
            minutes = runs[name]["minutes"]
            for w in WEIGHTS:
                weighted[name, w] = pa(mean_fit(fit, torch.softmax(log_p / w, 0)))
                cells += f"{weighted[name, w].mean():8.2f}"
        else:
            cells = f"{'':8s}" * len(WEIGHTS)
        print(f"{name:16s} {count:4d} {one_fit[name].mean():8.2f} {by_prior:10.2f} {error[name].mean():8.2f}{cells} "
              f"{mean['mpjpe'].mean():7.2f} {minutes:8.1f}")

    print("\npaired differences over the images (mean [95% interval], mm): Karcher, one fit")
    pairs = [("t100", "base (no SMC)")] + [(f"t{t}", "t100") for t in TEMPERATURES[1:]]
    pairs += [(f"n{t}", f"t{t}") for t in TEMPERATURES]
    for a, b in pairs:
        if a in error and b in error:
            print(f"  {a} - {b}: {interval(error[a] - error[b])}   {interval(one_fit[a] - one_fit[b])}")
    done = [name for name in RUNS if name in error]
    if len(done) == len(RUNS):
        best = min(done, key=lambda name: error[name].mean())
        w = min(WEIGHTS, key=lambda w: weighted[best, w].mean())
        print(f"\nrule 1: lowest Karcher {best} ({error[best].mean():.2f} mm); it goes to the 264 images with base")
        print(f"rule 2: weights of {best}: T_w = {w:g} ({weighted[best, w].mean():.2f} mm, "
              f"{interval(weighted[best, w] - error[best])} against the plain mean)")


if __name__ == "__main__":
    main()
