"""The temperature of the exploring noise on the 66 images of the 3DPW validation set (runs of
explore/hmr/anneal_temp.sh): the setting confirmed on the other 264 (camera free while refining, MidHip out, SMC with
32 explorers, 8 particles, seed 0) at temperatures 1, 0.7, 0.5, 0.3 and 0, next to the stored D-Flow and PoseD-Flow
rows (3 starts, MidHip in, camera fixed) on the same images.

    PYTHONPATH=src python explore/hmr/anneal_temp.py ~/data/experiments/hmr/valid3dpw/anneal_temp

The rule, fixed before the runs: the temperature with the lowest PA-MPJPE of the Karcher mean of its particles is
chosen; if it is not 1 and its Karcher mean is more than 1 mm below that of temperature 1, it runs on the other 264
images at seeds 0, 1 and 2 and counts if it is more than 1 mm below smc_s0..2 of explore/hmr/anneal_rest.sh at each
seed. One fit (a particle at random) and the particle chosen by -log p are shown, not judged. Validation only.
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

RUNS = ("t100", "t070", "t050", "t030", "t000")
MARGIN = 1.0  # mm


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("folder")
    folder = Path(parser.parse_args().folder).expanduser()
    body, full = SMPLX(device="cpu"), load_valid(VALID)
    runs = {name: torch.load(folder / f"{name}.pt", map_location="cpu", weights_only=True) for name in RUNS
            if (folder / f"{name}.pt").is_file()}
    images = next(iter(runs.values()))["images"]
    assert all(r["images"] == images for r in runs.values()), "other images"
    data = take(full, images)
    fits = {name: {key: r["fitted"][key].reshape(r["particles"], len(images), -1).float() for key in FIT}
            for name, r in runs.items()}
    for label, names in ROWS.items():
        row = load_row(STORED, names)
        fits[label] = {key: torch.as_tensor(row.fits[key])[:, images].float() for key in FIT}

    print(f"3DPW validation, {len(images)} images (every 5th); PA-MPJPE in mm\n")
    print(f"{'':16s} {'fits':>4s} {'one fit':>8s} {'by -log p':>10s} {'Karcher':>8s} {'MPJPE':>7s} "
          f"{'spread':>7s} {'minutes':>8s}")
    error, one_fit = {}, {}
    for name, fit in fits.items():
        count = len(fit["root"])
        single = np.stack([score(body, {key: fit[key][i] for key in FIT}, data)["pa_mpjpe"].double().numpy()
                           for i in range(count)])
        mean = score(body, mean_fit(fit), data)
        error[name], one_fit[name] = mean["pa_mpjpe"].double().numpy(), single.mean(0)
        by_prior, spread, minutes = float("nan"), float("nan"), float("nan")
        if name in runs:
            log_p = runs[name]["log_p"].double().numpy()
            by_prior = single[(-log_p).argmin(0), np.arange(len(images))].mean()
            spread = single.std(0).mean()  # mm, how far apart the particles of an image are in error
            minutes = runs[name]["minutes"]
        print(f"{name:16s} {count:4d} {one_fit[name].mean():8.2f} {by_prior:10.2f} {error[name].mean():8.2f} "
              f"{mean['mpjpe'].mean():7.2f} {spread:7.2f} {minutes:8.1f}")

    print("\npaired differences over the images against temperature 1 (mean [95% interval], mm): Karcher, one fit")
    for name in RUNS[1:]:
        if name in error and "t100" in error:
            print(f"  {name} - t100: {interval(error[name] - error['t100'])}   "
                  f"{interval(one_fit[name] - one_fit['t100'])}")
    done = [name for name in RUNS if name in error]
    if len(done) == len(RUNS):
        best = min(done, key=lambda name: error[name].mean())
        gain = error["t100"].mean() - error[best].mean()
        go = best != "t100" and gain > MARGIN
        print(f"\nrule: lowest Karcher {best} ({gain:+.2f} mm against t100): "
              f"{'goes to the 264 images' if go else 'stays at temperature 1'}")


if __name__ == "__main__":
    main()
