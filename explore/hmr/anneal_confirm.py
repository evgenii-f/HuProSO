"""The confirmation on the other 264 images of the 3DPW validation set of the run chosen on the 66 with the camera
frozen (explore/hmr/anneal_temp.py: n050, SMC with 32 explorers, temperature 0.5, MidHip out), against base (no SMC,
temperature 1, MidHip in) at seeds 0, 1 and 2 (runs of explore/hmr/anneal_rest.sh, queues c and d; base_s0 from
queue a), next to the stored D-Flow and PoseD-Flow rows (3 starts, camera frozen, MidHip in) on the same images.

    PYTHONPATH=src python explore/hmr/anneal_confirm.py ~/data/experiments/hmr/valid3dpw/anneal_rest264

The rules, fixed in explore/hmr/anneal_temp.py before the grid ran (1b added before these runs, at the user's
request, since one particle is what the anneal gives without averaging):
    1. n050 counts if its Karcher mean is more than 1 mm below that of base at each seed.
    1b. n050 counts for one particle if the PA-MPJPE of one particle (mean over its particles) is more than 1 mm below
       that of base at each seed.
    2. The weights softmax(log p / 10) (T_w chosen on the 66) count if the weighted mean of n050 is below the plain
       one at each seed and the 95% interval of the paired difference (mean over the seeds per image) lies below 0.
       On the 66 the chosen weights were not below the plain mean (+0.06 mm); the rule is applied as written.
The particle chosen by -log p is shown, not judged. Validation only.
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

SEEDS = (0, 1, 2)
CHOSEN, WEIGHT = "n050", 10.0
MARGIN = 1.0  # mm, rule 1


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("folder")
    folder = Path(parser.parse_args().folder).expanduser()
    body, full = SMPLX(device="cpu"), load_valid(VALID)
    names = [f"{s}_s{seed}" for s in ("base", CHOSEN) for seed in SEEDS]
    runs = {n: torch.load(folder / f"{n}.pt", map_location="cpu", weights_only=True) for n in names
            if (folder / f"{n}.pt").is_file()}
    images = next(iter(runs.values()))["images"]
    assert all(r["images"] == images for r in runs.values()), "other images"
    for n, r in runs.items():
        assert not r["settings"].get("free_transl", False), f"{n}: camera free"
    data = take(full, images)
    pa = lambda fit: score(body, fit, data)["pa_mpjpe"].double().numpy()

    print(f"3DPW validation, the other {len(images)} images, camera frozen; PA-MPJPE in mm\n")
    print(f"{'':16s} {'fits':>4s} {'one fit':>8s} {'by -log p':>10s} {'Karcher':>8s} {'w ' + format(WEIGHT, 'g'):>8s} "
          f"{'MPJPE':>7s} {'minutes':>8s}")
    plain, weighted, one = {}, {}, {}
    for n, r in runs.items():
        fit = {key: r["fitted"][key].reshape(r["particles"], len(images), -1).float() for key in FIT}
        single = np.stack([pa({key: fit[key][i] for key in FIT}) for i in range(len(fit["root"]))])
        log_p = r["log_p"].double()
        mean = score(body, mean_fit(fit), data)
        plain[n], one[n] = mean["pa_mpjpe"].double().numpy(), single.mean(0)
        weighted[n] = pa(mean_fit(fit, torch.softmax(log_p / WEIGHT, 0)))
        by_prior = single[(-log_p.numpy()).argmin(0), np.arange(len(images))].mean()
        print(f"{n:16s} {len(single):4d} {single.mean():8.2f} {by_prior:10.2f} {plain[n].mean():8.2f} "
              f"{weighted[n].mean():8.2f} {mean['mpjpe'].mean():7.2f} {r['minutes']:8.1f}")
    for label, row_names in ROWS.items():
        row = load_row(STORED, row_names)
        fit = {key: torch.as_tensor(row.fits[key])[:, images].float() for key in FIT}
        single = np.stack([pa({key: fit[key][i] for key in FIT}) for i in range(len(fit["root"]))])
        plain[label] = pa(mean_fit(fit))
        print(f"{label:16s} {len(single):4d} {single.mean(0).mean():8.2f} {'':>10s} {plain[label].mean():8.2f}")

    done = [seed for seed in SEEDS if f"base_s{seed}" in plain and f"{CHOSEN}_s{seed}" in plain]
    print("\npaired differences over the images (mean [95% interval], mm)")
    for seed in done:
        a, b = f"{CHOSEN}_s{seed}", f"base_s{seed}"
        print(f"  {a} - {b}, Karcher: {interval(plain[a] - plain[b])}, one particle: {interval(one[a] - one[b])};"
              f"   weighted - plain of {a}: {interval(weighted[a] - plain[a])}")
        for label in ROWS:
            print(f"    {a} - {label}: plain {interval(plain[a] - plain[label])}, weighted "
                  f"{interval(weighted[a] - plain[label])}")
    if len(done) == len(SEEDS):
        gains = [plain[f"base_s{s}"].mean() - plain[f"{CHOSEN}_s{s}"].mean() for s in SEEDS]
        verdict = all(g > MARGIN for g in gains)
        print(f"\nrule 1, {CHOSEN} against base: gains {', '.join(f'{g:.2f}' for g in gains)} mm: "
              f"{'counts' if verdict else 'does not count'}")
        gains = [one[f"base_s{s}"].mean() - one[f"{CHOSEN}_s{s}"].mean() for s in SEEDS]
        verdict = all(g > MARGIN for g in gains)
        print(f"rule 1b, {CHOSEN} against base, one particle: gains {', '.join(f'{g:.2f}' for g in gains)} mm: "
              f"{'counts' if verdict else 'does not count'}")
        diff = np.mean([weighted[f"{CHOSEN}_s{s}"] - plain[f"{CHOSEN}_s{s}"] for s in SEEDS], 0)
        below = all(weighted[f"{CHOSEN}_s{s}"].mean() < plain[f"{CHOSEN}_s{s}"].mean() for s in SEEDS)
        draws = np.random.default_rng(0).integers(0, len(diff), (10000, len(diff)))
        high = np.percentile(diff[draws].mean(1), 97.5)
        print(f"rule 2, weights exp(log p / {WEIGHT:g}): {interval(diff)}: "
              f"{'counts' if below and high < 0 else 'does not count'}")


if __name__ == "__main__":
    main()
