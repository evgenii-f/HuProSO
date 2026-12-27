"""The check on the other 264 images of the 3DPW validation set (runs of explore/hmr/anneal_rest.sh): base, nomidhip
(camera translation free while refining, MidHip out of the data term) and nomidhip with SMC (32 exploring particles,
8 refine), next to the stored D-Flow and PoseD-Flow rows (3 starts) on the same images.

    PYTHONPATH=src python explore/hmr/anneal_rest.py ~/data/experiments/hmr/valid3dpw/anneal_rest264

nomidhip was chosen on the 66 images (explore/hmr/anneal_free.py), which had been looked at many times; these 264
had not been looked at by the anneal. The rules, fixed before the runs:
    1. nomidhip is confirmed if, at seed 0, the PA-MPJPE of the Karcher mean of its particles is below that of base,
       the 95% interval of the paired difference over the images entirely below 0, and the PA-MPJPE of one fit (mean
       over particles and images) is not above that of base.
    2. SMC counts if, at each of seeds 0, 1 and 2, the PA-MPJPE of its Karcher mean is more than 1 mm below that of
       nomidhip at the same seed.
The D-Flow and PoseD-Flow rows are shown, not judged; they ran with MidHip and a fixed camera. Validation only.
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
from anneal_free import ROWS, depth, passes  # noqa: E402
from hp.hmr.body import SMPLX  # noqa: E402
from hp.hmr.ehf import load_valid, score  # noqa: E402
from hp.hmr.results import load_row  # noqa: E402

RUNS = ("base_s0", "nomidhip_s0", "nomidhip_s1", "nomidhip_s2", "smc_s0", "smc_s1", "smc_s2")
MARGIN = 1.0  # mm, rule 2


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("folder")
    folder = Path(parser.parse_args().folder).expanduser()
    body, full = SMPLX(device="cpu"), load_valid(VALID)
    runs = {name: torch.load(folder / f"{name}.pt", map_location="cpu", weights_only=True) for name in RUNS
            if (folder / f"{name}.pt").is_file()}
    images = runs["base_s0"]["images"]
    assert all(r["images"] == images for r in runs.values()), "other images"
    data = take(full, images)
    truth = data.joints[:, :22].double().numpy() * 1000
    fits = {name: {key: r["fitted"][key].reshape(r["particles"], len(images), -1).float() for key in FIT}
            for name, r in runs.items()}
    for label, names in ROWS.items():
        row = load_row(STORED, names)
        fits[label] = {key: torch.as_tensor(row.fits[key])[:, images].float() for key in FIT}

    print(f"3DPW validation, the other {len(images)} images; mm\n")
    print(f"{'':16s} {'fits':>4s} {'one fit':>8s} {'Karcher':>8s} {'MPJPE':>7s} {'|torso depth|':>14s} "
          f"{'minutes':>8s}")
    error, one_fit = {}, {}
    for name, fit in fits.items():
        count, joints, single = len(fit["root"]), [], []
        for i in range(count):
            one = {key: fit[key][i] for key in FIT}
            with torch.no_grad():
                found = body(one["root"], one["body_pose"], one["betas"], torch.zeros(len(images), 3))[1]
            joints.append(found[:, :22].double().numpy() * 1000)
            single.append(score(body, one, data)["pa_mpjpe"].double().numpy())
        mean = score(body, mean_fit(fit), data)
        torso = abs(depth(np.stack(joints), "torso") - depth(truth, "torso")).mean()
        error[name], one_fit[name] = mean["pa_mpjpe"].double().numpy(), np.stack(single).mean(0)
        minutes = runs[name]["minutes"] if name in runs else float("nan")
        print(f"{name:16s} {count:4d} {one_fit[name].mean():8.2f} {error[name].mean():8.2f} "
              f"{mean['mpjpe'].mean():7.2f} {torso:14.1f} {minutes:8.1f}")

    print("\npaired differences over the images (mean [95% interval], mm): Karcher mean, one fit")
    pairs = [("nomidhip_s0", "base_s0")] + [(f"smc_s{s}", f"nomidhip_s{s}") for s in range(3)]
    pairs += [(f"nomidhip_s{s}", label) for s in range(3) for label in ROWS]
    for a, b in pairs:
        if a in error and b in error:
            print(f"  {a} - {b}: {interval(error[a] - error[b])}   {interval(one_fit[a] - one_fit[b])}")
    if "nomidhip_s0" in error:
        verdict = passes(error["nomidhip_s0"], one_fit["nomidhip_s0"], error["base_s0"], one_fit["base_s0"])
        print(f"\nrule 1, nomidhip against base: {'confirmed' if verdict else 'not confirmed'}")
    gains = [error[f"nomidhip_s{s}"].mean() - error[f"smc_s{s}"].mean() for s in range(3)
             if f"smc_s{s}" in error and f"nomidhip_s{s}" in error]
    if len(gains) == 3:
        verdict = all(g > MARGIN for g in gains)
        listed = ", ".join(f"{g:.2f}" for g in gains)
        print(f"rule 2, SMC: gains {listed} mm: {'counts' if verdict else 'does not count'}")


if __name__ == "__main__":
    main()
