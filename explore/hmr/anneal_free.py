"""Does the body lean because the root joins the fit too late, or because the camera is fixed? The table of the three
runs of explore/hmr/anneal_free.sh (base; joint: root and shape move while exploring too; transl: the camera
translation moves while refining) on 66 images of the 3DPW validation set, next to the stored rows on the same images;
and of the fourth, all (root, shape and camera move from the first step on), added after the table of the three;
and of two variants of transl against its fit to the keypoints' error: nomidhip (MidHip out of the data term) and
sample (the data step draws from its Laplace approximation).

    PYTHONPATH=src python explore/hmr/anneal_free.py ~/data/experiments/hmr/valid3dpw/anneal_free
    PYTHONPATH=src python explore/hmr/anneal_free.py ~/data/experiments/hmr/valid3dpw/anneal_free_mac  # base and all

A folder holds runs of one machine: the random numbers of a CPU and a GPU differ, and the comparisons are paired.

The depth error of a segment is that of the vector between its two joints along the camera axis, predicted minus true
(signed, and its absolute value), averaged over both sides, the particles and the images.

The rule of joint and transl, fixed before the runs: a setting passes if
    the absolute depth error of the torso (pelvis to shoulders) is below that of base, the 95% bootstrap interval of the
    paired difference over the images entirely below 0, and
    the PA-MPJPE of the Karcher mean of its particles (mean over the images) is not above that of base.
If both pass, the one with the lower PA-MPJPE; if none, this is not the cause. The shins are shown, not judged.
Neither passed: transl had a lower PA-MPJPE of the Karcher mean but a larger torso error and worse single fits.

The rule of all, fixed before its run but after that table, so a pass has to be confirmed on the other 264 images: the
PA-MPJPE of the Karcher mean is below that of base, the interval entirely below 0, and the PA-MPJPE of one fit (mean
over the particles and images) is not above that of base. The torso error is shown, not judged.

The rule of nomidhip and sample, fixed before their runs (on the Mac, against its base): the same as that of all.
If both pass, the one with the lower PA-MPJPE of the Karcher mean, then checked on the other 264 images. sample is
expected to raise the median data term L / (2 sigma_y^2) from 0.6 (transl) towards the 8.9 of the true bodies; if it
does not, the draw does not work as intended.
Validation only.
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
from hp.hmr.body import SMPLX  # noqa: E402
from hp.hmr.ehf import load_valid, score  # noqa: E402
from hp.hmr.results import load_row  # noqa: E402

SETTINGS = ("base", "joint", "transl", "all", "nomidhip", "sample")
ROWS = {"fact_RDW D-Flow": ["v3_rsgm_rdw_s10_dflow", "v3_rsgm_rdw_s10_dflow_s12"],
        "PoseD-Flow": ["v3_posedflow", "v3_posedflow_s12"]}  # seeds 0-2
SEGMENTS = {"torso": ((0, 16), (0, 17)), "upper arm": ((16, 18), (17, 19)), "forearm": ((18, 20), (19, 21)),
            "thigh": ((1, 4), (2, 5)), "shin": ((4, 7), (5, 8))}  # SMPL joints, left and right


def depth(joints: np.ndarray, segment: str) -> np.ndarray:
    """[..., 2] the depth of the segment (its end minus its start along the camera axis), left and right."""
    return np.stack([joints[..., end, 2] - joints[..., start, 2] for start, end in SEGMENTS[segment]], -1)


def passes(judged: np.ndarray, other: np.ndarray, base_judged: np.ndarray, base_other: np.ndarray) -> bool:
    """judged below base with the whole interval, other not above base; all [N], one value per image."""
    difference = judged - base_judged
    draws = np.random.default_rng(0).integers(0, len(difference), (10000, len(difference)))
    return bool(np.percentile(difference[draws].mean(1), 97.5) < 0 and other.mean() <= base_other.mean())


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("folder")
    folder = Path(parser.parse_args().folder).expanduser()
    body, full = SMPLX(device="cpu"), load_valid(VALID)
    runs = {name: torch.load(folder / f"{name}.pt", map_location="cpu", weights_only=True) for name in SETTINGS
            if (folder / f"{name}.pt").is_file()}
    images = runs["base"]["images"]
    assert all(r["images"] == images and r["seed"] == runs["base"]["seed"] for r in runs.values()), "other images"
    data = take(full, images)
    truth = data.joints[:, :22].double().numpy() * 1000

    fits = {name: {key: r["fitted"][key].reshape(r["particles"], len(images), -1).float() for key in FIT}
            for name, r in runs.items()}
    for label, names in ROWS.items():
        row = load_row(STORED, names)
        fits[label] = {key: torch.as_tensor(row.fits[key])[:, images].float() for key in FIT}

    print(f"3DPW validation, {len(images)} images; PA-MPJPE, MPJPE and depth errors (signed / absolute) in mm\n")
    print(f"{'':16s} {'fits':>4s} {'one fit':>8s} {'Karcher':>8s} {'MPJPE':>7s}"
          + "".join(f" {name:>13s}" for name in SEGMENTS))
    torso, error, shin, one_fit = {}, {}, {}, {}
    for name, fit in fits.items():
        count = len(fit["root"])
        joints, single = [], []
        for i in range(count):
            one = {key: fit[key][i] for key in FIT}
            with torch.no_grad():
                found = body(one["root"], one["body_pose"], one["betas"], torch.zeros(len(images), 3))[1]
            joints.append(found[:, :22].double().numpy() * 1000)
            single.append(score(body, one, data)["pa_mpjpe"].double().numpy())
        mean = score(body, mean_fit(fit), data)
        off = {key: depth(np.stack(joints), key) - depth(truth, key) for key in SEGMENTS}
        torso[name], shin[name] = (abs(off[key]).mean((0, 2)) for key in ("torso", "shin"))
        error[name], one_fit[name] = mean["pa_mpjpe"].double().numpy(), np.stack(single).mean(0)
        print(f"{name:16s} {count:4d} {np.mean(single):8.2f} {error[name].mean():8.2f} {mean['mpjpe'].mean():7.2f}"
              + "".join(f" {v.mean():6.0f} /{abs(v).mean():5.0f}" for v in off.values()))
    print("\npaired differences over the images, minus base (mean [95% interval], mm)")
    print(f"{'':16s} {'|torso depth error|':>26s} {'PA-MPJPE, Karcher mean':>26s} {'|shin depth error|':>26s} "
          f"{'PA-MPJPE, one fit':>26s}")
    for name in list(fits)[1:]:
        print(f"{name:16s}" + "".join(f" {interval(v[name] - v['base']):>26s}" for v in (torso, error, shin, one_fit)))
    passed = [name for name in ("joint", "transl")
              if name in runs and passes(torso[name], error[name], torso["base"], error["base"])]
    best = min(passed, key=lambda name: error[name].mean()) if passed else "none"
    if "joint" in runs and "transl" in runs:
        print(f"\nrule of joint and transl: passed {', '.join(passed) or 'none'}; chosen {best}")
    for name in ("all", "nomidhip", "sample"):
        if name in runs:
            verdict = passes(error[name], one_fit[name], error["base"], one_fit["base"])
            term = np.median(runs[name]["loss"].numpy()) / (2 * runs[name]["settings"]["sigma_y"] ** 2)
            print(f"rule of {name}: {'passes' if verdict else 'fails'} (median data term {term:.1f})")


if __name__ == "__main__":
    main()
