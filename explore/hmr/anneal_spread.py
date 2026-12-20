"""Bias and spread of the particles in the frozen-camera grid (runs of explore/hmr/anneal_temp.sh, MidHip in, and
anneal_free/base.pt without SMC), on the 66 images of the 3DPW validation set. For each run: the mean angle of a joint
of a particle to the Karcher mean of its 8, and the PA-MPJPE of the Karcher mean of K of its particles (K = 1, 2, 4,
8; 12 random subsets for 2 and 4), with E_K^2 = B^2 + S / K fitted by least squares over K: B is what averaging cannot
remove, S the spread around it. Under SMC the 8 particles descend from 32 explorers, so a subset is not a run with
fewer particles; B and S describe the particles we have, not a cheaper procedure. Validation only.

    PYTHONPATH=src python explore/hmr/anneal_spread.py ~/data/experiments/hmr/valid3dpw/anneal_temp_frozen
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import roma
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "explore" / "hmr")]

from anneal_ehf import FIT, mean_fit, take  # noqa: E402
from anneal_fit import STORED, VALID  # noqa: E402
from hp.hmr.body import SMPLX  # noqa: E402
from hp.hmr.ehf import load_valid, score  # noqa: E402

RUNS = ("t100", "t070", "t050", "t030", "t000")
SIZES, SUBSETS = (1, 2, 4, 8), 12


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("folder")
    folder = Path(parser.parse_args().folder).expanduser()
    load = lambda path: torch.load(path, map_location="cpu", weights_only=True)
    runs = {"base (no SMC)": load(STORED / "anneal_free" / "base.pt"), **{n: load(folder / f"{n}.pt") for n in RUNS}}
    images = runs["t100"]["images"]
    assert all(r["images"] == images for r in runs.values()), "other images"
    body, data = SMPLX(device="cpu"), take(load_valid(VALID), images)
    pa = lambda fit: score(body, fit, data)["pa_mpjpe"].double().numpy()
    rng = np.random.default_rng(0)
    print("3DPW validation, 66 images, camera frozen, MidHip in; PA-MPJPE of the Karcher mean of K particles (mm)\n"
          f"{'':15s} {'spread':>7s} {'K = 1':>7s} {'2':>7s} {'4':>7s} {'8':>7s} {'B':>7s} {'sqrt S':>7s}")
    for name, r in runs.items():
        k = r["particles"]
        fit = {key: r["fitted"][key].reshape(k, len(images), -1).float() for key in FIT}
        mean_pose = roma.rotvec_to_rotmat(mean_fit(fit)["body_pose"].reshape(len(images), 21, 3).double())
        poses = roma.rotvec_to_rotmat(fit["body_pose"].reshape(k, len(images), 21, 3).double())
        spread = np.degrees(float(roma.rotmat_geodesic_distance(poses, mean_pose[None]).mean()))
        curve = {1: np.mean([pa({key: fit[key][i] for key in FIT}).mean() for i in range(k)]),
                 k: pa(mean_fit(fit)).mean()}
        for size in SIZES[1:-1]:
            curve[size] = np.mean([pa(mean_fit({key: fit[key][rng.choice(k, size, replace=False)] for key in FIT}))
                                   .mean() for _ in range(SUBSETS)])
        sizes = np.array(SIZES, dtype=float)
        design = np.stack([np.ones(len(sizes)), 1 / sizes], 1)
        (b2, s2), *_ = np.linalg.lstsq(design, np.array([curve[s] for s in SIZES]) ** 2, rcond=None)
        print(f"{name:15s} {spread:6.1f}° " + " ".join(f"{curve[s]:7.2f}" for s in SIZES)
              + f" {np.sqrt(max(b2, 0)):7.2f} {np.sqrt(max(s2, 0)):7.2f}", flush=True)
    print("spread: mean angle of a joint of a particle to the Karcher mean of the 8 (degrees)")


if __name__ == "__main__":
    main()
