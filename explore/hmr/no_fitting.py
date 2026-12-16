"""EHF metrics of the two starting points without any fitting: the "theirs" initialisation and the CLIFF poses.

    PYTHONPATH=src python explore/hmr/no_fitting.py

Checks that initialisation, bend decision, keypoints and metrics match DPoser's pipeline: DPoser v2 Table 2 gives
108.57 mm PA-MPJPE for "from scratch, no fitting" and 56.62 mm for CLIFF. The CLIFF poses are the ones shipped in
PoseD-Flow's data zip (data/ehf/CLIFF/smpl_poses_cliff.npz), which need not be DPoser's.
"""
from pathlib import Path

import numpy as np
import torch

from hp.hmr.body import SMPLX
from hp.hmr.ehf import initial, load_ehf, metrics

KEYPOINTS = "~/data/ehf/posedflow_zip/data/ehf/EHF_keypoints/vitpose_keypoints/predictions"
CLIFF = "~/data/ehf/posedflow_zip/data/ehf/CLIFF/smpl_poses_cliff.npz"
DPOSER_DATA = "~/data/ehf/dposer_data"


def summary(values: dict) -> dict:
    return {k: round(float(v.mean()), 2) for k, v in values.items()}


def main():
    ehf = load_ehf(KEYPOINTS, "~/data/ehf/EHF")
    body = SMPLX()
    start = initial(ehf, body, "theirs", f"{DPOSER_DATA}/smpl_mean_params.npz", f"{DPOSER_DATA}/bend_pose.npz")
    fitted = {"root": start["root"], "body_pose": start["body_pose"], "betas": start["betas"]}
    print("from scratch, no fitting:", summary(metrics(body, fitted, ehf.vertices)))

    cliff = np.load(Path(CLIFF).expanduser(), allow_pickle=False)
    index = {str(n).split("/")[-1].split("_")[0]: i for i, n in enumerate(cliff["imgname"])}
    rows = [index[n] for n in ehf.names]
    pose = torch.as_tensor(cliff["pose"][rows], dtype=torch.float32)
    shape = torch.as_tensor(cliff["shape"][rows], dtype=torch.float32)
    fitted = {"root": pose[:, :3], "body_pose": pose[:, 3:66], "betas": shape}
    print("CLIFF, no fitting:", summary(metrics(body, fitted, ehf.vertices)))


if __name__ == "__main__":
    main()
