"""A validation set for mesh recovery from 3DPW (von Marcard et al. 2018): real images, the OpenPose detections that
come with the dataset, and the SMPL joints of its ground truth. Settings of the HMR priors are chosen on it, not on
EHF (the test). Only the sequence files are read; the images are not needed.

    python scripts/make_hmr_valid_3dpw.py --out ~/data/hmr_valid/3dpw_valid_330.pt

Rule (fixed before any run on it):
  - the sequences of 3DPW's validation split, every person in them, except outdoors_crosscountry_00: 11 sequences,
    15 tracks. That sequence's translation (trans, and so jointPositions) is the same in every frame, and its ground
    truth, placed by the best translation, misses the detections by 21.8 px (median over frames) against 6.5 to
    13.2 px in the other sequences: its ground truth is broken;
  - a frame of a track is eligible if its camera pose is valid (campose_valid) and at least 12 of the 18 OpenPose
    points are detected (confidence > 0) inside the image;
  - per track, --per-track (22) frames evenly spaced in time over the eligible frames: 330 images.
Keypoints: OpenPose COCO-18 (poses2d: x, y, confidence) put into BODY_25; MidHip is the mean of the hips with the
product of their confidences (as for ViTPose on EHF); the feet have confidence 0. Image size: twice the principal
point (1080 x 1920 or 1920 x 1080). Box: the box of the detected points, for the "theirs" start.
Ground truth: the 24 SMPL joints (jointPositions) turned into the camera frame (cam_poses); the metrics compare the
22 body joints with the skeleton joints of the fitted SMPL-X (hp.hmr.ehf.metrics_joints).

The sequence files are Python 2 pickles; they are read by an unpickler that admits only numpy arrays.
"""
import argparse
import pickle
from pathlib import Path

import numpy as np
import torch

SEQUENCES = "~/data/3dpw/sequenceFiles/validation"
EXCLUDE = {"outdoors_crosscountry_00"}  # constant translation, ground truth broken (see above)
# BODY_25 index <- COCO-18 index (OpenPose's COCO model): nose, neck, arms, hips, legs, eyes, ears; MidHip and feet
# are filled below
BODY25_FROM_COCO18 = [0, 1, 2, 3, 4, 5, 6, 7, None, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17,
                      None, None, None, None, None, None]
R_HIP, L_HIP = 8, 11  # COCO-18
NUMPY_ONLY = {("numpy.core.multiarray", "_reconstruct"), ("numpy", "ndarray"), ("numpy", "dtype"),
              ("numpy.core.multiarray", "scalar")}


class NumpyUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) not in NUMPY_ONLY:
            raise pickle.UnpicklingError(f"refused {module}.{name}")
        return super().find_class(module, name)


def read_sequence(path: Path) -> dict:
    with open(path, "rb") as f:
        return NumpyUnpickler(f, encoding="latin1").load()


def to_body25(coco: np.ndarray) -> np.ndarray:
    """[18, 3] (x, y, confidence) -> [25, 3]."""
    out = np.zeros((25, 3))
    for i, j in enumerate(BODY25_FROM_COCO18):
        if j is not None:
            out[i] = coco[j]
    out[8, :2] = (coco[R_HIP, :2] + coco[L_HIP, :2]) / 2
    out[8, 2] = coco[R_HIP, 2] * coco[L_HIP, 2]
    return out


def make(folder: Path, per_track: int, min_points: int = 12) -> dict:
    keypoints, joints, boxes, heights, widths, names, tracks = [], [], [], [], [], [], []
    for path in sorted(folder.glob("*.pkl")):
        if path.stem in EXCLUDE:
            continue
        seq = read_sequence(path)
        intr = np.asarray(seq["cam_intrinsics"], dtype=np.float64)
        width, height = 2 * intr[0, 2], 2 * intr[1, 2]
        for p in range(len(seq["poses"])):
            det = np.asarray(seq["poses2d"][p], dtype=np.float64).transpose(0, 2, 1)  # [T, 18, 3]
            valid = np.asarray(seq["campose_valid"][p]).astype(bool)
            inside = ((det[..., 0] >= 0) & (det[..., 0] < width) & (det[..., 1] >= 0) & (det[..., 1] < height)
                      & (det[..., 2] > 0)).sum(-1)
            eligible = np.where(valid & (inside >= min_points))[0]
            if len(eligible) < per_track:
                raise RuntimeError(f"{path.stem} person {p}: only {len(eligible)} eligible frames.")
            pick = eligible[np.round(np.linspace(0, len(eligible) - 1, per_track)).astype(int)]
            world = np.asarray(seq["jointPositions"][p], dtype=np.float64).reshape(-1, 24, 3)
            for t in pick:
                pose = np.asarray(seq["cam_poses"][t], dtype=np.float64)
                joints.append(world[t] @ pose[:3, :3].T + pose[:3, 3])
                kp = to_body25(det[t])
                keypoints.append(kp)
                seen = kp[kp[:, 2] > 0, :2]
                boxes.append([*seen.min(0), *seen.max(0)])
                heights.append(height), widths.append(width)
                names.append(f"{path.stem}_p{p}_f{int(seq['img_frame_ids'][t]):05d}")
            tracks.append(f"{path.stem}_p{p}")
    f32 = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32)
    return {"keypoints": f32(keypoints), "joints": f32(joints), "boxes": f32(boxes), "height": f32(heights),
            "width": f32(widths), "names": names, "tracks": tracks, "per_track": per_track,
            "min_points": min_points, "excluded": sorted(EXCLUDE),
            "source": str(folder)}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--sequences", default=SEQUENCES)
    parser.add_argument("--per-track", type=int, default=22)
    parser.add_argument("--out", default="~/data/hmr_valid/3dpw_valid_330.pt")
    args = parser.parse_args()
    out = Path(args.out).expanduser()
    if out.exists():
        raise FileExistsError(f"{out} exists; the validation set is fixed once made.")
    out.parent.mkdir(parents=True, exist_ok=True)
    data = make(Path(args.sequences).expanduser(), args.per_track)
    torch.save(data, out)
    kp, box = data["keypoints"], data["boxes"]
    print(f"written {out}: {len(kp)} images from {len(data['tracks'])} tracks; detected points per image "
          f"{float((kp[..., 2] > 0).sum(-1).float().mean()):.1f} of 25; box height {float((box[:, 3] - box[:, 1]).min()):.0f}"
          f" .. {float((box[:, 3] - box[:, 1]).max()):.0f} px; depth {float(data['joints'][:, 0, 2].min()):.2f} .. "
          f"{float(data['joints'][:, 0, 2].max()):.2f} m")


if __name__ == "__main__":
    main()
