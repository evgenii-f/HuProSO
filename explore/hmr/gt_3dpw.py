"""Ground-truth SMPL poses of the 3DPW validation set of scripts/make_hmr_valid_3dpw.py, for diagnostics that compare
joint rotations (explore/drift/hmr.py): per image the local rotations of the 21 body joints (SMPL joints 1
to 21, the order of SMPL-X's body_pose), the root orientation in the camera frame, and the SMPL shape and gender. The
images are found by their names, <sequence>_p<person>_f<frame>, in the sequence files.

    PYTHONPATH=src python explore/hmr/gt_3dpw.py [--out <file>]

Writes ~/data/hmr_valid/3dpw_valid_330_gt.pt, or the file --out (refuses to overwrite), and checks the rotations:
SMPL-X joints of the ground-truth pose (zero shape) against the ground-truth SMPL joints, PA-MPJPE per image. The two
skeletons and shapes differ, so this is small but not zero; a wrong rotation would show as an error of the size of a
fit's.
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import roma
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from make_hmr_valid_3dpw import read_sequence  # noqa: E402
from hp.hmr.body import SMPLX  # noqa: E402
from hp.hmr.ehf import procrustes  # noqa: E402

VALID = "~/data/hmr_valid/3dpw_valid_330.pt"
SEQUENCES = "~/data/3dpw/sequenceFiles/validation"
OUT = "~/data/hmr_valid/3dpw_valid_330_gt.pt"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=OUT, help="the file written")
    out = Path(parser.parse_args().out).expanduser()
    if out.exists():
        raise SystemExit(f"exists: {out}")
    valid = torch.load(Path(VALID).expanduser(), map_location="cpu", weights_only=True)
    cache, body_pose, root, betas, genders = {}, [], [], [], []
    for name in valid["names"]:
        stem, person, frame = re.match(r"^(.*)_p(\d+)_f(\d+)$", name).groups()
        if stem not in cache:
            cache[stem] = read_sequence(Path(SEQUENCES).expanduser() / f"{stem}.pkl")
        seq, p = cache[stem], int(person)
        t = int(np.where(np.asarray(seq["img_frame_ids"]) == int(frame))[0][0])
        pose = np.asarray(seq["poses"][p][t], dtype=np.float64)
        cam = np.asarray(seq["cam_poses"][t], dtype=np.float64)[:3, :3]
        world = roma.rotvec_to_rotmat(torch.as_tensor(pose[:3]))
        root.append(roma.rotmat_to_rotvec(torch.as_tensor(cam) @ world))
        body_pose.append(torch.as_tensor(pose[3:66]))
        betas.append(torch.as_tensor(np.asarray(seq["betas"][p], dtype=np.float64)[:10]))
        genders.append(str(seq["genders"][p]))
    gt = {"names": list(valid["names"]), "body_pose": torch.stack(body_pose).float(), "root": torch.stack(root).float(),
          "betas": torch.stack(betas).float(), "genders": genders}
    body = SMPLX(device="cpu")
    with torch.no_grad():
        n = len(gt["names"])
        _, skeleton, _ = body(gt["root"], gt["body_pose"], torch.zeros(n, 10), torch.zeros(n, 3))
    joints, target = skeleton[:, :22].double(), valid["joints"][:, :22].double()
    error = (procrustes(joints, target) - target).norm(dim=-1).mean(-1) * 1000
    print(f"{n} images; PA-MPJPE of the ground-truth pose in SMPL-X against the SMPL joints: median "
          f"{error.median():.1f} mm, 95th percentile {error.quantile(0.95):.1f}, max {error.max():.1f}")
    torch.save(gt, out)
    print("written", out)


if __name__ == "__main__":
    main()
