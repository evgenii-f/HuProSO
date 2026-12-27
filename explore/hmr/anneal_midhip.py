"""Where the detected MidHip lies and where the fits put theirs, on the 66 images of the 3DPW validation set: the
detected MidHip (the mean of the two detected hips) against the one of the ground-truth body (anneal_fit.py --clean),
and for each fit the share of the way from the true MidHip to the detected one that its own MidHip goes in the image
(0: on the true one, 1: on the detection, below 0: the other way). Runs: anneal_free_mac/{base,transl,nomidhip}.pt
(camera frozen; camera free while refining; camera free and MidHip out of the data term) and the stored D-Flow and
PoseD-Flow rows (3 starts, camera frozen, MidHip in). Validation only.

    PYTHONPATH=src python explore/hmr/anneal_midhip.py
"""
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "explore" / "hmr")]

from anneal_ehf import take  # noqa: E402
from anneal_fit import STORED, VALID, clean_keypoints  # noqa: E402
from anneal_free import ROWS  # noqa: E402
from hp.hmr.body import SMPLX  # noqa: E402
from hp.hmr.camera import focal_length, project  # noqa: E402
from hp.hmr.ehf import load_valid  # noqa: E402
from hp.hmr.results import load_row  # noqa: E402

MIDHIP, KNEES = 8, [10, 13]  # BODY_25
FOLDER = STORED / "anneal_free_mac"


def main():
    body, full = SMPLX(device="cpu"), load_valid(VALID)
    load = lambda name: torch.load(FOLDER / f"{name}.pt", map_location="cpu", weights_only=True)
    runs = {name: load(name) for name in ("base", "transl", "nomidhip")}
    images = runs["base"]["images"]
    data, true = take(full, images), take(clean_keypoints(full, body), images)
    seen, clean = data.keypoints, true.keypoints
    height = clean[:, :15, 1].max(1).values - clean[:, :15, 1].min(1).values
    offset = seen[:, MIDHIP, :2] - clean[:, MIDHIP, :2]
    print("3DPW validation, 66 images\n"
          f"detected minus true MidHip (px, median): x {float(offset[:, 0].median()):+.1f}, y "
          f"{float(offset[:, 1].median()):+.1f} (image y down), {float((offset[:, 1] / height).median()):.3f} of the "
          f"body's image height; confidence {float(seen[:, MIDHIP, 2].median()):.2f} against "
          f"{float(seen[:, KNEES, 2].median()):.2f} for the knees\n")
    gt = full.joints[images, :22].double() * 1000
    focal, centre = focal_length(data.height, data.width), torch.stack([data.width, data.height], -1) / 2
    print(f"{'':18s} {'share of the way':>16s} {'pelvis-knee / true':>18s} {'thigh depth':>11s} {'px to detections':>16s}")

    def line(name, fits):
        points, joints = [], []
        for i in range(len(fits["root"])):
            q = lambda key: torch.as_tensor(fits[key])[i].float()
            with torch.no_grad():
                _, j, op = body(q("root"), q("body_pose"), q("betas"), torch.zeros(len(images), 3))
            joints.append(j[:, :22].double() * 1000)
            points.append(project(op + q("transl")[:, None], focal, centre))
        p, j = torch.stack(points), torch.stack(joints)
        share = (p[..., MIDHIP, 1] - clean[None, :, MIDHIP, 1]) / (seen[None, :, MIDHIP, 1] - clean[None, :, MIDHIP, 1])
        length = (p[..., KNEES, 1].mean(-1) - p[..., MIDHIP, 1]) / (clean[:, KNEES, 1].mean(1) - clean[:, MIDHIP, 1])
        thigh = (j[..., [4, 5], 2] - j[..., [1, 2], 2] - (gt[:, [4, 5], 2] - gt[:, [1, 2], 2])).mean()
        used = seen[None, :, :15, 2] > 0
        px = ((p[..., :15, :] - seen[None, :, :15, :2]).norm(dim=-1) * used).sum(-1) / used.sum(-1)
        print(f"{name:18s} {float(share.median()):+16.2f} {float(length.median()):18.2f} {float(thigh):+8.0f} mm "
              f"{float(px.median()):16.1f}")

    for name, r in runs.items():
        k = r["particles"]
        line(f"anneal {name}", {key: r["fitted"][key].reshape(k, len(images), -1)
                                for key in ("root", "body_pose", "betas", "transl")})
    for label, names in ROWS.items():
        row = load_row(STORED, names)
        line(label, {key: torch.as_tensor(row.fits[key])[:, images] for key in ("root", "body_pose", "betas", "transl")})
    print("\nshare of the way, pelvis-knee / true: medians over particles and images; thigh depth: signed error of the "
          "knee-minus-hip depth, mean; px to detections: median of the mean distance to the 15 body keypoints")


if __name__ == "__main__":
    main()
