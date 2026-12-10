"""Pictures of mesh recovery on EHF (scripts/evaluate_hmr.py), read from its result files: nothing is refitted. A case
is one image and a few fits (a row and a seed each: several methods, or the starts of one method); for it, the
photograph with the keypoints, and per fit its mesh laid over the photograph (through the camera of the fitting) and
its mesh aligned to the ground truth as PA-MPVPE aligns it (similarity Procrustes on the vertices), seen from the front
and from the side, the vertices coloured by their error and the ground truth as a blue ghost. The side view shows
what the photograph cannot: how far forward or back a limb is.

    from hp.hmr.body import SMPLX
    from hp.hmr.ehf import load_ehf
    from hp.hmr.results import load_row
    body, ehf = SMPLX(), load_ehf(KEYPOINTS, "~/data/ehf/EHF")
    row = load_row("~/data/experiments/hmr", ["posedflow", "posedflow_s3_8"])
    case = hmr_case(ehf, body, [("PoseD-Flow, seed 0", row, 0)], image=37, images_dir="~/data/ehf/EHF")
    fig = hmr_figure(case, render_case(case, body))
"""
import textwrap
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import roma
import torch

from hp.hmr.ehf import EHF, EHF_ROTATION, procrustes
from hp.visualization.denoising_figure import GT_COLOR, error_colors

MAX_ERROR = 150.0  # mm: the top of the colour scale of the vertex errors
VIEWS = {"front": 0, "side": 90}  # azimuths (deg) of the aligned meshes
# the limbs of OpenPose BODY_25 for the keypoint picture
LIMBS = [(1, 8), (1, 2), (2, 3), (3, 4), (1, 5), (5, 6), (6, 7), (8, 9), (9, 10), (10, 11), (8, 12), (12, 13), (13, 14),
         (1, 0), (0, 15), (15, 17), (0, 16), (16, 18), (11, 24), (11, 22), (22, 23), (14, 21), (14, 19), (19, 20)]


def load_photo(images_dir, name: str) -> np.ndarray:
    from PIL import Image

    with Image.open(Path(images_dir).expanduser() / f"{name}_img.jpg") as image:
        return np.asarray(image.convert("RGB"))


def fit_of(row, seed: int, image: int) -> Dict[str, torch.Tensor]:
    """The fit [1, ...] of one seed of a row (hp.hmr.results.Row) on one image."""
    s = row.seed_index(seed)
    return {k: v[s, image:image + 1] for k, v in row.fits.items()}


def to_view(points: np.ndarray) -> np.ndarray:
    """Camera frame (y down, z forward, the body facing -z) to the frame of pv_render (y up, the body facing +z)."""
    return points * np.array([1.0, -1.0, -1.0])


def hmr_case(ehf: EHF, body, entries: Sequence[Tuple[str, object, int]], image: int, images_dir,
             rotation=EHF_ROTATION) -> Dict:
    """One image: the photograph, keypoints [25, 3], focal, ground truth vertices (camera frame, no translation) and
    per entry (title, row, seed): its vertices in the camera frame, its vertices aligned to the ground truth, the
    error of every aligned vertex (mm) and the metrics and reprojection of the row on this image."""
    name = ehf.names[image]
    rot = roma.rotvec_to_rotmat(torch.tensor(rotation, dtype=torch.float32))
    gt = ehf.vertices[image] @ rot.T
    fits = []
    for title, row, seed in entries:
        if row.images != list(ehf.names):
            raise ValueError(f"{row.label}: other images than the EHF set.")
        fit = fit_of(row, seed, image)
        with torch.no_grad():
            vertices, _, _ = body(fit["root"], fit["body_pose"], fit["betas"], fit["transl"])
        vertices = vertices[0].double()
        aligned = procrustes(vertices[None], gt[None].double())[0]
        s = row.seed_index(seed)
        fits.append({"title": title, "seed": seed, "camera": vertices.numpy(), "aligned": aligned.numpy(),
                     "errors": ((aligned - gt.double()).norm(dim=-1) * 1000).numpy(),
                     "metrics": {k: float(v[s, image]) for k, v in row.metrics.items()},
                     "reprojection": float(row.reprojection[s, image])})
    height, width = float(ehf.height[image]), float(ehf.width[image])
    return {"image": image, "name": name, "photo": load_photo(images_dir, name), "keypoints": ehf.keypoints[image].numpy(),
            "focal": float(np.hypot(height, width)), "gt": gt.double().numpy(), "fits": fits}


def photo_box(case: Dict, margin: float = 0.12) -> Tuple[int, int, int, int]:
    """(x0, y0, x1, y1) of the crop of the photograph: the keypoints and every projected mesh, with a margin."""
    h, w = case["photo"].shape[:2]
    kp = case["keypoints"]
    points = [kp[kp[:, 2] > 0, :2]]
    for fit in case["fits"]:
        v = fit["camera"]
        points.append(case["focal"] * v[:, :2] / v[:, 2:3] + np.array([w / 2, h / 2]))
    p = np.concatenate(points)
    lo, hi = p.min(0), p.max(0)
    pad = margin * (hi - lo).max()
    side = (hi - lo).max() + 2 * pad
    c = (hi + lo) / 2
    x0, y0 = int(max(c[0] - side * 0.75 / 2, 0)), int(max(c[1] - side / 2, 0))  # 3:4 crops
    x1, y1 = int(min(c[0] + side * 0.75 / 2, w)), int(min(c[1] + side / 2, h))
    return x0, y0, x1, y1


def render_case(case: Dict, body, views: Dict[str, float] = VIEWS, size=(240, 340), top: float = MAX_ERROR,
                opacity: float = 0.75, scale: float = 0.5) -> Dict:
    """Images of a case: "photo" (the crop of the photograph), "box", and per fit "overlay" (its mesh over the
    crop, `opacity`) and one image per view of its aligned mesh coloured by its error (up to `top` mm) with the ground
    truth as a ghost; "gt" per view (blue). All meshes of a view are framed alike. scale: of the photograph for the
    rendering of the overlays (speed)."""
    from PIL import Image

    from hp.visualization.pv_render import render_camera, render_overlay

    faces = body.model.f.detach().cpu().numpy()
    photo = case["photo"]
    h, w = photo.shape[:2]
    x0, y0, x1, y1 = photo_box(case)
    small = np.asarray(Image.fromarray(photo).resize((int(w * scale), int(h * scale))), dtype=np.float64)
    out = {"photo": photo[y0:y1, x0:x1], "box": (x0, y0, x1, y1), "views": list(views), "fits": [], "gt": {}}
    gt = to_view(case["gt"])
    every = np.concatenate([gt] + [to_view(f["aligned"]) for f in case["fits"]])
    frame = dict(center=(every.max(0) + every.min(0)) / 2, radius=np.linalg.norm(every.max(0) - every.min(0)) / 2 * 1.05)
    common = dict(width=size[0], height=size[1], **frame)
    gt_colors = np.tile(GT_COLOR, (len(gt), 1))
    for view, azimuth in views.items():
        out["gt"][view] = render_overlay(gt, faces, colors=gt_colors, azimuths_deg=(azimuth,), **common)[0]
    for fit in case["fits"]:
        rgba = render_camera(fit["camera"], faces, int(w * scale), int(h * scale), case["focal"] * scale,
                             center=(w * scale / 2, h * scale / 2)).astype(np.float64)
        alpha = opacity * rgba[..., 3:] / 255
        laid = (small * (1 - alpha) + rgba[..., :3] * alpha).astype(np.uint8)
        laid = np.asarray(Image.fromarray(laid).resize((w, h)))[y0:y1, x0:x1]
        colors = error_colors(fit["errors"], top=top)
        meshes = np.stack([gt, to_view(fit["aligned"])])
        pictures = {view: render_overlay(meshes, faces, opacities=[0.25, 1.0], colors=np.stack([gt_colors, colors]),
                                         azimuths_deg=(azimuth,), **common)[0] for view, azimuth in views.items()}
        out["fits"].append({"overlay": laid, **pictures})
    return out


def fit_label(fit: Dict, names: Optional[Dict[str, str]] = None, width: int = 22) -> str:
    title = (names or {}).get(fit["title"], fit["title"])
    m = fit["metrics"]
    numbers = f"PA-MPJPE {m['pa_mpjpe']:.1f}" + (f"\nPA-MPVPE {m['pa_mpvpe']:.1f}" if "pa_mpvpe" in m else "")
    return f"{textwrap.fill(title, width)}\n{numbers} mm\nreprojection {fit['reprojection']:.0f}"


def hmr_figure(case: Dict, images: Dict, names: Optional[Dict[str, str]] = None, panel_width: float = 1.7,
               keypoints: bool = True, top: float = MAX_ERROR, title: Optional[str] = None):
    """A matplotlib figure: a column for the input (the photograph with the keypoints, the ground truth) and one per
    fit; a line for the photograph (the fit laid over it) and one per view of the aligned meshes; the colour bar of
    the vertex errors."""
    import matplotlib.pyplot as plt
    from matplotlib import cm, colors

    from hp.visualization.completion_figure import crop

    views = images["views"]
    meshes = crop(np.stack([[images["gt"][v] for v in views]] + [[f[v] for v in views] for f in images["fits"]]))
    photo = images["photo"]
    n_cols = 1 + len(images["fits"])
    photo_h = panel_width * photo.shape[0] / photo.shape[1]
    mesh_h = panel_width * meshes.shape[-3] / meshes.shape[-2]
    heights = [photo_h] + [mesh_h] * len(views)
    head = 1.0
    total_w, total_h = panel_width * n_cols + 1.2, sum(heights) + head + 0.2
    with plt.style.context("default"), plt.rc_context({"figure.facecolor": "white", "savefig.facecolor": "white",
                                                       "text.color": "black"}):
        fig = plt.figure(figsize=(total_w, total_h))
        grid = fig.add_gridspec(len(heights), n_cols + 1, height_ratios=heights,
                                width_ratios=[panel_width] * n_cols + [0.1], left=0.02, right=1 - 0.75 / total_w,
                                top=1 - head / total_h, bottom=0.2 / total_h, hspace=0.04, wspace=0.04)
        for c in range(n_cols):
            ax = fig.add_subplot(grid[0, c])
            if c == 0:
                ax.imshow(photo)
                if keypoints:
                    x0, y0 = images["box"][:2]
                    kp = case["keypoints"]
                    for a, b in LIMBS:
                        if kp[a, 2] > 0 and kp[b, 2] > 0:
                            ax.plot(kp[[a, b], 0] - x0, kp[[a, b], 1] - y0, color="#ff5a1f", lw=1)
                    seen = kp[:, 2] > 0
                    ax.scatter(kp[seen, 0] - x0, kp[seen, 1] - y0, s=4, color="#ffd400", zorder=3)
                ax.set_title(f"image {case['name']}\nkeypoints\n\n", fontsize=8)
            else:
                fit = case["fits"][c - 1]
                ax.imshow(images["fits"][c - 1]["overlay"])
                ax.set_title(fit_label(fit, names), fontsize=7)
            ax.axis("off")
            for r, view in enumerate(views):
                ax = fig.add_subplot(grid[1 + r, c])
                ax.imshow(meshes[c, r])
                ax.axis("off")
                if c == 0:
                    ax.text(0.02, 0.98, f"ground truth\n{view}", transform=ax.transAxes, va="top", fontsize=7,
                            color="0.3")
        bar = fig.add_subplot(grid[1:, n_cols])
        fig.colorbar(cm.ScalarMappable(norm=colors.Normalize(0, top),
                                       cmap=colors.ListedColormap(error_colors(np.linspace(0, top, 256), top=top))),
                     cax=bar, label="vertex error after alignment (mm)")
        if title:
            fig.suptitle(title, fontsize=9, y=1 - 0.08 / total_h)
    return fig
