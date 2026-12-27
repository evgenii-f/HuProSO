"""The camera of the fitting: perspective, identity rotation, focal sqrt(W^2 + H^2) (CLIFF's estimate, about 55
degrees of field of view), the principal point at the image centre; the body is moved by the translation tau.
"""
import torch

FIXED_BOX = (400.0, 100.0, 1000.0, 1200.0)  # DPoser's and PoseD-Flow's box of every EHF image (min x, min y, max x, max y)
CROP_ASPECT = 256 / 192  # height / width of the CLIFF crop
CROP_CAMERA = (0.9, 0.0, 0.0)  # their weak-perspective camera (s, tx, ty) in the crop


def focal_length(height: torch.Tensor, width: torch.Tensor) -> torch.Tensor:
    return torch.sqrt(height ** 2 + width ** 2)


def project(points: torch.Tensor, focal: torch.Tensor, center: torch.Tensor) -> torch.Tensor:
    """Pixels [B, N, 2] of camera-frame points [B, N, 3]: f (x / z, y / z) + c."""
    return focal[:, None, None] * points[..., :2] / points[..., 2:3] + center[:, None]


def box_center_scale(box, rescale: float = 1.1) -> tuple:
    """Center [2] and scale (side / 200) of the crop of a box (min x, min y, max x, max y), their bbox_from_detector."""
    x0, y0, x1, y1 = box
    center = torch.tensor([(x0 + x1) / 2, (y0 + y1) / 2])
    side = max((x1 - x0) * CROP_ASPECT, y1 - y0)
    return center, side / 200.0 * rescale


def crop_to_full(crop: torch.Tensor, center: torch.Tensor, scale: torch.Tensor, height: torch.Tensor,
                 width: torch.Tensor, focal: torch.Tensor) -> torch.Tensor:
    """CLIFF's cam_crop2full: the translation [B, 3] of the full-image camera from a weak-perspective camera
    (s, tx, ty) [B, 3] of the crop with center [B, 2] and scale [B]."""
    bs = scale * 200 * crop[:, 0] + 1e-9
    tz = 2 * focal / bs
    tx = 2 * (center[:, 0] - width / 2) / bs + crop[:, 1]
    ty = 2 * (center[:, 1] - height / 2) / bs + crop[:, 2]
    return torch.stack([tx, ty, tz], dim=-1)


def torso_depth(joints: torch.Tensor, keypoints: torch.Tensor, focal: torch.Tensor) -> torch.Tensor:
    """Their guess_init: the translation (0, 0, f h3d / h2d) [B, 3], h the mean length of the torso diagonals
    (left shoulder - right hip, right shoulder - left hip) of the model joints [B, 25, 3] and of the keypoints
    [B, 25, >= 2]."""
    edges = torch.tensor([[5, 12], [2, 9]])
    h3 = (joints[:, edges[:, 0]] - joints[:, edges[:, 1]]).norm(dim=-1).mean(-1)
    h2 = (keypoints[:, edges[:, 0], :2] - keypoints[:, edges[:, 1], :2]).norm(dim=-1).mean(-1)
    out = torch.zeros(len(joints), 3, dtype=joints.dtype, device=joints.device)
    out[:, 2] = focal * h3 / h2
    return out
