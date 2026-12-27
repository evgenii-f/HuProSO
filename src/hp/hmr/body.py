"""SMPL-X for the fitting: vertices, the 22 body joints and the 25 OpenPose joints, differentiable.

The body model is human_body_prior's BodyModel on SMPLX_NEUTRAL.npz with 10 betas; the hands are at the mean pose of
the model (hands_meanl, hands_meanr), as smplx.SMPLX with flat_hand_mean=False in DPoser's and PoseD-Flow's fitting
and evaluation; jaw, eyes and expression at zero. The OpenPose joints are those of DPoser's SMPLX (lib/body_model/
smpl.py): the skeleton joints 0 ... 21 and the vertices of smplx's vertex_joint_selector (nose, eyes, ears, toes,
heels; the vertex ids as in the extra_joints_idxs of their checkpoint).
"""
from pathlib import Path

import numpy as np
import roma
import torch

# OpenPose BODY_25 from the SMPL-X joints 0 ... 54 and the vertex joints 55 ... 65 (their joint_map)
OPENPOSE_FROM_SMPLX = [55, 12, 17, 19, 21, 16, 18, 20, 0, 2, 5, 8, 1, 4, 7, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65]
# nose, right eye, left eye, right ear, left ear, left big toe, left small toe, left heel, right big toe,
# right small toe, right heel: the joints 55 ... 65 of smplx.SMPLX
VERTEX_JOINTS = [9120, 9929, 9448, 616, 6, 5770, 5780, 8846, 8463, 8474, 8635]
NECK, R_SHOULDER, L_SHOULDER, R_HIP, L_HIP = 1, 2, 5, 9, 12  # OpenPose indices
TORSO = [R_SHOULDER, L_SHOULDER, R_HIP, L_HIP]  # the joints of the camera stage
IGNORED = [NECK, R_HIP, L_HIP]  # confidence 0 in the body stage (their ign_joints among the 25)

# COCO-WholeBody (ViTPose, 133 points): body 0-16, feet 17-22 (left big toe, small toe, heel, then right), face, hands.
# OpenPose from it, as their vitpose_to_openpose: the pelvis (MidHip) and the neck are the means of the hips and the
# shoulders, with the product of the two confidences.
_COCO_FOR_OPENPOSE = [0, None, 6, 8, 10, 5, 7, 9, None, 12, 14, 16, 11, 13, 15, 2, 1, 4, 3, 17, 18, 19, 20, 21, 22]


def vitpose_to_openpose(keypoints: np.ndarray) -> np.ndarray:
    """[133, 3] COCO-WholeBody (x, y, confidence) -> [25, 3] OpenPose BODY_25."""
    keypoints = np.asarray(keypoints, dtype=np.float64)
    if keypoints.shape != (133, 3):
        raise ValueError(f"expected 133 keypoints (x, y, confidence), got {keypoints.shape}")
    out = np.zeros((25, 3))
    for i, j in enumerate(_COCO_FOR_OPENPOSE):
        if j is not None:
            out[i] = keypoints[j]
    for i, (a, b) in ((1, (5, 6)), (8, (11, 12))):  # neck: shoulders, MidHip: hips
        out[i, :2] = (keypoints[a, :2] + keypoints[b, :2]) / 2
        out[i, 2] = keypoints[a, 2] * keypoints[b, 2]
    return out


def mean_pose_and_shape(path) -> tuple:
    """The SMPL mean pose [66] (axis-angle: root and 21 body joints) and shape [10] of SPIN's smpl_mean_params.npz,
    converted as DPoser's rot6d_to_axis_angle (the 6D vector holds the first two columns of the matrix)."""
    params = np.load(Path(path).expanduser(), allow_pickle=False)
    six = torch.as_tensor(params["pose"], dtype=torch.float64).reshape(-1, 3, 2)
    b1 = torch.nn.functional.normalize(six[..., 0], dim=-1)
    a2 = six[..., 1]
    b2 = torch.nn.functional.normalize(a2 - (b1 * a2).sum(-1, keepdim=True) * b1, dim=-1)
    rotmat = torch.stack([b1, b2, torch.linalg.cross(b1, b2)], dim=-1)
    pose = roma.rotmat_to_rotvec(rotmat).reshape(-1)[:66]
    return pose.float(), torch.as_tensor(params["shape"], dtype=torch.float32)


class SMPLX:
    """SMPL-X neutral with 10 betas; poses as axis-angle (root [B, 3], body [B, 63]) or rotation matrices."""

    def __init__(self, body_models: str = "~/data/body_models", device="cpu"):
        from human_body_prior.body_model.body_model import BodyModel

        path = Path(body_models).expanduser() / "smplx" / "SMPLX_NEUTRAL.npz"
        self.model = BodyModel(bm_fname=str(path), num_betas=10).to(device)
        params = np.load(path, allow_pickle=True)
        hands = np.concatenate([params["hands_meanl"], params["hands_meanr"]])
        self.hands = torch.as_tensor(hands, dtype=torch.float32, device=device)
        self.j_regressor = torch.as_tensor(params["J_regressor"][:22], dtype=torch.float32, device=device)
        self.device = device

    def __call__(self, root: torch.Tensor, body: torch.Tensor, betas: torch.Tensor, transl: torch.Tensor):
        """Vertices [B, 10475, 3], the 55 skeleton joints [B, 55, 3] and the OpenPose joints [B, 25, 3]; `body` is
        [B, 63] axis-angle or [B, 21, 3, 3] rotations."""
        if body.dim() == 4:
            body = roma.rotmat_to_rotvec(body).reshape(len(body), 63)
        out = self.model(root_orient=root, pose_body=body, betas=betas, trans=transl,
                         pose_hand=self.hands.expand(len(body), -1))
        vertices, joints = out.v, out.Jtr
        openpose = torch.cat([joints, vertices[:, VERTEX_JOINTS]], 1)[:, OPENPOSE_FROM_SMPLX]
        return vertices, joints, openpose

    def body_joints(self, vertices: torch.Tensor) -> torch.Tensor:
        """The 22 body joints [B, 22, 3] regressed from vertices [B, 10475, 3] (J_regressor rows 0 ... 21), as the
        evaluation on EHF does for the ground truth and the prediction alike."""
        return torch.einsum("jv,bvc->bjc", self.j_regressor.to(vertices.dtype), vertices)


KEPT = 25  # the joints the keypoints need: the body 0 ... 21, then jaw and eyes (at rest), which skin face vertices


class KeypointBody:
    """The OpenPose joints of SMPLX alone, from rotations: the same linear blend skinning as SMPLX, on the 25 joints
    and the 11 vertices the keypoints need instead of all 55 and 10475 (a fitting that never looks at the mesh). The
    hands carry no skinning weight and no pose blend shape on these vertices, and jaw and eyes stay at rest, so they
    drop out exactly (checked here). The kinematic chain runs level by level of the tree (8 batched steps, not one
    per joint), with parents known on the host: no device-to-host sync, which human_body_prior's lbs makes at every
    joint (it indexes a Python list with a tensor)."""

    def __init__(self, body: SMPLX):
        from human_body_prior.body_model.lbs import blend_shapes, vertices2joints

        m, device = body.model, body.device
        v = torch.as_tensor(VERTEX_JOINTS, device=device)
        template, shapes = m.init_v_template, m.shapedirs[..., :10]
        weights = m.weights[v]  # [11, 55]
        posedirs = m.posedirs.reshape(len(m.posedirs), -1, 3)[:, v]  # [9 * 54, 11, 3], joint-major
        if weights[:, KEPT:].abs().max() > 0 or posedirs[9 * (KEPT - 1):].abs().max() > 0:
            raise ValueError("the hands move the keypoint vertices of this model: KeypointBody does not apply.")
        parents = [int(p) for p in m.kintree_table[0][:KEPT].tolist()]
        depth = [0] * KEPT
        for j in range(1, KEPT):
            if not 0 <= parents[j] < j:
                raise ValueError("the kinematic tree is not ordered parent first.")
            depth[j] = depth[parents[j]] + 1
        order = sorted(range(KEPT), key=lambda j: (depth[j], j))  # the joints level by level
        at = {j: i for i, j in enumerate(order)}
        starts = [depth.count(d) for d in range(max(depth) + 1)]
        starts = [sum(starts[:d]) for d in range(len(starts) + 1)]  # level d is order[starts[d]:starts[d + 1]]
        self.levels = []  # (first, last + 1) in `order`, and the parents' places in the level above
        for d in range(1, max(depth) + 1):
            places = [at[parents[order[i]]] - starts[d - 1] for i in range(starts[d], starts[d + 1])]
            self.levels.append((starts[d], starts[d + 1], torch.tensor(places, device=device)))
        self.order = torch.tensor(order, device=device)
        self.back = torch.tensor([at[j] for j in range(KEPT)], device=device)  # level order -> joint order
        self.parent = torch.tensor([max(p, 0) for p in parents], device=device)
        self.has_parent = torch.tensor([[0.0]] + [[1.0]] * (KEPT - 1), device=device, dtype=template.dtype)
        self.template, self.shapes = template[0, v], shapes[v]  # [11, 3], [11, 3, 10]
        self.posedirs = posedirs[:9 * 21].reshape(9 * 21, -1)  # [189, 33]: the body joints 1 ... 21
        self.weights = weights[:, order]  # [11, 25], level order
        self.joints0 = vertices2joints(m.J_regressor, template)[:, :KEPT]  # [1, 25, 3]
        unit = blend_shapes(torch.eye(10, device=device, dtype=template.dtype), shapes)
        self.joint_shapes = vertices2joints(m.J_regressor, unit)[:, :KEPT]  # [10, 25, 3]
        # the 25 keypoints in the output of __call__: the joints 0 ... 24, then the 11 vertices
        self.pick = torch.tensor([i if i < 55 else KEPT + i - 55 for i in OPENPOSE_FROM_SMPLX], device=device)
        self.device = device

    def __call__(self, root: torch.Tensor, body: torch.Tensor, betas: torch.Tensor) -> torch.Tensor:
        """OpenPose joints [B, 25, 3] without translation, of root [B, 3, 3], body [B, 21, 3, 3], betas [B, 10]."""
        n, dtype = len(root), root.dtype
        eye = torch.eye(3, device=root.device, dtype=dtype)
        rot = torch.cat([root[:, None], body, eye.expand(n, KEPT - 22, 3, 3)], 1)  # jaw and eyes at rest
        joints = self.joints0.to(dtype) + torch.einsum("bk,kjc->bjc", betas, self.joint_shapes.to(dtype))
        offset = joints - joints[:, self.parent] * self.has_parent.to(dtype)  # to the parent; the root: its place
        rot, offset = rot[:, self.order], offset[:, self.order]  # level order
        turned, placed = [rot[:, :1]], [offset[:, :1]]  # the global rotation and position of each joint
        for first, stop, places in self.levels:
            parent_rot, parent_pos = turned[-1][:, places], placed[-1][:, places]
            turned.append(parent_rot @ rot[:, first:stop])
            placed.append(parent_pos + (parent_rot @ offset[:, first:stop, :, None])[..., 0])
        turned, placed = torch.cat(turned, 1), torch.cat(placed, 1)  # [B, 25, 3, 3], [B, 25, 3]
        shift = placed - (turned @ joints[:, self.order, :, None])[..., 0]  # the rigid motion of each joint
        weights = self.weights.to(dtype)
        skin_rot = torch.einsum("vj,bjkl->bvkl", weights, turned)
        skin_shift = torch.einsum("vj,bjk->bvk", weights, shift)
        pose_feature = (body - eye).reshape(n, -1)
        rest = (self.template.to(dtype) + torch.einsum("bl,vkl->bvk", betas, self.shapes.to(dtype))
                + (pose_feature @ self.posedirs.to(dtype)).reshape(n, -1, 3))
        vertices = (skin_rot @ rest[..., None])[..., 0] + skin_shift
        return torch.cat([placed[:, self.back], vertices], 1)[:, self.pick]
