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


class KeypointBody:
    """The OpenPose joints of SMPLX alone, from rotations: the same linear blend skinning on the skeleton and the 11
    vertices the keypoints need instead of all 10475 (a fitting that never looks at the mesh)."""

    def __init__(self, body: SMPLX):
        from human_body_prior.body_model.lbs import blend_shapes, vertices2joints

        m, v = body.model, torch.as_tensor(VERTEX_JOINTS, device=body.device)
        template, shapes = m.init_v_template, m.shapedirs[..., :10]
        self.template, self.shapes = template[:, v], shapes[v]
        self.posedirs = m.posedirs.reshape(len(m.posedirs), -1, 3)[:, v].reshape(len(m.posedirs), -1)
        self.weights = m.weights[v]
        self.parents, self.regressor = m.kintree_table[0].long(), m.J_regressor
        self.joints0 = vertices2joints(m.J_regressor, template)  # [1, 55, 3]
        unit = blend_shapes(torch.eye(10, device=body.device, dtype=template.dtype), shapes)
        self.joint_shapes = vertices2joints(m.J_regressor, unit)  # [10, 55, 3]
        self.hands = roma.rotvec_to_rotmat(body.hands.reshape(30, 3))
        self.device = body.device

    def __call__(self, root: torch.Tensor, body: torch.Tensor, betas: torch.Tensor) -> torch.Tensor:
        """OpenPose joints [B, 25, 3] without translation, of root [B, 3, 3], body [B, 21, 3, 3], betas [B, 10]."""
        from human_body_prior.body_model.lbs import lbs

        n = len(root)
        face = torch.eye(3, device=root.device, dtype=root.dtype).expand(n, 3, 3, 3)  # jaw and eyes at rest
        pose = torch.cat([root[:, None], body, face, self.hands.expand(n, -1, -1, -1)], 1)
        joints = self.joints0 + torch.einsum("bk,kjc->bjc", betas, self.joint_shapes)
        vertices, joints = lbs(betas, pose, self.template, self.shapes, self.posedirs, self.regressor,
                               self.parents, self.weights, joints=joints, pose2rot=False, dtype=root.dtype)
        return torch.cat([joints, vertices], 1)[:, OPENPOSE_FROM_SMPLX]
