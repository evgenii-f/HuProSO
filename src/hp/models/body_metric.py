"""How far a small turn of the joints moves the body: the quadratic form e^T M(x) e of the body-weighted score loss
(RSGM's loss_body_weight, docs/kinematic_loss_plan.md).

For a pose x [B, 19, 3, 3] (AmassJoints4Learning) and a tangent vector e [B, 19, 3] in the frames of the joints (the
pose moves along x_j exp(hat(h e_j))), e^T M(x) e is the mean squared velocity of the skin, per unit of area, with the
root fixed: twice the kinetic energy of a body of rigid bones with a unit of mass spread over the skin. The mass, the
first moment and the inertia of each bone come from the SMPL-X template and its skinning weights; toes count to the
feet, fingers to the hands, jaw and eyes to the head, and the pelvis does not move. Against finite differences of the
SMPL-X mesh (blend shapes included) the form is 2% high in the median.

`energy` is divided by MEAN_DIAGONAL, the mean diagonal of M over training poses, so that for an e with the same size
in every coordinate it is about |e|^2.
"""
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from hp.data.amass_cfg import AmassJoints4Learning
from hp.models.rsgm import PARENTS19, global_rotations
from hp.utils.paths import get_path

# m^2 / rad^2, over 2000 poses of PoseD-Flow's training split c10, seed 0 (docs/kinematic_loss_plan.md)
MEAN_DIAGONAL = 0.01126479


def default_body() -> Path:
    return Path(get_path("body_models")).expanduser() / "smplx" / "SMPLX_NEUTRAL.npz"


class BodyMetric:
    """The bones of a body model (constants, no parameters) and the form e^T M(x) e."""

    def __init__(self, body_model: Optional[str] = None):
        with np.load(body_model or default_body(), allow_pickle=True) as f:
            vertices, faces = torch.as_tensor(f["v_template"]).double(), torch.as_tensor(f["f"].astype(np.int64))
            skin = torch.as_tensor(f["weights"]).double()
            joints = torch.as_tensor(f["J_regressor"]).double() @ vertices
            parents = f["kintree_table"][0].astype(np.int64)
        a, b, c = vertices[faces].unbind(1)
        third = torch.linalg.cross(b - a, c - a).norm(dim=-1) / 6  # a third of a triangle's area to each corner
        area = torch.zeros(len(vertices), dtype=torch.float64)
        area.index_add_(0, faces.reshape(-1), third.repeat_interleave(3))
        self.area = area / area.sum()
        learned = [joint.value for joint in AmassJoints4Learning]

        def carrier(bone: int) -> int:  # the learned joint that moves a bone of the body model, -1: the root
            while bone not in learned:
                if bone == 0:
                    return -1
                bone = int(parents[bone])
            return learned.index(bone)

        n, rest = len(learned), joints[learned]
        mass = torch.zeros(n, dtype=torch.float64)
        moment = torch.zeros(n, 3, dtype=torch.float64)  # sum of m d, d from the joint in the rest pose
        second = torch.zeros(n, 3, 3, dtype=torch.float64)  # sum of m d d^T
        for bone in range(skin.shape[1]):
            j = carrier(bone)
            if j >= 0:
                m, d = self.area * skin[:, bone], vertices - rest[j]
                mass[j] += m.sum()
                moment[j] += m @ d
                second[j] += (m[:, None] * d).T @ d
        trace = second.diagonal(dim1=-2, dim2=-1).sum(-1)
        inertia = trace[:, None, None] * torch.eye(3, dtype=torch.float64) - second
        offset = torch.stack([rest[j] - (joints[0] if p < 0 else rest[p]) for j, p in enumerate(PARENTS19)])
        self.bones = (mass, moment, inertia, offset)

    def energy(self, x: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        """e^T M(x) e / MEAN_DIAGONAL [B] for poses x [B, 19, 3, 3] and tangent vectors e [B, 19, 3]."""
        if any(v.device != x.device or v.dtype != x.dtype for v in self.bones):
            self.bones = tuple(v.to(x.dtype).to(x.device) for v in self.bones)  # the type first: mps has no float64
        mass, moment, inertia, offset = self.bones
        rotations = global_rotations(x)  # [B, 19, 3, 3], relative to the root
        turns = (rotations @ e[..., None])[..., 0]  # the turn of each joint in the root's frame
        arms = rotations @ offset.T  # [B, 19, 3, 19]: the offset of joint j turned by joint p at [:, p, :, j]
        spin, speed = [], []  # angular velocity of each bone, velocity of its joint
        for j, p in enumerate(PARENTS19):
            if p < 0:
                spin.append(turns[:, j])
                speed.append(torch.zeros_like(turns[:, j]))
            else:
                spin.append(spin[p] + turns[:, j])
                speed.append(speed[p] + torch.linalg.cross(spin[p], arms[:, p, :, j]))
        spin, speed = torch.stack(spin, 1), torch.stack(speed, 1)
        centre = (rotations @ moment[..., None])[..., 0]
        local = (rotations.mT @ spin[..., None])[..., 0]
        total = (mass * speed.square().sum(-1) + 2 * (speed * torch.linalg.cross(spin, centre)).sum(-1)
                 + (local * (inertia @ local[..., None])[..., 0]).sum(-1))
        return total.sum(-1) / MEAN_DIAGONAL
