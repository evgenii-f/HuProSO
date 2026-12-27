"""EHF (Pavlakos et al. 2019, SMPL-X): 100 images of one subject with SMPL-X meshes, the test of DPoser's and
PoseD-Flow's mesh recovery; the initializations of the two protocols and the metrics (docs/hmr_plan.md).

Keypoints: ViTPose whole-body as PoseD-Flow published them (<name>_img.json, a list with one person: 'keypoints'
[133, 3]), converted to OpenPose BODY_25. Images (<name>_img.jpg, read only for their size) and meshes
(<name>_align.ply, in the frame of the motion capture; EHF_ROTATION turns them into the camera frame).

Protocol "theirs" (EHF.py of DPoser, human_mesh_recovery.py of PoseD-Flow): the translation from CLIFF's crop camera
(0.9, 0, 0) on the fixed box FIXED_BOX of every image, the SMPL mean pose and shape of smpl_mean_params.npz, and the
body pose of bend_pose.npz where the box of the keypoints (confidence > 0) starts below y = 400 px.
Protocol "clean": the mean pose and shape, the translation from the torso length (their guess_init).

Metrics per image, as their eval_EHF: the 22 body joints regressed (J_regressor) from the fitted mesh (hands at the
mean pose, no translation) and from the ground truth mesh; PA-MPJPE after a similarity Procrustes alignment of the
joints, PA-MPVPE after one of all 10475 vertices, PCK@50 (3D, after the alignment of the joints, % of joints within
50 mm), MPJPE after aligning the pelvis (the ground truth in the camera frame). In mm.
"""
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import roma
import torch

from hp.hmr.body import SMPLX, mean_pose_and_shape, vitpose_to_openpose
from hp.hmr.camera import CROP_CAMERA, FIXED_BOX, box_center_scale, crop_to_full, focal_length, torso_depth

EHF_ROTATION = [-2.98747896, 0.01172457, -0.05704687]  # rotation vector of the EHF camera (theirs)
BEND_BELOW = 400.0  # px: their bend_init, min y of the keypoint box
KEYPOINT_RESCALE = 1.2  # crop of a box of keypoints (SPIN's bbox_from_openpose); a detector's box takes 1.1


@dataclass
class EHF:
    names: list
    keypoints: torch.Tensor  # [N, 25, 3]
    height: torch.Tensor  # [N]
    width: torch.Tensor  # [N]
    vertices: Optional[torch.Tensor] = None  # [N, 10475, 3] ground truth, mocap frame
    joints: Optional[torch.Tensor] = None  # [N, 24, 3] ground truth SMPL joints, camera frame (3DPW)
    boxes: Optional[torch.Tensor] = None  # [N, 4] per-image boxes of the "theirs" start; None: FIXED_BOX

    def __len__(self):
        return len(self.names)

    def take(self, n: int) -> "EHF":
        cut = lambda x: None if x is None else x[:n]
        return EHF(self.names[:n], self.keypoints[:n], self.height[:n], self.width[:n], cut(self.vertices),
                   cut(self.joints), cut(self.boxes))


def load_ehf(keypoints_dir, images_dir=None, source: str = "vitpose") -> EHF:
    """EHF in the sorted order of the keypoint files (theirs: sorted globs). source "vitpose": the ViTPose files in
    keypoints_dir; "openpose": the OpenPose BODY_25 detections that come with EHF (<name>_2Djnt.json in images_dir,
    their --kpts openpose). Without images_dir no sizes and no ground truth: only for tests."""
    if source == "vitpose":
        keypoints_dir, suffix = Path(keypoints_dir).expanduser(), "_img.json"
    elif source == "openpose":
        keypoints_dir, suffix = Path(images_dir).expanduser(), "_2Djnt.json"
    else:
        raise ValueError(f"source must be vitpose or openpose, got {source}.")
    files = sorted(keypoints_dir.glob(f"*{suffix}"))
    if not files:
        raise FileNotFoundError(f"no *{suffix} in {keypoints_dir}")
    names = [f.name[: -len(suffix)] for f in files]
    if source == "vitpose":
        kp = [vitpose_to_openpose(np.array(json.loads(f.read_text())[0]["keypoints"])) for f in files]
    else:
        kp = [np.array(json.loads(f.read_text())["people"][0]["pose_keypoints_2d"]).reshape(25, 3) for f in files]
    keypoints = torch.as_tensor(np.stack(kp), dtype=torch.float32)
    if images_dir is None:
        nan = torch.full((len(names),), float("nan"))
        return EHF(names, keypoints, nan, nan.clone())
    import trimesh
    from PIL import Image

    images_dir = Path(images_dir).expanduser()
    sizes, vertices = [], []
    for name in names:
        with Image.open(images_dir / f"{name}_img.jpg") as image:
            sizes.append(image.size[::-1])  # (height, width)
        mesh = trimesh.load(images_dir / f"{name}_align.ply", process=False)
        vertices.append(np.asarray(mesh.vertices))
    sizes = torch.tensor(sizes, dtype=torch.float32)
    return EHF(names, keypoints, sizes[:, 0], sizes[:, 1], torch.as_tensor(np.stack(vertices), dtype=torch.float32))


def initial(ehf: EHF, body: SMPLX, protocol: str, mean_params, bend_pose) -> dict:
    """The start of the fitting: root [N, 3], body_pose [N, 63], betas [N, 10], transl [N, 3], focal [N],
    center [N, 2] (on body.device). With ehf.boxes the "theirs" start uses each image's box instead of FIXED_BOX;
    bend_pose None turns their bend rule off (it is tuned to EHF's frame)."""
    n, device = len(ehf), body.device
    pose, shape = mean_pose_and_shape(mean_params)
    root = pose[:3].expand(n, -1).clone()
    body_pose = pose[3:66].expand(n, -1).clone()
    betas = shape.expand(n, -1).clone()
    focal = focal_length(ehf.height, ehf.width)
    center = torch.stack([ehf.width, ehf.height], -1) / 2
    if protocol == "theirs":
        if bend_pose is not None:
            bend = torch.as_tensor(np.load(Path(bend_pose).expanduser(), allow_pickle=False)["pose"][0, 3:66],
                                   dtype=torch.float32)
            for i, kp in enumerate(ehf.keypoints):
                visible = kp[kp[:, 2] > 0]
                if len(visible) and float(visible[:, 1].min()) > BEND_BELOW:
                    body_pose[i] = bend
        if ehf.boxes is None:
            box_center, scale = box_center_scale(FIXED_BOX)
            box_center, scale = box_center.expand(n, -1), torch.full((n,), scale)
        else:
            pairs = [box_center_scale(tuple(float(v) for v in box), KEYPOINT_RESCALE) for box in ehf.boxes]
            box_center = torch.stack([c for c, _ in pairs])
            scale = torch.tensor([s for _, s in pairs])
        crop = torch.tensor(CROP_CAMERA).expand(n, -1)
        transl = crop_to_full(crop, box_center, scale, ehf.height, ehf.width, focal)
    elif protocol == "clean":
        with torch.no_grad():
            _, _, joints = body(root.to(device), body_pose.to(device), betas.to(device), torch.zeros(n, 3, device=device))
        transl = torso_depth(joints.cpu(), ehf.keypoints, focal)
    else:
        raise ValueError(f"protocol must be theirs or clean, got {protocol}.")
    start = dict(root=root, body_pose=body_pose, betas=betas, transl=transl, focal=focal, center=center)
    return {k: v.to(device, torch.float32) for k, v in start.items()}


def procrustes(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    """pred [B, N, 3] moved onto gt by the similarity (scale, rotation, translation) of least squares (Umeyama),
    their rigid_align."""
    pred, gt = pred.double(), gt.double()
    mp, mg = pred.mean(1, keepdim=True), gt.mean(1, keepdim=True)
    a, b = pred - mp, gt - mg
    u, s, vt = torch.linalg.svd(a.transpose(1, 2) @ b)
    d = torch.sign(torch.linalg.det(vt.transpose(1, 2) @ u.transpose(1, 2)))
    fix = torch.diag_embed(torch.stack([torch.ones_like(d), torch.ones_like(d), d], -1))
    rot = vt.transpose(1, 2) @ fix @ u.transpose(1, 2)  # gt-frame = rot @ pred-frame
    scale = (s * fix.diagonal(dim1=1, dim2=2)).sum(-1) / a.pow(2).sum((1, 2))
    return scale[:, None, None] * a @ rot.transpose(1, 2) + mg


def metrics(body: SMPLX, fitted: dict, gt_vertices: torch.Tensor, rotation=EHF_ROTATION) -> dict:
    """Per image [N] (mm, %): pa_mpjpe, pa_mpvpe, pck50, mpjpe; rotation: the rotation vector that turns the ground
    truth into the camera frame (EHF's; zero for meshes already in it)."""
    device = body.device
    with torch.no_grad():
        n = len(gt_vertices)
        vertices, _, _ = body(fitted["root"].to(device), fitted["body_pose"].to(device), fitted["betas"].to(device),
                              torch.zeros(n, 3, device=device))
        rot = roma.rotvec_to_rotmat(torch.tensor(rotation, dtype=torch.float32)).to(device)
        gt = gt_vertices.to(device) @ rot.T
        joints, joints_gt = body.body_joints(vertices), body.body_joints(gt)
        aligned = procrustes(joints, joints_gt)
        joint_err = (aligned - joints_gt.double()).norm(dim=-1)
        vertex_err = (procrustes(vertices, gt) - gt.double()).norm(dim=-1)
        rel = (joints - joints[:, :1]) - (joints_gt - joints_gt[:, :1])
    return {"pa_mpjpe": joint_err.mean(-1).cpu() * 1000, "pa_mpvpe": vertex_err.mean(-1).cpu() * 1000,
            "pck50": (joint_err < 0.05).double().mean(-1).cpu() * 100, "mpjpe": rel.norm(dim=-1).mean(-1).cpu() * 1000}


def metrics_joints(body: SMPLX, fitted: dict, gt_joints: torch.Tensor) -> dict:
    """Per image [N] (mm, %) against ground truth SMPL joints [N, >= 22, 3] in the camera frame (3DPW): pa_mpjpe,
    pck50, mpjpe on the 22 body joints, the fitted ones being the skeleton joints of SMPL-X (the two skeletons share
    the body joints but not their exact places, a bias common to every setting). No PA-MPVPE: the meshes differ."""
    device = body.device
    with torch.no_grad():
        n = len(gt_joints)
        _, skeleton, _ = body(fitted["root"].to(device), fitted["body_pose"].to(device), fitted["betas"].to(device),
                              torch.zeros(n, 3, device=device))
        joints, joints_gt = skeleton[:, :22], gt_joints[:, :22].to(device)
        joint_err = (procrustes(joints, joints_gt) - joints_gt.double()).norm(dim=-1)
        rel = (joints - joints[:, :1]) - (joints_gt - joints_gt[:, :1])
    return {"pa_mpjpe": joint_err.mean(-1).cpu() * 1000, "pck50": (joint_err < 0.05).double().mean(-1).cpu() * 100,
            "mpjpe": rel.norm(dim=-1).mean(-1).cpu() * 1000}


def load_valid(path) -> EHF:
    """A validation set: synthetic (scripts/make_hmr_valid.py, meshes) or 3DPW (scripts/make_hmr_valid_3dpw.py,
    joints and boxes); evaluate it with score()."""
    data = torch.load(Path(path).expanduser(), map_location="cpu", weights_only=True)
    if "joints" not in data:
        return load_synthetic(path)
    return EHF(names=list(data["names"]), keypoints=data["keypoints"].float(), height=data["height"].float(),
               width=data["width"].float(), joints=data["joints"].float(), boxes=data["boxes"].float())


def score(body: SMPLX, fitted: dict, data: EHF, rotation=EHF_ROTATION) -> dict:
    """The metrics of a data set: joints (3DPW) or meshes (EHF; synthetic with rotation [0, 0, 0])."""
    if data.joints is not None:
        return metrics_joints(body, fitted, data.joints)
    return metrics(body, fitted, data.vertices, rotation=rotation)


def load_synthetic(path) -> EHF:
    """A synthetic validation set of scripts/make_hmr_valid.py as an EHF (ground truth already in the camera frame:
    evaluate with metrics(..., rotation=[0, 0, 0]))."""
    data = torch.load(Path(path).expanduser(), map_location="cpu", weights_only=True)
    n = len(data["keypoints"])
    return EHF(names=[f"s{i:03d}" for i in range(n)], keypoints=data["keypoints"].float(),
               height=torch.full((n,), float(data["height"])), width=torch.full((n,), float(data["width"])),
               vertices=data["vertices"].float())
