"""Controls for the paired completion pilot on synthetic poses."""
import copy

import torch

from explore.evaluation import joint_fm_completion as pilot
from explore.training.joint_fm_score import Joint
from hp.models.poserfm import PoseRFM, random_rotations
from hp.models.rsgm import exp_frame


def test_systematic_resampling_keeps_pose_groups_separate():
    weights = torch.tensor([[0., 1., 0.], [1., 0., 0.], [1/3, 1/3, 1/3]])
    ids = pilot.systematic(weights, torch.Generator().manual_seed(7))
    assert ids.tolist() == [[1, 1, 1], [0, 0, 0], [0, 1, 2]]


def test_score_ascent_uses_unscaled_body_score_only_on_hidden():
    class Constant:
        def score(self, x, t):
            assert (t == pilot.TIME).all()
            return x.new_tensor([1., 0., 0.]).expand(*x.shape[:2], 3)

    x = random_rotations((3, 2), torch.Generator().manual_seed(7))
    out = pilot.refine(Constant(), x, torch.tensor([False, True]), False, None)
    delta = x.new_zeros(3, 2, 3)
    delta[:, 0, 0] = pilot.ETA * pilot.CORRECTIONS
    torch.testing.assert_close(out, exp_frame(x, delta))


def test_no_hidden_leakage_and_budget(monkeypatch):
    for name in ("ADAM_STEPS", "ODE_STEPS", "TEMPS", "SDE_STEPS"):
        monkeypatch.setattr(pilot, name, 2)
    torch.manual_seed(12)
    sfm = PoseRFM(19, hidden=(16,)).requires_grad_(False)
    joint = Joint(copy.deepcopy(sfm)).requires_grad_(False)
    nets = dict(sfm=sfm, joint=joint)
    visible = torch.ones(21, dtype=torch.bool)
    visible[list(pilot.comp.OCCLUSIONS["legs"])] = False
    poses = random_rotations((2, 21))
    altered = poses.clone()
    altered[:, ~visible] = torch.eye(3)

    def run(gt):
        calls = dict(sfm=0, joint=0)

        def counter(name):
            def count(*_):
                calls[name] += 1
            return count

        hooks = [sfm.net.register_forward_hook(counter("sfm")), joint.register_forward_hook(counter("joint"))]
        rows = {}
        try:
            for name, pred, cost, stats in pilot.predictions(nets, gt, "legs", 3, "cpu", 123):
                assert torch.equal(pred[:, :, visible], poses[:, None, visible].expand_as(pred[:, :, visible]))
                torch.testing.assert_close(pred.det(), torch.ones(2, 3, 21), atol=2e-5, rtol=0)
                torch.testing.assert_close(pred[:, :, pilot.comp.TOES], torch.eye(3).expand(2, 3, 2, 3, 3))
                base = 6 if name in ("score", "shuffled", "langevin") else 0
                assert sum(calls.values()) + base == cost
                calls.update(sfm=0, joint=0)
                if name == "smc":
                    assert len(stats) == 2 and stats[-1]["beta"] == 1
                    assert all(1 <= s["ess"] <= 3.00001 for s in stats)
                rows[name] = pred
        finally:
            for hook in hooks:
                hook.remove()
        return rows

    rows = run(poses)
    assert set(rows) == {"sfm", "joint", "score", "shuffled", "langevin", "smc"}
    torch.testing.assert_close(rows["sfm"], rows["joint"])
    assert not torch.equal(rows["score"], rows["shuffled"])
    torch.testing.assert_close(rows, run(altered), atol=0, rtol=0)
