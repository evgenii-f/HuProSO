"""Pose models of the 21 body joints (with the toes): the joint set, the training script, the reference poses, and the
generation protocol, which measures such a model on our 19 joints."""
import sys
from pathlib import Path

import pytest
import roma
import torch
from omegaconf import OmegaConf
from test_generation_protocol import Uniform, argv, fake  # noqa: F401  (fake: a fixture)
from test_train_cli import args
from test_training_smoke import rotations  # noqa: F401  (a fixture: random <Dataset>.pt files, and env settings)

from hp.data.amass_cfg import AmassJoints, AmassJoints4Learning, AmassJoints21, joint_set
from hp.evaluation import generation as G
from hp.evaluation import pareto as P
from hp.evaluation.completion import KEEP, TOES
from hp.evaluation.data import load_reference
from hp.evaluation.evaluate import EvalConfig, evaluate
from hp.models.io import load_model
from hp.training.cli import main

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


class Uniform21(Uniform):
    """Uniform rotations of 21 joints, the toes at rest."""
    density_space = "SO(3)^21"

    def __init__(self):
        super().__init__()
        self.num_joints = 21

    def sample(self, n, cond=None):
        pose = roma.random_rotmat(n * 21).view(n, 21, 3, 3)
        pose[:, list(TOES)] = torch.eye(3)
        return pose


def test_the_joint_sets_are_ours_and_ours_with_the_toes():
    assert joint_set(19) is AmassJoints4Learning and joint_set(21) is AmassJoints21
    assert [j.value for j in AmassJoints21] == list(range(1, 22))
    toes = [j for j in AmassJoints21 if j not in AmassJoints4Learning]
    assert toes == [AmassJoints.LeftToeBase, AmassJoints.RightToeBase]
    assert [AmassJoints21[k] for k in KEEP] == AmassJoints4Learning and [AmassJoints21[k] for k in TOES] == toes
    with pytest.raises(ValueError, match="19 or 21"):
        joint_set(22)


def test_the_reference_poses_of_21_joints_hold_those_of_19(rotations):  # noqa: F811
    all_joints = load_reference("valid", str(rotations), "original", joints=21)
    ours = load_reference("valid", str(rotations), "original")
    assert all_joints.shape[1:] == (21, 3, 3) and ours.shape[1:] == (19, 3, 3)
    assert torch.equal(all_joints[:, KEEP], ours)


def test_the_script_trains_a_model_of_21_joints(rotations, tmp_path):  # noqa: F811
    run = main(args(tmp_path, rotations, "data.joints=21"))
    assert load_model(run).num_joints == 21 and OmegaConf.load(run / "config.yaml").data.joints == 21
    with pytest.raises(ValueError, match="Cannot change"):
        main([f"resume={run}", "data.joints=19"])
    with pytest.raises(ValueError, match="19 or 21"):
        main(args(tmp_path, rotations, "data.joints=20"))


def test_a_run_of_21_joints_has_its_own_name():
    import train_rsgm_posedflow as T
    folder = "~/data/AMASS_rotations_posedflow_c10"
    assert T.run_name("posedflow", folder, "fact_RDW", 10) == "rsgm_posedflow_fact_RDW_s10"
    assert T.run_name("posedflow", folder, "fact_RDW", 10, 21) == "rsgm_posedflow_fact_RDW_j21_s10"
    assert T.run_name("posedflow", folder, "search", 11, 21) == "rsgm_posedflow_j21_s11"


def test_a_model_of_21_joints_is_measured_on_our_19():
    model = Uniform21()
    seen = G.shared_joints(model)
    assert isinstance(seen, G.SharedJoints) and seen.num_joints == 19 and not seen.has_log_prob
    assert seen.eval() is seen and seen.train(False) is seen and seen.name == "uniform"
    torch.manual_seed(0)
    full = model.sample(8)
    torch.manual_seed(0)
    assert torch.equal(seen.sample(8), full[:, KEEP])
    plain = Uniform()
    assert G.shared_joints(plain) is plain

    torch.manual_seed(1)
    reference = roma.random_rotmat(60 * 19).view(60, 19, 3, 3)
    config = EvalConfig(n_wasserstein=20, n_queries=10, n_generated=40, n_likelihood=10, repeats=2, sample_batch=20)
    report = evaluate(seen, reference, config)
    assert report["reference"]["joints"] == 19 and report["likelihood"] is None
    with pytest.raises(ValueError, match="real poses"):
        evaluate(model, reference, config)  # unwrapped, its 21 joints do not fit the reference


def test_generation_runs_a_model_of_21_joints_without_a_likelihood(fake, monkeypatch):  # noqa: F811
    evaluate_script, run, out, built, _, _ = fake

    def load(path, device, weights):
        built.append(Uniform21())
        return built[-1]
    monkeypatch.setattr(P, "load_model", load)
    assert evaluate_script.main(argv(run, out, "--split", "valid")) == 0
    import json
    row = json.loads((out / "valid" / "results.jsonl").read_text())
    assert "FID_val" in row and row.get("log_likelihood") is None and built
