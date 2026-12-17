"""The test-fit experiment (explore/test_fit): the tie-break of the objective, the cross-fit and the study loop."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "explore" / "test_fit"))
import common  # noqa: E402


def test_secondary_decides_only_ties():
    apd = np.array([5.0, 6.0, 7.0])[:, None] * np.ones((3, 100))
    tie = np.array([80.0, 80.0, 81.0])[:, None] * np.ones((3, 100))
    assert common.crossfit(tie, apd, -0.3)["best"] == 1  # equal means: the higher APD
    clear = np.array([80.0, 80.5, 81.0])[:, None] * np.ones((3, 100))
    assert common.crossfit(clear, apd, -0.3)["best"] == 0  # 0.5 mm is more than 1 cm of APD is worth


def test_crossfit_removes_the_luck_of_the_choice():
    rng = np.random.default_rng(0)
    noise = 50 + 10 * rng.standard_normal((40, 100))  # 40 equal trials: nothing to find
    c = common.crossfit(noise, np.zeros_like(noise), 0.0)
    assert c["fitted"] < 48.5 and abs(c["crossfit"] - 50) < 1.0
    real = noise.copy()
    real[7] -= 8  # one trial that is better
    c = common.crossfit(real, np.zeros_like(real), 0.0)
    assert c["best"] == 7 and c["crossfit"] < 44


def test_study_runs_the_known_points_first_and_resumes(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "ROOT", tmp_path)

    def objective(trial):
        x = trial.suggest_float("x", 0.0, 1.0)
        common.save_errors("s", trial.number, a=np.full((2, 10), x))
        trial.set_user_attr("a", x)
        return x

    common.optimize("s", objective, 3, [{"x": 0.5}, {"x": 0.25}], 2, {"model": "m"})
    study = common.optimize("s", objective, 5, [{"x": 0.5}, {"x": 0.25}], 2, {"model": "m"})
    assert len(common.complete(study)) == 5
    assert [t.params["x"] for t in study.trials[:2]] == [0.5, 0.25]
    numbers, errors = common.load_errors("s", study)
    assert numbers == [0, 1, 2, 3, 4] and errors["a"].shape == (5, 2, 10)
    with pytest.raises(SystemExit):
        common.optimize("s", objective, 6, [], 2, {"model": "other"})


def test_mesh_recovery_halves_the_batch_when_memory_is_short():
    import torch
    import hmr

    row, sizes = object.__new__(hmr.Row), []
    row.row, row.together = "cascade_sds", 9

    def batch(p, m, seed):
        sizes.append((seed, m))
        if m > 4:
            raise torch.cuda.OutOfMemoryError("short")
        return {key: np.arange(seed, seed + m)[:, None] * np.ones((1, 3)) for key in hmr.METRICS}

    row.batch = batch
    errors = row.fit({}, 9)
    assert sizes == [(0, 9), (0, 4), (4, 4), (8, 1)] and row.together == 4
    assert (errors["pa_mpjpe"][:, 0] == np.arange(9)).all()  # every noise draw once
