"""The fixed parts of scripts/tune_regularization.py: the settings of a trial, the commands, the objective, the rule."""
import importlib.util
import json
import math
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "tune_regularization.py"


@pytest.fixture(scope="module")
def tune():
    spec = importlib.util.spec_from_file_location("tune_regularization", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_trial_0_is_the_current_model(tune):
    net = tune.trainings("net", tune.STUDIES["net"]["reference"])
    assert net == [(["rdw"], ["model.args.dropout=0.1", "train.weight_decay=1e-05", "train.max_iterations=30000",
                              "train.checkpoint_every=0"])]
    e1, e23 = tune.trainings("cascade", tune.STUDIES["cascade"]["reference"])
    assert e1 == (["kx_e1"], ["model.args.dropout=0.1", "train.max_iterations=10000", "train.checkpoint_every=0"])
    assert e23[0] == ["kx_e2", "kx_e3"] and "model.args.dropout=0.1" in e23[1]


def test_the_budget_never_grows(tune):
    assert tune.STEPS * 4096 == 122_880_000  # every trial of "net": the batch of rdw is not searched
    lo, hi = tune.STUDIES["cascade"]["space"]["steps"]
    assert hi == 10_000 and lo < hi  # kx123's 10k steps per expert at most
    assert "batch_size" not in str(tune.trainings("net", dict(dropout=0.2, weight_decay=0.01)))


def test_smoke_is_tiny(tune):
    (_, net), = tune.trainings("net", dict(dropout=0.2, weight_decay=0.01), smoke=True)
    assert "train.max_iterations=200" in net
    for _, settings in tune.trainings("cascade", dict(dropout_e1=0.0, dropout_e23=0.3, steps=4000), smoke=True):
        assert "train.max_iterations=100" in settings


def test_composite_is_joined_as_kx123(tune, tmp_path):
    for c in ("kx_e1", "kx_e2", "kx_e3"):
        (tmp_path / f"rsgm_posedflow_{c}_s10" / "run_0001").mkdir(parents=True)
    command = tune.composite_command(tmp_path)
    t_s = command[command.index("--t-s") + 1:command.index("--out")]
    assert t_s == ["0.006", "0.02", "0.06"] and "--blend" not in command
    experts = command[command.index("--expert") + 1:command.index("--t-s")]
    assert [Path(e).parent.name for e in experts] == ["rsgm_posedflow_kx_e1_s10", "rsgm_posedflow_kx_e2_s10",
                                                      "rsgm_posedflow_kx_e3_s10"]
    assert command[command.index("--base") + 1].endswith("factorial/rsgm_posedflow_fact_RDW_s10/run_0001")


def test_run_folder_takes_the_newest(tune, tmp_path):
    assert tune.run_folder(tmp_path, "rdw").name == "run_0001"
    for n in (1, 2):
        (tmp_path / "rsgm_posedflow_rdw_s11" / f"run_000{n}").mkdir(parents=True)
    assert tune.run_folder(tmp_path, "rdw", 11).name == "run_0002"


def test_validation_uses_the_test_protocols(tune, tmp_path):
    c = tune.evaluation_commands("x trial 3", Path("/m"), "cuda:1", tmp_path)
    label, completion = c["completion"]
    assert label == "x trial 3 t14" and completion[completion.index("--run") + 1] == "x trial 3 t14=/m"
    for flag, value in (("--like", tune.POINT), ("--rotations", tune.V4), ("--batch", "250"), ("--split", "valid"),
                        ("--out", str(tmp_path / "completion")), ("--device", "cuda:1")):
        assert completion[completion.index(flag) + 1] == value
    assert "--together" in completion and "--poses" not in completion
    _, generation = c["generation"]
    assert generation[generation.index("--like") + 1] == "own" and "--quick" in generation
    _, denoising = c["denoising"]
    assert denoising[denoising.index("--like") + 1] == "ours" and "--sigmas" not in denoising  # 40 and 100 mm


def test_the_test_split_has_no_shortcuts(tune, tmp_path):
    c = tune.evaluation_commands("x trial 3", Path("/m"), "cuda:0", tmp_path, split="test")
    assert "--rotations" not in c["completion"][1] and "--quick" not in c["generation"][1]
    assert all(argv[argv.index("--split") + 1] == "test" for _, argv in c.values())


def test_objective(tune):
    leaders = dict(mean=80.0, best=40.0, w=14.0, den100=30.0)
    same = dict(mean=80.0, best=40.0, w=14.0, den100=30.0)
    assert tune.objective_value(same, leaders) == (0.0, 0.0)
    worse = dict(mean=88.0, best=40.0, w=14.0, den100=30.0)  # 10% worse on one of four numbers
    j, g = tune.objective_value(worse, leaders)
    assert j == pytest.approx(100 * math.log(1.1) / 4) and g == pytest.approx(100 * math.log(1.1))
    # the leaders only shift J: the order of two trials does not depend on them
    other = dict(mean=79.0, best=41.0, w=14.5, den100=29.0)
    for alt in (leaders, dict(mean=70.0, best=50.0, w=15.0, den100=31.73)):
        d = tune.objective_value(other, alt)[0] - tune.objective_value(worse, alt)[0]
        assert d == pytest.approx(tune.objective_value(other, leaders)[0] - tune.objective_value(worse, leaders)[0])


def test_test_rows(tune):
    ranked = list(range(100, 116))
    rows = tune.test_rows(ranked)
    assert rows[:3] == [100, 101, 102] and len(rows) == 5 and len(set(rows)) == 5
    assert all(r in ranked[3:10] for r in rows[3:])
    assert tune.test_rows(ranked) == rows  # drawn with a fixed seed


def test_leaders_from(tune, tmp_path):
    rows = [dict(label=label, occlusion=o, poses=1000, mpvpe_mean=m + i, mpvpe_min=b + i, apd=5.0)
            for label, m, b in (("DPoser: their full, DPoser method", 80, 45), ("PoseD-Flow: their checkpoint", 78, 50))
            for i, o in enumerate(("a", "b", "c", "d"))]
    path = tmp_path / "results.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows))
    got = tune.leaders_from(path)
    assert got["DPoser: their full, DPoser method"]["mean"] == pytest.approx(81.5)
    assert got["PoseD-Flow: their checkpoint"]["best"] == pytest.approx(51.5)
    path.write_text("\n".join(json.dumps(r) for r in rows[:7]))
    with pytest.raises(RuntimeError):
        tune.leaders_from(path)


def test_unique_keeps_order(tune):
    class T:
        def __init__(self, number):
            self.number = number
    trials = [T(0), T(4), T(0), T(2), T(4)]
    assert [t.number for t in tune.unique(trials)] == [0, 4, 2]


def test_failures_stop_the_worker(tune):
    optuna = pytest.importorskip("optuna")

    class Study:
        stopped = False

        def stop(self):
            self.stopped = True

    class Trial:
        def __init__(self, state):
            self.state = state

    fail, done = optuna.trial.TrialState.FAIL, optuna.trial.TrialState.COMPLETE
    callback, study = tune.StopAfterFailures(2), Study()
    for state in (fail, done, fail):
        callback(study, Trial(state))
    assert not study.stopped and not callback.stopped
    callback(study, Trial(fail))
    assert study.stopped and callback.stopped


class _Trial:
    def __init__(self, number, value, mean, best):
        self.number, self.value, self.user_attrs = number, value, dict(mean=mean, best=best)


def test_the_gate_before_the_test(tune):
    zero, chosen = _Trial(0, -4.01, 81.96, 46.72), _Trial(18, -4.57, 81.24, 45.85)
    check = {"18": dict(J=-4.68, numbers=dict(mean=81.20, best=45.73)),
             "0": dict(J=-4.02, numbers=dict(mean=81.98, best=46.73))}
    assert tune.completion_gain(zero.user_attrs, chosen.user_attrs) == pytest.approx(0.795)
    passed, why = tune.test_gate([chosen, zero], check)
    assert not passed and "+0.79 / +0.89" in why                    # the cascade study: below 1 mm, no test
    assert not tune.test_gate([chosen, zero], {})[0]                 # no seed check yet
    assert not tune.test_gate([zero, chosen], check)[0]              # trial 0 is the best: nothing adopted
    flipped = dict(check, **{"18": dict(J=-3.9, numbers=check["18"]["numbers"])})
    assert "does not hold" in tune.test_gate([chosen, zero], flipped)[1]
    big = _Trial(18, -6.0, 80.5, 45.6)
    big_check = dict(check, **{"18": dict(J=-6.1, numbers=dict(mean=80.6, best=45.5))})
    assert tune.test_gate([big, zero], big_check)[0]                 # 1.30 / 1.31 mm: the rows run
