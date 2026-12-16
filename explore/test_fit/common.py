"""What the test-fit studies share: the Optuna study of a stage, its errors per item and the cross-fit.

The studies of this folder are AN EXPERIMENT ON THE TEST DATA (2026-12-16): how far do our numbers fall when the
settings of a procedure are fitted on the test itself, as published numbers may have been? Their settings are never a
choice for the main tables: they are kept for reference only. Nothing is written outside ROOT.

Every study minimizes one number per trial,

    J = primary + weight * secondary,

with a weight so small that the secondary only decides between trials whose primaries are equal within the noise:

    completion   mean MPVPE (mm) - 0.3 * APD (cm)     the paired standard error of the mean over 1000 poses is
                                                      about 0.25 mm; trials of a study differ by 1 to 2 cm in APD
    mesh recovery   PA-MPJPE (mm) + 0.2 * PA-MPVPE (mm)

Three numbers per study (crossfit):
    start     the first trial: the setting in use before the fit
    fitted    the trial with the lowest J on all items, its primary on the same items (optimistic)
    cross-fit the items are split into two halves; the trial is chosen on one half and measured on the other, and the
              other way round, averaged over SPLITS random splits. fitted - cross-fit is what the choice owes to chance.
The halves are made of contiguous BLOCKS of items, as neighbouring items are similar (poses of one sequence).
"""
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import optuna

ROOT = Path(os.environ.get("TEST_FIT_ROOT", "~/data/experiments/test_fit")).expanduser()  # the variable: smoke tests
BLOCKS, SPLITS, SEED = 20, 500, 10
COMPLETE, RUNNING = optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.RUNNING
MAX_FAILED = 3  # failed trials after which a study stops
WAIT = 30  # seconds between two looks at a study that other workers finish


def git_commit() -> str:
    """The commit, with +dirty for uncommitted changes (but for untracked files)."""
    def git(*args):
        return subprocess.run(["git", *args], capture_output=True, text=True, cwd=Path(__file__).parent).stdout.strip()
    return git("rev-parse", "HEAD") + ("+dirty" if git("status", "--porcelain", "--untracked-files=no") else "")


def folder(name: str) -> Path:
    path = ROOT / name
    (path / "trials").mkdir(parents=True, exist_ok=True)
    return path


def open_study(name: str, create: bool = True) -> optuna.Study:
    """The study ROOT/<name>/study.db. Two workers that create it at once race on Optuna's tables: the loser retries."""
    file = folder(name) / "study.db"
    if not create and not file.is_file():
        raise SystemExit(f"no study {file}")
    for attempt in range(5):
        try:
            # a worker that is killed leaves its trial running: without a heartbeat for 5 minutes it counts as failed
            # and its settings are queued again
            storage = optuna.storages.RDBStorage(
                f"sqlite:///{file}", engine_kwargs={"connect_args": {"timeout": 120}}, heartbeat_interval=60,
                grace_period=300, failed_trial_callback=optuna.storages.RetryFailedTrialCallback(max_retry=2))
            return optuna.create_study(study_name=name, storage=storage, direction="minimize", load_if_exists=True)
        except Exception as error:
            if attempt == 4 or "already exists" not in str(error):
                raise
            time.sleep(2 + attempt)


def complete(study: optuna.Study) -> list:
    return [t for t in study.get_trials(deepcopy=False) if t.state == COMPLETE]


def optimize(name: str, objective, trials: int, first: list, startup: int, info: dict) -> optuna.Study:
    """Run the study until it has `trials` complete trials, those of other workers included. `first`: the settings that
    are run before the sampler's, existing points; the first of them is the setting in use before the fit. `info` is
    recorded at the start and must not change."""
    study = open_study(name)
    if "info" not in study.user_attrs:
        study.set_user_attr("info", info)
        study.set_user_attr("git", git_commit())
        for params in first:
            study.enqueue_trial(params)
    elif study.user_attrs["info"] != info:
        raise SystemExit(f"study {name} was made with other settings: {study.user_attrs['info']} != {info}")
    failed = sum(t.state == optuna.trial.TrialState.FAIL for t in study.trials)
    study.sampler = optuna.samplers.TPESampler(seed=SEED + len(study.trials), multivariate=True, constant_liar=True,
                                               n_startup_trials=startup)

    def stop(study, trial):
        states = [t.state for t in study.get_trials(deepcopy=False)]
        # trials that other workers still run count too, so the study does not overshoot
        if sum(s in (COMPLETE, RUNNING) for s in states) >= trials:
            study.stop()
        if sum(s == optuna.trial.TrialState.FAIL for s in states) - failed >= MAX_FAILED:
            raise SystemExit(f"study {name}: {MAX_FAILED} failed trials, stopped.")

    print(f"study {name} ({study.user_attrs['git']}): {len(complete(study))} of {trials} trials done", flush=True)
    while len(complete(study)) < trials:
        optuna.storages.fail_stale_trials(study)  # those of killed workers
        if sum(t.state in (COMPLETE, RUNNING) for t in study.trials) < trials:
            study.optimize(objective, n_trials=trials, callbacks=[stop], catch=(RuntimeError, ValueError))
        else:  # the last trials run in another worker
            time.sleep(WAIT)
    return study


def wait(name: str, trials: int, hours: float = 12.0) -> optuna.Study:
    """The study once it has `trials` complete trials (other workers may still run the last ones)."""
    end = time.time() + 3600 * hours
    while True:
        study = open_study(name) if (ROOT / name / "study.db").is_file() else None
        done = len(complete(study)) if study else 0
        if done >= trials:
            return study
        if time.time() > end:
            raise SystemExit(f"study {name}: {done} of {trials} trials after {hours} hours of waiting.")
        time.sleep(WAIT)


def save_errors(name: str, number: int, **errors) -> None:
    np.savez_compressed(folder(name) / "trials" / f"{number:03d}.npz", **errors)


def load_errors(name: str, study: optuna.Study) -> tuple:
    """(the numbers of the complete trials, {key: [trials, groups, items]}) of save_errors."""
    numbers = sorted(t.number for t in complete(study))
    files = [np.load(folder(name) / "trials" / f"{n:03d}.npz") for n in numbers]
    return numbers, {key: np.stack([f[key] for f in files]) for key in files[0].files}


def crossfit(primary: np.ndarray, secondary: np.ndarray, weight: float, splits: int = SPLITS, blocks: int = BLOCKS,
             seed: int = 0) -> dict:
    """The choice among trials by J = primary + weight * secondary, errors [trials, items]: index and value of the
    fitted trial, the cross-fitted value and how often the halves chose the fitted trial."""
    trials, items = primary.shape
    blocks = min(blocks, items)
    block = np.minimum(np.arange(items) * blocks // items, blocks - 1)
    j = primary + weight * secondary
    best = int(j.mean(1).argmin())
    rng, values, same = np.random.default_rng(seed), [], []
    for _ in range(splits):
        half = np.isin(block, rng.permutation(blocks)[: blocks // 2])
        for chosen_on, measured_on in ((half, ~half), (~half, half)):
            pick = int(j[:, chosen_on].mean(1).argmin())
            values.append((primary[pick, measured_on].mean(), measured_on.sum()))
            same.append(pick == best)
    values = np.array(values)
    return {"best": best, "fitted": float(primary[best].mean()), "start": float(primary[0].mean()),
            "crossfit": float((values[:, 0] * values[:, 1]).sum() / values[:, 1].sum()), "same": float(np.mean(same))}


def common_summary(name: str, keys: tuple, top: int = 8) -> tuple:
    """Print the best trials of a study; (study, trial numbers, errors per trial, group and item)."""
    study = open_study(name, create=False)
    done = sorted(complete(study), key=lambda t: t.value)
    print(f"\n{name}: {len(done)} complete of {len(study.trials)} trials, {study.user_attrs.get('info')}")
    print("  trial        J  " + "  ".join(f"{key:>8s}" for key in keys) + "  settings")
    for t in done[:top] + [t for t in done[top:] if t.number == 0]:
        print(f"  {t.number:5d}  {t.value:7.2f}  " + "  ".join(f"{t.user_attrs[key]:8.2f}" for key in keys) + "  "
              + ", ".join(f"{k} {v:.4g}" for k, v in t.params.items()))
    return (study, *load_errors(name, study)) if done else (study, [], {})
