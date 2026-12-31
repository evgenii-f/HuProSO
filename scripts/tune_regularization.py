"""Two small searches of the regularization, one per model (Optuna TPE, one objective): the RSGM network of s10
(study "net") and the experts of the cascade kx123 (study "cascade"). The plan and the rule below were fixed before
the first trial.

    python scripts/tune_regularization.py --study net --device cuda:0           # a worker (more: --worker 1 ...)
    python scripts/tune_regularization.py --study cascade --device cuda:0
    python scripts/tune_regularization.py --study net --summary                 # the trials, the rule, the test rows
    python scripts/tune_regularization.py --study net --seed-check --device cuda:0  # rule 1: the chosen with seed 11
    python scripts/tune_regularization.py --study net --test --device cuda:0    # rule 2: the test rows, once (gate)
    python scripts/tune_regularization.py --study net --leaders                 # the leaders' V4 completion numbers
    python scripts/tune_regularization.py --study cascade --dry-run             # trial 0's commands, nothing is run
    python scripts/tune_regularization.py --study cascade --smoke --device mps  # one tiny trial end to end

Study "net": the network and training of s10 (config rdw of scripts/train_rsgm_posedflow.py, the factorial cell
fact_RDW with the data on the device: residual timeres 1024 x 2, c10, batch 4096, 30k steps = 123M poses, AdamW at
lr 2e-3, EMA 0.999, seed 10). Searched: the dropout on [0, 0.4] and the weight decay of AdamW on [1e-5, 0.3] (log).
AdamW shrinks the weights by lr * weight_decay per step, so s10's 1e-5 is no decay at all (2e-8 per step), and the
joint search (scripts/tune_rsgm_joint.py) stopped at 1e-3. The budget stays 123M poses, that of every model in the
comparisons. 16 complete trials: trial 0 has s10's settings (0.1, 1e-5), then 5 random ones, then multivariate TPE.

Study "cascade": kx123, three experts fine-tuned from s10 (configs kx_e1, kx_e2, kx_e3: t in [0.002, 0.009],
[0.004, 0.03] and [0.013, 0.09], lr 5e-4, seed 10), used below 0.006, on [0.006, 0.02) and on [0.02, 0.06), with s10
above, hard switches (scripts/make_band_model.py). Searched: the dropout of E1 and the dropout shared by E2 and E3,
each on [0, 0.3] (0 and 0.3 were both worse than 0.1 for one expert), and the fine-tuning steps of every expert on
[2k, 10k] (log; never above kx123's 10k, so the budget does not grow; fewer steps also leave more of s10 in the EMA).
20 complete trials: trial 0 has kx123's settings (0.1, 0.1, 10k), then 7 random ones, then multivariate TPE.

A trial is evaluated with its final EMA weights, on the validation, with the protocols of the test:
- completion: V4 (the 1000 poses of ~/data/AMASS_rotations_v4), K = 10, the four occlusions, s10's point t14 (POINT),
  --together --batch 250: mean MPVPE and best of 10 (mm), averaged over the occlusions;
- generation: the validation (8601 poses), the model's own sampler (100 steps, as on the test), --quick: the
  Wasserstein distance W (deg per joint);
- denoising: the validation (100 sequences), the settings "ours": MPJPE at 100 mm (mm); 40 mm is recorded too.
Every result of a study is under <study dir>/eval/<protocol>, keyed by the label "<study> trial <n>".

Objective, minimised: J = 100/4 * sum of ln(value / leader) over these four numbers, in %: the mean gap to the
leaders (for gaps of a few % it is the mean relative gap). The leader of a number is the better of DPoser (their
full, authors' settings; generation with 1000 steps) and PoseD-Flow (their checkpoint; generation midpoint 100) on the
same validation protocol (LEADERS). The leaders shift J by a constant, so the order of the trials does not depend on
them: Optuna stores J with fixed normalizers (NORM, set before the first trial), and --summary reports J and G against
the leaders once all four are filled in. G is the largest of the four gaps (G < 0: better than the leader on every
number). Recorded too: APD, the energy score ES = MPJPE mean - 5 APD (mm), recall and precision of generation,
denoising at 40 mm, the minutes.

Rule, fixed before the first trial:
1. The choice is made on the validation: the complete trial with the lowest J. It is adopted if its J is below
   trial 0's and the gain keeps its sign with seed 11: its settings and trial 0's, both trained with seed 11
   (--seed-check) and evaluated with the same protocols.
2. The test, once per row, with every protocol of the test (completion on the 5000 test poses at t14, generation with
   54200 samples and the log-likelihood, denoising at 40 and 100 mm): the three trials with the lowest J and two
   drawn with seed 0 from ranks 4-10 (as for the expert grid, scripts/expert_grid.py). The references on the test are
   the rows of s10 and kx123 as they stand. The choice is fixed before the test; the test reports it and shows how
   the validation ranks the five.
3. If no trial is adopted, the current settings stay: a negative result, for the report.

Gate before adoption and the test (added 2026-12-15, after the test of the cascade study; it applies from then on).
A trial is adopted, and the test rows run, only if rule 1's trial's gain in completion over trial 0 on V4, (delta mean + delta best of 10) / 2, is at
least MIN_TEST_GAIN mm at both seeds (10 and the check's 11). Why: the cascade's trial 18 gained 0.79 / 0.89 mm on V4
at seeds 10 / 11, and on the test all five rows were 0.5-0.9 mm worse in mean than kx123; V4 sees only about 60-70%
of the test's differences (docs/experiments/2026-12-12_regularization.md). The gate is in completion because that is
where V4 and the test disagreed; a study aimed at generation or denoising needs its own. It is necessary, not
sufficient: pc_c18_l0.5 passed it on 2026-12-16 and lost on the test. --force runs the rows
anyway; the report must then say so.

Workers are processes that share the SQLite database of a study (<study dir>/optuna.db), so they run on one host. A
stopped worker leaves its trial RUNNING; the same command continues with new trials. A worker stops after 3 failed
trials in a row (the smoke after one) and then exits with 1, so `--smoke && <the study>` runs the study only if the
smoke trial went through.
"""
import argparse
import gc
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

# ---- settings, fixed before the studies -----------------------------------------------------
STUDY_DIR = "~/data/experiments/regularization"  # one folder per study
SEED, CHECK_SEED = 10, 11                         # the training seed of the trials, and that of rule 1's check
S10 = "~/data/experiments/factorial/rsgm_posedflow_fact_RDW_s10/run_0001"
POINT = "RDW b0 factorial/rsgm_posedflow_fact_RDW_s10, rsgm_inpaint_mean_apd_rdw_b0_wide t14"
V4 = "~/data/AMASS_rotations_v4"
BATCH = 250                                       # completion batch with --together, as the V4 and test rows
STEPS = 30_000                                    # the network's steps at batch 4096: 123M poses
EDGES = (0.006, 0.02, 0.06)                       # kx123: E1 below 0.006, E2 to 0.02, E3 to 0.06, s10 above
KEYS = ("mean", "best", "w", "den100")            # the four numbers of the objective
LEADERS = dict(mean=85.149, best=51.661,  # completion on V4 (--leaders): DPoser, their full, authors' settings
               # (PoseD-Flow, their checkpoint: 91.009 / 58.693 mm)
               w=14.389,                 # DPoser, their full, 1000 steps (PoseD-Flow, midpoint 100: 14.903)
               den100=31.73)             # PoseD-Flow, their checkpoint (DPoser, authors' settings: 32.23)
NORM = dict(mean=80.0, best=45.0, w=14.389, den100=31.73)  # the normalizers of the J that Optuna stores: fixed for
# the whole study (any positive constants give the same order of the trials)
REFS = "~/data/experiments/completion/cache_v4refs"  # the leaders' completion on V4 (scripts/evaluate.py --models)
REF_LABELS = ("DPoser: their full, DPoser method", "PoseD-Flow: their checkpoint")
STUDIES = {
    "net": dict(n_trials=16, n_startup=6,
                space=dict(dropout=(0.0, 0.4), weight_decay=(1e-5, 0.3)),
                reference=dict(dropout=0.1, weight_decay=1e-5)),
    "cascade": dict(n_trials=20, n_startup=8,
                    space=dict(dropout_e1=(0.0, 0.3), dropout_e23=(0.0, 0.3), steps=(2000, 10000)),
                    reference=dict(dropout_e1=0.1, dropout_e23=0.1, steps=10000)),
}
TEST_TOP, TEST_POOL, TEST_EXTRA, TEST_SEED = 3, (4, 10), 2, 0  # rule 2: ranks 1-3, and 2 drawn from ranks 4-10
MIN_TEST_GAIN = 1.0                                             # mm: the gate before the test (see above)
MAX_FAILS = 3                                                   # failed trials in a row that stop a worker
# -------------------------------------------------------------------------------------------------


def suggest(trial, study: str) -> dict:
    s = STUDIES[study]["space"]
    if study == "net":
        return dict(dropout=trial.suggest_float("dropout", *s["dropout"]),
                    weight_decay=trial.suggest_float("weight_decay", *s["weight_decay"], log=True))
    return dict(dropout_e1=trial.suggest_float("dropout_e1", *s["dropout_e1"]),
                dropout_e23=trial.suggest_float("dropout_e23", *s["dropout_e23"]),
                steps=trial.suggest_int("steps", *s["steps"], log=True))


def trainings(study: str, p: dict, smoke: bool = False) -> list:
    """The trainings of a trial: [(configs, key=value settings)] for scripts/train_rsgm_posedflow.py. Only the final
    checkpoint is written: a trial is evaluated with its final EMA weights."""
    if study == "net":
        steps, tiny = (200, ["train.valid_interval=100"]) if smoke else (STEPS, [])
        return [(["rdw"], [f"model.args.dropout={p['dropout']}", f"train.weight_decay={p['weight_decay']}",
                           f"train.max_iterations={steps}", "train.checkpoint_every=0", *tiny])]
    steps, tiny = (100, ["train.valid_interval=50"]) if smoke else (int(p["steps"]), [])
    common = [f"train.max_iterations={steps}", "train.checkpoint_every=0", *tiny]
    return [(["kx_e1"], [f"model.args.dropout={p['dropout_e1']}", *common]),
            (["kx_e2", "kx_e3"], [f"model.args.dropout={p['dropout_e23']}", *common])]


def run_folder(root: Path, config: str, seed: int = SEED) -> Path:
    """The newest run of a config under root, as scripts/train_rsgm_posedflow.py names it (PoseD-Flow's data)."""
    runs = sorted((root / f"rsgm_posedflow_{config}_s{seed}").glob("run_[0-9][0-9][0-9][0-9]"))
    return runs[-1] if runs else root / f"rsgm_posedflow_{config}_s{seed}" / "run_0001"


def train_command(configs: list, settings: list, root: Path, device: str, seed: int = SEED) -> list:
    return [sys.executable, "-u", str(ROOT / "scripts" / "train_rsgm_posedflow.py"), "--config", *configs,
            "--seeds", str(seed), "--device", device, "--run-root", str(root), "--check", "0", *settings]


def composite_command(root: Path, seed: int = SEED) -> list:
    """Join the three experts of a trial with s10 as kx123 was joined (hard switches at EDGES)."""
    experts = [str(run_folder(root, c, seed)) for c in ("kx_e1", "kx_e2", "kx_e3")]
    return [sys.executable, str(ROOT / "scripts" / "make_band_model.py"), "--base", str(Path(S10).expanduser()),
            "--expert", *experts, "--t-s", *map(str, EDGES), "--out", str(root / "composite")]


def evaluation_commands(label: str, folder: Path, device: str, out: Path, split: str = "valid",
                        smoke: bool = False) -> dict:
    """The arguments of scripts/evaluate.py for the three protocols, by protocol: (label, argv). On the validation
    the protocols of the test (completion on V4, generation without the log-likelihood); split "test": the test."""
    common = ["--split", split, "--device", device]
    inp = f"{label} t14"
    completion = ["completion", "--run", f"{inp}={folder}", "--like", POINT, "--together", "--batch", str(BATCH),
                  "--out", str(out / "completion"), *common]
    generation = ["generation", "--run", f"{label}={folder}", "--like", "own", "--out", str(out / "generation"),
                  *common]
    denoising = ["denoising", "--run", f"{label}={folder}", "--like", "ours", "--out", str(out / "denoising"),
                 *common]
    if split == "valid":
        completion += ["--rotations", V4]
        generation += ["--quick"]
    if smoke:
        completion += ["--poses", "20"]
        denoising += ["--poses", "4"]
    return dict(completion=(inp, completion), generation=(label, generation), denoising=(label, denoising))


def completion_numbers(parts: dict) -> dict:
    """Mean over the occlusions of mean MPVPE, best of K (mm), APD (cm), MPJPE and ES (mm); parts: {occlusion: m}."""
    from hp.evaluation.completion import summary
    rows = [summary(m) for m in parts.values()]

    def avg(key):
        return sum(r[key] for r in rows) / len(rows)

    return dict(mean=avg("mpvpe_mean"), best=avg("mpvpe_min"), apd=avg("apd"), mpjpe=avg("mpjpe_mean"),
                es=avg("mpjpe_mean") - 5 * avg("apd"))


def denoising_numbers(parts: dict) -> dict:
    """MPJPE and MPVPE (mm) per noise level, den40 / den100 ...; parts: {sigma: per-sequence metrics}."""
    import hp.evaluation.denoising as D
    out = {}
    for sigma, m in parts.items():
        s = D.summary(m)
        out[f"den{round(sigma * 1000)}"] = s["mpjpe"]
        out[f"den{round(sigma * 1000)}_mpvpe"] = s["mpvpe"]
    return out


def gaps(numbers: dict, leaders: dict) -> dict:
    """The gap of each number of the objective to its leader, 100 ln(value / leader), in %."""
    return {k: 100 * math.log(numbers[k] / leaders[k]) for k in KEYS}


def objective_value(numbers: dict, leaders: dict) -> tuple:
    """J, the mean gap, and G, the largest one (%)."""
    g = gaps(numbers, leaders)
    return sum(g.values()) / len(g), max(g.values())


def scores(numbers: dict, leaders) -> str:
    """J and G against the leaders when all are known, else J against NORM (J*), for the logs."""
    if leaders is None:
        return f"J* {objective_value(numbers, NORM)[0]:+.2f}%"
    return "J {:+.2f}% G {:+.2f}%".format(*objective_value(numbers, leaders))


def test_rows(ranked: list) -> list:
    """Rule 2: the rows of the test from the trials ranked by J (best first): ranks 1-3 and 2 drawn with seed 0
    from ranks 4-10."""
    import numpy as np
    pool = ranked[TEST_POOL[0] - 1:TEST_POOL[1]]
    drawn = np.random.default_rng(TEST_SEED).choice(len(pool), size=min(TEST_EXTRA, len(pool)), replace=False)
    return list(ranked[:TEST_TOP]) + [pool[i] for i in sorted(drawn)]


def completion_gain(zero: dict, chosen: dict) -> float:
    """The chosen trial's gain over trial 0 in completion, mm: (delta mean + delta best of 10) / 2, > 0 is better."""
    return ((zero["mean"] - chosen["mean"]) + (zero["best"] - chosen["best"])) / 2


def test_gate(ranked: list, checked: dict) -> tuple:
    """The gate before the test: (passed, why). Needs an adopted trial (rule 1) and the gain at both seeds."""
    zero = next((t for t in ranked if t.number == 0), None)
    if zero is None or not ranked or ranked[0].number == 0 or ranked[0].value >= zero.value:
        return False, "no trial below trial 0: nothing adopted, nothing to test"
    chosen = ranked[0]
    pair = [checked.get(str(n)) for n in (chosen.number, 0)]
    if not all(pair):
        return False, f"no seed-{CHECK_SEED} check of trials {chosen.number} and 0 yet (--seed-check)"
    if pair[0]["J"] >= pair[1]["J"]:
        return False, f"the sign does not hold with seed {CHECK_SEED}: nothing adopted"
    gains = (completion_gain(zero.user_attrs, chosen.user_attrs),
             completion_gain(pair[1]["numbers"], pair[0]["numbers"]))
    ok = min(gains) >= MIN_TEST_GAIN
    return ok, (f"completion gain of trial {chosen.number} over trial 0 {gains[0]:+.2f} / {gains[1]:+.2f} mm at seeds "
                f"{SEED} / {CHECK_SEED}, gate {MIN_TEST_GAIN:.1f} mm: " + ("passed" if ok else "not passed, no test"))


def leaders_from(results: Path, labels=REF_LABELS) -> dict:
    """The numbers of the reference rows in a completion results.jsonl, each the mean over the four occlusions:
    {label: {mean, best, apd, poses}}."""
    rows = [json.loads(line) for line in results.read_text().splitlines() if line.strip()]
    numbers = {}
    for label in labels:
        mine = [r for r in rows if r["label"] == label]
        if len(mine) != 4:
            raise RuntimeError(f"{label!r}: {len(mine)} occlusion(s) in {results}, 4 wanted")
        numbers[label] = dict(mean=sum(r["mpvpe_mean"] for r in mine) / 4, best=sum(r["mpvpe_min"] for r in mine) / 4,
                              apd=sum(r["apd"] for r in mine) / 4, poses=sorted({r["poses"] for r in mine}))
    return numbers


# ---- a trial ------------------------------------------------------------------------------------
def run(command: list, log: Path) -> None:
    with open(log, "a") as f:
        code = subprocess.call(command, stdout=f, stderr=subprocess.STDOUT, cwd=ROOT,
                               env={**os.environ, "PYTHONPATH": str(ROOT / "src")})
    if code != 0:
        script = next(Path(c).name for c in command if c.endswith(".py"))
        raise RuntimeError(f"{script} ended with code {code}, see {log}")


def train(study: str, p: dict, root: Path, device: str, seed: int = SEED, smoke: bool = False) -> Path:
    """Train the networks of a trial; the folder to evaluate (the run, or the composite of the experts)."""
    root.mkdir(parents=True, exist_ok=True)
    for configs, settings in trainings(study, p, smoke):
        run(train_command(configs, settings, root, device, seed), root / "train.log")
        for c in configs:
            if not (run_folder(root, c, seed) / "weights_ema.pt").is_file():
                raise RuntimeError(f"no EMA weights in {run_folder(root, c, seed)}, see {root / 'train.log'}")
            (run_folder(root, c, seed) / "train_state.pt").unlink(missing_ok=True)  # half the disk; no resuming
    if study == "net":
        return run_folder(root, "rdw", seed)
    run(composite_command(root, seed), root / "train.log")
    return root / "composite"


def evaluate(argv: list) -> dict:
    import evaluate as E
    code, got = E.call(None, argv, E.build_parser())
    if code != 0 or not got:
        raise RuntimeError(f"evaluate.py {' '.join(argv[:3])} ... ended with code {code}")
    return got


def evaluate_model(label: str, folder: Path, device: str, out: Path, split: str = "valid",
                   smoke: bool = False) -> dict:
    """The numbers of a model with the three protocols (the quick ones first, so a missing file shows early)."""
    commands = evaluation_commands(label, folder, device, out, split, smoke)
    name, argv = commands["denoising"]
    numbers = denoising_numbers(evaluate(argv)[name][1])
    name, argv = commands["generation"]
    row = evaluate(argv)[name][1]
    numbers.update(w=row["wasserstein"], recall=row.get("recall"), precision=row.get("precision"))
    if "log_likelihood" in row:
        numbers["log_likelihood"] = row["log_likelihood"]
    name, argv = commands["completion"]
    numbers.update(completion_numbers(evaluate(argv)[name][1]))
    gc.collect()
    return numbers


def line(numbers: dict) -> str:
    return (f"completion {numbers['mean']:.2f} / {numbers['best']:.2f} mm, APD {numbers['apd']:.2f} cm, "
            f"ES {numbers['es']:.2f}; W {numbers['w']:.2f}; denoising 40 / 100 mm {numbers.get('den40', math.nan):.2f}"
            f" / {numbers['den100']:.2f}")


def make_objective(args, tag: str):
    def objective(trial):
        p = suggest(trial, args.study)
        print(f"{tag} trial {trial.number:3d} START {p}", flush=True)
        start = time.perf_counter()
        root = args.study_dir / "trials" / f"trial_{trial.number:04d}"
        folder = train(args.study, p, root, args.device, smoke=args.smoke)
        trial.set_user_attr("model", str(folder))
        trial.set_user_attr("train_minutes", (time.perf_counter() - start) / 60)
        print(f"{tag} trial {trial.number:3d} trained in {(time.perf_counter() - start) / 60:.1f} min", flush=True)
        numbers = evaluate_model(f"{args.name} trial {trial.number}", folder, args.device, args.study_dir / "eval",
                                 smoke=args.smoke)
        for key, value in numbers.items():
            trial.set_user_attr(key, value)
        trial.set_user_attr("minutes", (time.perf_counter() - start) / 60)
        print(f"{tag} trial {trial.number:3d} DONE {scores(numbers, args.leaders)}: {line(numbers)}; "
              f"{(time.perf_counter() - start) / 60:.1f} min", flush=True)
        return objective_value(numbers, NORM)[0]
    return objective


class StopAfterFailures:
    """An Optuna callback that stops the worker after `limit` failed trials in a row (and remembers it)."""

    def __init__(self, limit: int):
        self.limit, self.states, self.stopped = limit, [], False

    def __call__(self, study, trial):
        import optuna
        self.states.append(trial.state)
        if len(self.states) >= self.limit and all(s == optuna.trial.TrialState.FAIL
                                                  for s in self.states[-self.limit:]):
            print(f"{self.limit} failed trial(s) in a row: this worker stops", flush=True)
            self.stopped = True
            study.stop()


# ---- study --------------------------------------------------------------------------------------
def create_study(args, worker: int = 0):
    import optuna
    cfg = STUDIES[args.study]
    sampler = optuna.samplers.TPESampler(seed=SEED + worker, multivariate=True, constant_liar=True,
                                         n_startup_trials=cfg["n_startup"])
    args.study_dir.mkdir(parents=True, exist_ok=True)
    storage = optuna.storages.RDBStorage(f"sqlite:///{args.study_dir / 'optuna.db'}",
                                         engine_kwargs={"connect_args": {"timeout": 120}})
    study = optuna.create_study(study_name=args.name, storage=storage, load_if_exists=True, direction="minimize",
                                sampler=sampler)
    if not study.trials:
        study.enqueue_trial(cfg["reference"])
    return study


def ranked_trials(args) -> tuple:
    """(complete trials by J, best first; the others); a study without a database is not created here."""
    import optuna
    if not (args.study_dir / "optuna.db").is_file():
        print(f"no database {args.study_dir / 'optuna.db'}", file=sys.stderr)
        return [], []
    trials = create_study(args).get_trials(deepcopy=False)
    done = [t for t in trials if t.state == optuna.trial.TrialState.COMPLETE]
    return sorted(done, key=lambda t: t.value), [t for t in trials if t.state != optuna.trial.TrialState.COMPLETE]


def unique(trials: list) -> list:
    """The trials without repeats, in order (a FrozenTrial cannot be hashed: its params are a dict)."""
    seen = set()
    return [t for t in trials if not (t.number in seen or seen.add(t.number))]


def seed_check_file(args) -> Path:
    return args.study_dir / f"seed{CHECK_SEED}.json"


def summary(args) -> None:
    ranked, others = ranked_trials(args)
    print(f"{args.name}: {len(ranked)} complete of {args.n_trials} planned, {len(others)} other "
          f"({', '.join(f'{t.number} {t.state.name}' for t in others) or 'none'})")
    if not ranked:
        return
    leaders = args.leaders or NORM
    print(f"\nby J (validation; %, mm, cm, deg, mm); "
          + (f"leaders {leaders}" if args.leaders else f"J* and G* against NORM {NORM}: the leaders are not filled in"))
    print(f"{'rank':>4} {'trial':>5}  {'params':<52} {'J':>7} {'G':>7}   mean /  best   APD    ES      W  den100   min")
    for rank, t in enumerate(ranked, 1):
        a = t.user_attrs
        params = ", ".join(f"{k} {v:.3g}" for k, v in t.params.items())
        j, g = objective_value(a, leaders)
        print(f"{rank:4d} {t.number:5d}  {params:<52} {j:+7.2f} {g:+7.2f}  "
              f"{a['mean']:6.2f} / {a['best']:5.2f} {a['apd']:5.2f} {a['es']:5.2f} {a['w']:6.2f} {a['den100']:6.2f}"
              f" {a.get('minutes', math.nan):5.1f}")
    zero = next((t for t in ranked if t.number == 0), None)
    chosen = ranked[0]
    if zero is not None:
        print("\ngaps to the leaders (%), " + ", ".join(KEYS))
        for t in unique([zero] + ranked[:3]):
            g = gaps(t.user_attrs, leaders)
            print(f"  trial {t.number:3d}: " + "  ".join(f"{k} {g[k]:+6.2f}" for k in KEYS))
    j = {t.number: objective_value(t.user_attrs, leaders)[0] for t in ranked}
    print(f"\nrule 1: the lowest J is trial {chosen.number} ({j[chosen.number]:+.2f}%)"
          + (f"; trial 0 has {j[0]:+.2f}%" if zero else "; trial 0 is not complete"))
    if zero is None or chosen.value >= zero.value:
        print("  nothing below trial 0: no adoption")
    else:
        checked = json.loads(seed_check_file(args).read_text()) if seed_check_file(args).is_file() else {}
        pair = [checked.get(str(n)) for n in (chosen.number, 0)]
        if all(pair):
            gain = pair[0]["J"] - pair[1]["J"]
            print(f"  seed {CHECK_SEED}: J of trial {chosen.number} minus trial 0's {gain:+.2f} "
                  f"(seed {SEED}: {chosen.value - zero.value:+.2f}): "
                  + ("the sign holds" if gain < 0 else "the sign does not hold, no adoption"))
        else:
            print(f"  a candidate: next --seed-check (its settings and trial 0's with seed {CHECK_SEED})")
    rows = test_rows([t.number for t in ranked])
    checked = json.loads(seed_check_file(args).read_text()) if seed_check_file(args).is_file() else {}
    passed, why = test_gate(ranked, checked)
    print(f"gate before adoption and the test: {why}" + ("; ADOPTED" if passed else "; the current model stays"))
    print(f"rule 2, the test rows (once each, when the study is complete and the gate passed): trials {rows}")


def seed_check(args) -> int:
    """Rule 1: the chosen trial's settings and trial 0's, trained with CHECK_SEED and evaluated as the trials."""
    ranked, _ = ranked_trials(args)
    if len(ranked) < args.n_trials:
        print(f"{len(ranked)} of {args.n_trials} trials complete: the study is not finished", file=sys.stderr)
        return 2
    path = seed_check_file(args)
    checked = json.loads(path.read_text()) if path.is_file() else {}
    zero = [t for t in ranked if t.number == 0]
    if not zero:
        print("trial 0 is not complete: nothing to compare with", file=sys.stderr)
        return 2
    for t in unique([ranked[0], *zero]):
        if str(t.number) in checked:
            continue
        root = args.study_dir / f"seed{CHECK_SEED}" / f"trial_{t.number:04d}"
        print(f"trial {t.number} {t.params}, seed {CHECK_SEED}: training", flush=True)
        folder = train(args.study, t.params, root, args.device, CHECK_SEED)
        numbers = evaluate_model(f"{args.name} seed{CHECK_SEED} trial {t.number}", folder, args.device,
                                 args.study_dir / "eval")
        checked[str(t.number)] = dict(params=t.params, model=str(folder), J=objective_value(numbers, NORM)[0],
                                      numbers=numbers)
        path.write_text(json.dumps(checked, indent=1))
        print(f"trial {t.number}, seed {CHECK_SEED}: {scores(numbers, args.leaders)}: {line(numbers)}", flush=True)
    summary(args)
    return 0


def test(args) -> int:
    """Rule 2: the test rows with every protocol of the test (cached, so a second call only reports)."""
    ranked, _ = ranked_trials(args)
    if len(ranked) < args.n_trials:
        print(f"{len(ranked)} of {args.n_trials} trials complete: the study is not finished", file=sys.stderr)
        return 2
    checked = json.loads(seed_check_file(args).read_text()) if seed_check_file(args).is_file() else {}
    passed, why = test_gate(ranked, checked)
    print(f"gate before the test: {why}", flush=True)
    if not passed and not args.force:
        print("no test (--force runs it anyway; the report must say so)", file=sys.stderr)
        return 3
    rows = test_rows([t.number for t in ranked])
    rank = {t.number: k for k, t in enumerate(ranked, 1)}
    print(f"the test rows of {args.name}: trials {rows} (validation ranks {[rank[n] for n in rows]})", flush=True)
    out = {}
    for number in rows:
        t = next(t for t in ranked if t.number == number)
        out[number] = evaluate_model(f"{args.name} trial {number}", Path(t.user_attrs["model"]), args.device,
                                     args.study_dir / "eval", split="test")
        print(f"trial {number} (validation rank {rank[number]}, J {t.value:+.2f}%), test: {line(out[number])}",
              flush=True)
    (args.study_dir / "test.json").write_text(json.dumps({str(k): v for k, v in out.items()}, indent=1))
    return 0


def dry_run(args) -> None:
    p = STUDIES[args.study]["reference"]
    root = args.study_dir / "trials" / "trial_0000"
    print(f"{args.name}, trial 0 = {p}; space {STUDIES[args.study]['space']}")
    for configs, settings in trainings(args.study, p, args.smoke):
        print("  " + " ".join(train_command(configs, settings, root, args.device)[1:]))
    folder = run_folder(root, "rdw")
    if args.study == "cascade":
        print("  " + " ".join(composite_command(root)[1:]))
        folder = root / "composite"
    for _, (_, argv) in evaluation_commands(f"{args.name} trial 0", folder, args.device, args.study_dir / "eval",
                                            smoke=args.smoke).items():
        print(f"  evaluate.py {' '.join(argv)}")
    print(f"leaders {args.leaders or LEADERS}, NORM {NORM}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--study", required=True, choices=sorted(STUDIES))
    parser.add_argument("--n-trials", type=int, default=None, help="complete trials wanted (default: the plan's)")
    parser.add_argument("--worker", type=int, default=0, help="the sampler's seed offset of this process")
    parser.add_argument("--device", default="cuda:0")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--summary", action="store_true")
    mode.add_argument("--seed-check", action="store_true",
                      help=f"rule 1: the chosen and trial 0 with seed {CHECK_SEED}")
    mode.add_argument("--test", action="store_true", help="rule 2: the test rows, every protocol of the test")
    parser.add_argument("--force", action="store_true", help="--test: run the rows although the gate fails")
    mode.add_argument("--leaders", action="store_true", dest="show_leaders",
                      help=f"the leaders' completion numbers from {REFS}")
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--smoke", action="store_true", help="one tiny trial: a few steps, 20 poses, 4 sequences")
    parser.add_argument("--root", default=STUDY_DIR, help="the folder of the studies, one subfolder per study")
    args = parser.parse_args()
    if args.show_leaders:
        for label, n in leaders_from(Path(REFS).expanduser() / "valid" / "results.jsonl").items():
            print(f"{label}: mean {n['mean']:.3f}, best {n['best']:.3f} mm, APD {n['apd']:.3f} cm, poses {n['poses']}")
        return 0
    args.name = f"regularization_{args.study}" + ("_smoke" if args.smoke else "")
    args.study_dir = Path(args.root).expanduser() / args.study / ("smoke" if args.smoke else "")
    args.n_trials = 1 if args.smoke else args.n_trials or STUDIES[args.study]["n_trials"]
    args.leaders = None if None in LEADERS.values() else dict(LEADERS)
    if args.device.startswith("cuda") and not (args.dry_run or args.summary):
        import torch
        torch.cuda.set_device(torch.device(args.device))  # a call that names no GPU lands here, not on GPU 0
    if args.dry_run:
        dry_run(args)
        return 0
    if args.summary:
        summary(args)
        return 0
    if args.seed_check:
        return seed_check(args)
    if args.test:
        return test(args)
    import optuna
    tag = f"[{args.study} w{args.worker}]"
    study = create_study(args, args.worker)
    stop = optuna.study.MaxTrialsCallback(args.n_trials, states=(optuna.trial.TrialState.COMPLETE,))
    print(f"{tag} {args.name} in {args.study_dir}, device {args.device}, {args.n_trials} complete trials wanted",
          flush=True)
    failures = StopAfterFailures(1 if args.smoke else MAX_FAILS)
    study.optimize(make_objective(args, tag), callbacks=[stop, failures], catch=(Exception,))
    return 1 if failures.stopped else 0


if __name__ == "__main__":
    sys.exit(main())
