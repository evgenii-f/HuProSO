"""The leaders of a study on fewer sequences, run again on more: the rule of config/denoising_tuning/
rsgm_rdw_window_{40,100}mm.yaml (chosen on the first 100 validation sequences, confirmed on all 200, of which 101-200
were not seen by the study). VALIDATION only.

For each study: its k best complete trials (Optuna database STUDY_DIR/<name>.db), their settings (the study's fixed
values and the trial's parameters) run on the first --sequences validation sequences with the same noise and seeds as
any study (run() with batch 10), and next to them the reference value given on the command line (the earlier best on
the same sequences). MPJPE / MPVPE in mm; the best of the k on the larger set is the candidate. Run from the root:

    PYTHONPATH=src python explore/evaluation/denoising_weights/confirm_top.py --device cuda:0 --k 3 --sequences 200 \\
        --studies rsgm_rdw_window_40mm=15.49 rsgm_rdw_window_100mm=27.67 \\
        --out ~/data/experiments/denoising/window_confirm
"""
import argparse
import json
import sys
import time
from pathlib import Path

import optuna

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
from tune_denoising import BATCH, SETTING_KEYS, STUDY_DIR, spec_of  # noqa: E402

from hp.evaluation.denoising import Body, build, gt_joints, metrics, noisy_joints, run, sequences  # noqa: E402


def leaders(name: str, k: int):
    storage = f"sqlite:///{Path(STUDY_DIR).expanduser() / f'{name}.db'}"
    study = optuna.load_study(study_name=name, storage=storage)
    done = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    return study.user_attrs["config"], sorted(done, key=lambda t: t.value)[:k]


def settings_of(config: dict, params: dict) -> dict:
    values = {**config["fixed"], **params}
    if "t_min_fraction" in values:
        values["t_min"] = values.pop("t_min_fraction") * values["t_max"]
    return {k: v for k, v in values.items() if k in SETTING_KEYS}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--studies", nargs="+", required=True, help="name=reference (mm on --sequences)")
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--sequences", type=int, default=200)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    body = Body(device=args.device)
    gt, _ = sequences("valid", n_valid=args.sequences)
    joints = gt_joints(gt, body)
    rows = []
    for item in args.studies:
        name, reference = item.split("=")
        config, trials = leaders(name, args.k)
        noisy = noisy_joints(joints, config["sigma"])
        model = build(spec_of(config["model"]), args.device)
        for trial in trials:
            start = time.perf_counter()
            pred = run(model, gt, noisy, config["sigma"], body, config["method"], BATCH, progress=False,
                       **settings_of(config, trial.params))
            m = metrics(pred, gt, noisy, body)
            row = dict(study=name, trial=trial.number, value_study=trial.value, params=trial.params,
                       mpjpe=float(m["mpjpe"].mean()), mpvpe=float(m["mpvpe"].mean()), reference=float(reference),
                       minutes=(time.perf_counter() - start) / 60)
            rows.append(row)
            print(f"{name:24s} trial {trial.number:3d}  on {config['sequences']}: {trial.value:6.2f}  on "
                  f"{args.sequences}: MPJPE {row['mpjpe']:6.2f}  MPVPE {row['mpvpe']:6.2f}  "
                  f"(reference {row['reference']:.2f}; {row['minutes']:.1f} min)", flush=True)
            (out / "confirm.json").write_text(json.dumps(dict(args=vars(args), rows=rows), indent=1))
        best = min((r for r in rows if r["study"] == name), key=lambda r: r["mpjpe"])
        verdict = "candidate for the test" if best["mpjpe"] < best["reference"] - 0.3 else "no gain over 0.3 mm"
        print(f"{name}: best on {args.sequences} is trial {best['trial']}, {best['mpjpe']:.2f} against "
              f"{best['reference']:.2f} mm: {verdict}", flush=True)
    print("written", out / "confirm.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
