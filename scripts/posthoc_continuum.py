"""Post-hoc continua of the regularized cascades: the weights of trained experts mixed smoothly in log t
(hp.models.continuum.from_cascade, no training), evaluated as the trials of the regularization studies
(scripts/tune_regularization.py: completion on V4, generation, denoising; the objective J), and the rows for the test.
Plan and rule: docs/noise_expert_plan.md, "Post-hoc continua of the regularized cascades".

    python scripts/posthoc_continuum.py build                              # CPU; about a minute per row
    python scripts/posthoc_continuum.py eval --part 0/2 --device cuda:0    # every second row, from the first
    python scripts/posthoc_continuum.py eval --part 1/2 --device cuda:1
    python scripts/posthoc_continuum.py summary                            # the questions, the pool by J, the test
    python scripts/posthoc_continuum.py test --device cuda:0               # the test rows (after the user's yes)

The gate before the test (2026-12-15, after the test of study cascade; plan "Post-hoc continua ..."): a row goes to
the test only if its gain in completion over cascade trial 0 (kx123's settings) on V4, h = (delta mean + delta best
of 10) / 2, is at least GATE mm at seed 10 and at seed 11. The seed-11 row is the same continuum built from study
cascade's seed check (pc_c18s11_l0.5 from seed11/trial_0018); it is a check, not in the pool.

    python scripts/posthoc_continuum.py build                              # builds the missing rows, the check too
    python scripts/posthoc_continuum.py eval --only pc_c18s11_l0.5 --device cuda:0
    python scripts/posthoc_continuum.py gate                               # exit code 0 if pc_c18_l0.5 passes
    python scripts/posthoc_continuum.py test --only pc_c18_l0.5 --device cuda:0   # once, only after the gate

Every command takes --out (default ~/data/experiments/noise_expert/posthoc): the folder of the models, the evaluations
and the results.

Rows (16), each a continuum built from an rsgm_multiband whose experts were fine-tuned from s10:
- A, smoothing on the regularized cascades: the composites of trial 0 (kx123's settings) and of the 10 best trials by
  J of study "cascade", at length 1.0 (pc_c<trial>_l1.0);
- B, the length on the best trial (18): 0.5, 2.0, 100 (pc_c18_l<length>; at 100 one averaged network below 0.06);
- C, more experts: the grid cascades g5_1024x2_d01_s10 and g7_1024x2_d01_s10 at length 1.0 (pc_g5_l1.0, pc_g7_l1.0).
Wider or deeper experts (2048, 512 x 5) were trained from scratch, not from s10, so their weights cannot be mixed.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import tune_regularization as R  # noqa: E402

STUDIES = Path(R.STUDY_DIR).expanduser()
GRID = Path("~/data/experiments/noise_expert/grid/composites").expanduser()
OUT = Path("~/data/experiments/noise_expert/posthoc").expanduser()  # models/<row>, eval/part<k>, results/<row>.json
TOP = [18, 17, 12, 14, 15, 19, 13, 11, 16, 7]  # the 10 best trials of study cascade by J (its --summary, 2026-12-15)
GATE = 1.0  # mm, as MIN_TEST_GAIN of scripts/tune_regularization.py (branch experimental/regularization)
SEED11 = STUDIES / "cascade" / "seed11.json"  # study cascade's seed check: trials 0 and 18 retrained with seed 11
CHECKS = {"pc_c18s11_l0.5": (STUDIES / "cascade" / "seed11" / "trial_0018" / "composite", 0.5)}
GATED = {"pc_c18_l0.5": "pc_c18s11_l0.5"}  # row -> its seed-11 check
TESTED = {"cascade trial 18", "cascade trial 17", "cascade trial 12", "cascade trial 11", "cascade trial 16"}
# ^ the rows of study cascade's own test (rule 2 of scripts/tune_regularization.py), run on workstation2 since
#   2026-12-15: on the test already, not run again here


def rows() -> dict:
    """row -> (the cascade's folder, length)."""
    out = {f"pc_c{k}_l1.0": (STUDIES / "cascade" / "trials" / f"trial_{k:04d}" / "composite", 1.0) for k in [0] + TOP}
    out.update({f"pc_c18_l{l}": (STUDIES / "cascade" / "trials" / "trial_0018" / "composite", float(l))
                for l in ("0.5", "2.0", "100")})
    out.update({f"pc_g{k}_l1.0": (GRID / f"g{k}_1024x2_d01_s10", 1.0) for k in (5, 7)})
    return out


def every_row() -> dict:
    """The rows and the seed checks (built and evaluated alike; only the rows enter the pool)."""
    return {**rows(), **CHECKS}


def label(row: str) -> str:
    return f"posthoc {row}"


def result_file(row: str) -> Path:
    return OUT / "results" / f"{row}.json"


def poses(n: int = 64):
    """The first n V4 poses as rotation matrices of the model's joints."""
    import roma
    import torch
    from hp.evaluation.completion import KEEP
    q = torch.load(Path(R.V4).expanduser() / "PoseDFlow_valid.pt", weights_only=True)[:n]
    return roma.unitquat_to_rotmat(q[:, 1:22].float())[:, KEEP]


def cmd_build(args):
    import torch
    from hp.models.continuum import from_cascade
    from hp.models.io import load_model, save_model
    for row, (source, length) in every_row().items():
        folder = OUT / "models" / row
        if (folder / "weights_ema.pt").is_file():
            print(f"{row}: exists, {folder}")
            continue
        if not (source / "model.json").is_file():
            print(f"{row}: no cascade at {source}, skipped", flush=True)
            continue
        cascade = load_model(source, weights="weights_ema")
        model = from_cascade(cascade, length)
        if row.endswith("_l1.0"):  # a check per cascade: a short length gives the cascade back
            sharp = from_cascade(cascade, 1e-3)
            x = poses().to(next(cascade.parameters()).dtype)
            with torch.no_grad():
                gap = max(((sharp.score(x, torch.full((64,), t0)) - cascade.score(x, torch.full((64,), t0))).abs().max()
                           / cascade.score(x, torch.full((64,), t0)).abs().max()).item()
                          for t0 in (0.003, 0.01, 0.04))
            print(f"{row}: length 1e-3 against the cascade, max relative difference {gap:.1e}", flush=True)
        save_model(model, folder, "weights")
        save_model(model, folder, "weights_ema")
        print(f"{row}: written to {folder} (from {source}, length {length}, centres "
              f"{[round(c, 5) for c in model.centres.exp().tolist()]})", flush=True)


def cmd_eval(args):
    import torch
    if args.device.startswith("cuda"):
        torch.cuda.set_device(torch.device(args.device))
    k, n = map(int, args.part.split("/"))
    names = [r for i, r in enumerate(every_row()) if i % n == k and (not args.only or r in args.only)]
    (OUT / "results").mkdir(parents=True, exist_ok=True)
    for row in names:
        folder = OUT / "models" / row
        if result_file(row).is_file():
            print(f"{row}: done before", flush=True)
            continue
        if not (folder / "weights_ema.pt").is_file():
            print(f"{row}: no model at {folder}, skipped", flush=True)
            continue
        numbers = R.evaluate_model(label(row), folder, args.device, OUT / "eval" / f"part{k}")  # one folder per process
        result_file(row).write_text(json.dumps(dict(model=str(folder), numbers=numbers), indent=1))
        print(f"{row}: {R.scores(numbers, R.LEADERS)}: {R.line(numbers)}", flush=True)


def study_rows(study: str) -> dict:
    """'<study> trial <n>' -> numbers, the complete trials of a regularization study."""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    db = STUDIES / study / "optuna.db"
    if not db.is_file():
        return {}
    s = optuna.load_study(study_name=f"regularization_{study}", storage=f"sqlite:///{db}")
    return {f"{study} trial {t.number}": t.user_attrs for t in s.trials if t.state.name == "COMPLETE"}


def pool() -> dict:
    """Every model with J on the V4 validation: the two studies' trials and the rows here."""
    out = {**study_rows("net"), **study_rows("cascade")}
    for row in rows():
        if result_file(row).is_file():
            out[row] = json.loads(result_file(row).read_text())["numbers"]
    return out


def tested() -> set:
    done = set(TESTED)
    for study in ("net", "cascade"):
        f = STUDIES / study / "test.json"
        if f.is_file():
            done |= {f"{study} trial {k}" for k in json.loads(f.read_text())}
    f = OUT / "test.json"
    if f.is_file():
        done |= set(json.loads(f.read_text()))
    return done


def j(numbers: dict) -> float:
    return R.objective_value(numbers, R.LEADERS)[0]


def cmd_summary(args):
    everything = pool()
    mine = {r: everything[r] for r in rows() if r in everything}
    print(f"post-hoc rows: {len(mine)} of {len(rows())} evaluated (validation; J and gaps in %, mm, cm, deg)\n")
    print("| row | J | mean | best of 10 | APD | W | den100 | its cascade (hard) | J of the cascade | ΔJ |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    deltas = {}
    for row, n in mine.items():
        hard = f"cascade trial {row[4:].split('_')[0]}" if row.startswith("pc_c") else None
        dj = j(n) - j(everything[hard]) if hard in everything else None
        if hard and row.endswith("_l1.0") and dj is not None:
            deltas[row] = dj
        print(f"| {row} | {j(n):+.2f} | {n['mean']:.2f} | {n['best']:.2f} | {n['apd']:.2f} | {n['w']:.2f} | "
              f"{n['den100']:.2f} | {hard or ''} | {'' if dj is None else f'{j(everything[hard]):+.2f}'} | "
              f"{'' if dj is None else f'{dj:+.2f}'} |")
    a = [f"pc_c{k}_l1.0" for k in [0] + TOP]
    if all(r in deltas for r in a):
        neg = sum(deltas[r] < 0 for r in a)
        mean = sum(deltas[r] for r in a) / len(a)
        verdict = ("smoothing helps the regularized cascades" if neg >= 9 else
                   "smoothing hurts the regularized cascades" if neg <= 2 else "no consistent effect of smoothing")
        print(f"\nRule A (length 1.0 against the same cascade with hard switches, {len(a)} cascades): ΔJ < 0 in {neg} "
              f"of {len(a)}, mean ΔJ {mean:+.2f}%: {verdict}.")
    else:
        print(f"\nRule A: waits for all {len(a)} rows of A ({sum(r in deltas for r in a)} so far).")
    ref = everything.get("pc_c0_l1.0")
    if ref:
        for r in ("pc_g5_l1.0", "pc_g7_l1.0", "pc_c18_l1.0"):
            if r in everything:
                print(f"C/A, descriptive: {r} minus pc_c0_l1.0 (kx123's settings, 3 experts): "
                      f"ΔJ {j(everything[r]) - j(ref):+.2f}%")
    ranked = sorted(everything, key=lambda r: j(everything[r]))
    done = tested()
    print(f"\nThe pool by J (validation; {len(ranked)} models: studies net and cascade, the rows here); top 10:")
    for i, r in enumerate(ranked[:10], 1):
        print(f"  {i:2d}. {r:<22} J {j(everything[r]):+.2f}%{'   on the test' if r in done else ''}")
    if len(mine) < len(rows()):
        print(f"\nThe test rows wait for every row here ({len(mine)} of {len(rows())}).")
        return
    chosen = R.test_rows(ranked)
    print(f"\nRule for the test (ranks 1-3 and 2 drawn with seed 0 from ranks 4-10): "
          + ", ".join(f"{r} (rank {ranked.index(r) + 1}{', on the test' if r in done else ''})" for r in chosen))
    todo = [r for r in chosen if r not in done]
    print(f"to run once on the test: {todo or 'none'}")


def gain(numbers: dict, reference: dict) -> float:
    """h in mm: (delta mean + delta best of 10) / 2, negative = better than the reference."""
    return (numbers["mean"] - reference["mean"] + numbers["best"] - reference["best"]) / 2


def gate(row: str) -> tuple:
    """(passed, why): the gain over cascade trial 0 of the same seed is at least GATE mm at seeds 10 and 11."""
    check = GATED.get(row)
    if check is None:
        return False, f"{row}: no seed check, no gate"
    everything = pool()
    if row not in everything or "cascade trial 0" not in everything:
        return False, f"{row}: not evaluated at seed 10"
    if not result_file(check).is_file() or not SEED11.is_file():
        return False, f"{row}: the seed-11 check {check} is not evaluated"
    h10 = gain(everything[row], everything["cascade trial 0"])
    h11 = gain(json.loads(result_file(check).read_text())["numbers"], json.loads(SEED11.read_text())["0"]["numbers"])
    ok = h10 <= -GATE and h11 <= -GATE
    return ok, (f"{row}: h against cascade trial 0 on V4 {h10:+.2f} mm (seed 10), {h11:+.2f} mm (seed 11, {check}); "
                f"gate -{GATE:.1f} mm at both: {'passed' if ok else 'not passed, no test'}")


def cmd_gate(args):
    ok = True
    for row in GATED:
        passed, why = gate(row)
        print(why)
        ok &= passed
    return 0 if ok else 1


def cmd_test(args):
    import torch
    if args.device.startswith("cuda"):
        torch.cuda.set_device(torch.device(args.device))
    everything = pool()
    if any(r not in everything for r in rows()):
        print("not every row is evaluated: no test", file=sys.stderr)
        return 2
    ranked = sorted(everything, key=lambda r: j(everything[r]))
    todo = [r for r in (args.only or R.test_rows(ranked)) if r not in tested()]
    if args.only:  # rows named by hand: each must pass the gate
        for r in todo:
            passed, why = gate(r)
            print(why, flush=True)
            if not passed:
                return 1
    path = OUT / "test.json"
    out = json.loads(path.read_text()) if path.is_file() else {}
    for r in todo:
        if r.startswith("pc_"):
            folder = OUT / "models" / r
        else:  # a trial of a study: its own model
            study, _, n = r.split()
            folder = STUDIES / study / "trials" / f"trial_{int(n):04d}" / ("composite" if study == "cascade" else
                                                                         "")
            if study == "net":
                folder = R.run_folder(folder, "rdw")
        out[r] = R.evaluate_model(label(r) if r.startswith("pc_") else f"regularization_{r}", folder, args.device,
                                  OUT / "eval", split="test")
        path.write_text(json.dumps(out, indent=1))
        print(f"{r} (validation rank {ranked.index(r) + 1}), test: {R.line(out[r])}", flush=True)
    return 0


def main():
    global OUT
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--out", default=str(OUT), help="the folder written (models/, eval/, results/, test.json)")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build", parents=[common])
    e = sub.add_parser("eval", parents=[common])
    e.add_argument("--part", default="0/1", help="k/n: rows k, k + n, ... (one process per GPU)")
    e.add_argument("--only", nargs="+", choices=list(every_row()))
    e.add_argument("--device", default="cuda:0")
    sub.add_parser("summary", parents=[common])
    sub.add_parser("gate", parents=[common])
    t = sub.add_parser("test", parents=[common])
    t.add_argument("--only", nargs="+", choices=list(GATED), help="these rows only, each after its gate")
    t.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    OUT = Path(args.out).expanduser()
    return {"build": cmd_build, "eval": cmd_eval, "summary": cmd_summary, "gate": cmd_gate,
            "test": cmd_test}[args.cmd](args) or 0


if __name__ == "__main__":
    sys.exit(main())
