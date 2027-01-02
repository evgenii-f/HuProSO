"""Rarity weights in the experts only: does the cascade keep the gain of data weighting on rare poses without its cost
in generation? VALIDATION only, one setting.

Why: one network trained with rarity weights (docs/experiments/2026-11-22_data_weighting.md) is a trade: the rarest
fifth of the validation poses is completed 4.4 mm better, but generation pays (beta 3.3: W 14.52 -> 17.31 deg,
FID_val 0.036 -> 0.074), because the weights change the density the network learns. In the cascade the mass of the
samples is set by the base above t 0.06 (the samples "stay the base's", 2026-12-02 report; the 1536x6 checkpoint at
20k moved APD by +0.40 cm while the experts move it by -1.7%), and the experts below 0.06 set the local fit that
completion uses. So weights in the experts only might keep the gain on rare poses with the base's generation.

Rows:
    kx123        the cascade (control): s10 above 0.06, E1-E3 fine-tuned from s10 (kx_e1..3, seed 10)
    kx123_b3.3   the same cascade, experts trained with the same recipe and seed plus the rarity weights of
                 beta 3.3 (data_weighting/weights_b3.3.pt: ESS 0.39 N, 9.9% of the poses at the cap 10, 14.2% at
                 the floor 0.1); the base is s10, unchanged
beta 3.3 is the strong setting of the data-weighting line (two seeds, the one put on the test); no other beta is run.

Rule, written 2026-12-29 before any run, agreed with the user:
    Rare poses.  The rarest fifth of the 1000 V4 poses (200 poses, the largest rarity: rarity.py's measure, the RMS
                 angle per joint to the 5th nearest c100 training pose; fixed by `rarity` before any completion).
    Better.      At t14 or at t91r5, h = (d mean + d best of 10) / 2 on the rarest fifth is below -2 mm with its paired
                 95% bootstrap interval below 0, and
    no harm      on all 1000 poses h is at most +1 mm at both points, and in generation (own sampler, 8601
                 validation poses, against the kx123 row of generation_b1536 made on workstation1) FID_val is at
                 most 0.0025 and W at most 0.10 deg higher.
    Decision.    All three hold: a candidate for the test (5000 poses, t14) once, after the user's yes. Otherwise
                 kx123 stays and the result is recorded as measured.
    For scale: kx123 with its experts' seed 11 differs from kx123 by -0.26 mm in the mean on V4.
What it cannot show: V4 gains below t 0.06 have not carried over to the test before (pc_c18, scr2k), so even a pass
is a reason for one test, not a result; one seed; 3DPW is a test set and is not used.

Commands (workstation1, from the root, PYTHONPATH=src):
    python explore/noise_expert/expert_weighting.py rarity                  # rarity of the V4 poses, seconds
    python explore/noise_expert/expert_weighting.py train --device cuda:0   # 3 experts, about 5 min
    python explore/noise_expert/expert_weighting.py build                   # the cascade folder, seconds
    python explore/noise_expert/expert_weighting.py v4 --device cuda:0      # V4 at t14 and t91r5, about 40 min
    python explore/noise_expert/expert_weighting.py generation --device cuda:0   # about 30 min
    python explore/noise_expert/expert_weighting.py all --device cuda:0     # all five in order
    python explore/noise_expert/expert_weighting.py summary                 # tables and the rule (Mac)
The rule was not met (2027-01-02); the user asked for the test row all the same, outside the rule, once:
    python explore/noise_expert/expert_weighting.py test --device cuda:0    # 5000 test poses at t14, hours
Outputs (new): noise_expert/weighting_b3.3/rsgm_posedflow_kx_e{1,2,3}_s10/run_0001, noise_expert/band/kx123_b3.3,
noise_expert/weighting_b3.3/v4_rarity.pt, completion/cache/valid/kx123_b3.3_V4_{t14,t91r5},
generation_b1536/valid/kx123_b3_3 (a new row beside kx123's), noise_expert/weighting_b3.3/summary.md.
Every step skips what is already there.
"""
import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "explore/noise_expert"), str(ROOT / "explore/evaluation/data_weighting")]

EXP = Path("~/data/experiments").expanduser()
OUT = EXP / "noise_expert/weighting_b3.3"
WEIGHTS = "~/data/experiments/data_weighting/weights_b3.3.pt"
S10 = EXP / "factorial/rsgm_posedflow_fact_RDW_s10/run_0001"
EXPERTS = [OUT / f"rsgm_posedflow_kx_e{e}_s10/run_0001" for e in (1, 2, 3)]
CASCADE = EXP / "noise_expert/band/kx123_b3.3"
EDGES = ["0.006", "0.02", "0.06"]
LABEL = "kx123_b3.3"
V4 = Path("~/data/AMASS_rotations_v4").expanduser()
C10 = Path("~/data/AMASS_rotations_posedflow_c10/PoseDFlow_train.pt").expanduser()
POINT = "RDW b0 factorial/rsgm_posedflow_fact_RDW_s10, rsgm_inpaint_mean_apd_rdw_b0_wide t14"  # = expert_grid.py
SETTINGS = {"t14": [], "t91r5": ["--set", "resample=5", "guidance=0.03330060246460422"]}
OCCS = ("left_leg", "legs", "arms", "trunk")
CACHE = EXP / "completion/cache"
GENERATION = EXP / "generation_b1536"
RARE_SHARE, RARE_GAIN, ALL_HARM, FID_BAND, W_BAND = 0.2, 2.0, 1.0, 0.0025, 0.10


def run(argv):
    print("+", " ".join(argv), flush=True)
    subprocess.run(argv, check=True, cwd=ROOT)


def finished(run_dir: Path) -> bool:
    return (run_dir / "weights_ema.pt").is_file() and '"finished": true' in (run_dir / "status.json").read_text() \
        if (run_dir / "status.json").is_file() else False


def cmd_rarity(args):
    """Rarity of the V4 poses as rarity.py measures the training poses (no pose is excluded: none is in c100)."""
    path = OUT / "v4_rarity.pt"
    if path.exists():
        print(f"{path}: there")
        return
    from rarity import JOINTS, K, REF_STRIDE, matrices
    ref = matrices(torch.as_tensor(torch.load(C10, weights_only=True)))[::REF_STRIDE].to(args.device)
    q = matrices(torch.as_tensor(torch.load(V4 / "PoseDFlow_valid.pt", weights_only=True))).to(args.device)
    kth = torch.cat([(c @ ref.T).topk(K, dim=1).values[:, -1] for c in q.split(250)])
    j = len(JOINTS)
    chord2 = (6 * j - 2 * kth).clamp_min(0) / j
    r = torch.acos((1 - chord2 / 4).clamp(-1, 1)).rad2deg().cpu()
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(r, tmp)
    os.replace(tmp, path)
    rare = r >= torch.quantile(r, 1 - RARE_SHARE)
    print(f"V4 rarity (deg): median {r.median():.2f}, rarest fifth from {r[rare].min():.2f} ({int(rare.sum())} poses)")


def cmd_train(args):
    if all(finished(r) for r in EXPERTS):
        print("experts: there")
        return
    run([sys.executable, "-u", "scripts/train_rsgm_posedflow.py", "--config", "kx_e1", "kx_e2", "kx_e3", "--seeds", "10",
         "--run-root", str(OUT), "--device", args.device, f"train.sample_weights={WEIGHTS}"])


def cmd_build(args):
    if CASCADE.exists():
        print(f"{CASCADE}: there")
        return
    run([sys.executable, "scripts/make_band_model.py", "--base", str(S10), "--expert", *map(str, EXPERTS),
         "--t-s", *EDGES, "--out", str(CASCADE)])


def v4_dir(label, point):
    return CACHE / "valid" / f"{label}_V4_{point}"


def cmd_v4(args):
    for point, extra in SETTINGS.items():
        if all((v4_dir(LABEL, point) / f"{o}_metrics.pt").exists() for o in OCCS):
            print(f"{LABEL} V4 {point}: there")
            continue
        run([sys.executable, "-u", "scripts/evaluate.py", "completion", "--run", f"{LABEL} V4 {point}={CASCADE}",
             "--like", POINT, *extra, "--split", "valid", "--rotations", str(V4), "--device", args.device])


def gen_dir(label):
    """The folder of a row in evaluate.py's generation cache (hp.evaluation.pareto.slug: kx123_b3.3 -> kx123_b3_3)."""
    return re.sub(r"[^A-Za-z0-9]+", "_", label).strip("_")


def cmd_generation(args):
    if (GENERATION / "valid" / gen_dir(LABEL) / "likelihood.json").exists():
        print(f"generation {LABEL}: there")
        return
    run([sys.executable, "-u", "scripts/evaluate.py", "generation", "--run", f"{LABEL}={CASCADE}", "--like", "own",
         "--split", "valid", "--out", str(GENERATION), "--device", args.device])


def cmd_test(args):
    """The test row outside the rule (the user's decision, 2027-01-02): t14, 5000 test poses, as kx123 T t14."""
    if all((CACHE / f"{LABEL}_T_t14" / f"{o}_metrics.pt").exists() for o in OCCS):
        print(f"{LABEL} T t14: there")
        return
    run([sys.executable, "-u", "scripts/evaluate.py", "completion", "--run", f"{LABEL} T t14={CASCADE}", "--like", POINT,
         "--together", "--batch", "250", "--split", "test", "--device", args.device])


def test_summary(say, rng):
    rows = [f"{n}_T_t14" for n in ("kx123", LABEL)]
    if not all((CACHE / r / f"{o}_metrics.pt").exists() for r in rows for o in OCCS):
        say("\nTest: not there")
        return
    import torch as _t
    say("\nTEST, outside the rule (5000 poses, t14, --together --batch 250; per occlusion and all)\n")
    say("| occlusion | kx123 | kx123_b3.3 | d mean [95%] | h [95%] |")
    say("|---|---|---|---|---|")
    per = {}
    for o in OCCS:
        m = []
        for r in rows:
            v = _t.load(CACHE / r / f"{o}_metrics.pt", weights_only=True)["plain"]
            e = v["mpvpe"].double()
            e = e * 1000 if e.mean() < 10 else e
            a = v["apd"].double()
            m.append((e.mean(1).numpy(), e.min(1).values.numpy(), (a * 100 if a.mean() < 1 else a).numpy()))
        per[o] = m
    groups = {o: [per[o]] for o in OCCS}
    groups["all"] = [per[o] for o in OCCS]
    for name, parts in groups.items():
        c = [np.mean([p[0][k] for p in parts], 0) for k in range(3)]
        n = [np.mean([p[1][k] for p in parts], 0) for k in range(3)]
        dm, h = n[0] - c[0], ((n[0] - c[0]) + (n[1] - c[1])) / 2
        (ml, mh), (hl, hh) = boot_ci(dm, rng), boot_ci(h, rng)
        say(f"| {name} | {c[0].mean():.2f} / {c[1].mean():.2f} / {c[2].mean():.2f} | {n[0].mean():.2f} / "
            f"{n[1].mean():.2f} / {n[2].mean():.2f} | {dm.mean():+.2f} [{ml:+.2f}, {mh:+.2f}] | "
            f"{h.mean():+.2f} [{hl:+.2f}, {hh:+.2f}] |")


def cmd_all(args):
    for step in (cmd_rarity, cmd_train, cmd_build, cmd_v4, cmd_generation):
        step(args)


def boot_ci(x, rng, n=2000):
    b = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)]
    return np.quantile(b, 0.025), np.quantile(b, 0.975)


def cmd_summary(args):
    import json
    from front_gap import per_pose
    lines = []

    def say(text=""):
        print(text)
        lines.append(text)

    r = torch.load(OUT / "v4_rarity.pt", weights_only=True).numpy()
    rare = r >= np.quantile(r, 1 - RARE_SHARE)
    labels = json.loads((V4 / "labels.json").read_text())
    rng = np.random.default_rng(0)
    say("All numbers VALIDATION (V4, 1000 poses, K = 10; mean / best of 10 in mm, APD in cm; h = (d mean + d best of "
        "10) / 2 against kx123, paired over poses, bootstrap 95%).\n")
    say("| point | poses | kx123 | kx123_b3.3 | h [95%] |")
    say("|---|---|---|---|---|")
    checks = {}
    for point in SETTINGS:
        if not all((v4_dir(n, point) / f"{o}_metrics.pt").exists() for n in ("kx123", LABEL) for o in OCCS):
            say(f"| {point} | not there | | | |")
            continue
        (cm, cb, ca), (nm, nb, na) = (per_pose(f"valid/{n}_V4_{point}") for n in ("kx123", LABEL))
        h = ((nm - cm) + (nb - cb)) / 2
        groups = {"all": np.ones(len(h), bool), "rarest fifth": rare, "other four fifths": ~rare}
        groups.update({d: np.array([x == d for x in labels]) for d in dict.fromkeys(labels)})
        for name, g in groups.items():
            lo, hi = boot_ci(h[g], rng)
            say(f"| {point} | {name} ({int(g.sum())}) | {cm[g].mean():.2f} / {cb[g].mean():.2f} / {ca[g].mean():.2f} | "
                f"{nm[g].mean():.2f} / {nb[g].mean():.2f} / {na[g].mean():.2f} | {h[g].mean():+.2f} [{lo:+.2f}, {hi:+.2f}] |")
        lo, hi = boot_ci(h[rare], rng)
        checks[f"rare gain {point}"] = bool(h[rare].mean() < -RARE_GAIN and hi < 0)
        checks[f"no harm all {point}"] = bool(h.mean() <= ALL_HARM)
    path = {n: GENERATION / "valid" / gen_dir(n) for n in ("kx123", LABEL)}
    if all((p / "generation.json").exists() and (p / "harness.json").exists() for p in path.values()):
        from hp.evaluation import generation as G
        rows = {}
        for n, p in path.items():
            rows[n] = G.numbers({s: json.loads((p / f"{s}.json").read_text())["result"]
                                 for s in ("generation", "harness") if (p / f"{s}.json").exists()})
        say("\nGeneration (own sampler, 8601 validation poses, workstation1)\n")
        say("| row | FID_val | APD (cm) | dNN (rad) | W (deg) | precision | recall |")
        say("|---|---|---|---|---|---|---|")
        for n, x in rows.items():
            say(f"| {n} | {x['FID_val']:.4f} ± {x['FID_val_ci']:.4f} | {x['APD']:.2f} ± {x['APD_ci']:.2f} | "
                f"{x['dNN']:.4f} | {x['wasserstein']:.2f} | {x['precision']:.2f} | {x['recall']:.2f} |")
        c, n = rows["kx123"], rows[LABEL]
        checks["no harm generation"] = bool(n["FID_val"] - c["FID_val"] <= FID_BAND
                                            and n["wasserstein"] - c["wasserstein"] <= W_BAND)
    else:
        say("\nGeneration: not there")
    need = [f"rare gain {p}" for p in SETTINGS]
    complete = len(checks) == 5
    passed = complete and any(checks[k] for k in need) and all(v for k, v in checks.items() if k not in need)
    say(f"\nRule: {checks} -> " + ("incomplete" if not complete else
                                    "PASSED: a candidate for one test after the user's yes" if passed else "not met"))
    test_summary(say, rng)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["rarity", "train", "build", "v4", "generation", "all", "test", "summary"])
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    {"rarity": cmd_rarity, "train": cmd_train, "build": cmd_build, "v4": cmd_v4, "generation": cmd_generation,
     "all": cmd_all, "test": cmd_test, "summary": cmd_summary}[args.command](args)


if __name__ == "__main__":
    main()
