"""Riemannian optimizers for RSGM and PoseD-Flow: the tables of the report. VALIDATION only.

Question: do the RSGM procedures gain from an optimizer that works on SO(3)^J (one second moment per joint, steps
R <- R exp(-lr m / (sqrt(v) + eps)): PoseD-Flow's RiemannianAdam, our SO3Adam) instead of Adam per coordinate?

  mesh recovery (SDS)   3DPW validation, 330 images, s10 trial 35, seeds 0-2: Adam against SO3Adam at three lr
                        (scripts/evaluate_hmr.py --pose-optimizer riemannian --pose-lr, branch
                        experimental/riemannian-sds-hmr), files hmr/valid3dpw/v3_rsds_*.json
  denoising (SDS)       200 validation chunks, the tuned settings of s10 at 40 and 100 mm, lr_R = f sqrt(6) lr_A,
                        f in 0.5, 1, 2 (explore/evaluation/denoising_weights/riemannian_adam.py, branch
                        experimental/riemannian-sds-denoise), file denoising/riemannian_adam/riemannian_adam.json
  completion (D-Flow)   PoseD-Flow's validation poses (AMASS_rotations_posedflow_c10, 1000 poses, K = 10):
                        PoseD-Flow's checkpoint, their protocol, with Adam and with RiemannianAdam; s10 at
                        rsgm_dflow_mean_apd_rdw_b0 trial 53 with RiemannianAdam at its lr and at 2.45 x
                        (scripts/evaluate.py completion --set optimizer=riemannian), cache completion/cache/valid

Rules, written before the runs: SDS keeps Adam unless SO3Adam's best lr wins by more than 1.0 mm PA-MPJPE (HMR) or
0.3 mm MPJPE / 0.5 mm MPVPE at a noise level (denoising). For PoseD-Flow the optimizer is not a choice: their code
(pose_completion.py) uses RiemannianAdam, so the row is run with it either way.

s10's Adam point is the Optuna trial (another random draw on the same poses), so its comparison is not paired.

    python explore/evaluation/riemannian_adam/summary.py
"""
import json
from pathlib import Path

import numpy as np
import torch

EXP = Path("~/data/experiments").expanduser()
HMR = EXP / "hmr" / "valid3dpw"
DENOISING = EXP / "denoising" / "riemannian_adam" / "riemannian_adam.json"
VALID = EXP / "completion" / "cache" / "valid"
STUDY = EXP / "completion" / "optuna" / "rsgm_dflow_mean_apd_rdw_b0.db"
OCCLUSIONS = ("left_leg", "legs", "arms", "trunk")
HMR_ROWS = {"Adam (trial 35)": "v3_rsds_adam", "SO3Adam lr 0.00968": "v3_rsds_so3_lr0.00968",
            "SO3Adam lr 0.01936": "v3_rsds_so3_lr0.01936", "SO3Adam lr 0.03871": "v3_rsds_so3_lr0.03871"}
COMPLETION_ROWS = ("PoseD-Flow their protocol, Adam", "PoseD-Flow their protocol, RiemannianAdam",
                   "RDW b0 s10 dflow t53, RiemannianAdam", "RDW b0 s10 dflow t53 lr x2.45, RiemannianAdam")


def interval(d, rng, n=2000):
    boot = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)]
    return "{:+.2f} [{:+.2f}, {:+.2f}]".format(d.mean(), *np.quantile(boot, [0.025, 0.975]))


def hmr(rng):
    print("\nMesh recovery, 3DPW validation, 330 images, s10 SDS trial 35, seeds 0-2 (mm)\n")
    print("| pose optimizer | PA-MPJPE, mean over seeds (sd) | MPJPE | PCK@50 | - Adam, paired over images [95%] |")
    print("|---|---|---|---|---|")
    per = {}
    for label, name in HMR_ROWS.items():
        data = json.loads((HMR / f"{name}.json").read_text())
        seeds = list(data["seeds"].values())
        per[label] = np.mean([s["per_image"]["pa_mpjpe"] for s in seeds], axis=0)
        pa = [np.mean(s["per_image"]["pa_mpjpe"]) for s in seeds]
        over = data["over_seeds"]
        diff = interval(per[label] - per["Adam (trial 35)"], rng) if label != "Adam (trial 35)" else ""
        print(f"| {label} | {np.mean(pa):.2f} ({np.std(pa, ddof=1):.2f}) | {over['mpjpe']['mean']:.2f} | "
              f"{over['pck50']['mean']:.2f} | {diff} |")


def denoising():
    report = json.loads(DENOISING.read_text())["report"]
    print("\nDenoising, validation, 200 chunks, s10's tuned settings, SO3Adam - Adam [95%] (mm)\n")
    print("| noise | f | lr | MPJPE SO3Adam / Adam | MPVPE SO3Adam / Adam | d MPJPE | d MPVPE |")
    print("|---|---|---|---|---|---|---|")
    for key, e in report.items():
        f, level = key[1:].split("_")
        r, p = e["rows"], e["paired"]
        d = ["{:+.2f} [{:+.2f}, {:+.2f}]".format(p[m]["mean"], p[m]["lo"], p[m]["hi"]) for m in ("mpjpe", "mpvpe")]
        print(f"| {level} | {f} | {e['settings']['lr']:.4f} | {r['so3adam']['mpjpe']:.2f} / {r['adam']['mpjpe']:.2f} | "
              f"{r['so3adam']['mpvpe']:.2f} / {r['adam']['mpvpe']:.2f} | {d[0]} | {d[1]} |")


def per_pose(row):
    """Per pose, mean over the occlusions: MPVPE mean over K, best of K, APD (cm)."""
    folder = VALID / row.replace(" ", "_")
    out = [[], [], []]
    for occ in OCCLUSIONS:
        m = torch.load(folder / f"{occ}_metrics.pt", weights_only=True)["plain"]
        out[0].append(m["mpvpe"].mean(1))
        out[1].append(m["mpvpe"].min(1).values)
        out[2].append(m["apd"])
    return [torch.stack(x).mean(0).double().numpy() for x in out]


def completion(rng):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.load_study(study_name=STUDY.stem, storage=f"sqlite:///{STUDY}")
    print("\nCompletion, PoseD-Flow's validation poses (posedflow_c10), 1000 poses, K = 10 (MPVPE mm, APD cm)\n")
    print("| row | " + " | ".join(OCCLUSIONS) + " | mean | best of 10 | APD |")
    print("|---" * 8 + "|")
    rows = {r: per_pose(r) for r in COMPLETION_ROWS}
    for r, v in rows.items():
        occ = [torch.load(VALID / r.replace(" ", "_") / f"{o}_metrics.pt", weights_only=True)["plain"]["mpvpe"]
               .mean().item() for o in OCCLUSIONS]
        print(f"| {r} | " + " | ".join(f"{x:.2f}" for x in occ) + " | "
              + " | ".join(f"{x.mean():.2f}" for x in v) + " |")
    t = study.trials[53]
    a = t.user_attrs
    best = np.mean([a[f"{o}_mpvpe_min"] for o in OCCLUSIONS])
    print(f"| RDW b0 s10 dflow t53, Adam (Optuna trial 53, lr {t.params['lr']:.4f}) | "
          + " | ".join(f"{a[f'{o}_mpvpe_mean']:.2f}" for o in OCCLUSIONS)
          + f" | {t.values[0]:.2f} | {best:.2f} | {t.values[1]:.2f} |")
    adam, riem = rows[COMPLETION_ROWS[0]], rows[COMPLETION_ROWS[1]]
    print("\nPoseD-Flow, RiemannianAdam - Adam, paired over the 1000 poses [95%]: mean "
          + interval(riem[0] - adam[0], rng) + ", best of 10 " + interval(riem[1] - adam[1], rng)
          + f", APD {(riem[2] - adam[2]).mean():+.2f}")
    print("\nThe Adam trials of the study near these APD values (mean MPVPE mm at APD cm):")
    for apd, mean, n in sorted((tr.values[1], tr.values[0], tr.number) for tr in study.trials if tr.values):
        if 4.5 < apd < 6.1:
            print(f"  t{n}: {mean:.2f} at {apd:.2f}")


def main():
    rng = np.random.default_rng(0)
    hmr(rng)
    denoising()
    completion(rng)


if __name__ == "__main__":
    main()
