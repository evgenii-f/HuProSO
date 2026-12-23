"""A small Optuna study of our anneal (row D of ablation.py) on VALIDATION, 200 chunks, one level per study, kx123,
(E, K) = (1, 1), acceleration term at scale 1, 100 steps (the budget stays): is (1, 1) with the settings of mesh
recovery far from what the anneal can do on denoising?

Why (2026-12-23): sds_weight.py tunes the weight of SDS with our solver; to compare tuned with tuned, the anneal gets
a search of the same size over the settings it never had for denoising. Searched (narrow ranges about the current
values, which are enqueued as trial 0): explore_until 0.25-1.0 rad (0.5), temperature 0.25-1.0 (0.5), gn_iters 1-4
(3), floor 1e-4-1e-2 log (1e-3), max_turn 0.3-1.5 rad (1.0). Objective: mean MPJPE (mm) over the 200 chunks.

Rule (written 2026-12-23 before the runs): per level the best trial is "D tuned"; it is compared, paired, with D and
with B(c*) of sds_weight.py on the same chunks (both chosen on them). D tuned is a new row: if it is used on the test,
it runs there once, as a row of its own.

Run (one GPU, a study per level, resumable: the database keeps the trials):
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTHONPATH=src python \
        explore/evaluation/denoising_smc/anneal_study.py --level 100 --trials 15 --device cuda:0
Summary:
    PYTHONPATH=src python explore/evaluation/denoising_smc/anneal_study.py --level 100 --summary
"""
import argparse
import dataclasses
import sys
import time
from pathlib import Path

import optuna
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from anneal_denoise import CHOSEN, anneal_chunks, to_body, velocity_precision  # noqa: E402

from hp.evaluation.denoising import Body, gt_joints, metrics, noisy_joints, sequences  # noqa: E402
from hp.hmr.priors import joints_of  # noqa: E402
from hp.models.io import load_model  # noqa: E402

DATA = Path("~/data/experiments/denoising").expanduser()
KX123 = Path("~/data/experiments/noise_expert/band/kx123").expanduser()
CURRENT = dict(explore_until=0.5, temperature=0.5, gn_iters=3, floor=1e-3, max_turn=1.0)


def storage(level: int) -> str:
    folder = DATA / "optuna"
    folder.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{folder / f'smc_anneal_{level}mm.db'}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--level", type=int, required=True, choices=[40, 100])
    parser.add_argument("--trials", type=int, default=15)
    parser.add_argument("--chunks", type=int, default=200)
    parser.add_argument("--chunks-per-batch", type=int, default=20)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    study = optuna.create_study(study_name=f"smc_anneal_{args.level}mm", storage=storage(args.level),
                                direction="minimize", load_if_exists=True,
                                sampler=optuna.samplers.TPESampler(seed=args.seed))
    done = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if args.summary:
        for t in sorted(done, key=lambda t: t.value):
            print(f"  trial {t.number:3d}  {t.value:6.2f} mm  {t.user_attrs.get('mpvpe', float('nan')):6.2f}  "
                  f"{t.params}")
        return 0
    sigma = args.level / 1000
    gt, names = sequences("valid", n_valid=200)
    gt, names = gt[:args.chunks], names[:args.chunks]
    body = Body(device="cpu")
    model = load_model(KX123, device=args.device)
    own = joints_of(model)
    skeleton = body.skeleton.to(args.device)
    all_gt, _ = sequences("valid", n_valid=200)
    inv_var = velocity_precision(gt_joints(all_gt, body), order=2)
    torch.manual_seed(args.seed)
    noisy = noisy_joints(gt_joints(gt, body), sigma)
    out = DATA / "smc_anneal_study"
    out.mkdir(parents=True, exist_ok=True)
    if not study.trials:
        study.enqueue_trial(CURRENT)

    def objective(trial: optuna.Trial) -> float:
        settings = dataclasses.replace(
            CHOSEN, particles=1, explore_particles=1,
            explore_until=trial.suggest_float("explore_until", 0.25, 1.0),
            temperature=trial.suggest_float("temperature", 0.25, 1.0),
            gn_iters=trial.suggest_int("gn_iters", 1, 4),
            floor=trial.suggest_float("floor", 1e-4, 1e-2, log=True),
            max_turn=trial.suggest_float("max_turn", 0.3, 1.5))
        torch.manual_seed(args.seed)
        parts, start = [], time.time()
        for lo in range(0, len(gt), args.chunks_per_batch):
            y = noisy[lo:lo + args.chunks_per_batch]
            parts.append(anneal_chunks(model, skeleton, y, sigma, inv_var, s=settings, order=2).cpu())
        particles = torch.cat(parts, 1)
        pred = to_body(particles[0].double(), own).view(len(gt), gt.shape[1], 21, 3, 3).float()
        m = metrics(pred, gt, noisy, body)
        mpjpe, mpvpe = float(m["mpjpe"].mean()), float(m["mpvpe"].mean())
        trial.set_user_attr("mpvpe", mpvpe)
        trial.set_user_attr("seconds", time.time() - start)
        file = out / f"valid_{args.level}mm_trial{trial.number}.pt"
        torch.save(dict(particles=particles, params=trial.params, names=names), file.with_suffix(".tmp"))
        file.with_suffix(".tmp").rename(file)
        print(f"  trial {trial.number}: {mpjpe:.2f} / {mpvpe:.2f} mm, {time.time() - start:.0f} s, {trial.params}",
              flush=True)
        return mpjpe

    study.optimize(objective, n_trials=max(0, args.trials - len(done)))
    print("best", study.best_trial.number, study.best_value, study.best_params)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
