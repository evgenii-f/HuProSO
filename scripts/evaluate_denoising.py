"""Motion denoising as in PoseD-Flow (Tab. 3, hp/evaluation/denoising.py): denoises the noisy joints of the validation
or the test sequences with every model and noise level and caches the predictions and per-frame metrics in
~/data/experiments/denoising/cache/<model>/<split>_<sigma>mm.pt. On a server (the file of the sequences,
~/data/experiments/denoising/sequences.pt, and smpl_mean_params.npz copied there from the Mac):

    python scripts/evaluate_denoising.py --split valid --device cuda:0
    python scripts/evaluate_denoising.py --split valid --models "w/o prior" --sigmas 0.04 --device cpu
    python scripts/evaluate_denoising.py --split valid --summary            # the table of what is cached
    python scripts/evaluate_denoising.py --split test --models "PoseD-Flow: their checkpoint" --device cuda:0

The test is run once per row, with settings chosen before on validation (--split test must be given explicitly). The
rows of the test with their sources: config/denoising_test_points.yaml, run by
scripts/evaluate.py denoising --points config/denoising_test_points.yaml (the same caches).
D-Flow keeps the gradients of all ODE steps of all frames of --batch sequences: the memory grows with --batch.

Stopping and continuing: every finished cell (model, noise level) is in the cache, and the cell in progress is saved
after every batch of sequences (<split>_<sigma>mm.partial). Ctrl+C once, or `touch ~/data/experiments/denoising/STOP`,
stops after the current batch (Ctrl+C twice: at once, losing at most that batch). Run the same command again to
continue: the finished cells are read from the cache and the cell in progress continues after its last batch.
"""
import argparse
import re
import signal
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hp.evaluation.denoising import PAPER, SIGMAS, cached_run, summary  # noqa: E402

CACHE = "~/data/experiments/denoising/cache"
STOP_FILE = Path("~/data/experiments/denoising/STOP").expanduser()
# RSGM in DPoser's optimization, per noise level: the best trials of the Optuna studies on validation
# (config/denoising_tuning/rsgm_sds_<mm>mm.yaml, RSGM 512x4 c10, 40 trials each): 40 mm trial 36, 18.69 mm;
# 100 mm trial 29, 30.87 mm. t_min = t_min_fraction * t_max.
SDS = {0.04: dict(t_max=0.05949959532179853, t_min=0.05949959532179853 * 0.38708311854899335,
                  sds_weight=7.7486572605596375, lr=0.04133605348828209, steps_per_iter=67),
       0.1: dict(t_max=0.05147455761154559, t_min=0.05147455761154559 * 0.8807515453505762,
                 sds_weight=4.381518863971957, lr=0.042200143285960834, steps_per_iter=133)}
# the same at DPoser's number of steps (3 x 60 at 40 mm, 3 x 80 at 100 mm), for a comparison at an equal budget
SDS_DPOSER_STEPS = {0.04: {**SDS[0.04], "steps_per_iter": 60}, 0.1: {**SDS[0.1], "steps_per_iter": 80}}
# DPoser in its own optimization, tuned the same way (config/denoising_tuning/dposer_sds_<mm>mm.yaml, 40 trials each,
# 2026-11-20): 40 mm trial 35, 18.72 mm (its own settings 19.19); 100 mm trial 8, 31.60 mm (32.24).
# The rule of those files: these settings form one more DPoser row, run once on the test.
DPOSER_TUNED = {0.04: dict(t_max=0.2244177443120188, t_min=0.2244177443120188 * 0.3508951887230231,
                           sds_weight=0.7582837766246451, lr=0.0406711936379964, steps_per_iter=133),
                0.1: dict(t_max=0.37543588378633885, t_min=0.37543588378633885 * 0.4846267739770443,
                          sds_weight=0.15444642587070062, lr=0.021884365766058848, steps_per_iter=267)}
# RSGM at the budget of the tuned DPoser (config/denoising_tuning/rsgm_sds_budget_<mm>mm.yaml, RSGM 512x4 c10, steps
# fixed at 3 x 133 / 3 x 267, 30 trials each, 2026-11-21): 40 mm trial 25, 18.62 mm; 100 mm trial 0, i.e. SDS at twice
# the steps, 30.89 mm. The rule of those files: one row of RSGM 1536x6 at these settings, run once on the test.
SDS_BUDGET = {0.04: dict(t_max=0.0768501009858013, t_min=0.0768501009858013 * 0.29767789851716797,
                         sds_weight=3.4205697288594195, lr=0.03562882722479637, steps_per_iter=133),
              0.1: dict(t_max=0.0515, t_min=0.0515 * 0.881, sds_weight=4.38, lr=0.0422, steps_per_iter=267)}
RUNS = {
    "RSGM 512x4: their c10": "~/data/experiments/rsgm_posedflow_small_s10/run_0001",
    "RSGM 1536x6: their c10": "~/data/experiments/rsgm_posedflow_s10/run_0001",
    "RSGM 512x4: their full": "~/data/experiments/full/rsgm_posedflow_small_s10/run_0001",
    "RSGM res_norm: their c10": "~/data/experiments/rsgm_posedflow_res_norm_s10/run_0001",
    # abl residual and the same trained with more of the loss at small noise (likelihood, log-normal noise levels)
    "RSGM abl residual: their c10": "~/data/experiments/rsgm_posedflow_abl_residual_s10/run_0001",
    "RSGM abl residual lik: their c10": "~/data/experiments/rsgm_posedflow_abl_residual_lik_s10/run_0001",
    "RSGM abl residual ln m3: their c10": "~/data/experiments/rsgm_posedflow_abl_residual_ln_m3_s10/run_0001",
    "RSGM abl residual ln m4: their c10": "~/data/experiments/rsgm_posedflow_abl_residual_ln_m4_s10/run_0001",
}
MODELS = {
    # DPoser's optimization without its prior term: the "w/o prior" row
    "w/o prior": dict(method="dposer"),
    "PoseD-Flow: their checkpoint": dict(posedflow="~/data/posedflow_ckpt/checkpoints/epoch-009_step-0_loss-0.0000.ckpt"),
    # D-Flow suits the flow model, not the diffusion models (10 validation sequences at 40 mm: RSGM 24-28 mm, still
    # falling at 600 steps; DPoser via D-Flow 24.2): one declared row with their settings, not tuned
    "RSGM 512x4: their c10, D-Flow": dict(run=RUNS["RSGM 512x4: their c10"]),
    # RSGM in DPoser's optimization (score distillation on SO(3)^J), the procedure we tune: settings per noise level
    # chosen on validation with RSGM 512x4 c10 (config/denoising_tuning/rsgm_sds_<mm>mm.yaml) and used for every RSGM
    **{f"{name}, DPoser method": dict(run=run, method="dposer", settings=SDS) for name, run in RUNS.items()},
    # the first guess of the settings (10 validation sequences at 40 mm), before the Optuna studies; its test was run
    # by mistake with the commit before the tuned settings (2026-11-17), and is reported as such
    **{f"{name}, DPoser method, first guess": dict(run=run, method="dposer",
                                                   settings={sigma: dict(t_max=0.05, t_min=0.01, sds_weight=10.0)
                                                             for sigma in (0.04, 0.1)})
       for name, run in RUNS.items()},
    "RSGM 1536x6: their c10, DPoser method, DPoser's tuned budget": dict(run=RUNS["RSGM 1536x6: their c10"],
                                                                        method="dposer", settings=SDS_BUDGET),
    "RSGM 512x4: their c10, DPoser method, DPoser's steps": dict(run=RUNS["RSGM 512x4: their c10"], method="dposer",
                                                                settings=SDS_DPOSER_STEPS),
    # DPoser retrained on their full data: its own optimization (the DPoser rows of their table) and D-Flow
    "DPoser: their full, DPoser method": dict(run="~/data/experiments/full/dposer_posedflow_s10/run_0001",
                                              method="dposer"),
    "DPoser: their full, DPoser method, tuned": dict(run="~/data/experiments/full/dposer_posedflow_s10/run_0001",
                                                     method="dposer", settings=DPOSER_TUNED),
    "DPoser: their full, D-Flow": dict(run="~/data/experiments/full/dposer_posedflow_s10/run_0001"),
}
# The cells of the factorial (2 blocks: all 32; 5 blocks: the 17 of sections 23 and 23.1 of
# docs/experiments/2026-11-14_score_network_architectures.md), seed 10, in DPoser's optimization at the settings SDS
# of RSGM 512x4, not tuned per cell: a comparison of the networks at one fixed point, as the inpainting of the
# factorial.
# Names "RSGM fact d2 <cell>" / "RSGM fact d5 <cell>"; select them with --match.
D2 = ["0"] + ["".join(f for i, f in enumerate("RNADW") if bits >> i & 1) for bits in range(1, 32)]
D5 = ["R", "RD", "RN", "RA", "RAD", "RW", "RDW", "RNW", "RAW", "RADW", "DW", "RND", "RNDW", "RNAD", "RNADW", "RNA",
      "RNAW"]
MODELS.update({f"RSGM fact d2 {c}": dict(run=f"~/data/experiments/factorial/rsgm_posedflow_fact_{c}_s10/run_0001",
                                         method="dposer", settings=SDS) for c in D2})
D5_ROOT = "~/data/experiments/factorial_depth"
MODELS.update({f"RSGM fact d5 {c}": dict(run=f"{D5_ROOT}/rsgm_posedflow_fact_d5_{c}_s10/run_0001", method="dposer",
                                         settings=SDS) for c in D5})
# the input in every layer (section 24 of the score report)
MODELS["RSGM fact d2 RDW_xin"] = dict(run="~/data/experiments/factorial/rsgm_posedflow_fact_RDW_xin_s10/run_0001",
                                      method="dposer", settings=SDS)
# the time of the full TimeResNet, with DPoser's and with fitted frequencies (section 25)
for c in ("RDW_time", "RDW_time_fit"):
    MODELS[f"RSGM fact d2 {c}"] = dict(run=f"~/data/experiments/factorial/rsgm_posedflow_fact_{c}_s10/run_0001",
                                       method="dposer", settings=SDS)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", required=True, choices=["valid", "test"])
    parser.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    parser.add_argument("--match", default=None, help="a regex: only the --models whose name it matches")
    parser.add_argument("--sigmas", nargs="+", type=float, default=list(SIGMAS), choices=list(SIGMAS))
    parser.add_argument("--device", default="mps")
    parser.add_argument("--batch", type=int, default=10, help="sequences per batch (speed and memory only)")
    parser.add_argument("--cache", default=CACHE)
    parser.add_argument("--summary", action="store_true", help="only print what is cached")
    args = parser.parse_args()
    if args.match:
        args.models = [m for m in args.models if re.search(args.match, m)]

    requested = []  # a soft stop: Ctrl+C once or the STOP file; Ctrl+C twice stops at once

    def on_sigint(*_):
        if requested:
            raise KeyboardInterrupt
        requested.append(True)
        print("\n  stop requested: stops after the current batch (Ctrl+C again: at once)", flush=True)

    def stop() -> bool:
        if STOP_FILE.is_file():
            STOP_FILE.unlink()
            print("\n  stop requested by the STOP file", flush=True)
            requested.append(True)
        return bool(requested)

    if not args.summary:
        signal.signal(signal.SIGINT, on_sigint)
    cells_total = len(args.models) * len(args.sigmas)
    t0 = time.time()
    print(f"{'model':48s} " + " ".join(f"{'sigma ' + str(round(s * 1000)) + ' mm':>24s}" for s in args.sigmas))
    for i, name in enumerate(args.models):
        cells = []
        for j, sigma in enumerate(args.sigmas):
            m = None
            if not stop():
                if not args.summary:
                    print(f"[cell {i * len(args.sigmas) + j + 1} / {cells_total}, {(time.time() - t0) / 60:.0f} min] "
                          f"{name}, {round(sigma * 1000)} mm", flush=True)
                m = cached_run(args.cache, name, MODELS[name], args.split, sigma,
                               None if args.summary else args.device, args.batch, stop=stop)
            if m is None:
                cells.append(f"{'-':>24s}")
                continue
            s = summary(m)
            cells.append(f"{s['mpjpe']:7.2f} / {s['mpvpe']:6.2f} ({s['input_mpjpe']:5.1f})")
        print(f"{name:48s} " + " ".join(cells), flush=True)
    if requested:
        print("stopped; run the same command again to continue", flush=True)
        return 1
    print("cells: MPJPE / MPVPE (MPJPE of the input), mm; "
          f"paper AMASS 40 / 100 mm: " + ", ".join(f"{k} {v[0]} / {v[1]}" for k, v in PAPER.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
