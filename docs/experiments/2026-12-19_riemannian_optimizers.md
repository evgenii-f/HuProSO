# Riemannian optimizers of poses: none beats Adam for RSGM, PoseD-Flow's completion row needs its own

## Summary

- Question: the RSGM procedures optimize rotations with Adam per coordinate. Does an optimizer on SO(3)^J (one second
  moment per joint, steps R ← R exp(−lr m̂ / (√v̂ + ε)): PoseD-Flow's RiemannianAdam, our SO3Adam) do better?
- SDS, mesh recovery (3DPW validation, 330 images, seeds 0-2): the best SO3Adam lr gives 80.51 against 80.66 mm
  PA-MPJPE (paired −0.14 [−1.24, +1.05] mm). The rule asked for more than 1.0 mm: Adam stays.
- SDS, motion denoising (200 validation chunks): the best factor, f = 1 (equal first steps), gives −0.05 mm MPJPE and
  −0.22 [−0.42, −0.01] mm MPVPE at 100 mm, −0.03 / −0.01 mm at 40 mm. The rule asked for 0.3 / 0.5 mm: Adam stays.
- D-Flow completion with PoseD-Flow's checkpoint: their own code (`pose_completion.py`) uses RiemannianAdam, our port
  used Adam. With RiemannianAdam their row is better on PoseD-Flow's validation poses in all three numbers: mean
  MPVPE −1.48 [−2.02, −0.97] mm, best of 10 −3.16 [−3.74, −2.59] mm, APD +0.29 cm. The PoseD-Flow row of our
  comparison was too weak. On the test (2026-12-20) the row with their optimizer reproduces their published table
  (81.60 mm at APD 5.05 cm against their 81.48 mm at 5.04 cm): [PoseD-Flow reproduced](2026-12-20_posedflow_reproduction.md).
- D-Flow completion with s10 (trial 53 of `rsgm_dflow_mean_apd_rdw_b0`): RiemannianAdam at the trial's lr gives
  92.02 mm at APD 5.80 cm, at 2.45 × the lr 89.81 mm at 5.11 cm, against Adam's 89.00 mm at 5.16 cm (unpaired). No
  clear gain or loss without a search of the lr; s10 keeps Adam.
- **Second-order steps on SO(3)^J (2026-12-20) do not help either; Adam stays.**
  - L-BFGS in s10's D-Flow (V4, seeds 10 and 11): mean MPVPE +5.72 and +6.32 mm worse than Adam at equal APD.
  - Gauss-Newton in SDS denoising (200 chunks):
    - at 40 mm, level in MPJPE (+0.01 mm) and 0.37 mm worse in MPVPE, at 2.2 times the time;
    - at 100 mm, 0.6-1.1 mm worse in MPJPE.
  - [Section](#2026-12-20-second-order-steps-l-bfgs-in-d-flow-gauss-newton-in-sds-denoising).

## Setup

- Model: `factorial/rsgm_posedflow_fact_RDW_s10/run_0001` (fact_RDW s10, β 0), the RSGM row of the comparison;
  PoseD-Flow's checkpoint `~/data/posedflow_ckpt/checkpoints/epoch-009_step-0_loss-0.0000.ckpt`.
- Optimizers. Adam on the tangent coordinates δ of R exp(δ̂): one second moment per coordinate, a joint moves by up to
  √3 lr per step. SO3Adam (`hp.models.dflow.SO3Adam`) and `riemannian_adam_dflow`: geoopt's RiemannianAdam on
  PoseD-Flow's SO3Power, written out (the Riemannian gradient ŝ = skew(Rᵀ ∂L/∂R), one second moment 2|s|² per joint,
  the moments carried over unchanged, their weight decay without effect on SO(3)); a joint moves by about lr/√2 per
  step. Equal first steps need lr_R = √6 lr_A, the centre of the SDS grids.
- Mesh recovery: SDS trial 35 of s10 on 3DPW validation (330 images), seeds 0-2; only the body pose of stage 2 moves
  by SO3Adam (`FitSettings.pose_optimizer`, `pose_lr`), root and shape keep Adam. lr_R ∈ {0.00968, 0.01936, 0.03871}
  around √6 × 0.0079. `scripts/evaluate_hmr.py --pose-optimizer riemannian --pose-lr`, branch
  `experimental/riemannian-sds-hmr`.
- Motion denoising: the best trials of `rsgm_rdw_weights_{40,100}mm` unchanged except the optimizer, lr_R = f √6 lr_A,
  f ∈ {0.5, 1, 2}, 200 validation chunks, the Gaussian filter (σ 2 frames) of the RSGM rows, paired per chunk with the
  study's own Adam run. `explore/evaluation/denoising_weights/riemannian_adam.py`, branch
  `experimental/riemannian-sds-denoise`.
- Completion: PoseD-Flow's validation poses (`AMASS_rotations_posedflow_c10`, `valid_poses(n=1000)`), K = 10, the four
  occlusions, `--together`. PoseD-Flow: their protocol (lr 0.1, 200 steps, 300 for the arms, running weight 1e-3,
  Euler 100) with Adam and with RiemannianAdam, the same random draws. s10: trial 53 (lr 0.0882, running weight 0.0020,
  200 steps, Heun EDM 25) with RiemannianAdam at lr 0.0882 and 0.2161 (2.45 ×); Adam's numbers are the trial's own
  (another random draw on the same poses). `scripts/evaluate.py completion --set optimizer=riemannian` (dev,
  d0e8d97).
- Rules, written before the runs: SO3Adam replaces Adam in SDS only if its best lr wins by more than 1.0 mm PA-MPJPE
  (mesh recovery) or 0.3 mm MPJPE / 0.5 mm MPVPE at a noise level (denoising). For PoseD-Flow the optimizer is not a
  choice: their protocol is run with their optimizer, and the test row once.
- Machine: workstation1, one GPU, 2026-12-19/20. Completion took 16 min per occlusion (24 for the arms) for PoseD-Flow.

## Results

All numbers in this section are validation.

**Mesh recovery** (3DPW validation, 330 images, s10 SDS trial 35, seeds 0-2; mm):

| pose optimizer | PA-MPJPE, mean over seeds (sd) | MPJPE | PCK@50 | − Adam, paired over images [95%] |
|---|---|---|---|---|
| Adam (trial 35), lr 0.0079 | 80.66 (0.39) | 157.60 | 38.91 | |
| SO3Adam lr 0.00968 | **80.51** (0.38) | 158.83 | 37.83 | −0.14 [−1.24, +1.05] |
| SO3Adam lr 0.01936 | 81.07 (0.46) | 156.43 | 39.38 | +0.41 [−0.11, +0.97] |
| SO3Adam lr 0.03871 | 82.49 (0.21) | 158.32 | 38.40 | +1.84 [+0.11, +3.37] |

The best SO3Adam lr is level with Adam, far from the 1.0 mm of the rule; larger steps are worse.

**Motion denoising** (200 validation chunks, s10's tuned settings; SO3Adam − Adam paired per chunk [95%], mm):

| noise | f | lr_R | MPJPE SO3Adam / Adam | MPVPE SO3Adam / Adam | Δ MPJPE | Δ MPVPE |
|---|---|---|---|---|---|---|
| 40 mm | 0.5 | 0.0506 | 15.52 / 15.49 | 31.44 / 31.19 | +0.03 [+0.01, +0.05] | +0.25 [+0.17, +0.32] |
| 40 mm | 1 | 0.1013 | 15.47 / 15.49 | 31.18 / 31.19 | −0.03 [−0.04, −0.01] | −0.01 [−0.05, +0.03] |
| 40 mm | 2 | 0.2025 | 15.51 / 15.49 | 31.13 / 31.19 | +0.02 [−0.01, +0.04] | −0.06 [−0.17, +0.05] |
| 100 mm | 0.5 | 0.0517 | 27.79 / 27.67 | 49.10 / 48.17 | +0.12 [+0.07, +0.16] | +0.93 [+0.75, +1.11] |
| 100 mm | 1 | 0.1034 | 27.62 / 27.67 | 47.95 / 48.17 | −0.05 [−0.08, −0.02] | −0.22 [−0.42, −0.01] |
| 100 mm | 2 | 0.2067 | 27.67 / 27.67 | 47.90 / 48.17 | −0.00 [−0.09, +0.08] | −0.26 [−0.88, +0.36] |

The point of equal first steps (f = 1) is the best and measurably better at 100 mm, by a fifth of a millimetre,
below the rule's 0.5 mm.

**Completion with D-Flow** (PoseD-Flow's validation poses, 1000 poses, K = 10; MPVPE mean per occlusion, mean and
best of 10 in mm, APD in cm):

| row | left_leg | legs | arms | trunk | mean | best of 10 | APD |
|---|---|---|---|---|---|---|---|
| PoseD-Flow, their protocol, Adam | 87.02 | 107.63 | 112.47 | 42.29 | 87.35 | 56.06 | 4.77 |
| PoseD-Flow, their protocol, RiemannianAdam | 85.12 | 105.35 | 110.66 | 42.36 | **85.87** | **52.90** | 5.06 |
| s10 t53, Adam (Optuna trial 53, lr 0.0882) | 87.37 | 107.43 | 115.70 | 45.51 | 89.00 | 54.53 | 5.16 |
| s10 t53, RiemannianAdam, lr 0.0882 | 92.26 | 111.27 | 117.30 | 47.26 | 92.02 | 53.90 | 5.80 |
| s10 t53, RiemannianAdam, lr 0.2161 | 89.25 | 107.92 | 116.83 | 45.24 | 89.81 | 55.65 | 5.11 |

PoseD-Flow, RiemannianAdam − Adam, paired over the 1000 poses: mean −1.48 [−2.02, −0.97] mm, best of 10 −3.16
[−3.74, −2.59] mm, APD +0.29 cm. Their optimizer is better on every axis for their model.

For s10 the Adam front of the study has 89.00 mm at APD 5.16 (t53), 90.25 at 5.01 (t49) and 95.45 at 6.03 (t24).
RiemannianAdam at 2.45 × lr lies about 0.8 mm above that front at the same APD; at the trial's lr it lies about
1.7 mm below a straight line between t53 and t24 at APD 5.80, a sparse part of the front (60 trials). Neither is a
paired comparison.

**PoseD-Flow on the test, before this check** (their 5000 test poses, K = 10; MPVPE mean per occlusion, APD per
occlusion):

| | left_leg | legs | arms | trunk | mean | APD |
|---|---|---|---|---|---|---|
| their Tab. 2 (PoseRFM) | 83.81 | 95.00 | 107.36 | 39.75 | 81.48 | 6.02 / 7.23 / 5.72 / 1.21 (5.05) |
| our run of their checkpoint, Adam | 79.8 | 92.4 | 106.9 | 39.5 | 79.65 | 5.15 / 6.60 / 5.63 / 1.07 (4.61) |

Our Adam run of their checkpoint already had a lower error than their table and a smaller spread: another point of the
accuracy-diversity trade, not a better one. Why our run of their code and checkpoint differs from their table
(4 mm at left_leg, about ten standard errors) is not known.

## Conclusions

- In SDS (mesh recovery, denoising) the optimizer's geometry does not matter at tuned settings: the joint angles are
  small and Adam's lr is tuned, so per-joint and per-coordinate steps end in the same place. Adam stays; the
  branches `experimental/riemannian-sds-hmr` and `experimental/riemannian-sds-denoise` are not merged.
- In D-Flow it matters, at least for PoseD-Flow's flow at their settings (lr 0.1 tuned with their optimizer): a
  per-coordinate second moment changes the length and the direction of the steps on the start noise. This was a flaw
  of our port, not an improvement of their code. Every PoseD-Flow completion row must use RiemannianAdam; the test
  row with their protocol runs once (`PoseD-Flow: their checkpoint, RiemannianAdam`), and the tuned row
  `PoseD-Flow: their checkpoint, D-Flow t17` was tuned with Adam and is out of date.
- In denoising (`hp.models.motion_denoising`, 2026-11-16 report) and mesh recovery (`hp.hmr.fit`, SO3Adam on the
  start of D-Flow) PoseD-Flow already ran with their optimizer: only completion was affected. Their denoising gap then was large (18.5 against 25.9 mm with Adam on 2 chunks,
  [rsgm_state_and_growth.md](../rsgm_state_and_growth.md) 4.2).
- For s10's D-Flow RiemannianAdam is not a free gain at Adam's settings; whether it helps after its own search of lr
  and running weight is open. Inpainting, not D-Flow, is RSGM's completion row, so this is not urgent.

## What it does not show

- The test of the optimizer switch for PoseD-Flow is in its own report
  ([PoseD-Flow reproduced](2026-12-20_posedflow_reproduction.md)). There the mean went the other way from validation
  (+1.95 mm), with a higher APD and a lower best of 10.
- Speed: every run had the same number of steps; whether the Riemannian step converges in fewer steps is not measured.
- Joint tuning: SDS's other settings were tuned for Adam; SO3Adam was given only its lr.
- Our RiemannianAdam is geoopt's algorithm written out, not geoopt itself; it was not compared step by step with geoopt
  on the same inputs (that needs geoopt installed).
- s10's comparison in completion is unpaired (Optuna's random draw against ours).

## Where things are

- Tables: `python explore/evaluation/riemannian_adam/summary.py` (reads everything below).
- Mesh recovery: `~/data/experiments/hmr/valid3dpw/v3_rsds_{adam,so3_lr0.00968,so3_lr0.01936,so3_lr0.03871}.{json,pt}`.
- Denoising: `~/data/experiments/denoising/riemannian_adam/` (`riemannian_adam.json`, `so3adam_f*_{40,100}mm.pt`).
- Completion: `~/data/experiments/completion/cache/valid/PoseD-Flow_their_protocol,_{Adam,RiemannianAdam}`,
  `RDW_b0_s10_dflow_t53,_RiemannianAdam`, `RDW_b0_s10_dflow_t53_lr_x2.45,_RiemannianAdam`; s10's Adam trial in
  `~/data/experiments/completion/optuna/rsgm_dflow_mean_apd_rdw_b0.db`.
- Log: `~/data/experiments/riemannian_adam.log`. Test row: `~/data/experiments/posedflow_riemannian_test.log`,
  cache `completion/cache/PoseD-Flow:_their_checkpoint,_RiemannianAdam`.
- Code: completion option on dev (d0e8d97, `hp.models.dflow.riemannian_adam_dflow`, `--set optimizer=riemannian`);
  SDS options on the two unmerged branches above.

## 2026-12-20: second-order steps (L-BFGS in D-Flow, Gauss-Newton in SDS denoising)

**Question.** A first-order step on SO(3)^J was no better than Adam. Does a step that uses curvature help, on the
manifold, with the same budget of network calls or less?

**Setup.** All numbers in this section are validation. Both ran on workstation2, 2026-12-20, one GPU each.

- **L-BFGS in D-Flow** (`hp.models.dflow.lbfgs_dflow`, branch `experimental/rsgm-optimizers`, 823fa08):
  - one L-BFGS per pose on SO(3)^J; the chart is re-centred at each accepted point, and the pairs are carried in body
    coordinates;
  - memory 10, Armijo backtracking per pose;
  - the first step is steepest descent of Adam's first-step length (rms per coordinate);
  - budget the same as Adam: 200 passes through the ODE, each with its backward pass.
  - Model and settings: fact_RDW s10 and s11 at trial 53 of `rsgm_dflow_mean_apd_rdw_b0` (lr 0.0882, running weight
    0.00197, Heun EDM 25), V4 (1000 poses), K = 10, the same starts as the Adam rows.
  - Adam rows: the controls of the pairs re-check (`pairs_recheck control_s1{0,1} V4 t53`).
  - Smoke on the Mac (16 PoseD-Flow validation poses): L-BFGS reached a lower objective than Adam. Visible error at
    200 passes was 0.026 against 0.032 rad, and at 50 passes 0.066 against 0.084 rad.
  - Rule, written before the run: in both seeds L-BFGS − Adam must have a mean MPVPE lower by more than 1.0 mm, and an
    APD not lower by more than 0.2 cm.
- **Gauss-Newton in SDS denoising** (`hp.models.motion_denoising.gauss_newton_step`, branch
  `experimental/riemannian-sds-denoise`, 3b21403):
  - after each network call, one Levenberg-Marquardt step on that call's whole objective, instead of one Adam step;
  - the poses move as R exp(δ̂);
  - the norms are handled by IRLS, with floors of 0.01 m for the data and 0.002 m for the vertex steps;
  - the normal equations are solved by 30 matrix-free conjugate-gradient steps through the body model, with damping
    0.1;
  - the step is cut to 1, 1/2, 1/4 or 0 by the objective;
  - the prior is a proximal term towards that call's x0_hat.
  - Everything else is the best trial of `rsgm_rdw_weights_{40,100}mm` (s10): times, noise draws, weights, the filter
    (Gaussian, σ 2 frames) and the same 200 chunks. Adam was re-run on the same GPU for its time.
  - Settings:
    - gn10: 10 calls per iteration (30 in all);
    - gn10_r0.5: the same with halved steps;
    - gn30: 90 calls.
    - Adam uses 201 calls at 40 mm and 399 at 100 mm.
  - Rule, written before the run: GN wins at a noise level if it is better by more than 0.3 mm MPJPE or 0.5 mm MPVPE,
    or if it is within 0.1 / 0.2 mm with at most half of Adam's calls and no more wall time.

**L-BFGS in D-Flow** (V4, 1000 poses, K = 10; MPVPE in mm, APD in cm; paired over the poses [95%]):

| seed | optimizer | mean | best of 10 | APD | L-BFGS − Adam: mean | best of 10 | APD |
|---|---|---|---|---|---|---|---|
| s10 | Adam | 92.35 | 57.27 | 5.09 | | | |
| s10 | L-BFGS | 98.08 | 62.40 | 5.14 | +5.72 [+4.83, +6.64] | +5.13 [+4.28, +6.00] | +0.05 |
| s11 | Adam | 91.95 | 57.72 | 5.03 | | | |
| s11 | L-BFGS | 98.27 | 62.89 | 5.18 | +6.32 [+5.47, +7.14] | +5.17 [+4.26, +6.06] | +0.15 |

L-BFGS is about 6 mm worse in both seeds, at the same APD. It took 11.1 minutes per occlusion. The rule is not met.

**Gauss-Newton in SDS denoising** (200 validation chunks, s10's tuned settings, filter σ 2; GN − Adam paired over
the chunks [95%], mm):

| noise | setting | calls (Adam) | minutes (Adam) | MPJPE GN / Adam | MPVPE GN / Adam | Δ MPJPE | Δ MPVPE |
|---|---|---|---|---|---|---|---|
| 40 mm | gn10 | 30 (201) | 37.8 (16.8) | 15.50 / 15.49 | 31.56 / 31.19 | +0.01 [−0.02, +0.03] | +0.37 [+0.23, +0.52] |
| 40 mm | gn10_r0.5 | 30 | 36.7 | 15.58 / 15.49 | 31.88 / 31.19 | +0.08 [+0.05, +0.12] | +0.69 [+0.49, +0.88] |
| 40 mm | gn30 | 90 | 91.6 | 15.49 / 15.49 | 31.57 / 31.19 | −0.00 [−0.02, +0.02] | +0.38 [+0.24, +0.51] |
| 100 mm | gn10 | 30 (399) | 10.9 (4.3) | 28.50 / 27.67 | 50.62 / 48.18 | +0.83 [+0.72, +0.93] | +2.44 [+2.04, +2.83] |
| 100 mm | gn10_r0.5 | 30 | 10.9 | 28.81 / 27.67 | 51.36 / 48.18 | +1.14 [+0.99, +1.29] | +3.18 [+2.69, +3.67] |
| 100 mm | gn30 | 90 | 32.4 | 28.24 / 27.67 | 51.12 / 48.18 | +0.57 [+0.48, +0.66] | +2.95 [+2.53, +3.33] |

At 40 mm GN equals Adam in MPJPE with 15% of the calls, but it is worse in MPVPE and takes 2.2 times the wall time:
each call carries 30 CG steps through the body model. At 100 mm every setting is worse. The rule is not met at
either level.

**Conclusions of this phase.**

- Neither second-order step improves RSGM's procedures, so Adam stays in D-Flow and in SDS. These are measured
  results at the settings tuned for Adam; the ideas are not closed beyond that.
- L-BFGS reached a lower D-Flow objective in the smoke test, yet completed worse. A likely reading: in D-Flow the
  short, normalized Adam steps keep the start noise near its draw and so act as a regulariser, and a better optimum of
  the visible-joint loss is not a better guess of the hidden joints. The objective on V4 itself was not recorded.
- GN fits each call's objective, with a single draw of x0_hat, almost completely. Adam's many small steps average over
  many draws. Fewer calls cost accuracy at 100 mm, and the CG through the body model costs the time saved on calls.
- This and the first phase together: for RSGM, neither the geometry of the pose step nor curvature beats Adam at its
  tuned settings.

**What it does not show.**

- Joint tuning: both optimizers kept the settings tuned for Adam (D-Flow's running weight; SDS weights and times).
- L-BFGS at fewer passes (it was ahead at 50 passes in the smoke) or with a trust region was not run on V4.
- GN with more draws of x0_hat per step, which would average the prior as Adam does, was not run.

**Where things are.**

- L-BFGS: cache `~/data/experiments/completion/cache/valid/rsgm_optim_lbfgs_s1{0,1}_V4_t53`; table
  `python explore/evaluation/rsgm_optimizers/lbfgs_dflow.py summary` (branch `experimental/rsgm-optimizers`); log
  `~/data/experiments/edm2/chain_gpu0.log`.
- GN: `~/data/experiments/denoising/gauss_newton/` (`gauss_newton.json`, `{adam,gn10,gn10_r0.5,gn30}_{40,100}mm.pt`,
  `run.log`); script `explore/evaluation/denoising_weights/gauss_newton.py` (branch
  `experimental/riemannian-sds-denoise`).
