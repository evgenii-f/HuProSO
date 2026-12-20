# Riemannian optimizers: equal to Adam in RSGM's SDS, needed for PoseD-Flow's completion row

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
  comparison was too weak; the test row with their optimizer is running (2026-12-20).
- D-Flow completion with s10 (trial 53 of `rsgm_dflow_mean_apd_rdw_b0`): RiemannianAdam at the trial's lr gives
  92.02 mm at APD 5.80 cm, at 2.45 × the lr 89.81 mm at 5.11 cm, against Adam's 89.00 mm at 5.16 cm (unpaired). No
  clear gain or loss without a search of the lr; s10 keeps Adam.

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

- The test: the PoseD-Flow test row with RiemannianAdam is running; validation suggests about 1.5 mm lower mean and a
  larger APD, but PoseD-Flow's validation poses (87% HDM05) once inverted a test gain (noise expert plan, V4).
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
- Log: `~/data/experiments/riemannian_adam.log`. Test row (running): workstation1,
  `~/data/experiments/posedflow_riemannian_test.log`, cache `completion/cache/PoseD-Flow:_their_checkpoint,_RiemannianAdam`.
- Code: completion option on dev (d0e8d97, `hp.models.dflow.riemannian_adam_dflow`, `--set optimizer=riemannian`);
  SDS options on the two unmerged branches above.
