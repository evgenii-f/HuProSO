# PoseD-Flow's completion table reproduced: the gap was our port's optimizer

## Summary

- Question: our run of PoseD-Flow's checkpoint with their completion protocol gave 79.65 mm mean MPVPE at APD 4.61 cm
  on their test, against 81.48 mm at 5.04 cm in their Tab. 2 (4 mm apart at left_leg). Since 2026-11-19 this row was
  the lowest mean of our comparison, and the cause of the gap was not known.
- Cause: our port optimized the start noise with Adam per coordinate, while their `pose_completion.py` uses geoopt's
  RiemannianAdam. On 2026-12-19, on validation, their optimizer was better for their model in all three numbers
  ([Riemannian optimizers](2026-12-19_riemannian_optimizers.md)). The test row with RiemannianAdam was then run once.
- **Result (test, 5000 poses, K = 10): 81.60 / 49.62 / 5.05 (mean / best of 10 in mm, APD in cm).** That is within
  0.3 mm of their table at every occlusion and within 0.06 cm in APD: **their published numbers are reproduced.**
- Paired with our earlier Adam row: mean +1.95 [+1.73, +2.19] mm, best of 10 −0.64 [−0.86, −0.42] mm, APD +0.44 cm.
  The two optimizers sit at different points of the accuracy-diversity trade, and neither is better on all three
  numbers. On validation RiemannianAdam had also had the lower mean (−1.48 mm); on the test the mean goes the other
  way.
- Decision, by the rule of 2026-12-19 (their protocol with their optimizer, test row run once): **the PoseD-Flow
  completion row of the comparison is now 81.60 / 49.62 / 5.05.** Rows that were measured against 79.65 mm now
  stand against 81.60 mm. PoseD-Flow's rows in mesh recovery and denoising are not affected: those already used their
  optimizer.

## Setup

- Model: PoseD-Flow's checkpoint `~/data/posedflow_ckpt/checkpoints/epoch-009_step-0_loss-0.0000.ckpt`.
- Data: their AMASS test split (`PoseDFlow_test.pt` in `~/data/AMASS_rotations_posedflow_c10`), 5000 poses, the four
  occlusions (`left_leg`, `legs`, `arms`, `trunk`), K = 10 hypotheses per pose. Metrics as in the
  [completion report](2026-11-13_pose_completion_rsgm_vs_dposer.md), section 1. All numbers here are TEST.
- Protocol: theirs, unchanged except for the optimizer. D-Flow on the start noise with lr 0.1, 200 steps (300 for the
  arms) and running weight 1e-3.
- Optimizers:
  - Old row: our port's Adam on the tangent coordinates of R exp(δ̂), with one second moment per coordinate. A
    joint moves by up to √3 lr per step.
  - New row: `riemannian_adam_dflow` (`hp.models.dflow`, dev d0e8d97). It is geoopt's RiemannianAdam on SO(3) written
    out, with one second moment per joint, and a joint moves by about lr/√2 per step.
  - At their lr 0.1, Adam's first steps were therefore up to √6 ≈ 2.45 times longer.
- Command (workstation1, GPU 0, 2026-12-20, 358 minutes; the arms took 120):
  `scripts/evaluate.py completion --run "PoseD-Flow: their checkpoint, RiemannianAdam=<checkpoint>"
  --set optimizer=riemannian --split test --together --batch 250 --device cuda:0`.
- Rule, written on 2026-12-19 before the run: the optimizer of PoseD-Flow is not a choice. Their protocol is run with
  their optimizer, and the test row once. This row was not chosen by its test numbers.
- Comparison: the test row of 2026-11-19 (`PoseD-Flow: their checkpoint`, Adam). It used the same poses and is paired
  per pose, but not the same random draws.

## Results

**Test** (5000 poses, K = 10). Per occlusion: MPVPE mean / best of 10 in mm, APD in cm. Last three columns: means over
the occlusions.

| row | left_leg | legs | arms | trunk | mean | best of 10 | APD |
|---|---|---|---|---|---|---|---|
| RiemannianAdam (2026-12-20) | 83.80 / 45.99 / 5.98 | 95.02 / 59.57 / 7.23 | 107.64 / 66.65 / 5.78 | 39.94 / 26.28 / 1.22 | 81.60 | **49.62** | 5.05 |
| Adam, our port (2026-11-19) | 79.82 / 47.15 / 5.15 | 92.35 / 59.58 / 6.60 | 106.93 / 66.75 / 5.63 | 39.51 / 27.57 / 1.07 | **79.65** | 50.26 | 4.61 |
| PoseD-Flow, Tab. 2 (published) | 83.81 / – / 6.02 | 95.00 / – / 7.23 | 107.36 / – / 5.72 | 39.75 / – / 1.21 | 81.48 | – | 5.04 |

Our RiemannianAdam row minus their table, mean MPVPE / APD:

| occlusion | mean MPVPE (mm) | APD (cm) |
|---|---|---|
| left_leg | −0.01 | −0.04 |
| legs | +0.02 | −0.00 |
| arms | +0.28 | +0.06 |
| trunk | +0.19 | +0.01 |

The reproduction holds at every occlusion. The 4 mm gap at left_leg is gone.

**RiemannianAdam − Adam, paired over the 5000 poses [95% bootstrap]:**

| occlusion | mean (mm) | best of 10 (mm) | APD (cm) |
|---|---|---|---|
| left_leg | +3.99 [+3.52, +4.44] | −1.17 [−1.62, −0.73] | +0.83 |
| legs | +2.67 [+2.24, +3.07] | −0.02 [−0.47, +0.40] | +0.63 |
| arms | +0.71 [+0.17, +1.25] | −0.09 [−0.65, +0.46] | +0.15 |
| trunk | +0.43 [+0.26, +0.61] | −1.28 [−1.49, −1.07] | +0.15 |
| all (per pose, mean of the four) | +1.95 [+1.73, +2.19] | −0.64 [−0.86, −0.42] | +0.44 |

Where RiemannianAdam spreads the hypotheses more (the legs), its mean is higher. Its best of 10 is lower or level at
every occlusion.

**Validation, for comparison** (PoseD-Flow's 1000 validation poses, 2026-12-19, from the
[Riemannian optimizers report](2026-12-19_riemannian_optimizers.md)):

| row | mean | best of 10 | APD |
|---|---|---|---|
| Adam | 87.35 | 56.06 | 4.77 |
| RiemannianAdam | 85.87 | 52.90 | 5.06 |
| RiemannianAdam − Adam [95%] | −1.48 [−2.02, −0.97] | −3.16 [−3.74, −2.59] | +0.29 |

The two splits agree on the direction of APD and of the best of 10. On the mean they disagree in sign.

## Conclusions

- **The table is reproduced.** With their optimizer, our pipeline (data split, occlusions, metrics, their checkpoint
  and ODE) gives their published numbers to within 0.3 mm. The pipeline is right. The only difference was the
  optimizer of our port, not their code or checkpoint.
- **"Adam is better" does not follow.** Adam had the lower mean, but also the lower APD and the worse best of 10: it is
  another point of the same trade.
  - At their lr, Adam's steps were up to 2.45 times longer.
  - A likely reading: the start noise moves further, and the hypotheses end closer together and nearer the mean pose.
    This was not tested separately, for example by Adam at lr / 2.45.
  - On the validation poses (87% HDM05) the same switch lowered the mean. Validation and test disagree in sign here, as
    they did for the tuned row t17 (completion report, section 14).
- **The comparison uses the reproduced row:** PoseD-Flow completion = 81.60 / 49.62 / 5.05 (test).
  - Statements made against 79.65 mm change by +1.95 mm. For example, the expert report's "5.2 mm below the best mean
    of the main table" becomes 7.2 mm. That cascade row is a test finding outside its validation rule (see that report).
  - The tuned row `PoseD-Flow: their checkpoint, D-Flow t17` and the PoseD-Flow fronts by APD (completion report,
    sections 14-22) were made with Adam. They are out of date and were not re-run.
- Mesh recovery and denoising rows of PoseD-Flow are unchanged: `hp.hmr.fit` and `hp.models.motion_denoising` already
  ran it with its optimizer (Riemannian optimizers report, Conclusions).

## What it does not show

- One random draw per row. The two rows differ in optimizer and in their draws, so the paired intervals include draw
  noise. A second seed of either row was not run.
- Whether Adam at an lr matched to RiemannianAdam's step (lr / 2.45) lands on the same point. This would separate step
  length from the per-joint second moment.
- PoseD-Flow's fronts with RiemannianAdam: only their protocol's point was run on the test.
- Their best of K: Tab. 2 publishes no best of K, so only the mean and APD were compared with it.

## Where things are

- Tables: `python explore/evaluation/riemannian_adam/posedflow_test.py`.
- Cache: `~/data/experiments/completion/cache/PoseD-Flow:_their_checkpoint,_RiemannianAdam/` (new row) and
  `.../PoseD-Flow:_their_checkpoint/` (Adam row, 2026-11-19).
- Log: `~/data/experiments/posedflow_riemannian_test.log`; the run itself was on workstation1.
- Code: `hp.models.dflow.riemannian_adam_dflow` and the option `--set optimizer=riemannian` of `scripts/evaluate.py`
  (dev, d0e8d97).
