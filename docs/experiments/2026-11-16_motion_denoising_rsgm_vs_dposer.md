# Motion denoising: RSGM against DPoser and PoseD-Flow (PoseD-Flow's protocol)

PoseD-Flow (CVPR 2026, Tab. 3) cleans the noisy 3D joints of a motion by fitting body poses to them under a pose prior.
Does RSGM, our score model on SO(3)^J, do this better than DPoser and PoseD-Flow on their protocol? Which way of
using the prior works for it: their D-Flow or DPoser's optimization (score distillation, SDS)?

## Summary

- **2026-12-06: tuning the weights of the SDS terms and DPoser's post-smoothing gains both priors 2-2.5 mm on the
  test; RSGM stays level with DPoser at 40 mm and is 0.71 mm better at 100 mm.** With the same five knobs tuned on
  validation for each (prior, temporal and data weights, final steps, a Gaussian filter over the frames), the test
  gives RSGM `fact_RDW` s10 15.34 / 27.41 and 26.09 / 38.61 mm, DPoser 15.32 / 27.62 and 26.79 / 38.73 mm (MPJPE /
  MPVPE at 40 / 100 mm); paired, MPJPE +0.02 [−0.04, +0.08] and −0.71 [−0.85, −0.57] mm. The gain needs the filter:
  without it the tuned settings are worse than before (validation). Guided reverse sampling instead of SDS and the noise-expert
  cascade kx123 bring nothing (negative), and tuning the noise window again with the weights gains at most
  0.04 mm (negative). See the section "2026-12-06".
- **2026-12-09: the 0.71 mm at 100 mm is probably in part DPoser's filter: not a claim.** DPoser's study chose too
  narrow a filter at 100 mm. With the filter that validation picks for each prior, the validation lead of RSGM there
  falls from 1.14 to 0.38 mm of MPJPE [0.25, 0.52]; the test was not run again. Robust and adaptive filters bring
  nothing beyond the width of the Gaussian, except 0.09 mm for DPoser at 100 mm. See "Other filters over the frames".
- **2026-12-17 (validation): the prior matters a lot, the choice between two good priors little so far.** Removing the
  prior term from RSGM's tuned settings costs 3.8 / 12.1 mm of MPJPE at 40 / 100 mm (an upper bound: the weights were
  tuned with it). Of four ideas on top, averaging similar frames passed its rule, −0.70 mm at 100 mm; twice the steps,
  the noise experts and smoother heads and wrists gave little. With a filter of its own PoseD-Flow comes close at 40 mm
  (RSGM −0.90 [−2.25, +0.15] mm) and stays 3.2 mm behind at 100 mm. The test of these rows is fixed and not run yet.
  See the section "2026-12-17".
- **Tuned alike, RSGM matches DPoser in MPJPE with half the steps, and beats it at the same steps.** DPoser was
  tuned afterwards by the same procedure as RSGM (section "2026-11-20: DPoser tuned the same way") and chose about
  twice RSGM's steps (399 against 201 at 40 mm, 801 against 399 at 100 mm). Against it, "ours" (RSGM 1536x6 c10 with
  SDS) differs by −0.02 mm [−0.08, +0.04] at 40 mm and −0.10 mm [−0.24, +0.03] at 100 mm: a tie. RSGM 1536x6 tuned
  again at DPoser's steps (section "2026-11-21: RSGM at the tuned DPoser's budget") is better than the tuned DPoser
  by 0.19 mm [0.15, 0.23] at 40 mm and 0.19 mm [0.07, 0.31] at 100 mm: 17.56 against 17.75 and 28.50 against 28.69 mm.
- **In MPVPE, "ours" is better than the tuned DPoser at 40 mm,** 30.84 against 31.49 mm, −0.65 mm [−0.83, −0.47]; at
  100 mm it is a tie, −0.09 mm [−0.39, +0.22]. The tuning of DPoser, on MPJPE alone, cost it 0.75 mm of MPVPE at 40 mm.
- **Against DPoser at its authors' settings, "ours" is better in MPJPE,** by a small margin: 17.73 against 17.89 mm,
  −0.16 mm [−0.23, −0.09], and 28.59 against 29.10 mm, −0.52 mm [−0.65, −0.38]; MPVPE is a tie. This was the
  comparison the test was planned for; it set tuned RSGM against untuned DPoser.
- **Both diffusion priors beat PoseD-Flow's checkpoint clearly:** 18.62 and 33.77 mm, 0.9 and 5.2 mm behind "ours".
- **The network hardly matters.** On the test, every isotropic RSGM at the tuned settings lies within 0.06 mm of
  "ours": 1536x6, 512x4 c10, 512x4 full, res_norm and abl_residual.
- **D-Flow does not suit the diffusion models.** RSGM via D-Flow scores 19.94 / 32.29 mm on the test, and DPoser via
  D-Flow 24.03 / 51.71. Score distillation is the way for both.
- **The settings had to be tuned, for both priors.** RSGM's hand-picked first guess loses 3.9 mm to DPoser at 100 mm;
  tuned, it wins. DPoser gains 0.14 / 0.41 mm from its tuning, mostly from more steps.
- **Decision.** For motion denoising we use RSGM with SDS at the tuned settings. The claim the test supports: "as
  accurate as a tuned DPoser at half the network calls, and 0.2 mm more accurate in MPJPE at the same calls"; in
  MPVPE RSGM is better or level at 40 mm and level at 100 mm. The margins are small (0.1-0.2 mm, one seed).
  Per-joint noise in training does not help here (validation; see
  [the per-joint noise report](2026-11-18_denoising_per_joint_noise.md)).

## Setup

### Protocol (`src/hp/evaluation/denoising.py`, `src/hp/models/motion_denoising.py`)

- **Test.** The 190 HumanEva chunks of PoseD-Flow and DPoser: AMASS SMPL-X stageii fits. The first and last 10% of
  each file are cut, the motion is resampled to 30 Hz by linspace, and it is chunked into 60 frames. Their scripts as
  published give 1002 chunks (240 without the 10% cut). This preprocessing, DPoser's, gives exactly the 190 of the
  paper. HumanEva is in their validation split, so no model trained on their training data has seen it.
- **Validation.** 100 chunks of HDM05, SFU and MoSh with the same preprocessing, drawn with seed 0. All settings were
  chosen there. Both splits are in `~/data/experiments/denoising/sequences.pt`.
- **Noise.** Gaussian, σ = 40 or 100 mm, on the 22 body joints of SMPL-X neutral (betas 0, root orientation identity),
  seeded by the sequence index. The input MPJPE is 63.8 / 159.5 mm on the test and 63.7 / 159.3 mm on validation.
- **Metrics (mm).** MPJPE of the 22 joints, the metric of their table, averaged over all frames. MPVPE of all
  vertices with the toes at rest is an addition and is not in the paper.
- **D-Flow.** As PoseD-Flow, with their settings. One ODE start per frame, Euler 100. The loss is the joint MSE, plus a
  temporal geodesic term (weight 1e-2 at 40 mm, 1e-1 at 100 mm), plus 1e-5 x the running cost. Their RiemannianAdam
  at lr 0.25, for 300 / 400 steps.
- **DPoser's optimization.** Rewritten from DPoser-X `motion_denoising.py`: Adam on the axis-angle poses with a data
  term, a temporal term and the prior term, for 3 iterations of `steps_per_iter` steps. DPoser's own settings are
  3 x 60 steps with t from 0.25 to 0.05 at 40 mm, and 3 x 80 steps with t from 0.25 to 0.1 at 100 mm, weight 1. For
  RSGM the prior term is score distillation on SO(3)^J (`dposer_denoise`): at every step the pose is noised by
  IGSO(3) at time t, denoised by one Tweedie step, and pulled toward the result with weight `sds_weight`.
- **"w/o prior".** The same optimization without the prior term.

### Models

| row | weights |
|---|---|
| PoseD-Flow | their checkpoint, `~/data/posedflow_ckpt/checkpoints/epoch-009_step-0_loss-0.0000.ckpt` |
| DPoser | ours, retrained on their full data, `~/data/experiments/full/dposer_posedflow_s10/run_0001` |
| RSGM 1536x6 c10 | `~/data/experiments/rsgm_posedflow_s10/run_0001` |
| RSGM 512x4 c10 | `~/data/experiments/rsgm_posedflow_small_s10/run_0001` |
| RSGM 512x4 full | `~/data/experiments/full/rsgm_posedflow_small_s10/run_0001` |
| RSGM res_norm c10 | `~/data/experiments/rsgm_posedflow_res_norm_s10/run_0001` |
| RSGM abl_residual c10 | `~/data/experiments/rsgm_posedflow_abl_residual_s10/run_0001` |

All runs use seed 10. "c10" is the 10% condition subset of their training data, and "full" is all of it.

### Tuning and the rule for the test

- **Studies.** Two Optuna studies (TPE, 40 trials each) tuned the SDS of RSGM 512x4 c10 on the 100 validation chunks,
  one per noise level: `config/denoising_tuning/rsgm_sds_{40,100}mm.yaml`, `scripts/tune_denoising.py`. The objective
  was MPJPE. The space was t_max, t_min as a fraction of t_max, sds_weight, lr, and the number of steps per
  iteration: 67 or 133 at 40 mm, and 80, 133 or 267 at 100 mm.
- **Best trials.**
  - 40 mm, trial 36, 18.69 mm: t_max 0.0595, t_min 0.387 t_max, weight 7.75, lr 0.0413, 3 x 67 steps.
  - 100 mm, trial 29, 30.87 mm: t_max 0.0515, t_min 0.881 t_max, weight 4.38, lr 0.0422, 3 x 133 steps.
- **The rule, written in the YAML files before the test.**
  - The best trial's settings are used for every RSGM row.
  - The RSGM row with the lowest validation MPJPE at these settings is "ours".
  - A second row reports RSGM 512x4 at DPoser's number of steps, with the other settings of the best trial.
  - The test is run once per row.
- **abl_residual.** It joined later, from the per-joint-noise line, as a declared extra row.
- **Untuned rows.** PoseD-Flow and the D-Flow rows run with their authors' settings. DPoser runs with its authors'
  settings and, since 2026-11-20, also with settings tuned like RSGM's (section "2026-11-20: DPoser tuned the same
  way").
- **Machines.** The test ran on workstation1, cuda, in one run (`test2.log`). The validation rows ran on the
  servers and the Mac.

### The settings of every row

DPoser's optimization: Adam on the axis-angle poses, 3 iterations, the noise time t going down linearly from t_max
to t_min over all steps. t is the model's own time: RSGM's IGSO(3) time and DPoser's VP-SDE time are on different
scales, so their windows are not comparable. Validation and test MPJPE in mm; for the RSGM rows a range over the
isotropic networks.

| model | noise | t_max | t_min | sds_weight | lr | steps | chosen by | valid | test |
|---|---|---|---|---|---|---|---|---|---|
| RSGM, every isotropic network | 40 mm | 0.0595 | 0.0230 (0.387 t_max) | 7.75 | 0.0413 | 3 x 67 = 201 | `rsgm_sds_40mm`, trial 36, on 512x4 c10 | 18.57–18.73 | 17.68–17.74 |
| RSGM, every isotropic network | 100 mm | 0.0515 | 0.0453 (0.881 t_max) | 4.38 | 0.0422 | 3 x 133 = 399 | `rsgm_sds_100mm`, trial 29, on 512x4 c10 | 30.79–30.92 | 28.59–28.65 |
| RSGM 512x4 c10, DPoser's steps | 40 / 100 mm | as above | as above | as above | as above | 3 x 60 / 3 x 80 | the rule (equal budget) | 18.75 / 31.56 | 17.70 / 29.20 |
| RSGM, first guess | 40 / 100 mm | 0.05 | 0.01 | 10 | 0.03 | 3 x 60 / 3 x 80 | by hand, 10 sequences at 40 mm | 19.00 / 35.72 (1536x6) | 17.69 / 33.00 (1536x6) |
| RSGM abl_residual_aniso (per joint) | 40 mm | 0.0166 | 0.0064 | 7.75 | 0.0413 | 3 x 67 | "t geo" map of the isotropic set (`rsgm_sds_aniso_40mm` found nothing better) | 19.47 | – |
| RSGM abl_residual_aniso (per joint) | 100 mm | 0.0170 | 0.0067 (0.394 t_max) | 7.53 | 0.0378 | 3 x 133 | `rsgm_sds_aniso_100mm`, trial 22 | 32.68 | – |
| DPoser full | 40 mm | 0.25 | 0.05 | 1 | 0.03 | 3 x 60 = 180 | the authors (not tuned) | 19.19 | 17.89 |
| DPoser full | 100 mm | 0.25 | 0.10 | 1 | 0.03 | 3 x 80 = 240 | the authors (not tuned) | 32.23 | 29.10 |
| DPoser full, tuned | 40 mm | 0.224 | 0.079 (0.351 t_max) | 0.76 | 0.0407 | 3 x 133 = 399 | `dposer_sds_40mm`, trial 35 | 18.72 | 17.75 |
| DPoser full, tuned | 100 mm | 0.375 | 0.182 (0.485 t_max) | 0.15 | 0.0219 | 3 x 267 = 801 | `dposer_sds_100mm`, trial 8 | 31.60 | 28.69 |
| RSGM 1536x6, tuned DPoser's budget | 40 mm | 0.0769 | 0.0229 (0.298 t_max) | 3.42 | 0.0356 | 3 x 133 = 399 | `rsgm_sds_budget_40mm`, trial 25, on 512x4 c10 | 18.62 (512x4) | 17.56 |
| RSGM 1536x6, tuned DPoser's budget | 100 mm | 0.0515 | 0.0454 (0.881 t_max) | 4.38 | 0.0422 | 3 x 267 = 801 | `rsgm_sds_budget_100mm`, trial 0, on 512x4 c10 | 30.89 (512x4) | 28.50 |
| w/o prior | 40 / 100 mm | – | – | – (no prior term) | 0.03 | 3 x 60 / 3 x 80 | DPoser's settings without the prior term | 23.43 / 50.54 | 22.73 / 49.57 |

D-Flow: the ODE start of every frame is optimized through Euler 100, start weight guess_weight 0.75, with RiemannianAdam
for the priors on SO(3)^J and Adam for DPoser's Euclidean latent.

| model | noise | lr | steps | temp_weight | running_weight | chosen by | valid | test |
|---|---|---|---|---|---|---|---|---|
| PoseD-Flow, their checkpoint | 40 mm | 0.25 | 300 | 1e-2 | 1e-5 | the authors | 19.83 | 18.62 |
| PoseD-Flow, their checkpoint | 100 mm | 0.25 | 400 | 1e-1 | 1e-5 | the authors | 31.73 | 33.77 |
| RSGM 512x4 c10 / DPoser full | 40 / 100 mm | as PoseD-Flow | as PoseD-Flow | as PoseD-Flow | as PoseD-Flow | PoseD-Flow's settings, not tuned | 31.81 / 33.53 and 24.22 / 50.78 | 19.94 / 32.29 and 24.03 / 51.71 |

What tuning changed for RSGM: a narrow, low window of noise (t about 0.05, where DPoser uses 0.25 to 0.05), a prior
weight 4-8 times DPoser's, and at 100 mm almost a single noise level (t_min 0.88 t_max) with more steps. The first
guess had a wider and lower window (0.05 to 0.01) and fewer steps. At 100 mm it lost 4.4 mm to the tuned set on the
test (33.00 against 28.59 mm). In the pictures of `motion_denoising.ipynb` its bodies also look less natural; that
is a visual impression, not a measurement.

## Results

### Validation (100 chunks), MPJPE / MPVPE, mm

| row | steps (40 / 100 mm) | 40 mm | 100 mm |
|---|---|---|---|
| w/o prior | 180 / 240 | 23.43 / 49.29 | 50.54 / 72.63 |
| PoseD-Flow, their checkpoint (D-Flow) | 300 / 400 | 19.83 / **37.19** | 31.73 / 56.89 |
| DPoser, its own method | 180 / 240 | 19.19 / 38.15 | 32.23 / 54.38 |
| DPoser, its own method, tuned (best trials) | 399 / 801 | 18.72 / 38.98 | 31.60 / 55.06 |
| DPoser via D-Flow | 300 / 400 | 24.22 / 78.47 | 50.78 / 77.19 |
| RSGM 512x4 c10, D-Flow | 300 / 400 | 31.81 / 53.45 | 33.53 / 57.07 |
| **RSGM 1536x6 c10, SDS ("ours")** | 201 / 399 | **18.57** / 37.62 | **30.79** / 51.22 |
| RSGM 512x4 c10, SDS | 201 / 399 | 18.71 / 38.19 | 30.87 / 51.43 |
| RSGM 512x4 full, SDS | 201 / 399 | 18.66 / 38.16 | 30.90 / 51.52 |
| RSGM res_norm c10, SDS | 201 / 399 | 18.73 / 37.99 | 30.92 / 51.21 |
| RSGM abl_residual c10, SDS | 201 / 399 | 18.63 / 37.97 | 30.81 / 51.26 |
| RSGM 512x4 c10, SDS, DPoser's steps | 180 / 240 | 18.75 / 38.06 | 31.56 / **51.20** |

The tuned rows of 1536x6, 512x4 full and res_norm ran on the servers. Their files were copied to the Mac cache on
2026-11-21 and give the numbers above. The 512x4 c10 row above is the Mac run, in cache_aniso; its server run gave
18.72 / 30.87.

The RSGM settings were tuned on these same chunks, so the RSGM rows are optimistic. They differ among themselves by
at most 0.16 mm.

### Test (190 HumanEva chunks), MPJPE / MPVPE, mm

| row | 40 mm | 100 mm |
|---|---|---|
| paper: w/o prior / VPoser / Pose-NDF | 24.19 / 23.42 / 22.13 | 51.48 / 49.10 / 46.10 |
| paper: DPoser / PoseRFM (their model) | 19.87 / 18.88 | 33.18 / 34.68 |
| w/o prior | 22.73 / 43.83 | 49.57 / 67.56 |
| PoseD-Flow, their checkpoint (D-Flow) | 18.62 / 31.76 | 33.77 / 55.04 |
| DPoser, its own method | 17.89 / **30.74** | 29.10 / **40.92** |
| DPoser, its own method, tuned | 17.75 / 31.49 | 28.69 / 41.16 |
| RSGM 1536x6 c10, SDS, tuned DPoser's budget | **17.56** / 31.20 | **28.50** / 41.28 |
| DPoser via D-Flow | 24.03 / 79.64 | 51.71 / 79.80 |
| RSGM 512x4 c10, D-Flow | 19.94 / 32.92 | 32.29 / 50.26 |
| **RSGM 1536x6 c10, SDS ("ours")** | 17.73 / 30.84 | **28.59** / 41.07 |
| RSGM 512x4 c10, SDS | **17.68** / 31.12 | **28.59** / 41.39 |
| RSGM 512x4 full, SDS | **17.68** / 31.09 | 28.65 / 41.39 |
| RSGM res_norm c10, SDS | 17.73 / 30.87 | 28.63 / 41.32 |
| RSGM abl_residual c10, SDS | 17.74 / 31.18 | **28.59** / 41.40 |
| RSGM 512x4 c10, SDS, DPoser's steps | 17.70 / 31.07 | 29.20 / 41.53 |
| RSGM 1536x6 c10, SDS, first guess (see below) | 17.69 / 30.36 | 33.00 / 43.33 |
| RSGM abl_residual lik c10, SDS (after the fact) | 17.71 / 31.20 | 28.71 / 41.56 |
| RSGM abl_residual ln m3 c10, SDS (after the fact) | 17.76 / 31.08 | **28.53** / 41.22 |
| RSGM abl_residual ln m4 c10, SDS (after the fact) | 17.85 / 31.06 | 28.62 / 41.31 |

The rows "after the fact" were not meant for the test: the networks trained with more weight on small noise (lik,
log-normal noise levels) lost to the isotropic rows on validation and were left out. They were run on the test on
2026-11-21 on workstation1 all the same, after the other rows. They were not used for any choice, and they fall in
the range of the other RSGM rows (17.71-17.85 and 28.53-28.71 mm).

Our reruns are lower than the paper's numbers for every row we share with it: w/o prior by 1.5 / 1.9 mm, DPoser by
2.0 / 4.1 mm and PoseD-Flow by 0.3 / 0.9 mm. Only rows run on the same protocol here are compared. Likely causes are our SMPL-X fits of HumanEva and the
body model; their data may be the SMPL+H fits.

### Paired against DPoser at its authors' settings on the test (per-sequence MPJPE, row − DPoser)

Each entry is the mean difference in mm, its 95% bootstrap interval over the 190 sequences, and the share of
sequences where the row is better.

| row | 40 mm | 100 mm |
|---|---|---|
| PoseD-Flow | +0.73 [+0.54, +0.91], 26% | +4.67 [+3.60, +5.74], 32% |
| **RSGM 1536x6, SDS ("ours")** | **−0.16 [−0.23, −0.09], 65%** | **−0.52 [−0.65, −0.38], 73%** |
| RSGM 512x4 c10, SDS | −0.21 [−0.28, −0.14], 65% | −0.51 [−0.65, −0.37], 75% |
| RSGM 512x4 full, SDS | −0.21 [−0.28, −0.14], 69% | −0.46 [−0.58, −0.33], 71% |
| RSGM res_norm, SDS | −0.16 [−0.23, −0.08], 66% | −0.47 [−0.61, −0.33], 71% |
| RSGM 512x4 c10, SDS, DPoser's steps | −0.19 [−0.26, −0.12], 63% | +0.10 [−0.06, +0.26], 53% |
| RSGM 512x4 c10, D-Flow | +2.05 [+1.64, +2.51], 18% | +3.19 [+2.42, +3.97], 28% |
| RSGM 1536x6, SDS, first guess | −0.19 [−0.24, −0.15], 76% | +3.90 [+3.72, +4.08], 0% |

The MPVPE of "ours" − DPoser is +0.10 [−0.07, +0.28] at 40 mm and +0.15 [−0.20, +0.50] at 100 mm. The other RSGM
rows are 0.1-0.6 mm worse than DPoser in MPVPE.

Against "ours", the other tuned RSGM rows differ by −0.05 to +0.06 mm in MPJPE. At 100 mm, RSGM 512x4 at DPoser's
number of steps is 0.61 mm [0.53, 0.68] worse than the same model at 3 x 133 steps. At 40 mm the two are equal:
+0.02 mm [−0.00, +0.04].

Per subject at 100 mm (S1 / S2 / S3), "ours" is 28.43 / 28.59 / 28.75 and DPoser is 28.97 / 29.22 / 29.15 mm. The gain
holds for each subject.

## 2026-11-20: DPoser tuned the same way

The test above sets RSGM at settings tuned on validation against DPoser at its authors' settings. To compare the
priors and not the tuning, DPoser was tuned by the same procedure.

- **Studies.** `config/denoising_tuning/dposer_sds_{40,100}mm.yaml`: DPoser full in its own optimization, 100
  validation chunks, 40 trials each (TPE), objective MPJPE, run on workstation1 (cuda). The space is that of the RSGM
  studies with DPoser's own scale of t (t_max 0.03-0.8, log), sds_weight 0.1-30 (log), lr 0.01-0.1, and the same
  numbers of steps plus DPoser's own (60, 67, 133 at 40 mm; 80, 133, 267 at 100 mm). Trial 0 is DPoser's settings,
  trial 1 the same at 3 x 133 steps.
- **The rule, written in the files before the runs.** The best trial forms one more row, "DPoser: their full, DPoser
  method, tuned", run once on the test. Both DPoser rows stay in the report; "ours" is not chosen again.
- **Best trials** (validation MPJPE / MPVPE, mm): 40 mm trial 35, 18.72 / 38.98 (DPoser's settings 19.19 / 38.18);
  100 mm trial 8, 31.60 / 55.06 (32.24 / 54.38). Trial 1, DPoser's settings at 3 x 133 steps, already gives 19.07 and
  31.89: most of the gain is the number of steps. The best trials keep DPoser's broad window (t from about 0.2-0.4 down
  to 0.08-0.18) and a weight below 1, and both chose the largest number of steps offered (3 x 133 and 3 x 267).

Test, paired over the 190 sequences, "ours" − tuned DPoser (mean difference in mm, 95% bootstrap interval, share of
sequences where "ours" is better):

| metric | 40 mm | 100 mm |
|---|---|---|
| MPJPE | −0.02 [−0.08, +0.04], 52% | −0.10 [−0.24, +0.03], 55% |
| MPVPE | −0.65 [−0.83, −0.47], 68% | −0.09 [−0.39, +0.22], 57% |
| steps (network calls) | 201 against 399 | 399 against 801 |

- The tuned DPoser gains 0.14 mm [0.11, 0.18] at 40 mm and 0.41 mm [0.31, 0.52] at 100 mm in MPJPE over its
  authors' settings, and loses 0.75 mm [0.60, 0.91] and 0.24 mm [−0.02, +0.50] in MPVPE.
- Every tuned isotropic RSGM row is within −0.07 to −0.01 mm of the tuned DPoser at 40 mm and −0.10 to −0.04 mm at
  100 mm in MPJPE; only 512x4 c10 and 512x4 full at 40 mm have intervals that exclude 0, by 0.00-0.01 mm.
- At DPoser's original steps (180 / 240) RSGM 512x4 gets 17.70 / 29.20 mm: as the tuned DPoser at 40 mm with less
  than half its steps, 0.51 mm [0.33, 0.69] behind it at 100 mm with 30% of its steps.
- Per subject (S1 / S2 / S3) the tuned DPoser is 17.84 / 17.85 / 17.57 and 28.52 / 28.74 / 28.82 mm; "ours" is
  17.82 / 17.66 / 17.69 and 28.43 / 28.59 / 28.75 mm.

## 2026-11-21: RSGM at the tuned DPoser's budget

The tuned DPoser uses twice RSGM's steps. The RSGM studies had tried those numbers of steps in only 2 of 40 trials
each, so whether RSGM gains from them was open.

- **Studies.** `config/denoising_tuning/rsgm_sds_budget_{40,100}mm.yaml`: RSGM 512x4 c10, steps fixed at the tuned
  DPoser's (3 x 133 at 40 mm, 3 x 267 at 100 mm), t_max, t_min, sds_weight and lr tuned again (lr from 0.005, t_min
  up to 0.95 t_max at 100 mm), 30 trials each, 100 validation chunks, objective MPJPE, workstation1. Trial 0: the
  tuned RSGM settings at twice the steps; trial 1: the same at half the lr.
- **The rule, written in the files before the runs.** The best trial forms the row "RSGM 1536x6: their c10, DPoser
  method, DPoser's tuned budget" (the network of "ours"), run once on the test and compared with the tuned DPoser.
  "ours" is not chosen again.
- **Best trials** (validation, RSGM 512x4 c10, MPJPE / MPVPE, mm): 40 mm trial 25, 18.62 / 39.54 (t_max 0.0769, t_min
  0.298 t_max, weight 3.42, lr 0.0356), against 18.69 / 38.20 at 3 x 67 steps; 100 mm trial 0, i.e. the earlier
  settings at twice the steps, 30.89 / 52.32, against 30.87 / 51.39 at 3 x 133. On validation the extra steps gave
  0.07 mm at 40 mm and nothing at 100 mm, at a cost of 1 mm of MPVPE.

Test, 190 sequences, MPJPE / MPVPE (mm), and paired differences of the budget row (mean, 95% interval, share of
sequences where the budget row is better):

| row | steps | 40 mm | 100 mm |
|---|---|---|---|
| RSGM 1536x6, tuned DPoser's budget | 399 / 801 | **17.56** / 31.20 | **28.50** / 41.28 |
| RSGM 1536x6 ("ours") | 201 / 399 | 17.73 / **30.84** | 28.59 / **41.07** |
| DPoser, tuned | 399 / 801 | 17.75 / 31.49 | 28.69 / 41.16 |
| budget row − tuned DPoser, MPJPE | | −0.19 [−0.23, −0.15], 75% | −0.19 [−0.31, −0.07], 61% |
| budget row − tuned DPoser, MPVPE | | −0.29 [−0.47, −0.10], 58% | +0.13 [−0.17, +0.43], 52% |
| budget row − "ours", MPJPE | | −0.17 [−0.23, −0.12], 68% | −0.09 [−0.16, −0.02], 59% |
| budget row − "ours", MPVPE | | +0.36 [+0.16, +0.57], 42% | +0.21 [+0.06, +0.37], 43% |

- At an equal budget RSGM is more accurate than the tuned DPoser in MPJPE at both noise levels, by 0.19 mm; in
  MPVPE it is better at 40 mm and level at 100 mm.
- Against "ours", the extra steps give 0.17 / 0.09 mm of MPJPE and cost 0.36 / 0.21 mm of MPVPE: the same trade
  as on validation. The test gain at 40 mm (0.17 mm) is larger than validation suggested (0.07 mm on 512x4).

### Findings on the way

- **PoseD-Flow's optimizer.** Their RiemannianAdam (geoopt, on their `SO3Power`) keeps one second moment per joint,
  so a joint turns by about lr/√2 per step. Adam per coordinate takes steps up to √6 times larger at the same lr.
  With plain Adam at their lr of 0.25, PoseD-Flow gave 25.9 mm on 2 validation chunks; with their optimizer it gave
  18.5 mm. D-Flow now has `optimizer="riemannian"`, which the denoising rows use. The completion results of
  [2026-11-13](2026-11-13_pose_completion_rsgm_vs_dposer.md) used plain Adam for all models and were not re-run.
- **An MPS bug.** On the Mac (MPS, torch 2.13), the SMPL-X `BodyModel` returns wrong joints, off by up to 9 m, for
  more than 1024 poses in one call. With 1024 or fewer it matches the CPU to 4e-7. `Body` now runs in chunks of 512
  poses, and the metrics version was raised to 2 so that the cache is recomputed. CUDA is not affected.
- **The first-guess test, a mistake reported as such.** The test of the RSGM SDS rows was first run (2026-11-17)
  with the commit before the tuned settings. That commit used the hand settings: t from 0.05 to 0.01, weight 10,
  DPoser's steps. Those files are kept under the label "first guess", and the tuned rows were then tested once. The
  first guess is close at 40 mm (17.69 mm) and far behind at 100 mm (33.00 mm). It was not used for any choice.
- **RSGM via D-Flow, validation against test.** RSGM via D-Flow gives 31.81 mm on validation but 19.94 mm on the test
  at 40 mm. The reason is a tail: on 4 of the 100 validation chunks D-Flow diverges, to 122-166 mm. These are SFU
  yoga and HDM05 chunks. Without them the mean is 27.18 mm, and the median is 21.33 mm on validation against 19.22
  mm on the test. The 190 HumanEva chunks (walking, jogging, gestures and the like) have no such chunk; their
  maximum is 43 mm.
- **Per-joint noise.** Per-joint noise in training (aniso, per joint) is worse than isotropic noise on validation; see
  [the per-joint noise report](2026-11-18_denoising_per_joint_noise.md).
- **Per-axis noise (aniso_x).** A quick look (2026-11-20) used the first 30 validation chunks, the isotropic SDS
  settings with "t geo", and the per-axis model `fact_NA_x` from `experimental/aniso-models` at 2a8946c. It is worse
  still. MPJPE at 40 / 100 mm:

  | model | 40 mm | 100 mm |
  |---|---|---|
  | isotropic fact_N | 19.48 | 32.22 |
  | per-joint fact_NA | 20.20 | 34.23 |
  | per-axis fact_NA_x | 21.61 | 38.18 |
  | DPoser, same chunks | 19.78 | 33.14 |

  This was not a protocol run: it ran from a scratch overlay of that branch, and nothing was cached in the repository.

## 2026-12-06: The weights of the SDS terms and post-smoothing

The earlier studies tuned the noise window, the prior weight, lr and the steps of SDS, and kept DPoser's other
choices: temporal weight 10 (1 + i), data weight 100 / (1 + i²) in iteration i, no smoothing. Is there more in those?
Branch `experimental/denoise-weights`; model RSGM `fact_RDW` s10 (19 joints, isotropic,
`~/data/experiments/factorial/rsgm_posedflow_fact_RDW_s10/run_0001`) at the "ours" window, lr and steps.

### Setup

- **New knobs** (`hp.models.motion_denoising.dposer_denoise`): `temp_weight` (a factor on the temporal term),
  `data_decay` (data weight 100 / (1 + i²)^data_decay; 0 is flat), `final_steps` (steps without the prior at the
  end), `post_smooth` (a Gaussian filter of sigma frames over the axis-angle poses on a window of ±3 frames,
  DPoser's own post-processing, `smooth_poses`). Defaults reproduce the earlier rows bit for bit.
- **Validation:** 200 chunks (`sequences("valid", n_valid=200)`; the first 100 are those of the earlier studies),
  same noise and seeds in every trial.
- **RSGM studies** `config/denoising_tuning/rsgm_rdw_weights_{40,100}mm.yaml`: sds_weight (log, about 0.3-3.3x its
  tuned value: 2.5-25 at 40 mm, 1.5-15 at 100 mm), temp_weight 0.25-8 (log), data_decay 0-1, final_steps {0, 20, 50},
  post_smooth {0, 0.5, 1, 1.5, 2}; 40 TPE trials each, objective MPJPE; trial 0 "ours", trial 1 "ours" + filter
  sigma 1. Workstation1 (40 mm) and workstation2 (100 mm), commit ba97fda.
- **The rule, in the files before the runs:** the best trial forms the row "RSGM fact_RDW s10: their c10, DPoser
  method, tuned weights", run once on the test; if it beats "ours" there by more than 0.2 mm, DPoser's weights are
  tuned in the same space before any claim against DPoser, since neither the weights nor the filter are specific
  to RSGM.
- **DPoser studies** `config/denoising_tuning/dposer_weights_{40,100}mm.yaml` (written after the RSGM studies, before
  any test of this phase): DPoser (ours, their full data) at its tuned window, lr and steps (`dposer_sds_*`),
  sds_weight in the same ratio to its tuned value as RSGM's range (0.245-2.45 at 40 mm, 0.053-0.53 at 100 mm), the
  other four knobs as for RSGM; 40 trials each, workstation2, commit 2e8cba1. The best trial forms the row "DPoser:
  their full, DPoser method, tuned weights", run once on the test.
- **Diagnostic** (`explore/evaluation/denoising_weights/diagnostic.py`, validation, before the studies): "ours"
  with one term changed at a time.
- **Edge of the filter** (`explore/evaluation/denoising_weights/smooth_edge.py`): the best RSGM settings run once
  without the filter, then sigma 0-4 and a box (sigma infinite), windows ±3 and ±5, on the same chunks.

### Diagnostic (validation, 200 chunks, "ours" on fact_RDW s10), MPJPE / MPVPE, mm

| variant | 40 mm | 100 mm |
|---|---|---|
| ours | 18.86 / 39.13 | 31.09 / 52.90 |
| ours + filter sigma 1 | **17.29** / **38.04** | 29.10 / **51.66** |
| ours + filter sigma 2 | 17.81 / 38.62 | **28.78** / 51.72 |
| no prior | 23.67 / 57.52 | 50.75 / 96.94 |
| no temporal term | 29.03 / 53.30 | 62.50 / 100.19 |
| temporal x0.5 | 19.64 / 36.76 | 34.49 / 51.97 |
| temporal x2 | 20.91 / 44.95 | 32.55 / 58.65 |
| temporal x4 | 26.35 / 53.93 | 38.30 / 68.34 |
| flat data weight | 26.95 / 38.29 | 59.00 / 65.92 |
| 50 final steps without prior | 20.13 / 41.56 | 35.77 / 55.89 |

The prior and the temporal term both matter (without them 5-20 and 10-31 mm worse); each single change of the
weights is worse than "ours", and only the filter helps alone.

### Studies (validation, 200 chunks), best trials, MPJPE / MPVPE, mm

| study | trial 0 (start) | trial 1 (+ filter 1) | best | best settings |
|---|---|---|---|---|
| RSGM 40 mm | 18.86 / 39.13 | 17.29 / 38.04 | **15.49** / **31.19** (t34) | sds 16.05, temp 0.41, data_decay 0.24, final 0, filter 2 |
| RSGM 100 mm | 31.10 / 52.90 | 29.11 / 51.67 | **27.67** / **48.17** (t39) | sds 14.84, temp 2.04, data_decay 0.09, final 0, filter 2 |
| DPoser 40 mm | 18.94 / 40.28 | 16.85 / 39.03 | 15.72 / 33.37 (t39) | sds 1.17, temp 0.43, data_decay 0.83, final 0, filter 1.5 |
| DPoser 100 mm | 31.84 / 56.41 | 30.08 / 55.65 | 28.83 / 50.50 (t28) | sds 0.259, temp 0.42, data_decay 0.83, final 0, filter 1.5 |

- Both priors gain about 3 mm of MPJPE on validation. RSGM moves to a larger prior weight (2-3.4x) and an almost
  flat data weight; DPoser keeps its data decay and lowers the temporal weight. No good trial uses final steps.
- RSGM's best trials sit on two edges: filter sigma 2 (the largest value) and, at 100 mm, sds_weight 14.8 of 15.
  The RSGM 100 mm study found its best only at trial 39 (best of the first 20: 29.73 mm); the DPoser 40 mm study also
  found its best at the last trial. Neither may have converged.

### Edge of the filter (validation, RSGM best settings run once without the filter), MPJPE / MPVPE, mm

| filter sigma (window ±3) | 40 mm | 100 mm |
|---|---|---|
| 0 | 25.20 / 37.19 | 35.62 / 52.03 |
| 1 | 16.79 / 31.90 | 29.47 / 48.85 |
| 1.5 | 15.63 / 31.21 | 28.11 / 48.29 |
| 2 (the studies' choice) | **15.49** / **31.19** | 27.67 / **48.17** |
| 2.5 | 15.60 / 31.31 | 27.56 / 48.18 |
| 3 | 15.72 / 31.42 | **27.54** / 48.21 |
| box (sigma infinite) | 16.22 / 31.83 | 27.65 / 48.37 |

- The sigma-2 rows reproduce the studies' values exactly. The edge does not matter: sigma 3 gains 0.13 mm at
  100 mm (below the 0.3 mm set in advance), nothing at 40 mm; a window of ±5 is no better (best 15.63 and 27.56 mm).
  The filter stays at sigma 2 and no further study was run.
- **Without the filter, the tuned settings are much worse than "ours"** (25.20 against 18.86 mm, 35.62 against
  31.09 mm). The studies weakened the temporal term (40 mm) and the data decay and let the filter remove the jitter:
  the gain is the optimization and the filter together, not better weights alone.

### Test (190 HumanEva chunks), MPJPE / MPVPE, mm

Each new row run once (workstation2, CUDA). The other rows are the earlier test rows: s10 "ours" and kx123 from the
same day on workstation2, 1536x6 "ours", tuned DPoser and PoseD-Flow from the cache of this report.

| row | 40 mm | 100 mm |
|---|---|---|
| **RSGM fact_RDW s10, tuned weights** | 15.34 / **27.41** | **26.09** / **38.61** |
| **DPoser, tuned weights** | **15.32** / 27.62 | 26.79 / 38.73 |
| RSGM fact_RDW s10, ours | 17.71 / 31.19 | 28.57 / 41.37 |
| RSGM 1536x6, ours | 17.73 / 30.84 | 28.59 / 41.07 |
| DPoser, tuned | 17.75 / 31.49 | 28.69 / 41.16 |
| PoseD-Flow, their checkpoint | 18.62 / 31.76 | 33.77 / 55.04 |

Paired over the chunks (mean, 95% bootstrap interval, share of chunks where the first row is better):

| difference | 40 mm | 100 mm |
|---|---|---|
| RSGM tuned weights − DPoser tuned weights, MPJPE | +0.02 [−0.04, +0.08], 54% | **−0.71 [−0.85, −0.57], 79%** |
| RSGM tuned weights − DPoser tuned weights, MPVPE | −0.21 [−0.38, −0.03], 58% | −0.13 [−0.45, +0.20], 55% |
| RSGM tuned weights − RSGM s10 ours, MPJPE | −2.37 [−2.50, −2.25], 100% | −2.48 [−2.63, −2.33], 99% |
| RSGM tuned weights − RSGM s10 ours, MPVPE | −3.78 [−4.07, −3.49], 99% | −2.76 [−3.01, −2.52], 96% |
| DPoser tuned weights − DPoser tuned, MPJPE | −2.43 [−2.54, −2.32] | −1.90 [−2.19, −1.60] |
| DPoser tuned weights − DPoser tuned, MPVPE | −3.87 [−4.13, −3.61] | −2.42 [−2.88, −1.96] |

- The weights and the filter gain 2-2.5 mm of MPJPE and 2.5-4 mm of MPVPE on the test, for both priors.
- Against DPoser tuned the same way, RSGM is level at 40 mm (MPJPE +0.02, MPVPE −0.21 mm) and better at 100 mm
  by 0.71 mm of MPJPE; MPVPE is level. Without the DPoser studies, the comparison would have read −2.4 / −2.6 mm in
  RSGM's favour: the rule paid off.
- PoseD-Flow is now 3.3 / 7.7 mm behind RSGM.

### The window tuned again with the weights (2026-12-08, validation, negative)

The window, lr and steps of "ours" came from RSGM 512x4 c10 without a filter; the weights studies kept them. Studies
`config/denoising_tuning/rsgm_rdw_window_{40,100}mm.yaml` (commit 9918d50, workstation2) tuned t_max, t_min, lr,
sds_weight, temp_weight, data_decay and the filter (sigma 1-3) together, 40 trials each on the first 100 validation
chunks, trial 0 the best point of the weights studies. The rule, in the files before the runs: the 3 best trials run
again on all 200 chunks (`explore/evaluation/denoising_weights/confirm_top.py`; chunks 101-200 unseen), and the best
of them goes to the test only if it beats the weights studies' 15.49 / 27.67 mm by more than 0.3 mm. MPJPE / MPVPE, mm:

| study | trial | on 100 (search) | on 200 |
|---|---|---|---|
| 40 mm | 0 (the earlier best) | **15.43** | **15.49** / **31.19** |
| 40 mm | 36 (t_max 0.085, weight 6.4) | 15.52 | 15.59 / 32.04 |
| 40 mm | 24 | 15.69 | 15.80 / 33.75 |
| 100 mm | 38 (t_max 0.030, t_min 0.68 t_max, weight 27.9) | **27.51** | **27.63** / **47.80** |
| 100 mm | 0 (the earlier best) | 27.56 | 27.67 / 48.17 |
| 100 mm | 22 | 27.57 | 27.74 / 48.35 |

No trial beat the earlier point at 40 mm, and at 100 mm the best gains 0.04 mm: no test row. At 100 mm the leaders
move to a lower, wider window (t_max 0.025-0.036 instead of 0.051) with a larger prior weight, at the same error: the
surface is flat. Every leader keeps the filter at sigma 2. The settings of SDS for this model are exhausted; further
gains need a change of the method or of the model.

### Other filters over the frames (2026-12-09, validation)

Most of the gain of this phase needs the filter, and before the filter the errors are heavy-tailed. Does a nonlinear
or adaptive filter do better than the Gaussian? `explore/evaluation/denoising_weights/robust_filter.py` applies 31
filters to the same unfiltered predictions of the best trials (200 validation chunks, nothing optimized again), all on
the axis-angle vectors with a window of at most ±3 frames: the Gaussian (sigma 1-3), a running median or a Hampel
outlier filter followed by the Gaussian, the Gaussian re-weighted by Huber weights, and a Gaussian whose width
generalized cross-validation (GCV) picks per chunk or per joint. The rule, in the script before the run: the best filter replaces the
study's Gaussian only if it gains more than 0.3 mm of MPJPE. Best of each family, MPJPE / MPVPE, mm:

| filter | RSGM 40 mm | RSGM 100 mm | DPoser 40 mm | DPoser 100 mm |
|---|---|---|---|---|
| the study's Gaussian (RSGM sigma 2, DPoser 1.5) | 15.49 / 31.19 | 27.67 / 48.17 | 15.71 / 33.27 | 28.81 / 50.46 |
| Gaussian, best sigma | 15.49 / 31.19 (2) | 27.54 / 48.21 (3) | 15.71 / 33.42 (2) | 28.14 / 50.31 (3) |
| Huber | 15.49 / 31.19 | 27.54 / 48.21 | 15.71 / 33.42 | **28.05** / 50.21 |
| Hampel + Gaussian | 15.64 / 31.37 | 27.75 / 48.37 | 15.88 / 33.66 | 28.33 / 50.35 |
| median + Gaussian | 17.03 / 32.75 | 28.05 / 48.59 | 16.72 / 34.28 | 28.67 / 50.62 |
| GCV per chunk | 15.59 / 31.25 | 27.86 / 48.31 | 15.84 / 33.49 | 28.35 / 50.39 |

- **The nonlinear filters do not help.** Median, Hampel and GCV are worse than the best Gaussian everywhere. Huber
  equals it, except for DPoser at 100 mm, where it gains 0.09 mm.
- **DPoser was under-filtered at 100 mm.** Its study chose sigma 1.5, although at the same weights sigma 2, also in the
  study's grid, is 0.51 mm better and sigma 3, outside it, 0.67 mm. By the rule DPoser gets Huber (c 1.5, sigma 3,
  −0.76 mm) at 100 mm; RSGM keeps sigma 2 (−0.13 mm is below the threshold), and nothing changes at 40 mm.

RSGM − DPoser on validation at 100 mm (paired, mean, 95% bootstrap interval, share of chunks where RSGM is better):

| filters | MPJPE | MPVPE |
|---|---|---|
| of the studies | −1.14 [−1.33, −0.95], 80% | −2.30 [−2.95, −1.66], 71% |
| by the rule above | −0.38 [−0.52, −0.25], 66% | −2.05 [−2.66, −1.45], 68% |

Two thirds of the validation lead in MPJPE came from DPoser's filter, so the test lead of 0.71 mm is probably too
large as well. **The test was not run again** (the user's decision): the cached test predictions are already filtered,
so it needs a new run of both rows, and its result would not change what we do next. It has to be run before
"RSGM is better than DPoser at 100 mm" is claimed anywhere; the filters for it are fixed in `test_filter.py`.

### Where the remaining error is (2026-12-08, validation, RSGM tuned weights)

`explore/evaluation/denoising_weights/error_sources.py`, cheap edits of the cached predictions, 200 chunks:

- **Head and hands hold about 80% of the vertex error** (6464 of the 10475 vertices). The rotations of the head and
  the wrists move none of the 22 observed joints, so only the prior determines them. With the ground truth there,
  MPVPE falls from 31.19 to 25.24 mm at 40 mm and from 48.17 to 43.87 mm at 100 mm; MPJPE does not change. This is a
  ceiling, not an expected gain.
- **The ends of a chunk** cost at most 0.39 / 0.59 mm of MPJPE (if the three frames at each end were as good as the
  middle). The filter itself, applied to the ground truth, has an error of 5.0 mm.
- **Averaging seeds gains nothing:** 3 seeds at 100 mm give 29.38 instead of 29.44 mm (`seed_spread.py`, the first 20
  chunks).

### Two negative side lines

- **Reverse process instead of SDS** (`explore/evaluation/denoising_weights/reverse_probe.py`, validation, the first
  100 chunks, a probe, not a study). RSGM's reverse SDE guided by the likelihood of the noisy joints, as inpainting
  does completion (DPS-like, through the network and SMPL-X), from the SDS result at t0 = 0.06 (SDEdit) or from noise,
  K = 8 samples averaged per joint; MPJPE / MPVPE, mm. The rule written before the second run: if no setting reaches SDS at 100 mm, the
  line is closed.

  | setting | 40 mm | 100 mm |
  |---|---|---|
  | SDS ("ours") | 18.66 / 37.81 | 30.84 / 51.31 |
  | from SDS, mean of 8 | 23.64 / 41.61 | 40.93 / 64.24 |
  | the same, guidance x2 | 23.95 / 41.70 | 41.39 / 63.12 |
  | the same, guidance x4 | 24.86 / 42.92 | 45.45 / 67.87 |
  | + temporal term (on v(t)) | 18.96 / 37.20 | 37.58 / 61.49 |
  | from noise, + temporal term | 22.77 / 44.99 | 41.33 / 70.16 |
  | + temporal term on its own scale, 10 mm per frame | 30.10 / 50.13 | 53.79 / 81.45 |
  | the same, 20 mm per frame | 20.50 / 39.20 | 44.50 / 70.20 |
  | the same, 40 mm per frame | 18.96 / 37.19 | 38.42 / 63.14 |
  | the same, 40 mm per frame, + filter sigma 1 | 17.97 / 36.03 | 38.18 / 62.77 |
  | SDS + filter sigma 1 | 17.07 / 36.74 | 28.83 / 50.11 |

  Stronger guidance and a stiffer temporal term make it worse; the best setting is 7.6 mm behind SDS at 100 mm and
  costs 2-4 times as much. A single sample is 3-4 mm worse than the mean of 8. Closed as negative.

  A second try (2026-12-08, `explore/evaluation/denoising_weights/prox_probe.py`, the same 100 chunks, workstation2,
  commit b914dff) added what the first lacked: a proximal data step at every sampler step (DiffPIR-like: 50 Adam
  steps on |FK(x) − y|² / 2σ² + a velocity term + d(x, x̂0)² / 2λs(t), then re-noising), a small start t0 from the
  SDS result with tuned weights, and the filter on x̂0 inside the loop. 20 steps from t0 to 0.001, K = 1. MPJPE /
  MPVPE, mm:

  | setting | 40 mm | 100 mm |
  |---|---|---|
  | SDS tuned weights (the start) | **15.43** / **30.46** | **27.56** / **47.13** |
  | t0 0.005 | 16.45 / 31.86 | 28.50 / 49.29 |
  | t0 0.01 | 16.91 / 32.50 | 30.56 / 51.98 |
  | t0 0.02 | 17.15 / 33.12 | 33.21 / 54.96 |
  | t0 0.01, λ 0.1 (+ filter 2) | 19.61 / 35.96 (19.11) | 30.64 / 52.46 (29.91) |
  | t0 0.01, filter inside the loop | 18.15 / 33.23 | 31.60 / 52.71 |

  Every setting is worse than the SDS result it starts from, and the more of the reverse pass (larger t0), the
  worse. The data step alone reproduces SDS (checked on 4 chunks with t0 0.001 and one step), so the loss is the
  per-frame reverse pass itself: its one-step denoising moves each frame towards typical poses, and the data step
  anchored to it does not undo that. SDS uses the prior only as a weak regulariser in a narrow window, which is why
  it wins. The rule written before the run (no setting 0.3 mm better than SDS at 100 mm) closes the reverse process
  for denoising.
- **The noise-expert cascade kx123** (s10 above t = 0.06, experts fine-tuned from s10 below; branch
  `experimental/noise-expert`, `~/data/experiments/noise_expert/band/kx123`), at the "ours" settings of s10, test:
  17.74 / 30.98 and 28.54 / 41.23 mm against s10's 17.71 / 31.19 and 28.57 / 41.37 mm. Paired: MPJPE +0.03
  [+0.00, +0.05] and −0.03 [−0.07, +0.01], MPVPE −0.21 [−0.32, −0.11] and −0.14 [−0.25, −0.04] mm. The SDS windows
  (t 0.023-0.060 and 0.045-0.051) lie entirely in its expert E3 (t 0.02-0.06), whose denoising loss there is 2.3%
  higher than s10's on HumanEva poses and lower only on MoSh / SFU (measured by the noise-expert line, not in a file
  of this report). No gain for denoising; it was not tried with the tuned weights.

## 2026-12-17: What the prior is worth, and four ideas on top of the tuned weights (validation)

The tuned weights of 2026-12-06 leave RSGM level with DPoser or slightly ahead. How much of the result is the prior at
all, and does a change on our side move it? Everything here is **validation** (200 chunks unless stated), on the best
trials of the weight studies; the differences are paired per chunk, with the 95% bootstrap interval. The rules were
written in the scripts before the runs.

### The prior and the number of steps (`prior_share.py`, workstation2)

| row (filter sigma 2; DPoser its chosen filter) | 40 mm | 100 mm |
|---|---|---|
| RSGM, tuned weights | 15.49 / 31.19 | 27.67 / 48.17 |
| the same without the prior term | 19.27 / 48.37 | 39.75 / 88.20 |
| RSGM at DPoser's number of steps (about twice) | 15.51 / 31.16 | 27.70 / 48.47 |
| DPoser, tuned weights | 15.71 / 33.27 | 28.05 / 50.21 |

- **Without the prior** MPJPE rises by 3.77 [3.35, 4.31] and 12.08 [11.67, 12.50] mm, MPVPE by 17.18 [16.23, 18.15]
  and 40.03 [38.89, 41.17] mm. The steps, the other weights and the filter are the ones tuned with the prior, so this
  is what removing the term costs, rather an upper bound of what the prior is worth: without it, a stronger temporal
  term would probably do better. A row for a paper would need its own small study.
- **Twice the steps bring RSGM nothing** at these weights: MPJPE +0.02 [−0.00, +0.04] and +0.03 [−0.01, +0.08] mm,
  MPVPE −0.03 [−0.14, +0.09] and +0.30 [+0.20, +0.41] mm. DPoser's larger budget is no hidden advantage here.

### The four ideas, change against RSGM with its filter

| change | MPJPE 40 mm | MPJPE 100 mm | MPVPE 40 mm | MPVPE 100 mm |
|---|---|---|---|---|
| twice the steps | +0.02 | +0.03 | −0.03 | +0.30 |
| noise experts kx123 for s10 (`expert_tuned.py`, Mac) | −0.02 [−0.04, −0.00] | −0.03 [−0.06, +0.01] | −0.20 [−0.32, −0.08] | −0.20 [−0.32, −0.07] |
| wider average of head and wrists (best width) | 0 | 0 | −0.23 [−0.29, −0.18] | −0.39 [−0.52, −0.26] |
| **average of similar frames** (best k) | −0.28 [−0.36, −0.22] | **−0.70 [−0.85, −0.55]** | −0.23 [−0.30, −0.15] | −0.37 [−0.53, −0.21] |

- **Average of similar frames** (`filter_probes.py`): every frame is averaged with its k most similar frames of the
  same chunk that are more than 6 frames away, weighted by the distance of the joints, and then filtered. This passes
  the rule (more than 0.3 mm MPJPE or 0.5 mm MPVPE for RSGM) at 100 mm and is just below it at 40 mm. It helps DPoser
  too, −0.31 and −0.46 mm, so RSGM's lead at 100 mm goes from 0.38 to 0.62 mm. The gain comes from slow motions: by
  quarters of the chunks from the slowest to the fastest, −1.68, −0.61, −0.23 and −0.28 mm for RSGM at 100 mm. Frames
  mirrored left-right add nothing.
- **Head and wrists:** a wider average (sigma 4 or 8 frames, or the whole chunk) stays below the rule. Their error is
  mostly a bias, which averaging cannot remove: at 40 mm 13.8 / 24.4 / 27.2 degrees per frame (head, left, right wrist)
  and still 11.7 / 21.3 / 24.5 degrees for the mean over the chunk. DPoser gains more at 40 mm (−0.82 mm MPVPE).
- **Noise experts:** small but measurable in MPVPE, −0.20 mm at both levels. That is right at the edge of the rule for
  a search of the noise band (0.2 mm MPVPE or 0.1 mm MPJPE at one level); the search was not run. The test of
  kx123 at these settings, run once by another line of work on 2026-12-16, agrees: 15.32 / 27.17 and 26.09 / 38.45 mm,
  against s10 MPVPE −0.25 [−0.35, −0.15] and −0.16 [−0.25, −0.06] mm, MPJPE −0.02 [−0.04, −0.00] and +0.01 mm.

### PoseD-Flow with a filter

The test rows of PoseD-Flow above have no filter, while the two diffusion priors have one. With the filter that
validation picks for it (Gaussian, sigma 1.5; the first 100 chunks, where its predictions exist):

| row, 100 chunks | 40 mm | 100 mm |
|---|---|---|
| PoseD-Flow, no filter | 19.83 / 37.19 | 31.73 / 56.89 |
| PoseD-Flow, filter | 16.33 / 33.37 | 30.72 / 55.85 |
| RSGM, tuned weights and filter | 15.43 / 30.46 | 27.56 / 47.13 |
| DPoser, tuned weights and filter | 15.63 / 32.43 | 28.07 / 49.86 |

RSGM − PoseD-Flow, MPJPE: −0.90 [−2.25, +0.15] mm at 40 mm and −3.17 [−4.01, −2.38] mm at 100 mm. At 40 mm PoseD-Flow
is better on 61% of the chunks and a few failed ones carry its mean, so the 3.3 mm between the two test rows at 40 mm
(15.34 and 18.62) come mostly from the filter. The lead at 100 mm holds. Averaging similar frames does not help
PoseD-Flow (−0.05 mm at 40 mm, +0.70 mm at 100 mm; one setting per level, RSGM's k).

### What the test will compare (fixed before it)

`test_filter.py` holds it: RSGM, DPoser and PoseD-Flow, each with the filter chosen on validation, and with the
averaging of similar frames where validation supports it (k: RSGM 3 / 2, DPoser 3 / 1, PoseD-Flow 3 / none at 40 /
100 mm). The main rows are the filter alone at 40 mm and averaging with the filter at 100 mm; the other variant is
secondary. "Better" is said only if the interval of the paired MPJPE excludes 0. On validation the main rows give
RSGM − DPoser −0.22 [−0.28, −0.15] mm at 40 mm and −0.62 [−0.76, −0.49] mm at 100 mm. Validation was used to choose
these settings, so the gains on it are slightly optimistic. **Test: not run yet.**

### Where this leaves the line

So far changes on the model's side (experts, a larger network) move MPJPE by at most 0.1 mm: the joints are seen in
every frame, and the data term and the averaging over time do much of the work once a good prior is there. MPVPE reacts
more, since it contains the head and the wrists that the joints do not show. The line stays open. Ideas not tried: a
search of the noise band of the experts, a prior over several frames, the width of the averaging chosen by the speed
of the motion, weights tuned together with the averaging.

## Conclusions

- Tuned the same way, RSGM with score distillation is at least as accurate a prior as DPoser for motion denoising on
  this test: level in MPJPE with half the optimizer steps and network calls (differences of 0.02 and 0.10 mm), and
  0.19 mm better at the same steps. In MPVPE it is better at 40 mm (0.29-0.65 mm) and level at 100 mm. Against DPoser
  at its authors' settings, RSGM is 0.16 / 0.52 mm better; that gap was mostly DPoser's untuned step count.
- More steps buy RSGM a little MPJPE (0.1-0.2 mm) for a little MPVPE (0.2-0.4 mm). "Ours" at 201 / 399 steps is the
  cheaper point of that trade, and stays the row we report.
- Both priors beat PoseD-Flow clearly, by 0.9 and 5.1-5.2 mm.
- PoseD-Flow's D-Flow is a method for flow models. For diffusion priors, RSGM and DPoser alike, SDS is much better,
  and D-Flow diverges on some validation chunks.
- The tuning is worth it for both priors. For RSGM the noise window of SDS has to be narrow (t_max about 0.05-0.08),
  and at 100 mm almost a single level (t_min 0.88 t_max). For DPoser the gain is mostly more steps.
- Choice of network: any isotropic RSGM will do. The rule picked 1536x6, but 512x4 c10 is just as good on the test
  and much cheaper.
- The line is closed for now. Open for later: HPS, the second dataset of their table; a joint MPJPE + MPVPE objective;
  a second seed; guided sampling (DPS-like) with RSGM instead of SDS.
- 2026-12-06: the weights of the terms and a light filter (sigma 2 frames) are worth 2-2.5 mm for both priors and
  become the denoising settings we report: "RSGM fact_RDW s10, tuned weights" against "DPoser, tuned weights". With
  them RSGM is level at 40 mm and 0.7 mm better at 100 mm in MPJPE; MPVPE is level or slightly better. The
  reverse-process line and the noise-expert cascade are closed for denoising.
- 2026-12-09: the search for filters is closed. The lead at 100 mm is not claimed until the test is repeated with the
  filters chosen on validation; until then the two priors count as about equal in MPJPE. If the line continues, the
  largest room found is in the unobserved rotations of the head and the wrists, which show in MPVPE only.
- 2026-12-17: the line is open again. The next step is the one test of the rows fixed in `test_filter.py`; the ideas that
  gave little are recorded as measured and can be taken up again.

## What it does not show

- **One seed** of each model and of the optimization. The intervals cover the choice of sequences only. The
  differences among the RSGM networks (≤ 0.06 mm on the test) are below what a second seed would likely move.
- **Budgets compared at the tuned DPoser's choice only.** RSGM was tuned again at DPoser's steps, but DPoser was not
  tuned at RSGM's (201 / 399). That DPoser at RSGM's steps would be worse than at its own is likely (its own
  settings at 3 x 133 already gain over 3 x 60 / 3 x 80) but not measured. PoseD-Flow runs with its authors' settings.
- **The objective was MPJPE only.** The tuned DPoser traded MPVPE for MPJPE at 40 mm; a joint objective might move both
  priors.
- **The edge of the search space.** At 100 mm the best t_min fraction of the first study (0.88) was near the edge of
  its range (0.9); the budget study widened it to 0.95 and kept 0.88.
- **The settings were tuned on RSGM 512x4 c10** and used for 1536x6. Tuned on 1536x6 itself, it might gain a little.
- **HPS,** the second dataset of their table, is not evaluated yet. The data has been downloaded.
- **Absolute numbers** are not comparable with the paper. Our reruns of their rows are 0.3-4.1 mm lower.
- **The validation table** mixes Mac and server runs. The validation numbers of the first guess (19.00 / 35.72 mm
  for 1536x6) are no longer in a file: the tuned runs replaced them in the cache.
- **2026-12-06, the weights phase.** One seed; two studies may not have converged (their best trials were the last:
  RSGM 100 mm and DPoser 40 mm); RSGM's sds_weight at 100 mm is at the edge of its range. The objective was MPJPE.
  The filter is post-processing of the poses, not a property of the prior: most of the gain over "ours" is shared by
  any prior. The settings were tuned on fact_RDW s10 and DPoser only, not on 1536x6.
- **2026-12-09, the filters.** Validation only. The filters were compared at fixed weights; the weights were not tuned
  again with the wider filter, which might move either prior. The best of 31 filters was chosen and measured on the
  same 200 chunks, so DPoser's gain of 0.76 mm is slightly optimistic.

## Where things are

- **Code.**
  - `src/hp/evaluation/denoising.py`: data, noise, metrics, cache, and the soft stop and resume of runs.
  - `src/hp/models/motion_denoising.py`: D-Flow, DPoser's optimization, and SDS for RSGM.
  - `src/hp/models/dflow.py`: RiemannianAdam.
  - `src/hp/evaluation/denoising_results.py`: the loader, paired bootstrap and groups.
  - `src/hp/visualization/denoising_figure.py`.
- **Tests.** `tests/test_denoising.py`, `tests/test_denoising_results.py`.
- **Scripts.**
  - `scripts/evaluate.py denoising --points config/denoising_test_points.yaml`: the 13 rows of the test with the
    sources of their settings and their validation numbers, run by one command (e.g. on HPS later, or `--split valid`
    to check them); the points file is written by `scripts/denoising_test_points.py`. Caches made on another machine
    count as made with other settings when the weights file there has another modification time (res_norm and
    abl_residual on the Mac): they are kept, not recomputed, unless `--recompute`.
  - `scripts/evaluate_denoising.py`: the rows (`MODELS`) and the tuned settings `SDS`.
  - `scripts/tune_denoising.py`.
  - Configs: `config/denoising_tuning/rsgm_sds_{40,100}mm.yaml`, `dposer_sds_{40,100}mm.yaml`,
    `rsgm_sds_budget_{40,100}mm.yaml`; the settings are `SDS`, `DPOSER_TUNED` and `SDS_BUDGET` in
    `scripts/evaluate_denoising.py`.
- **Notebooks.**
  - `explore/evaluation/motion_denoising.ipynb`: the tables of this report, the paired tests, the groups, the error
    per frame, and pictures of sequences.
  - `explore/evaluation/denoising_optimization.ipynb`: the course of the studies.
- **Data.**
  - Sequences: `~/data/experiments/denoising/sequences.pt` (Mac and both servers).
  - Cache: `~/data/experiments/denoising/cache/<row>/<split>_<sigma>mm.pt`. All test rows are on the Mac, copied
    from workstation1. Per-joint rows are in `cache_aniso/`.
  - Studies: `~/data/experiments/denoising/optuna/{rsgm,dposer,rsgm_budget}_sds_{40,100}mm.{db,json}` (the budget
    ones are `rsgm_sds_budget_*`; Mac and workstation1).
  - Test logs on workstation1: `test2.log` (the tuned RSGM rows; on the Mac as `test2_workstation1.log`),
    `test_abl_rest.log` (lik / ln), `test_dposer_tuned.log` and `test_rsgm_budget.log`, in
    `~/data/experiments/denoising/`.
- **2026-12-06, the weights phase** (branch `experimental/denoise-weights`).
  - Configs: `config/denoising_tuning/rsgm_rdw_weights_{40,100}mm.yaml`, `dposer_weights_{40,100}mm.yaml`,
    `rsgm_rdw_window_{40,100}mm.yaml`.
  - Studies: `~/data/experiments/denoising/optuna/{rsgm_rdw,dposer}_weights_{40,100}mm.{db,json}` and
    `rsgm_rdw_window_{40,100}mm.{db,json}` (Mac; also on the server that ran them); the confirmation on 200 chunks in
    `~/data/experiments/denoising/window_confirm/confirm.json`.
  - Scripts: `explore/evaluation/denoising_weights/diagnostic.py` (out `denoising/weights_diagnostic/`),
    `smooth_edge.py` (`denoising/smooth_edge/`), `reverse_probe.py` (`denoising/reverse_probe{,2}/`), `prox_probe.py` (`denoising/prox_probe/`),
    `confirm_top.py` (`denoising/window_confirm/`), `test_compare.py` (the test tables of the section).
  - The filters and the error sources (Mac): `robust_filter.py` (`denoising/robust_filter/rsgm.json`, `dposer.json` for
    40 mm, `dposer_100mm.json`), `test_filter.py` (its first version, at commit d6fd763: the paired differences,
    `denoising/robust_filter/valid_100mm.json`; never run on the test), `error_sources.py` (`denoising/error_sources/`), `seed_spread.py`
    (`denoising/seed_spread/`). Unfiltered validation predictions: `denoising/smooth_edge/` (RSGM),
    `denoising/smooth_edge_dposer/` (DPoser, run on the Mac).
  - Test rows: `~/data/experiments/denoising/tuned_weights_test/<row>/test_{40,100}mm.pt`; s10 "ours" and kx123:
    `~/data/experiments/noise_expert/denoising_ws2/`.
  - Logs (Mac, `~/data/experiments/denoising/`): `weights_gpu1.log`, `weights_100mm.log`,
    `dposer_weights_chain.log`, `tuned_weights_test.log`, `reverse_probe2.log`, `window_chain.log`, `prox_probe.log`.
- **2026-12-17** (branch `experimental/denoise-weights`, scripts in `explore/evaluation/denoising_weights/`).
  - `prior_share.py` (`denoising/prior_share/`) and `filter_probes.py` (`denoising/filter_probes/filter_probes.json`),
    both run on workstation2 at commit 48ddbba, log `denoising/step0.log`.
  - `expert_tuned.py` (`denoising/expert_tuned/`, Mac; it needs `src/hp/models/band.py` of `experimental/noise-expert`).
  - `test_filter.py` (`denoising/test_filter/valid.json`; the test will be `test.json`) and `test_nofilter.sh`, which
    makes its input, `denoising/tuned_weights_test_nofilter/`.
  - The test of kx123 at the tuned weights: `denoising/tuned_weights_test_kx123/`.
