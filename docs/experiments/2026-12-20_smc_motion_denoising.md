# Motion denoising by an annealed posterior (SMC) with an acceleration term

The SMC anneal of mesh recovery (`hp.hmr.anneal`, [HMR report](2026-12-08_hmr_ehf.md)) fits poses to data under the
prior by Tweedie steps and Gauss-Newton data steps. Motion denoising has an exact Gaussian likelihood. Does this
procedure, with the prior inside it, denoise better than DPoser, PoseD-Flow and our SDS on PoseD-Flow's protocol
(Tab. 3)? This line continues
[Motion denoising: RSGM against DPoser and PoseD-Flow](2026-11-16_motion_denoising_rsgm_vs_dposer.md) (the
protocol, the published rows and SDS "ours" are from there).

## Summary

- **Test (HumanEva, 190 chunks, no filter): the anneal with an adaptive acceleration weight has the lowest MPJPE of all
  rows at both noise levels.** 15.19 / 30.36 mm (MPJPE / MPVPE) at 40 mm and 26.53 / 41.55 mm at 100 mm, against
  DPoser 17.89 / 30.74 and 29.10 / 40.92, PoseD-Flow 18.62 / 31.76 and 33.77 / 55.04, our SDS 17.73 / 30.84 and
  28.59 / 41.07. Paired against DPoser: MPJPE −2.70 [−2.86, −2.54] and −2.58 [−2.90, −2.25] mm; MPVPE −0.38
  [−0.95, +0.20] and +0.63 [−0.02, +1.27] mm, level.
- **What makes it work is the acceleration term in an exact second-order data step.** With the term
  $\frac12\sum_f W_j |J_{f+1} - 2J_f + J_{f-1}|^2$ in the Gauss-Newton system (pentadiagonal over the 60 frames,
  solved by block elimination), the chunk is one problem; per frame or with a velocity term the anneal is far
  behind SDS. The first-order procedures (Adam in DPoser's method, D-Flow) stall with the same term (2 chunks); the
  baselines therefore run as published, with their own velocity terms.
- **A weight per chunk by the discrepancy principle.** One weight $W$ oversmooths the fast chunks (their fit residual
  1.09-1.24 $\sigma^2$ per coordinate). Taking per chunk the largest of $\{1, 0.25, 0.1\}\,W$ whose residual is at most
  $\sigma^2$ passed its rule on validation (−1.31 / −2.75 mm MPJPE at 40 / 100 mm against $W$) and gave −1.04 and
  −1.60 mm on the test, MPVPE −0.32 and −0.53 mm, all intervals below 0.
- **One particle is enough.** (E, K) = (1, 1) is within 0.3 mm MPJPE of (32, 8) (+0.02 / +0.09 mm) with 32 times fewer
  particles; MPVPE is 0.6-0.8 mm worse. The cascade kx123 gives the same as s10 (within 0.05 mm).
- **Cost: the same order as DPoser.** On one RTX 4090, at 30 chunks per batch: SMC 0.76 s per 60-frame chunk, the
  adaptive SMC 1.6 s, DPoser 0.43-0.57 s, our SDS 0.48-0.96 s, PoseD-Flow 9-12 s. For a single chunk the SMC is about 4
  times DPoser (7.5 against 2 s), the adaptive 7-8 times.
- **Not better than everything.** Our SDS with the filters and the averaging of similar frames chosen on validation is
  still better on the test at 100 mm (24.47 / 37.17 mm), and DPoser and SDS with tuned weights and a filter (12-06)
  have 2.7-2.8 mm better MPVPE. The comparison without filters is the one this line makes.
- **2026-12-23, ablation (validation): the anneal from high noise is part of the gain, not only the solver and the
  term.** With the same solver, term and 100 network calls: the full anneal against the same anneal started at small
  noise from the fit without prior is −1.69 [−1.92, −1.44] / −4.42 mm (MPJPE / MPVPE) at 100 mm and +0.11 [+0.06,
  +0.16] / −1.45 mm at 40 mm, so the rule (both levels) fails only on 40 mm MPJPE. SDS with this solver and the
  Tweedie weight 1/s is worse than no prior at all (+5.5 / +7.6 mm). At 40 mm the solver and term alone already beat
  DPoser and our SDS by 2.3 / 1.7 mm of MPJPE (first 100 chunks). See section 11.
- **2026-12-24, tuned (validation): SDS with this solver and a tuned weight beats the anneal, tuned or not, at both
  levels; the ablation's "anneal beats SDS" held for the weight 1/s only.** With the prior term $0.07/s$ instead of
  $1/s$ (grid of 6, flat between 0.05 and 0.1): 15.56 / 31.47 mm at 40 mm and 28.73 / 47.51 at 100 mm, against the
  anneal 16.44 / 33.48 and 30.05 / 49.54 and the best of a 15-trial study of the anneal 16.11 / 32.02 and 30.01 /
  50.18. Tuned anneal − tuned SDS: MPJPE +0.55 [+0.49, +0.60] and +1.29 [+1.10, +1.50] mm, MPVPE +0.55 and +2.68 mm;
  SDS is better on 92 % and 88 % of the chunks. Both at the term's scale 1, chosen on the chunks they are compared on.
  See section 12.
- **Decision.** The adaptive SMC on kx123, (1, 1), is our denoising procedure for the comparison without post-hoc
  filters (its test rows stand). Reopened by section 12: SDS with this solver and the weight $0.07/s$ is better on
  validation at the term's scale 1; with the adaptive weight and on the test it has not run. Open: the MPVPE at 100 mm, filters on top of the anneal, and the unknown $\sigma$ outside the protocol.

## Setup

- **Protocol** as in the 11-16 report. Validation: 200 chunks of 60 frames (HDM05, SFU, MoSh). Test: 190 HumanEva
  chunks. Gaussian noise of 40 or 100 mm per coordinate on the 22 SMPL-X joints, seeded per chunk. MPJPE and MPVPE in
  mm, no filter unless stated. Paired differences per chunk with 95% intervals (`hp.evaluation.denoising_results.paired`).
- **Procedure** (`explore/evaluation/denoising_smc/anneal_denoise.py`): `hp.hmr.anneal` with the setting of mesh
  recovery (smc_t050): 100 EDM steps from uniform rotations, Tweedie covariance from the score's Jacobian, Gauss-Newton
  data steps with line-search cuts, SMC weights and resampling while $\sqrt{s} > 0.5$ rad, temperature 0.5. The data
  term is the exact likelihood $|J - y|^2 / (2\sigma^2)$, $J$ the forward kinematics of SMPL-X (root at identity,
  betas 0). A particle is a whole chunk; its system is pentadiagonal (acceleration) and solved by block Thomas in
  float64 (on the GPU under CUDA).
- **Acceleration weights** $W_j = 1 / \mathrm{RMS}^2$ of the true acceleration of joint $j$ over the 200 validation
  chunks (2-8 mm); joints that do not move (pelvis, hips, spine1) get none.
- **Models.** fact_RDW s10 (`~/data/experiments/factorial/rsgm_posedflow_fact_RDW_s10/run_0001`) in the first
  phases; from 12-22 the cascade kx123 (`~/data/experiments/noise_expert/band/kx123`), the baseline of all tests
  since 12-20.
- **Published rows** read from the denoising cache (`~/data/experiments/denoising/cache`): "DPoser: their full,
  DPoser method", "PoseD-Flow: their checkpoint", "RSGM 1536x6: their c10, DPoser method" (our SDS, settings of 11-21).
- **Machines.** Validation runs on workstation1 and 2 (CUDA) and the Mac; the scale-1 test on the Mac; the other
  tests and the benchmark on workstation1 (RTX 4090).

## Results

### 1. Per frame, velocity or acceleration (validation, 2026-12-20, smoke)

First chunk at 100 mm, MPJPE / MPVPE (mm), raw and with the SDS pipeline (filter, similar frames, filter); SDS
34.95 / 50.12 and 23.79 / 41.94. From the docstring of `anneal_denoise.py`.

| variant | raw | + pipeline |
|---|---|---|
| per frame (10 chunks) | 67.46 / 108.65 | 30.90 / 52.58 |
| velocity term, no prior | 49.39 / 68.63 | 49.20 / 67.03 |
| velocity term, anneal | 49.34 / 68.77 | 49.44 / 66.80 |
| acceleration term, no prior | 28.59 / 50.98 | 26.67 / 47.41 |
| acceleration term, anneal | 25.96 / 44.67 | 25.07 / 42.25 |

A frame alone (66 coordinates for 57 angles) is far behind; the velocity term oversmooths (its value at the fit 260
against 1625 at the truth); the acceleration term fits the motion and the prior adds 2.6 mm on this chunk.

### 2. Full validation, (E, K) = (32, 8), fact_RDW s10 (2026-12-21/22, `smc_accel`)

| row (200 chunks) | 40 mm | 100 mm |
|---|---|---|
| SDS raw | 25.20 / 37.19 | 35.62 / 52.03 |
| SDS + pipeline (stands) | 15.21 / 30.97 | 26.97 / 47.79 |
| anneal, raw | 16.39 / 32.78 | 29.95 / 48.87 |
| anneal + similar frames | 16.09 / 32.30 | 29.78 / 48.36 |
| anneal without prior (data + term, `smc_noprior`) | 17.09 / 36.57 | 33.91 / 57.12 |

The rule fixed before (beat the standing pipeline by 0.3 mm MPJPE or 0.5 mm MPVPE) fails: anneal + similar frames
minus the pipeline is +0.89 [+0.50, +1.30] mm at 40 mm and +2.81 [+2.05, +3.62] at 100 mm. Without any filter the
anneal beats SDS raw by 8.8 / 5.7 mm. The prior is worth 0.7 / 4.0 mm of MPJPE and 3.8 / 8.3 mm of MPVPE over the
fit of data and term alone. On the first 100 chunks the raw anneal is the best row without a filter: 16.20 / 29.51 mm
MPJPE against our SDS 18.57 / 30.79, DPoser 19.19 / 32.23 and PoseD-Flow 19.83 / 31.73.

**Failures** (`failures.py`, chunks 0-2, seeds 1-2): the bad chunks repeat with other seeds within 0.1 mm, and the 32
particles agree within 2-3 mm from the 10th exploring step, so the SMC had nothing better to keep. They are the
fast chunks: the truth's acceleration term is 4000-10600 (median 537), the fit's 12-80 times smaller.

### 3. Particles (validation, rule fixed before: the cheapest within 0.3 mm MPJPE of (32, 8) at both levels)

| (E, K) | 40 mm | 100 mm | paired MPJPE / MPVPE − (32, 8) |
|---|---|---|---|
| (32, 8) | 16.39 / 32.78 | 29.95 / 48.87 | |
| (1, 1) | 16.41 / 33.57 | 30.04 / 49.49 | 40 mm +0.02 [+0.01, +0.03] / +0.79 [+0.70, +0.88]; 100 mm +0.09 [+0.06, +0.11] / +0.62 [+0.50, +0.74] |

(1, 1) is taken. (8, 1) and (16, 1) were stopped after 12 and 6 chunks (slow CPU-bound runs before the GPU fix).

### 4. Cascade kx123, (1, 1) (validation, `smc_kx123_p1_e1`)

16.44 / 33.48 mm at 40 mm and 30.05 / 49.54 at 100 mm, the same as s10 (first 100 chunks, kx123 − s10 MPJPE: +0.05
[+0.02, +0.08] and +0.03 [−0.04, +0.11] mm). kx123 is kept as the baseline model of all tests.

### 5. The term in first-order procedures (2 chunks, 100 mm, `accel_rows.py`, smoke)

DPoser's method without a prior, MPJPE / MPVPE (mm): their velocity term 49.4 / 75.6; no term 79.3 / 128.2; our
acceleration term at its weight 116.0 / 127.1, with 5 times the steps 86.0 / 96.0, at 0.1 of it 77.5 / 87.9, at 0.01
50.4 / 68.2. With the prior, at the SMC's weight: DPoser 118.7 / 130.7, PoseD-Flow 180.5 / 221.8. The weights span
100-7000 per joint; Adam does not reach in its budget the optimum the exact solve reaches. The planned rows with the
term in the baselines were dropped: the baselines run as published, the term with its second-order step is part of
our procedure.

### 6. A weaker term on the fast chunks (validation, 10 chunks, 100 mm, `scale_check.py`)

MPJPE / MPVPE (mm), in brackets the fit residual in $\sigma^2$ per coordinate (joints 4-21); (32, 8).

| chunks | scale 1 | scale 0.25 | scale 0.1 |
|---|---|---|---|
| failed at 1 (1, 2, 10, 12, 18) | 51.46 / 70.44 (1.09-1.24) | 38.43 / 56.30 | 33.65 / 52.54 |
| the others (0, 8, 14, 19, 25) | 28.68 / 46.53 (0.95-1.04) | 28.09 / 47.10 | 28.79 / 49.11 |

The residual separates the two groups: a fit that is not oversmoothed leaves about the noise, $\sigma^2$ per
coordinate.

### 7. Adaptive weight (rule written 2026-12-23 before the runs at 0.25 and 0.1, `adaptive.py`)

Rule: per chunk the largest scale of {1, 0.25, 0.1} whose residual is at most 1.0 $\sigma^2$, else 0.1; the row is
taken if its paired MPJPE against scale 1 is below 0 with the interval below 0 at both levels. kx123, (1, 1).

| validation, 200 chunks | 40 mm | 100 mm |
|---|---|---|
| scale 1 | 16.44 / 33.48 | 30.05 / 49.54 |
| scale 0.25 | 15.55 / 33.59 | 27.66 / 47.73 |
| scale 0.1 | 16.21 / 35.05 | 27.95 / 48.75 |
| **adaptive** | **15.13 / 32.45** | **27.29 / 46.83** |
| adaptive − scale 1 | −1.31 [−1.72, −0.93] / −1.03 [−1.39, −0.70] | −2.75 [−3.51, −2.04] / −2.71 [−3.54, −1.95] |
| chunks at 1 / 0.25 / 0.1 | 152 / 44 / 4 | 127 / 54 / 19 |

It passes. Each fixed scale gains MPJPE but loses MPVPE somewhere; the residual picks per chunk.

### 8. Test (HumanEva, 190 chunks, no filter, each row once)

| row | 40 mm | 100 mm |
|---|---|---|
| SMC kx123 (1, 1), scale 1 (Mac, 2026-12-22/23) | 16.24 / 30.68 | 28.13 / 42.08 |
| **SMC kx123 (1, 1), adaptive** (workstation1, 2026-12-23) | **15.19 / 30.36** | **26.53** / 41.55 |
| DPoser: their full, DPoser method | 17.89 / 30.74 | 29.10 / **40.92** |
| PoseD-Flow: their checkpoint | 18.62 / 31.76 | 33.77 / 55.04 |
| ours: RSGM 1536x6 c10, SDS | 17.73 / 30.84 | 28.59 / 41.07 |

Paired, adaptive minus the row, MPJPE / MPVPE (mm):

| against | 40 mm | 100 mm |
|---|---|---|
| scale 1 | −1.04 [−1.29, −0.81] / −0.32 [−0.46, −0.20] | −1.60 [−2.00, −1.22] / −0.53 [−0.78, −0.29] |
| DPoser | −2.70 [−2.86, −2.54] / −0.38 [−0.95, +0.20] | −2.58 [−2.90, −2.25] / +0.63 [−0.02, +1.27] |
| PoseD-Flow | −3.42 [−3.67, −3.16] / −1.40 [−2.07, −0.76] | −7.24 [−8.15, −6.34] / −13.49 [−15.18, −11.78] |
| ours (SDS) | −2.54 [−2.71, −2.36] / −0.48 [−1.04, +0.09] | −2.06 [−2.40, −1.72] / +0.48 [−0.09, +1.04] |

Chunks per scale on the test: 129 / 60 / 1 at 40 mm and 110 / 66 / 14 at 100 mm, close to validation. The gain of the
adaptive weight over scale 1 is smaller than on validation (−1.04 / −1.60 against −1.31 / −2.75 mm) but holds.

With filters (other rows of the 11-16 report, test): DPoser tuned + filter 15.32 / 27.62 and 26.79 / 38.73, RSGM s10
tuned + filter 15.34 / 27.41 and 26.09 / 38.61 (12-06); SDS + pipeline (filter, similar frames, filter of 12-17),
printed by `anneal_denoise.py --split test` as its reference, 14.64 / 26.58 and 24.47 / 37.17 mm.

### 9. Cost (workstation1, RTX 4090, `benchmark.py`, data in [the json](2026-12-20_smc_motion_denoising_benchmark.json))

Seconds per 60-frame chunk; network calls per batch (sequential, independent of the batch size): fwd = forward
without gradient through the network, fwd+bwd = backpropagated through, jac = forward with the Jacobian by jacfwd (57
tangents).

| row | calls per batch | 40 mm, B = 1 / 10 / 30 | 100 mm, B = 1 / 10 / 30 |
|---|---|---|---|
| DPoser | 180 / 240 fwd | 1.92 / 0.47 / 0.43 | 2.24 / 0.62 / 0.57 |
| ours (SDS) | 201 / 399 fwd | 2.07 / 0.53 / 0.48 | 4.12 / 1.06 / 0.96 |
| PoseD-Flow | 30 000 / 40 000 fwd+bwd | 36.6 / 11.35 / 9.17 | 46.2 / 12.9 / 11.6 |
| SMC (1, 1) | 100 jac | 7.47 / 1.29 / 0.76 | 7.69 / 1.31 / 0.76 |
| SMC adaptive | 100-300 jac | 12.7 / 2.85 / 1.55 | 17.9 / 3.82 / 1.67 |

B = 1 is the mean of 3 chunks; B = 10 and 30 one batch each, after an untimed warm-up. Peak memory 0.2-3.6 GiB. The
adaptive row reruns the chunks above the limit within the batch, so a batch of 30 costs about two SMC runs; pooling
the reruns over a whole set should bring it near 1 + the share rerun (1.3-1.5), not measured. For one chunk the SMC is
bound by the latency of its small linear algebra (eigh, Gauss-Newton with line search), not by the network.

### 10. Polish after the anneal (validation, another session, `polish.py`)

Newton steps on the anneal's objective at $\sqrt{s} = 0.1$ rad (the HMR setting): applied everywhere it fails its
rule (+0.73 / +0.83 mm MPJPE / MPVPE at 40 mm, +1.29 / +2.23 at 100 mm). Gated by the fit residual (gate made after
seeing those chunks) it gives −0.09 / −0.63 and −0.19 / −0.33 mm; no test run, no decision.

### 11. Is it the anneal? (validation, 2026-12-23, `ablation.py`)

The comparison with the published procedures mixes three things: the term (acceleration against velocity), the
solver (exact Gauss-Newton against Adam) and the use of the prior (anneal from t = 1 with the Tweedie covariance
against SDS at small noise). Same solver, term (scale 1), kx123 and 100 network calls in every row, one setting each:
A no prior (damped Gauss-Newton from the rest pose); B SDS with this solver (from A, t from the top to the bottom of
our SDS's window, sqrt(s) 0.115-0.045 rad at 40 mm and 0.100-0.088 at 100 mm, a pull to the Tweedie mean of a fresh
noisy copy with the isotropic weight 1/s); C the anneal from the top of that window, started from A; D the full
anneal (section 4). Rule, written before B and C ran: the anneal gives an advantage if D − B and D − C are below 0
with the interval below 0 at both levels.

| row (200 chunks) | 40 mm | 100 mm |
|---|---|---|
| A no prior | 17.09 / 36.57 | 33.91 / 57.12 |
| B SDS, this solver | 22.59 / 43.30 | 41.52 / 68.85 |
| C anneal at small noise | 16.33 / 34.93 | 31.73 / 53.96 |
| D full anneal | 16.44 / 33.48 | 30.05 / 49.54 |

| paired, MPJPE / MPVPE (mm) | 40 mm | 100 mm |
|---|---|---|
| D − B | −6.15 [−6.56, −5.76] / −9.81 | −11.48 [−12.46, −10.52] / −19.31 |
| D − C | +0.11 [+0.06, +0.16] / −1.45 [−1.95, −0.94] | −1.69 [−1.92, −1.44] / −4.42 [−5.18, −3.67] |
| C − B | −6.26 / −8.36 | −9.79 / −14.89 |
| C − A | −0.76 [−0.81, −0.71] / −1.64 | −2.17 [−2.31, −2.02] / −3.15 |
| D − A | −0.65 [−0.72, −0.58] / −3.09 | −3.86 [−4.13, −3.59] / −7.57 |

The rule fails on one cell: at 40 mm the full anneal is 0.11 mm of MPJPE behind the anneal at small noise, while
its MPVPE is 1.45 mm better; at 100 mm the high-noise part adds 1.7 mm of MPJPE and 4.4 mm of MPVPE. The Tweedie
covariance is what makes the prior help at small noise: with the isotropic pull (B) the prior makes things worse than
none, by 5.5 / 7.6 mm. B and C cost the same (7-8 min per level on workstation1, the fit A included).

On the first 100 chunks the fit without prior (A) is better than DPoser and our SDS at 40 mm (−2.30 [−2.80, −1.77]
and −1.68 [−2.19, −1.13] mm of MPJPE) and worse at 100 mm (+1.08 and +2.52): at 40 mm most of the lead over the
published procedures is the term and the solver; at 100 mm it is the prior, used by the anneal.

### 12. SDS with a tuned weight against a tuned anneal (validation, 2026-12-24, `sds_weight.py`, `anneal_study.py`)

Section 11 compared the anneal with SDS at one untuned weight. Both were tuned here, on the 200 validation chunks,
the term at scale 1, (E, K) = (1, 1), 100 steps, kx123 (workstation2, both GPUs shared with other jobs).

- **SDS (B) weight.** The prior term $c\,|\log(x^\top \hat x_0) - v|^2 / (2s)$, $c$ on a grid of 6 placed by a pilot
  on 10 chunks ($c$ from 0.3 to $10^{-4}$: minimum about 0.03-0.1, $c \le 10^{-3}$ is the fit without prior). Rule
  written before: $c^*$ is the lowest mean MPJPE per level; "the anneal beats SDS with a tuned weight" if D − B($c^*$)
  is below 0 with the interval below 0 at both levels.
- **Anneal (D) study.** Optuna TPE, 15 trials per level, objective mean MPJPE; trial 0 the current settings (it
  reproduced D within 0.02 mm); ranges explore_until 0.25-1.0 rad, temperature 0.25-1.0, gn_iters 1-4, floor
  $10^{-4}$-$10^{-2}$ (log), max_turn 0.3-1.5 rad. The best trial per level is "D tuned".

| row (200 chunks), MPJPE / MPVPE (mm) | 40 mm | 100 mm |
|---|---|---|
| A no prior | 17.09 / 36.57 | 33.91 / 57.12 |
| B, $c = 1$ (section 11) | 22.59 / 43.30 | 41.52 / 68.85 |
| B, $c = 0.14$ | 15.94 / 32.08 | 29.18 / 49.00 |
| B, $c = 0.1$ | 15.67 / 31.64 | 28.79 / 47.87 |
| **B, $c = 0.07$** ($c^*$ at both levels) | **15.56 / 31.47** | **28.73 / 47.51** |
| B, $c = 0.05$ | 15.57 / 31.53 | 28.87 / 47.67 |
| B, $c = 0.035$ | 15.66 / 31.82 | 29.21 / 48.31 |
| B, $c = 0.025$ | 15.78 / 32.18 | 29.64 / 49.12 |
| D full anneal | 16.44 / 33.48 | 30.05 / 49.54 |
| D tuned (40 mm trial 13, 100 mm trial 14) | 16.11 / 32.02 | 30.01 / 50.18 |

| paired, MPJPE / MPVPE (mm) | 40 mm | 100 mm |
|---|---|---|
| D − B($c^*$) | +0.88 [+0.81, +0.94] / +2.01 [+1.63, +2.39] | +1.32 [+1.17, +1.48] / +2.04 [+1.51, +2.58] |
| D tuned − B($c^*$) | +0.55 [+0.49, +0.60] / +0.55 [+0.23, +0.87] | +1.29 [+1.10, +1.50] / +2.68 [+2.13, +3.23] |
| D tuned − D | −0.33 [−0.38, −0.27] / −1.46 [−1.79, −1.12] | −0.04 [−0.13, +0.07] / +0.64 [+0.35, +0.93] |
| B($c^*$) − A | −1.53 [−1.62, −1.44] / −5.10 | −5.18 [−5.41, −4.96] / −9.61 |

The rule fails the other way: SDS with the tuned weight is better than the anneal and than the tuned anneal at both
levels, on 92 % (40 mm) and 88 % (100 mm) of the chunks by MPJPE. The grid is flat at its minimum (0.05-0.1 within
0.15 mm), so choosing $c^*$ on these chunks favours B by little. The study gained at 40 mm only (best trials with
explore_until 0.27-0.36 rad and 4 Gauss-Newton passes) and nothing at 100 mm. Read with section 11: with the term in
an exact Gauss-Newton step, a weak isotropic pull to the Tweedie mean at small noise does better here than the anneal
from $t = 1$ with the Tweedie covariance; the weight $1/s$ was about 14 times too strong. SDS uses forward calls of
the network only (no Jacobian); its cost was not measured on a free GPU (the times on the shared workstation2, about
900 s per weight and level for B and 200-1100 s per trial for D, are not a benchmark).

## Conclusions

- An exact second-order data step with an acceleration term turns the anneal from far behind SDS (per frame, velocity)
  into the most accurate procedure without filters. The prior inside it is worth 0.7-4 mm MPJPE and 4-8 mm MPVPE.
- The weight of the term matters chunk by chunk, and the discrepancy principle sets it without the truth: on the test
  −1.0 / −1.6 mm MPJPE and −0.3 / −0.5 mm MPVPE.
- One particle suffices; the SMC's exploration adds 0.6-0.8 mm of MPVPE only.
- The anneal from high noise matters at 100 mm (−1.7 mm MPJPE, −4.4 mm MPVPE against starting at small noise) and
  for MPVPE at 40 mm; the claim "the anneal helps" holds with that 40 mm MPJPE exception (+0.11 mm). At 40 mm the lead
  over the published procedures is mostly the term and the exact solver.
- That held against SDS at the weight $1/s$ only. With the weight tuned ($0.07/s$), SDS with the same solver is better
  than the anneal and than a tuned anneal at both levels (validation, term at scale 1): −0.55 / −1.29 mm MPJPE against
  the tuned anneal. For denoising the gain is the term in the exact second-order step plus a weak pull of the prior;
  the anneal's own part is not needed there. Whether that holds with the adaptive weight and on the test, and for
  mesh recovery, is open.
- Against the published procedures run as published, without filters: 2.6-2.7 mm better MPJPE than DPoser, 3.4-7.2 mm
  than PoseD-Flow, level MPVPE with DPoser and our SDS at 100 mm, at a cost of the same order as DPoser.
- Next, if pursued: MPVPE at 100 mm (end bones with one particle), the filters or the similar-frame averaging on top
  of the anneal (validation first), pooled reruns of the adaptive weight, and $\sigma$ estimated from the data.

## What it does not show

- **Two test rows of one line.** The scale-1 row was tested first; the adaptive weight followed from the validation
  failures (sections 2 and 6, before the test), but it was taken up when the scale-1 test at 100 mm had been seen
  (MPVPE behind DPoser). Each row ran once and both are reported.
- **More was printed on the test than the rows.** `anneal_denoise.py --split test` also prints the anneal with the
  pipeline and with similar frames, and SDS + pipeline as its reference; none of them was chosen. The SDS + pipeline
  numbers are, for RSGM, the test planned (not yet run) in the 11-16 report's 12-17 section: they have now been seen.
- **The ablation's SDS (B) was one untuned variant** (weight 1/s); section 12 tuned it and the conclusion turned.
  Tuned in section 12 is the weight only: SDS's window (of 11-21, chosen for Adam) and its 100 steps were kept.
- **Section 12 chooses on the chunks it reports** (both B's weight and D's study), and only at the term's scale 1;
  the adaptive weight of section 7 was not combined with B, and B has no test row.
- **$\sigma$ is known** (the protocol). In use it would have to be estimated.
- **One seed** of each run; the validation (HDM05, SFU, MoSh) and the test (HumanEva) differ in motion.
- **Not with filters.** Our SDS with the validated pipeline is still better on the test at 100 mm (24.47 against 26.53
  mm), and filtered rows have 2.7-2.8 mm better MPVPE; filters on top of the anneal were not tried on the adaptive row.
- **Cost on one machine, one run per cell**; networks differ (kx123 4 x 4.4M, ours 12.2M, DPoser 7.2M, PoseD-Flow
  0.8M), so calls of different kinds are not comparable one to one.

## Where things are

- Code: branch `experimental/smc-denoise`, `explore/evaluation/denoising_smc/`: `anneal_denoise.py` (the procedure;
  `--temporal acceleration --particles 1 --explore 1 --model <kx123> --scale s --split valid|test`), `failures.py`,
  `grid.py`, `scale_check.py`, `accel_rows.py` (first-order check), `adaptive.py` (rule and rows, `--split test` with
  the published rows), `test_rows.py`, `benchmark.py`, `polish.py`, `ablation.py`, `sds_weight.py`, `anneal_study.py`; `hp.hmr.anneal` (anneal, Jacobian, Tweedie
  precision); `hp.models.motion_denoising` (`accel` option).
- Runs (`~/data/experiments/denoising/`, on the Mac): `smc_accel` ((32, 8), s10), `smc_noprior`, `smc_p1_e1` ((1, 1),
  s10), `smc_kx123_p1_e1` (+ `_s025`, `_s010`, each with `_test`), `smc_failures`, `smc_scale`,
  `smc_kx123_p1_e1_polish`, `smc_ablation_low`, `smc_ablation_sds`, `smc_sds_weight` (`valid_<mm>mm_c<c>.pt`), `smc_anneal_study`
  (`valid_<mm>mm_trial<n>.pt`; Optuna `optuna/smc_anneal_<mm>mm.db`); each has `valid|test_<mm>mm.pt` (key `particles`) and `report.json`; the benchmark
  `benchmark_ws1.json` (copied next to this report) and `.log`.
- Published rows: `~/data/experiments/denoising/cache/<label>/test_<mm>mm.pt`.
