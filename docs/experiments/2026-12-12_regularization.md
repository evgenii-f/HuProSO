# Regularization of s10 and of the cascade kx123

Does more regularization (dropout, weight decay, fewer fine-tuning steps) improve the RSGM network s10 or the
experts of the cascade kx123 on the protocols of the test?

## Summary

- **Negative on the test.** The cascade study adopted dropout 0.23 for E1 and 0.20 for E2 / E3 with 8.6k steps
  (trial 18) by its rule on validation, and the sign held at a second seed. On the test (5000 poses, t14) all five
  test rows are worse than kx123 in mean (+0.49 to +0.86 mm, every paired interval above 0); in best of 10 trials 18
  and 17 are level with it and the other three 0.16 to 0.25 mm worse. Trial 18 gives
  75.07 / 41.99 mm against kx123's 74.41 / 41.89 mm. Most of the loss is on the trunk occlusion (+1.3 to +2.3 mm).
- **Validation and test disagree in sign.** On V4 trial 18 was 0.72 mm (seed 10) and 0.78 mm (seed 11) better than
  kx123's recipe in mean. On the test it is 0.66 mm worse. Gains under 1 mm on V4 do not predict the test for these
  cascades.
- **The net study found nothing.** Its best trial (dropout 0.068, weight decay 2.5e-5) ties s10 on validation
  (J −1.96 against −1.90%). Dropout above 0.15 is monotonically worse; weight decay up to 0.25 does not help. The seed
  check was skipped by the user's decision; its test rows (trials 5, 0, 11, 7, 9) have not been run.
- **Generation and denoising do not move** in either study (validation W within 0.1°, denoising at 100 mm within
  0.1 mm for the good trials; on the test W 16.32-16.38° against kx123's 16.33°).
- **Why V4 misses it (2026-12-16):** a difference between two cascades varies by 1-2 mm (sd) from dataset to dataset.
  V4 has four datasets and the test two, so a gain of about 1 mm on one need not appear on the other, however many
  poses are drawn. Requiring the gain in every dataset rejects the misleading row but also kx123's own 7 mm over s10
  ([section](#2026-12-16-would-a-consistency-rule-on-v4-have-helped)).
- **Decision (user, 2026-12-15): kx123 and s10 stay, by a gate added after the test.** A gain under 1 mm in
  completion on V4 is not resolvable (trial 18: +0.79 / +0.89 mm at seeds 10 / 11), so the current model stays and the
  test rows do not run. The gate was written after this test had been seen and is applied to it retrospectively
  (`MIN_TEST_GAIN` in the script). **It is not sufficient:** on 2026-12-16 it let through pc_c18_l0.5 (trial 18's
  experts mixed smoothly, 1.03 / 1.08 mm on V4), which lost to kx123 on the test by 0.42 mm. Dropout of E1 above 0.2 is
  not supported by the test; values below 0.1 were not tested.

## Setup

**Models.**

- s10: `~/data/experiments/factorial/rsgm_posedflow_fact_RDW_s10/run_0001` (config `rdw` of
  `scripts/train_rsgm_posedflow.py`: residual timeres 1024 × 2, dropout 0.1, AdamW weight decay 1e-5, lr 2e-3,
  batch 4096, 30k steps = 123M poses, EMA 0.999, data c10, seed 10).
- kx123: three experts fine-tuned from s10 (configs `kx_e1`, `kx_e2`, `kx_e3`; bands [0.002, 0.009], [0.004, 0.03],
  [0.013, 0.09]; lr 5e-4; 10k steps; dropout 0.1), switched hard at t = 0.006, 0.02 and 0.06, s10 above
  (`scripts/make_band_model.py`). See [the small-noise expert report](2026-12-02_small_noise_expert.md).

**Studies** (`scripts/tune_regularization.py`, Optuna TPE multivariate, one objective). The plan and the rules below
were written in the script's docstring before the first trial.

| study | trials | random start | searched | trial 0 |
|---|---|---|---|---|
| net | 16 | 6 | dropout [0, 0.4]; weight decay [1e-5, 0.3] (log); 30k steps fixed | s10: 0.1, 1e-5 |
| cascade | 20 | 8 | dropout E1 [0, 0.3]; dropout E2 = E3 [0, 0.3]; steps per expert [2k, 10k] (log) | kx123: 0.1, 0.1, 10k |

Each trial is trained with seed 10 and evaluated on validation with the protocols of the test, final EMA weights:

- completion: V4 (1000 poses), K = 10, four occlusions, s10's point t14, `--together --batch 250`;
- generation: validation (8601 poses), the own sampler with 100 steps, `--quick`;
- denoising: validation (100 sequences), the settings "ours", at 100 mm (40 mm recorded).

**Objective.** The objective, in %, is the mean gap to the leaders over the four numbers:

$$J = \frac{100}{4}\sum_m \ln\frac{v_m}{L_m}$$

| m | v_m |
|---|---|
| mean | completion mean MPVPE (mm) |
| best | completion best of 10 (mm) |
| w | generation Wasserstein W (deg per joint) |
| den100 | denoising MPJPE at 100 mm (mm) |

L_m is the better of DPoser (their full, authors' settings) and PoseD-Flow (their checkpoint) on the same validation
protocol: 85.149 mm, 51.661 mm, 14.389° and 31.73 mm. G is the largest of the four gaps. ES was recorded and not
optimized.

**Rules.**

1. The trial with the lowest J is adopted if it is below trial 0 and the sign holds when both are retrained with
   seed 11.
2. The test rows are run once each with every test protocol: validation ranks 1-3 and two rows drawn (seed 0) from
   ranks 4-10. The references are the existing test rows of s10 and kx123.

**Machines and cost.**

- Studies: workstation1, net on GPU 0 and cascade on GPU 1, 2026-12-12/13, about 17 min per trial.
- Seed check of the cascade: workstation2.
- Test: workstation2, one GPU, 66-137 min per row and about 7.7 h for five rows. Completion on 5000 poses takes
  56-121 min of each row.

## Results

### Net study (validation)

| rank | trial | dropout | weight decay | J (%) | mean / best (mm) | APD (cm) | W (°) | den100 (mm) |
|---|---|---|---|---|---|---|---|---|
| 1 | 5 | 0.068 | 2.5e-5 | −1.96 | 84.27 / 49.33 | 5.43 | 14.48 | 30.84 |
| 2 | 0 (s10) | 0.1 | 1e-5 | −1.90 | 84.22 / 49.34 | 5.47 | 14.52 | 30.85 |
| 3 | 11 | 0.073 | 1.3e-5 | −1.63 | 84.36 / 49.71 | 5.44 | 14.52 | 30.90 |
| 7 | 13 | 0.002 | 8.4e-5 | −0.50 | 85.77 / 51.82 | 5.30 | 14.38 | 30.81 |
| 12 | 2 | 0.253 | 0.023 | +2.66 | 88.46 / 53.50 | 5.29 | 15.19 | 31.07 |
| 16 | 10 | 0.379 | 0.003 | +7.61 | 94.88 / 57.58 | 5.68 | 15.96 | 31.23 |

Dropout around 0.07-0.1 is best. Without dropout completion loses 1.5-2.5 mm, and above 0.15 every number gets
worse. Weight decay has no visible effect up to 0.25. The best trial ties s10 (0.06% J). All 16 trials are in
[the summary](2026-12-12_regularization_summary.txt).

### Cascade study (validation)

| rank | trial | dropout E1 | dropout E2/E3 | steps | J (%) | mean / best (mm) | APD (cm) | W (°) | den100 (mm) |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 18 | 0.230 | 0.197 | 8587 | −4.57 | 81.24 / 45.85 | 5.64 | 14.55 | 30.86 |
| 2 | 17 | 0.268 | 0.212 | 8561 | −4.56 | 81.35 / 45.78 | 5.66 | 14.56 | 30.87 |
| 3 | 12 | 0.220 | 0.133 | 5645 | −4.55 | 81.36 / 45.99 | 5.63 | 14.53 | 30.80 |
| 8 | 11 | 0.207 | 0.125 | 4575 | −4.42 | 81.48 / 46.18 | 5.63 | 14.52 | 30.80 |
| 9 | 16 | 0.289 | 0.075 | 4131 | −4.41 | 81.68 / 46.24 | 5.70 | 14.50 | 30.75 |
| 13 | 0 (kx123) | 0.1 | 0.1 | 10000 | −4.01 | 81.96 / 46.72 | 5.63 | 14.51 | 30.79 |
| 20 | 5 | 0.001 | 0.154 | 7400 | −2.34 | 83.75 / 48.75 | 5.59 | 14.54 | 30.81 |

On validation all 12 trials above kx123 have dropout E1 ≥ 0.18, and the worst trials have dropout E1 ≤ 0.08. The
gain is completion only (−0.7 mm mean, −0.9 mm best of 10 for trial 18), at equal APD. The fine-tuning steps matter
little: trial 2 with 2.9k steps reaches −4.28%.

### Seed check of the cascade (validation, seed 11)

| | J (%) | mean / best (mm) | APD (cm) | ES (mm) | W (°) | den 40 / 100 (mm) |
|---|---|---|---|---|---|---|
| trial 18 | −4.68 | 81.20 / 45.73 | 5.64 | 41.22 | 14.55 | 18.58 / 30.83 |
| trial 0 | −4.02 | 81.98 / 46.73 | 5.63 | 41.96 | 14.51 | 18.62 / 30.76 |
| difference | −0.66 | −0.78 / −1.00 | +0.01 | −0.74 | +0.04 | −0.04 / +0.07 |

The difference was −0.56% J at seed 10. By rule 1 as written before the study, trial 18 was adopted. The completion
gain, (Δ mean + Δ best of 10) / 2, is 0.79 mm at seed 10 and 0.89 mm at seed 11, below the 1 mm gate added after the
test (see Conclusions).

### Test of the cascade

The test rows ran once each: 5000 poses, K = 10, point t14, `--together --batch 250`. Generation used 54200 samples
with the own sampler (100 steps) and the log-likelihood over 15000 test poses. Denoising used 190 sequences with the
settings "ours". The kx123 and s10 rows are the earlier test rows of the small-noise expert line, with the same
protocol; the kx123 completion row was recomputed from its cache (`cache/kx123_T_t14`).

| row | validation rank | mean / best (mm) | APD (cm) | ES (mm) | W (°) | log-lik. (nats) | den 40 / 100 (mm) |
|---|---|---|---|---|---|---|---|
| trial 18 (adopted) | 1 | 75.07 / 41.99 | 5.53 | 35.98 | 16.37 | 146.46 | 17.73 / 28.61 |
| trial 17 | 2 | 75.19 / 42.03 | 5.53 | 36.05 | 16.38 | 146.38 | 17.72 / 28.61 |
| trial 12 | 3 | 75.07 / 42.12 | 5.50 | 36.15 | 16.34 | 146.44 | 17.72 / 28.55 |
| trial 11 | 8 | 74.91 / 42.05 | 5.48 | 36.13 | 16.34 | 146.36 | 17.73 / 28.54 |
| trial 16 | 9 | 75.28 / 42.14 | 5.50 | 36.36 | 16.32 | 146.36 | 17.73 / 28.52 |
| kx123 | – | **74.41 / 41.89** | 5.46 | – | 16.33 | 146.75 | – |
| s10 | – | 81.70 / 47.89 | 5.50 | – | 16.34 | 144.53 | – |

Paired against kx123 (`explore/noise_expert/test_pairing.py`, 95% bootstrap over the poses, mm):

| row | Δ mean | Δ best of 10 | Δ mean, trunk |
|---|---|---|---|
| trial 18 | +0.65 [+0.52, +0.79] | +0.10 [−0.04, +0.24] | +1.95 [+1.76, +2.13] |
| trial 17 | +0.78 [+0.62, +0.93] | +0.13 [−0.02, +0.28] | +2.28 [+2.06, +2.48] |
| trial 12 | +0.66 [+0.53, +0.77] | +0.23 [+0.09, +0.35] | +1.64 [+1.48, +1.80] |
| trial 11 | +0.49 [+0.36, +0.62] | +0.16 [+0.02, +0.29] | +1.27 [+1.10, +1.43] |
| trial 16 | +0.86 [+0.71, +1.01] | +0.25 [+0.10, +0.39] | +1.95 [+1.76, +2.14] |

Every test row is worse than kx123 in mean; in best of 10 trials 18 and 17 are level with it. The rows ran on the same
poses and noise as kx123: within a pose, the errors of their 10 hypotheses correlate with kx123's at 0.86-0.96 on
every occlusion, the trunk included. So the loss is not an artefact of a different draw. The five rows lie within
0.37 mm of each other in mean, and validation rank 8 (trial 11) has the lowest test mean.

Generation is level. The log-likelihood is 0.3-0.4
nats lower than kx123's (one run each, no interval). No kx123 denoising row exists with these settings; across the
five rows denoising varies by at most 0.09 mm.

Per occlusion, mean MPVPE (mm), test:

| row | left leg | legs | arms | trunk |
|---|---|---|---|---|
| trial 18 | 69.36 | 89.53 | 101.24 | 40.15 |
| trial 17 | 69.46 | 89.53 | 101.31 | 40.47 |
| trial 12 | 69.04 | 89.95 | 101.45 | 39.84 |
| trial 11 | 68.92 | 89.60 | 101.64 | 39.47 |
| trial 16 | 69.16 | 89.94 | 101.87 | 40.15 |
| kx123 | 68.98 | 89.06 | 101.42 | 38.20 |

The trunk occlusion carries most of the loss (+1.3 to +2.3 mm). The legs lose 0.5-0.9 mm, and the arms are level.

Against the other methods on the test, from the main table of
[the small-noise expert report](2026-12-02_small_noise_expert.md):

- PoseD-Flow (their checkpoint): 79.65 / 50.26 mm.
- DPoser (retrained): 81.19 / 47.22 mm.

Trial 18 is still 4.6 and 6.1 mm ahead of them in mean, but behind kx123.

## Conclusions

- More dropout in the cascade's experts helps on V4 and hurts on the test. kx123 stays the cascade and s10 the
  network; no regularization setting is adopted for use.
- **A gate before the test and before adoption (added 2026-12-15, after this test).** A trial that rule 1 adopts must
  also gain at least 1 mm in completion, (Δ mean + Δ best of 10) / 2, over trial 0 on V4 at both seeds; otherwise the
  current model stays and the test rows do not run (`--force` overrides, and the report must say so). Applied to this
  study retrospectively, it keeps kx123 (trial 18: 0.79 / 0.89 mm) and would have saved the 7.7 GPU hours of the test.
  It was chosen knowing this test, so keeping kx123 is a decision informed by the test, stated here as such.
- The validation gain was reproducible across seeds (−0.72 and −0.78 mm), so it is not training noise. Both seeds use
  the same 1000 poses, so the second seed does not check V4 itself.
- V4 had the large effect right (kx123 against s10: −3.30 mm, test −7.28; it was chosen for such agreement) and
  PoseD-Flow's validation had it wrong (+1.84 mm). Between cascades, at about 1 mm, V4 is not reliable: this study and
  pc_c18_l0.5 are two cases. A new search on V4 should first state why V4 can resolve its effect.
- For s10, the dropout 0.1 of the factorial and its (non-)decay are confirmed on validation.

## 2026-12-16: would a consistency rule on V4 have helped?

**Question.** Can V4 alone, without another look at the test, tell a gain that transfers from one that does not, if
the gain has to hold in each of its datasets or occlusions? The rules were written into
`explore/noise_expert/v4_consistency.py` before its cells were looked at; some cells of kx123 - s10 and the trunk of
pc_c18_l0.5 were already known. Data: 15 rows at t14 with per-pose metrics on V4 (1000 poses) and on the test (5000).
The check uses test results that exist already and chooses no model.

**Trial 18 minus trial 0 on V4**, mean MPVPE in mm (* = 95% interval over the poses excludes 0), and the larger effect
it modifies, kx123 minus s10:

| dataset | left leg | legs | arms | trunk | all, seed 10 | all, seed 11 | kx123 − s10 |
|---|---|---|---|---|---|---|---|
| HumanEva | −3.89* | −0.06 | −2.63* | −3.29* | −2.47 | −3.05 | +0.43 |
| HDM05 | −4.11* | −2.36* | −0.98 | +0.39 | −1.77 | −1.73 | +2.66 |
| SFU | +0.88 | −1.92* | +0.95 | −0.43 | −0.13 | +0.05 | −5.78 |
| MoSh | +0.75 | +3.41* | +1.42* | +0.47 | +1.51 | +1.61 | −10.51 |
| V4 | −1.59 | −0.23 | −0.31 | −0.71 | −0.71 | −0.78 | −3.30 |

- **V4's average hides a trade.** More dropout helps on HumanEva and HDM05, does nothing on SFU and hurts on MoSh,
  the same way at both seeds. The trunk gain comes from HumanEva alone.
- **Dropout seems to undo part of the cascade.** It helps where kx123 is worse than s10 and hurts where kx123 gains
  most. The test is on the side of SFU and MoSh in both comparisons. This is a reading of four datasets, not a test of it.
- **On the test** trial 18 is worse than kx123 by +0.65 mm [+0.52, +0.79], the other four rows by +0.49 to +0.86, each
  with an interval above 0; on the trunk by +1.27 to +2.28. pc_c18_l0.5 has trial 18's pattern (V4 −2.46, −2.08, −0.27,
  +0.30; test +0.42 [+0.27, +0.56]).

**The rules on every pair of the 15 rows.** "Right" and "wrong" count the claims "a is better than b" made on V4,
against the sign of the test where its interval excludes 0 (54 pairs at 1 mm or more, 46 below). The rows share
experts and some are near copies, so the pairs are not independent.

| rule on V4 | ≥ 1 mm: right | wrong | missed | < 1 mm: right | wrong | missed |
|---|---|---|---|---|---|---|
| mean, interval excludes 0 | 42 | 4 | 12 | 13 | 16 | 33 |
| and a gain of 1 mm (the gate, one seed) | 31 | 0 | 23 | 1 | 2 | 45 |
| and a gain in all four occlusions | 36 | 0 | 18 | 4 | 13 | 42 |
| and no cell significantly worse | 18 | 0 | 36 | 2 | 0 | 44 |
| and a gain in all four datasets | 13 | 0 | 41 | 4 | 0 | 42 |

Below 1 mm V4's mean is no better than a coin (13 right, 16 wrong). On V4 the trials and pc_c18_l0.5 ran with
`--together` and the older rows, kx123's among them, without it, so pairs across the two groups share the poses but
not the noise (correlation 0.0; trial 18 against trial 0: 0.86-0.92). This widens their intervals and does not shift D.

The last two rules make no wrong claim and miss most real gains. Both reject kx123 against s10 (HumanEva +0.43, HDM05
+2.66, SFU −5.78, MoSh −10.51 mm), the largest real gain of the line. No rule is adopted.

**The reason is the spread between datasets** (`explore/noise_expert/v4_spread.py`). The difference of two rows
has an sd between V4's datasets of 1.8 mm for trial 18 - trial 0 and 6.0 mm for kx123 - s10. If the datasets of V4 and
of the test came from one population, the gap between the two sets would have an sd of sd · √(1/4 + 1/2). Over the 45
pairs of ten rows (the trials left out) the observed gaps are about that size (root mean square 1.13,
1 expected). Three consequences:

- More poses from the same four datasets do not repair V4. More datasets do.
- The test has two datasets. Even a perfect validation would predict its difference between two such cascades only to
  about 1.8 / √2 ≈ 1.3 mm (one sd). Differences below that on the test are partly a property of Transitions and SSM.
- The bootstrap intervals over poses, here and in earlier reports, speak about these datasets, not about new ones.

The sd rests on four values per pair, and the test is taken as two equal shares: an order of magnitude.

## What it does not show

- **The reference was not retrained in this study.** It is the original kx123 model. Trial 0 is kx123's recipe
  retrained inside the study, and it was not run on the test. The study's training path is checked against kx123 on V4
  only: 81.96 / 46.72 against 81.95 / 46.80 mm, Δ mean 0.00 [−0.41, +0.45].
  On validation, kx123's recipe at seeds 10 and 11 differs
  by 0.02 mm in mean. On the test two near copies of kx123 at seeds 10 and 11 differ by 0.32 mm (74.39 and 74.07), so
  half of trial 18's 0.66 mm is within reach of the seed.
- **Low dropout was not tested.** All test rows have dropout E1 between 0.21 and 0.29; no row with dropout E1 below
  0.1 reached the test. Within the tested rows, dropout and the number of steps vary together.
- **One point.** Only t14 was used, not t91r5 or the fronts over APD.
- **3DPW not checked.** kx123 was 20 mm worse than s10 there. Whether more dropout narrows that gap is open.
- **The net study has no seed check and no test.** The seed check was skipped by the user's decision, since its best
  trial only tied s10; its test rows have not been run.

## Where things are

- **Script:** `scripts/tune_regularization.py` (docstring: plan and rules), tests in
  `tests/test_tune_regularization.py`. Branch `experimental/regularization`; commits 1c2739a, 11fa668 (the GPU
  synchronization fix of the harness) and 32cd137.
- **Mac:** `~/data/experiments/regularization/`:
  - `{net,cascade}/optuna.db`;
  - `cascade/seed11.json` and `cascade/test.json`;
  - per-pose completion metrics in `cascade/eval_ws1` (V4, all trials) and `cascade/eval_ws2` (seed 11 and the test);
  - logs `net.log`, `cascade.log`, `cascade_seed11.log` and `cascade_test.log`.
- **This folder:**
  - the summaries of both studies: [2026-12-12_regularization_summary.txt](2026-12-12_regularization_summary.txt);
  - the seed check and the test numbers: [2026-12-12_regularization.json](2026-12-12_regularization.json).
- **workstation1:** `~/data/experiments/regularization/{net,cascade}/trials/trial_NNNN/` (trained models; for the
  cascade the `composite` folders) and `eval/` (validation results).
- **workstation2:**
  - `~/data/experiments/regularization/cascade/seed11/` (seed-11 models);
  - `~/data/experiments/regularization/cascade/trials/` (copies of the five test composites);
  - `~/data/experiments/regularization/cascade/eval/` (seed-check and test results, with the per-pose completion
    metrics).
- **References on the test:** `~/data/experiments/completion/cache/kx123_T_t14/` (completion of kx123).
