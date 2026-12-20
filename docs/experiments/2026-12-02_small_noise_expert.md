# A second network for small noise: a cascade of experts that wins on the AMASS test and loses on 3DPW

## Summary

- **Last phase (2026-12-16): variants of the cascade win on validation and lose on the test.** The experts' weights
  were mixed smoothly in log t, and their dropout was raised. The best variant, pc_c18_l0.5, is 1.03 / 1.08 mm better
  than kx123's recipe on V4 at seeds 10 / 11 (the average of the gains in mean and best of 10). On the AMASS test its
  mean is 0.42 mm [+0.27, +0.57] worse than kx123's and its best of 10 level (74.83 / 42.02 against 74.41 / 41.89 mm).
  Nothing is adopted; the phase is closed
  ([section](#2026-12-16-a-continuum-of-experts-and-regularized-experts)).
- **What that phase showed on V4 (validation only):** experts trained apart and mixed afterwards beat the same
  continuum trained jointly, by 0.76 and 1.14 mm in S.
- **V4 does not decide between cascades at the 1 mm level.** A gate of 1 mm at two seeds let through a row that lost.
- **Outcome (2026-12-11).** On 3DPW, a test set no part of the line had seen, the cascade kx123 is **20.2 mm worse
  than s10** ((Δ mean + Δ best of 10) / 2, [+19.6, +20.8]), in 88% of the poses and all 24 sequences; its seed
  control goes the same way. The rule written before the run is not met. **The cascade is not adopted; s10 stays
  the RSGM row.**
- **Why.** The experts fit the training poses more closely (denoising loss 3-6 lower), are level with s10 on held-out
  AMASS poses and worse on 3DPW (up to +9.3 at t 0.006); the completions do not land closer to training poses. Why
  the cascade still completes AMASS better is not explained.
- **s10 is the best learned prior on 3DPW** (138.54 / 88.26 mm, mean / best of 10; DPoser 139.12 / 91.81, PoseD-Flow
  146.89 / 91.26), but every learned prior loses 57-88 mm from AMASS to 3DPW, while a plain retrieval of the nearest
  training poses keeps its error and beats them all there (121.52 / 85.32), being about 40 mm behind them on AMASS.
- **The grid on V4 (2026-12-07 to 12-10)** kept kx123: dropout 0.1 is needed, 1024x2 experts beat smaller ones,
  k = 2 to 7 and the positions of the edges barely matter. V4 itself was chosen by its agreement with the test.

Earlier phases (2026-12-02 to 12-07):

- **One expert below t 0.03** (fine-tuned from `fact_RDW` s10, used only at small noise) improves inpainting on
  validation by 1.51 mm at t91r5 and 0.63 mm at t14. On validation this is a move along s10's own front: at equal APD
  it is 0.66 mm worse than s10 with other settings. By the rule written before the test the line stopped there. The
  test, run once for the report, showed −3.65 mm (t91r5) and −4.68 mm (t14) against s10.
- **The band causes the gain, not the extra fine-tuning.** A control fine-tuned the same way on all t gains −0.47 mm
  on validation (one third of the expert's gain) and −1.03 mm on the test (against −3.65).
- **A cascade of three experts** on half-decade bands below t 0.06 (E1, E2, E3) failed its validation rule: +0.93 mm
  against one expert. On the user's decision it was run on the test outside the rule. There it is 2.0 mm (t91r5) and
  2.6 mm (t14) better than one expert. At t14 it reaches 74.41 / 41.89 / 5.46 (mean / best of 10 / APD), 7.3 mm
  below s10 and 5.2 mm below the best mean of the main table (PoseD-Flow, 79.65 at APD 4.61).
- **Validation and test disagree in sign at t14.** Validation at t14, run after the test: the cascade is 1.84 mm
  *worse* than s10 and 2.47 mm worse than one expert. The cascade is a test finding seen after the fact, not a chosen
  model, and it does not enter the main table.
- **A front-gap metric S** (the gain beyond s10's own validation front at the same APD) ranks the seven t91r5 rows
  like the test (Kendall τ 0.71 with the test best of 10, against 0.14 for the raw mean), but it does not agree with
  the test at t14.
- **Generation and denoising do not change.** Test generation of the cascade: FID .0121, W 16.33°, recall 11.51°,
  precision 12.49° (s10: .0121, 16.34, 11.57, 12.47). The test log-likelihood of real poses rises by 2.2 nats.
  Denoising at 40 mm with one expert: equal.

## Setup

- **Base.** `fact_RDW` β 0, seed 10 (`factorial/rsgm_posedflow_fact_RDW_s10/run_0001`), TimeResNet 1024×2, 4.4M
  parameters, trained on c10 (every 10th frame).
- **Composite.** One network per diffusion time t, never mixed: an expert below its edge, the base above. The noise
  process is the base's, so every sampler, the likelihood and every protocol run unchanged. Code:
  `src/hp/models/band.py` (`rsgm_band` for one expert, `rsgm_multiband` for several, with an optional blend in log t);
  a composite folder is made by `scripts/make_band_model.py`.
- **Experts.** Fine-tuned from s10: 10k steps, lr 5e-4, seed 10, the same network and recipe, t drawn only in the
  expert's range (`loss_t_min`, `loss_t_max`; configs in `scripts/train_rsgm_posedflow.py`). About 1 minute each.

  | expert | trained on t | used on t |
  |---|---|---|
  | one expert (`expert_ft`) | [0.002, 0.15] | below 0.03 |
  | control (`ft_full`) | [0.002, 1] | below 0.03 |
  | E1 | [0.002, 0.009] | below 0.006 |
  | E2 | [0.004, 0.03] | [0.006, 0.02) |
  | E3 | [0.013, 0.09] | [0.02, 0.06) |
  | E4 | [0.04, 0.3] | [0.06, 0.2) |
  | P (dropout 0.3) | [0.002, 0.15] | below 0.03 |

  Composites: 1 = E1, E2; 2 = E1, E2, E3 (the cascade, `kx123`); 3 = as 2 with a blend over [e/1.5, e·1.5] at each
  edge; 4 = E1 to E4; 5 = P.
- **Completion.** Inpainting with s10's settings, not re-tuned: t91r5 (400 EDM steps, resample 5, guidance 0.0333)
  and t14 (resample 15, guidance 0.0599). K = 10 hypotheses, four occlusions (left leg, legs, arms, trunk), MPVPE in
  mm averaged over the occlusions, APD in cm. Validation: the first 1000 validation poses (HumanEva, HDM05, SFU, MoSh).
  Test: 5000 poses (Transitions, SSM). Command: `scripts/evaluate.py completion --like "RDW b0
  factorial/rsgm_posedflow_fact_RDW_s10, rsgm_inpaint_mean_apd_rdw_b0_wide t14" --together --batch 250`, with
  `--set resample=5 guidance=0.0333…` for t91r5. Every
  comparison is paired: the same poses and the same noise draws for every row. Intervals are 95% bootstrap over poses.
- **Rules.** Each phase had its rule written before its runs ([plan](../noise_expert_plan.md)). Which test runs
  were inside a rule and which outside is said at each table.
- **Machines.** workstation1 and workstation2 (one GPU each), generation on validation on the Mac.

## Results

### 1. One expert (2026-12-02 to 12-03)

Stage 1 on validation (500 poses, t91) compared three ways to train the expert; all 9 composites (3 experts × t_s
0.03, 0.05, 0.1) beat s10, the fine-tuned one at t_s 0.03 most. A base-quality network swapped in below t_s (seed
11) gives +0.22 mm, so the gain is not an artefact of swapping. Details in the [plan](../noise_expert_plan.md).

Validation (1000 poses) and test (5000 poses), paired against s10:

| point | split | s10 | one expert | Δ mean | Δ best of 10 |
|---|---|---|---|---|---|
| t91r5 | validation | 88.33 / 48.57 / 6.43 | 86.82 / 47.83 / 6.26 | −1.51 [−1.78, −1.23] | −0.75 |
| t14 | validation | 82.39 / 48.61 / 5.37 | 81.76 / 48.60 / 5.31 | −0.63 [−1.12, −0.14] | −0.01 |
| t91r5 | test | 87.76 / 47.60 / 6.54 | 84.10 / 45.67 / 6.27 | −3.65 [−3.76, −3.54] | −1.93 |
| t14 | test | 81.70 / 47.89 / 5.50 | 77.01 / 45.04 / 5.24 | −4.68 [−4.87, −4.50] | −2.85 |

The rule passed on validation, but the gain was read as a move along s10's front (s10 trial 9 reaches 86.16 / 47.64
/ 6.25), so the line stopped and the test was run once for the report. The test gain is 2.4-7.4 times the
validation gain.

### 2. Step 0: the band or the steps, and a proxy for the test (2026-12-06)

- **Control `ft_full`** (the same fine-tuning on all t, used below 0.03): validation t91r5 87.86 / 48.25 /
  6.40, −0.47 mm against s10 (one expert −1.51); t14 −0.16 (−0.63). Test t91r5 86.73 / 47.02 / 6.47, −1.03 mm (one
  expert −3.65). The band, not the steps, causes most of the gain.
- **Distance to the training poses is not a proxy.** On the test the gain grows little with the distance of the
  hidden part to its nearest c10 pose: the farthest quarter gains 1.2 times the average. By the rule the proxy was
  dropped (`explore/noise_expert/gain_vs_distance.py`).
- **The loss on a log grid of t** (`explore/noise_expert/loss_by_log_t.py`): s10's gap between validation and
  training poses peaks at t 0.016-0.04. The expert fits the training poses more closely than s10 and the validation
  poses slightly worse, so the gain is not regularization.

### 3. k experts on log-spaced bands (2026-12-06 to 12-07)

Validation (1000 poses, t91r5), the rule's metric is the mean on the far quarter of the validation (by distance of
the hidden part); a composite had to beat one expert there by more than 1 mm. Test (5000 poses, t91r5), run on the
user's decision outside the rule, as an investigation of the valid/test disagreement:

| row | validation | val. − one expert | test | test − one expert |
|---|---|---|---|---|
| s10 | 88.33 / 48.57 / 6.43 | +1.51 [+1.23, +1.78] | 87.76 / 47.60 / 6.54 | +3.65 [+3.54, +3.76] |
| one expert | 86.82 / 47.83 / 6.26 | 0 | 84.10 / 45.67 / 6.27 | 0 |
| control `ft_full` | 87.86 / 48.25 / 6.40 | +1.04 | 86.73 / 47.02 / 6.47 | +2.63 [+2.54, +2.71] |
| 1. E1, E2 | 87.82 / 48.05 / 6.39 | +1.00 [+0.73, +1.28] | 83.11 / 44.10 / 6.37 | −1.00 [−1.13, −0.88] |
| **2. E1, E2, E3** | 87.75 / 48.11 / 6.40 | +0.93 [+0.61, +1.25] | **82.06 / 43.63 / 6.33** | **−2.04 [−2.18, −1.91]** |
| 3. as 2, blended | 87.67 / 48.07 / 6.40 | +0.85 [+0.54, +1.16] | 82.09 / 43.66 / 6.33 | −2.01 [−2.15, −1.88] |
| 4. E1 to E4 | 87.94 / 48.09 / 6.44 | +1.12 [+0.78, +1.44] | 82.15 / 43.59 / 6.38 | −1.95 [−2.10, −1.82] |
| 5. P (dropout 0.3) | 88.60 / 48.63 / 6.47 | +1.78 [+1.49, +2.08] | 87.16 / 47.18 / 6.51 | +3.06 [+2.95, +3.16] |

None passed the validation rule (far quarter: composites 2-4 within 0.6 mm of one expert), so the k experts were
closed as negative on validation. On the test the order is reversed: every cascade with E3 beats one expert by
about 2 mm in mean and best of 10, at a higher APD. E3 (t 0.02-0.06) adds 1.0 mm over E1 + E2; E4 and the blend add
nothing; dropout removes most of the gain.

The cascade at t14 (test run on the user's decision; validation run afterwards to fill the cell):

| split | s10 | one expert | cascade | cascade − s10 | cascade − one expert |
|---|---|---|---|---|---|
| validation (1000) | 82.39 / 48.61 / 5.37 | 81.76 / 48.60 / 5.31 | 84.23 / 49.17 / 5.72 | +1.84 [+1.05, +2.65] | +2.47 [+1.89, +3.06] |
| test (5000) | 81.70 / 47.89 / 5.50 | 77.01 / 45.04 / 5.24 | **74.41 / 41.89 / 5.46** | −7.28 [−7.61, −6.96] | −2.60 [−2.85, −2.36] |

Per occlusion at t14, mean MPVPE in mm:

| split | row | left leg | legs | arms | trunk |
|---|---|---|---|---|---|
| validation | s10 | 80.53 | 100.95 | 104.00 | 44.08 |
| validation | cascade | 83.85 | 103.29 | 105.37 | 44.42 |
| test | s10 | 80.09 | 100.50 | 103.90 | 42.29 |
| test | one expert | 73.48 | 93.62 | 101.62 | 39.33 |
| test | cascade | 68.98 | 89.06 | 101.42 | 38.20 |

The test gain sits on the legs (−11.1 and −11.4 mm); on validation the legs lose most (+3.3 and +2.3 mm). On
validation the cascade also raises APD by 0.35 cm; on the test its APD stays at s10's.

Against the main table on the test (5000 poses, K = 10; rows fixed on validation before this line):

| method | mean | best of 10 | APD |
|---|---|---|---|
| cascade, t14 | 74.41 | 41.89 | 5.46 |
| one expert, t14 | 77.01 | 45.04 | 5.24 |
| PoseD-Flow, their checkpoint (D-Flow) | 79.65 | 50.26 | 4.61 |
| RSGM 1536×6 (t2) | 80.86 | 44.41 | 6.30 |
| DPoser, retrained | 81.19 | 47.22 | 5.36 |
| RSGM `fact_RDW` s10 (t34) | 82.48 | 45.84 | 6.07 |

### 4. A validation metric beyond the front (2026-12-07)

S compares a row with s10's own validation front (all trials of the inpainting studies on the same 1000 poses) at
the row's APD, for the mean and for best of 10, and averages the two gaps. Written before it was computed;
`explore/noise_expert/front_gap.py`. Over the seven t91r5 rows, Kendall τ with the test: S 0.52 (mean) and 0.71
(best of 10), the raw validation mean 0.33 and 0.14. S puts the cascades (−0.31 to −0.51 mm) below one expert
(+0.30), as the test does. It stays small (at most 0.5 mm against 3-4 mm on test) and misorders P and one expert. At
t14 it does not agree with the test: the cascade has S +0.63 [−0.14, +1.33]. Details in the plan.

### 5. Generation and denoising

Generation: validation Heun 25 steps, 8601 samples (`--quick`); test the protocol of the main table, 54200 samples,
the own sampler 100 steps, log-likelihood over 15000 test poses. W, recall, precision in deg per joint.

| split | row | FID | FID own | APD | dNN | W | recall | precision | log-lik. |
|---|---|---|---|---|---|---|---|---|---|
| validation | s10 | 0.0327 | 0.0097 | 16.04 | 0.0822 | 15.24 | 11.98 | 12.99 | – |
| validation | one expert | 0.0326 | 0.0089 | 15.76 | 0.0810 | 15.22 | 11.94 | 12.73 | – |
| validation | cascade | 0.0326 | 0.0089 | 15.76 | 0.0803 | 15.21 | 11.91 | 12.73 | – |
| test | s10 | 0.0121 | 0.0086 | 14.92 | 0.0734 | 16.34 | 11.57 | 12.47 | 144.53 |
| test | cascade | 0.0121 | 0.0087 | 14.94 | 0.0720 | 16.33 | 11.51 | 12.49 | 146.75 |

The samples stay the base's. On validation both composites move slightly towards the training poses (FID own −8%,
APD −1.7%); on the test they do not. The test log-likelihood rises by 2.2 nats (one run, no interval).

Denoising on the test at 40 mm (SDS, the "ours" settings, t 0.0595 to 0.0230): one expert 17.72 / 31.16 against s10
17.72 / 31.23. At 100 mm the SDS never reaches t < 0.03, so the composite equals s10 by construction.

## 2026-12-07: the expert grid and the validation V4

Full rules and tables: [plan](../noise_expert_plan.md), sections "Expert grid" to "The edges of kx123".

**A new validation, calibrated on the test.** PoseD-Flow's validation file is 87% HDM05 and has no MoSh
(`explore/noise_expert/valid_labels.py`). V4 takes 250 poses each of HumanEva, HDM05, SFU (from that file) and MoSh
(AMASS SMPL+H release), equal weight (`explore/noise_expert/v4_valid.py`, `~/data/AMASS_rotations_v4`). It was
chosen because it orders 10 rows whose test results were known like the test: 43 of 45 pairs the test separates,
against 36-37 for PoseD-Flow's validation (`explore/noise_expert/valid_calibration.py`). **V4 was chosen with the
test**, so nothing chosen on it is chosen on an independent validation.

**The grid** (validation, V4, 1000 poses; `scripts/expert_grid.py`): experts of three sizes (512x2, 512x5, 1024x2,
each fine-tuned from the factorial run of its size), dropout 0 or 0.1, k = 2, 3, 5, 7 log-spaced bands on
[0.002, 0.06]; 24 composites and a seed-11 control. Ranked by rule B: the front-gap S on V4 at t14 (the gaps of mean
and best of 10 to s10's own V4 front at the row's APD).

- Dropout 0.1 is needed: without it every size is worse than s10 (S +1.3 to +4.0 mm).
- 1024x2 experts fine-tuned from s10 beat the 512 ones by about 0.5 mm in S (size and initialization confounded).
- k = 2 to 7 differ by 0.1-0.15 mm; the seed noise floor at t14 is 0.087 mm.
- **kx123 stays**: the lowest S, g3_1024x2_d01_s11 (kx123's recipe with seed 11), is 0.075 mm below kx123, under the
  floor. Wider experts (2048x2, 2048x3) and the upper edge 0.1 do not pass rule B either.
- **The edges** 0.006 / 0.02 / 0.06 (6 settings, each edge moved to the ends of its experts' training range, t91r5):
  moving an edge down changes S by at most 0.04 mm, moving it up costs 0.12-0.13 mm. The edges stay.

**Test runs in this phase, none of them a selection** (5000 poses, t14): five grid composites to check V4's ranking
(V4 orders 19 of 21 test-separated pairs the same way, all 14 with a V4 gap above the floor; the 1024x2 rows are
1.6-2.9 mm ahead of the 512 rows), and two rows run outside the rule on the user's decision: g3_2048x2 is 2.02 mm
[1.78, 2.25] worse than kx123 although V4 had them level; kx123w (upper edge 0.1, t91r5) is level with kx123 (+0.05
[+0.00, +0.09]).

## 2026-12-11: check on 3DPW, the cascade does not transfer

**Why.** No number of this line came from a selection on an independent validation (the first validation rejected
the cascade, the test brought it back, V4 was chosen by its agreement with the test). This check runs the frozen
models once on poses no part of the line had seen. Plan and rule written before the runs ([plan](../noise_expert_plan.md),
"Check on 3DPW").

**Data.** The body poses of 3DPW's test split: 24 sequences, every person and frame with a valid camera pose, 35515
poses (`explore/noise_expert/fresh_3dpw.py`, `~/data/AMASS_rotations_3dpw`; the pickles are read by an unpickler
that allows only numpy). PoseD-Flow's protocol unchanged: every 10th pose, whole batches of 500, so 3500 poses; four
occlusions, K = 10, MPVPE in mm, APD in cm. Median angle to the nearest c10 training pose: 13.3° (quartiles
11.1-15.8°), against 9.7° (7.9-13.1°) for the AMASS test. The 3DPW poses are SMPL fits to video and IMUs, not
marker-based mocap; on a quick look (not kept as a script) their ankles barely bend, knees bend less and shoulders
are more abducted than in AMASS.

**Rule.** kx123 is confirmed if (Δ mean + Δ best of 10) / 2 against s10 has its paired 95% interval below 0. The
other rows are reported and choose nothing.

**Result** (test, 3500 poses, run once on workstation2; `fresh_3dpw.py --summary` and `energy_score.py`; ES is the
energy score, below):

| row | mean | best of 10 | APD | ES | (Δ mean + Δ best of 10) / 2 vs s10 |
|---|---|---|---|---|---|
| **RSGM s10, t14** | **138.54** | **88.26** | 7.65 | **82.16** | 0 |
| cascade kx123, t14 | 162.38 | 104.82 | 8.95 | 96.71 | +20.20 [+19.58, +20.81] |
| g3_1024x2_d01_s11 (kx123, seed 11), t14 | 163.44 | 105.76 | 8.96 | 97.59 | +21.20 [+20.57, +21.85] |
| DPoser, retrained, authors' settings | 139.12 | 91.81 | 7.06 | 86.56 | +2.06 [+1.26, +2.88] |
| DPoser, retrained, t3 (tuned on our validation) | 150.56 | 99.17 | 7.60 | 94.04 | +11.46 [+10.60, +12.34] |
| PoseD-Flow, authors' checkpoint and settings | 146.89 | 91.26 | 8.59 | 84.79 | +5.68 [+4.83, +6.52] |
| kNN retrieval (below) | 121.52 | 85.32 | 5.95 | 74.39 | – |

**The rule is not met: kx123 is 20.2 mm worse than s10 on 3DPW.** The seed control goes the same way. The loss is
everywhere (`fresh_3dpw.py --detail`): kx123 is worse in 87.6% of the poses (median +19.2 mm) and in all 24
sequences (+9.0 to +27.7 mm), and in every occlusion (mean / best of 10, mm):

| occlusion | s10 | kx123 | DPoser, authors' settings |
|---|---|---|---|
| left leg | 168.5 / 104.3 | 213.6 / 137.8 | 189.5 / 118.5 |
| legs | 174.7 / 115.9 | 198.7 / 134.9 | 160.2 / 107.9 |
| arms | 145.7 / 89.2 | 161.7 / 98.6 | 142.5 / 101.7 |
| trunk | 65.3 / 43.7 | 75.5 / 48.0 | 64.4 / 39.2 |

**s10 is the best learned prior on 3DPW** in mean, best of 10 and ES; its margin over DPoser with the authors'
settings is small in mean (0.6 mm) and larger in best of 10 (3.6 mm). No row was tuned on 3DPW.

**Every learned prior loses much more than retrieval.** Loss from the AMASS test (5000 poses) to 3DPW (3500), mean /
best of 10 in mm: s10 +56.9 / +40.4, DPoser (authors' settings) +57.9 / +44.6, PoseD-Flow +67.2 / +41.0, DPoser t3
+71.0 / +54.2, kx123 +88.0 / +62.9. The rows tuned more closely to AMASS (kx123, DPoser t3) lose more.

A retrieval baseline (`explore/noise_expert/knn_completion.py`, from the cross-branch review session): the 10
training poses nearest in the visible joints give the hidden joints of the 10 hypotheses.

| set | kNN retrieval | s10 t14 | DPoser, authors' settings | PoseD-Flow, authors' |
|---|---|---|---|---|
| AMASS test (5000) | 120.33 / 78.39 / 6.90 / 68.46 | 81.65 / 47.91 / 5.52 / 41.87 | 81.19 / 47.22 / 5.36 / 42.38 | 79.65 / 50.26 / 4.61 / 44.66 |
| 3DPW test (3500) | 121.52 / 85.32 / 5.95 / 74.39 | 138.54 / 88.26 / 7.65 / 82.16 | 139.12 / 91.81 / 7.06 / 86.56 | 146.89 / 91.26 / 8.59 / 84.79 |

Mean / best of 10 / APD / ES (mm, APD in cm). 3DPW mean per occlusion, kNN against s10: left leg 128.6 against 168.5,
legs 146.6 against 174.7, arms 149.7 against 145.7, trunk 61.2 against 65.3 mm.

Retrieval keeps its error from AMASS to 3DPW, though its matches get worse, and on 3DPW it beats every learned prior
in mean, best of 10 and ES (s10 is better on the arms). On AMASS it is about 40 mm behind them. So the 3DPW loss is
a failure of the learned conditionals in general, and the experts make it worse.

**Energy score.** ES = E d(X, y) − ½ E d(X, X′), with d the mean distance over the hidden joints: MPJPE (mm) − 5 APD
(cm), since APD is the unbiased K(K−1) mean of the same distance (`explore/noise_expert/energy_score.py`). It is
proper (a sum of per-joint energy scores, blind to correlations between joints) and needs no reference front.
Paired Δ ES against s10 t14: AMASS test kx123 −6.03 [−6.29, −5.76]; 3DPW kx123 +14.56 [+14.00, +15.11]; V4 kx123
−3.84 [−4.45, −3.25]. On V4 s10's two front points t14 and t91r5 have the same ES (+0.15 [−0.46, +0.75]), as a
proper score of points on one front should.

### Why: the experts fit the training poses and generalize worse

**Denoising loss per t** (`explore/noise_expert/transfer_dsm.py`; s10 and kx123, EMA weights, 3000 poses per set,
the same noise for both; s10 / kx123 / difference):

| t | AMASS train | AMASS test | 3DPW test | 3DPW valid |
|---|---|---|---|---|
| 0.003 | 54.81 / 49.51 / −5.30 | 56.65 / 56.15 / −0.49 | 72.38 / 72.97 / +0.58 | 74.54 / 72.96 / −1.58 (3) |
| 0.006 | 49.27 / 43.83 / −5.45 | 53.11 / 53.04 / −0.06 | 74.49 / 83.83 / +9.33 | 75.20 / 84.63 / +9.43 (3) |
| 0.012 | 39.81 / 33.98 / −5.83 | 46.75 / 46.39 / −0.36 | 77.14 / 82.61 / +5.47 | 77.61 / 84.88 / +7.26 (3) |
| 0.025 | 28.39 / 25.15 / −3.24 | 37.21 / 37.25 / +0.04 | 68.62 / 75.17 / +6.54 | 79.10 / 80.77 / +1.67 (2) |
| 0.05 | 19.16 / 17.09 / −2.07 | 26.44 / 26.60 / +0.16 | 47.19 / 49.57 / +2.38 | 55.48 / 55.61 / +0.12 |
| 0.09 | 13.29 / 13.29 / +0.00 | 17.61 / 17.61 / +0.00 | 28.33 / 28.33 / +0.00 | 32.10 / 32.10 / +0.00 |
| 0.2 | 6.89 / 6.89 / +0.00 | 8.20 / 8.20 / +0.00 | 10.53 / 10.53 / +0.00 | 12.64 / 12.64 / +0.00 |

The 3DPW validation poses are 3000 drawn from the 10413 of 3DPW's validation split. Batches of 50 whose loss is
above 10 times the median of their column are dropped for both models (their number in brackets): s10's loss explodes
on two implausible parkour frames of that split (joints bent by 150-175°; up to 4.8·10^5 for one pose), the experts'
does not.

Where kx123 uses its experts (t below 0.06) it fits the training poses better than s10 (loss 2-6 lower), is level
with s10 on held-out AMASS test poses (within ±0.5) and worse on 3DPW (+5.5 to +9.3 at t 0.006-0.025 on the test,
+7.3 to +9.4 at 0.006-0.012 on the validation, that is 9-13% of s10's loss). Above 0.06 both are s10. This is the
signature of overfitting at small noise, and it sits in the same range of t where the cascade loses on 3DPW.

**Where completions land** (`explore/noise_expert/transfer_landing.py`; 300 poses × 10 hypotheses × 4 occlusions;
angle of the 19 model joints to the nearest c10 training pose, median):

| set | ground truth | s10 | kx123 | kx123 closer than s10 | mean kx123 − s10 |
|---|---|---|---|---|---|
| AMASS test | 10.61° | 10.39° | 10.85° | 24% of completions | +0.48° |
| 3DPW test | 14.46° | 13.79° | 15.18° | 12% of completions | +1.44° |

The cascade's completions land *farther* from the training poses than s10's, not closer, on both sets, which fits
its higher APD on 3DPW. The experts do not copy training poses into the completions.

**Open.** On AMASS the cascade completes better (−6.6 mm on the test, −3.4 on V4) while its denoising loss on those
poses is level with s10's. The gain does not come from better denoising near clean held-out poses, nor from pulling
completions towards training poses. A guess, not tested: the experts change the score along the sampler's path,
away from clean poses, in a way that helps when the visible joints are typical of AMASS and hurts when they are not.

## 2026-12-16: a continuum of experts, and regularized experts

**Questions.** kx123 switches between three networks at fixed times. (1) Does one network whose weights change smoothly
with log t do as well? (2) Are its experts better trained jointly or apart? (3) Does smooth mixing add to more
regularization of the experts? Plans and rules, each written before its runs: [plan](../noise_expert_plan.md), from
"A continuum of experts" on.

**Model** (`src/hp/models/continuum.py`): s10's weights plus a mix of offsets that depends on the time,

$$\theta(t) = \theta_{s10} + e(t) \sum_j w_j(t) A_j, \qquad w_j(t) = \mathrm{softmax}_j\left(-\frac{(\log t - \log c_j)^2}{2 l^2}\right)$$

with M centres c_j and a length l in log t. The envelope e(t) is 0 at large t, where the model is s10. A short l gives
hard bands, an infinite l one offset for all t. At a fixed t the sampler runs one network, at about the cost of s10.

| rows | offsets A_j | training |
|---|---|---|
| ct1, ct16_l* | 1 or 16 | jointly, from s10 with the offsets at zero |
| pc3_l* | 3, from kx123's experts: θ_E − θ_s10 | none: kx123's experts, trained apart, mixed afterwards |
| ct3_l* | 3, at pc3's centres | jointly, as ct16 |
| pc_c\<k\>_l* | 3, from trial k of the cascade study | none: the trial's experts, mixed afterwards |

**Metrics.** S is the gap to s10's V4 front at equal APD (section 4; negative is better; seed floor 0.087 mm).
h = (Δ mean + Δ best of 10) / 2 in mm. J is the objective of the regularization studies: the mean of 100 ln(value /
leader) over mean, best of 10, generation W and denoising at 100 mm, in %. The leader is the better of DPoser and
PoseD-Flow on the same validation.

### Smooth mixing: trained jointly or apart (validation, V4, 1000 poses, t14)

| row | l | mean | best of 10 | APD | S | S − kx123 [95%] |
|---|---|---|---|---|---|---|
| kx123 | hard | 81.95 | 46.80 | 5.66 | −3.357 | 0 |
| ct16_l0.25 | 0.25 | 82.72 | 46.39 | 5.92 | −3.177 | +0.180 [−0.095, +0.455] |
| ct16_l0.5 | 0.5 | 83.02 | 46.71 | 5.91 | −2.866 | +0.491 [+0.194, +0.786] |
| ct16_l1.0 | 1.0 | 83.11 | 46.89 | 5.90 | −2.731 | +0.626 [+0.291, +0.963] |
| ct1 | infinite | 82.92 | 47.52 | 5.73 | −2.517 | +0.840 [+0.459, +1.225] |
| pc3_l0.5 | 0.5 | 81.52 | 46.75 | 5.61 | −3.601 | −0.244 [−0.350, −0.139] |
| **pc3_l1.0** | 1.0 | 80.98 | 46.64 | 5.55 | **−3.922** | −0.565 [−0.803, −0.326] |
| ct3_l0.5 | 0.5 | 82.81 | 46.97 | 5.86 | −2.846 | |
| ct3_l1.0 | 1.0 | 82.98 | 46.91 | 5.89 | −2.787 | |

- **Trained jointly, the continuum is worse than kx123** at every length, and S rises with the length.
- **Trained apart, smooth mixing is better than the hard switches.** The gain is mostly in the mean (−0.97 mm at
  l = 1.0), with an APD 0.11 cm lower.
- **The training makes the difference, not the number of offsets.** ct3 has pc3's centres, envelope and lengths and is
  worse by +0.755 [+0.464, +1.043] at l = 0.5 and +1.135 [+0.758, +1.512] at l = 1.0. It lands where ct16 does.
- **Off AMASS** (denoising loss on 1000 poses of 3DPW's validation split, `explore/noise_expert/dsm_bands.py`): the
  ct16 rows are 8-15% worse than s10 below t 0.06, kx123 2-11%. ct1, one offset for all t, stays within −1.3 to +3.5%
  of s10. Completion on that split was planned for these rows; no results of it are on the Mac.

### Mixing the regularized experts (validation, 16 rows)

The study "cascade" ([report](2026-12-12_regularization.md)) raised the experts' dropout from 0.1 to about 0.2 and won
on validation (trial 18, J −4.57% against −4.01% for trial 0, kx123's recipe). `scripts/posthoc_continuum.py` mixes
the experts of trial 0 and of the ten best trials.

Length 1.0 minus the same cascade with hard switches, over the 11 cascades:

| number | mean difference | lower in | share of ΔJ |
|---|---|---|---|
| mean (mm) | −0.71 | 11 of 11 | −0.22 |
| best of 10 (mm) | +0.19 | 1 of 11 | +0.10 |
| APD (cm) | −0.15 | 11 of 11 | not in J |
| W (deg) | +0.17 | 0 of 11 | +0.28 |
| denoising at 100 mm (mm) | 0.00 | 4 of 11 | 0.00 |

- **By the rule, smoothing at l = 1.0 hurts these cascades**: ΔJ < 0 in 2 of 11, +0.17% on average. It is a trade: the
  mean improves everywhere, the spread of the samples and W get worse.
- **The length, on trial 18** (J −4.57% with hard switches): −4.66% at 0.5, −4.35% at 1.0, −3.21% at 2.0 and
  −2.23% at 100 (one averaged network). The experts have to stay distinct.
- **Five or seven experts** (kx123's settings, l = 1.0) give J −3.95% and −3.92%, three give −4.09%.

### The test (AMASS, 5000 poses, t14)

**Which row ran.** The rule on J chose five rows of a pool of 52: pc_c18_l0.5 and trials 18, 17, 19 and 13. Trials 18
and 17 were already on the test and had lost to kx123 there. The user and the regularization session then set a gate:
h against trial 0 on V4 at least 1 mm better at seeds 10 and 11. Trials 19 and 13 failed it (−0.61, −0.53 mm).
pc_c18_l0.5 passed (−1.03 mm, and −1.08 mm for its seed-11 copy) and ran once.

| row | left leg | legs | arms | trunk | mean | best of 10 | APD | Δ mean vs kx123 |
|---|---|---|---|---|---|---|---|---|
| s10 | 80.09 | 100.50 | 103.90 | 42.29 | 81.70 | 47.89 | 5.50 | +7.28 [+6.96, +7.61] |
| kx123 | 68.98 | 89.06 | 101.42 | 38.20 | 74.41 | 41.89 | 5.46 | 0 |
| near copy of kx123, seed 10 | 69.03 | 89.10 | 101.26 | 38.17 | 74.39 | 41.85 | 5.46 | −0.03 [−0.04, −0.01] |
| near copy of kx123, seed 11 | 68.28 | 89.37 | 100.68 | 37.96 | 74.07 | 41.72 | 5.43 | −0.34 [−0.41, −0.27] |
| cascade trial 18 (dropout 0.2) | 69.36 | 89.53 | 101.24 | 40.15 | 75.07 | 41.99 | 5.53 | +0.65 [+0.52, +0.79] |
| **pc_c18_l0.5** (trial 18, mixed) | 69.08 | 89.12 | 100.97 | 40.16 | 74.83 | 42.02 | 5.47 | +0.42 [+0.27, +0.57] |

Mean per occlusion, mean and best of 10 in mm, APD in cm. The near copies are g3_1024x2_d01_s10 and _s11 of the expert
grid, whose test rows are from 2026-12-09/10. Trial 18's interval is from the
[regularization report](2026-12-12_regularization.md), which checks its evaluation in the same way.

- **pc_c18_l0.5 is worse than kx123 in mean and level in best of 10** (+0.13 [−0.02, +0.28]). Both near copies of
  kx123 have lower values in both. Generation W is 16.42° against
  16.33°, the log-likelihood 146.33 against 146.75 nats. Denoising at 40 / 100 mm is level with trial 18 (17.68 / 28.60
  against 17.73 / 28.61 mm).
- **The trunk flips sign.** There the row loses 1.96 mm [+1.78, +2.16] to kx123 on the test, in 64% of the poses, and
  gains 0.63 mm on V4. On the test the arms gain 0.45 mm in mean, and the legs are level. The five
  regularized cascades on the test lose on the trunk too (+1.3 to +2.3 mm), so the loss comes with the
  regularized experts, not with the mixing.
- **The mixing itself** changes trial 18 by −0.24 mm in mean and +0.03 mm in best of 10 (V4: −0.42 and −0.06).

**Was the procedure the same?** kx123 and its near copies were trained and tested before the regularization
studies. The six rows that lost to it went through the studies' script, which calls the same trainer and the same
`evaluate.py`. Checked on 2026-12-16 (`explore/noise_expert/posthoc_tables.py`, parts 4-6; first computed in the
session "non parametric"):

- **The evaluation was the same.** pc_c18_l0.5 and kx123 ran at the same point t14 with the same batches, and the
  errors of their 10 hypotheses within a pose correlate at 0.88 to 0.93 per occlusion (at least 0.85 in every batch of
  250 poses; −0.11 when the hypotheses are shifted by one). So the poses and the noise draws were the same, and the
  trunk loss is not an artefact of the evaluation.
- **The training path is checked on validation only.** kx123's recipe trained inside the study (trial 0) gives 81.96 /
  46.72 mm on V4 against kx123's 81.95 / 46.80. With both mixed at l = 1.0 the difference in mean is +0.11 mm
  [−0.32, +0.55]. Trial 0 was not run on the test.
- **Old and new V4 rows do not share their noise**: kx123, ct and pc3 ran without `--together`, the rows of the
  studies and the 16 rows here with it. They can be compared pose by pose, not hypothesis by hypothesis.

### What this phase leaves

- **Decision (user, 2026-12-16): the phase is closed.** kx123 stays the cascade, s10 the RSGM row.
- **V4 misjudged the cascades again, and its average hides why.** pc_c18_l0.5 minus kx123 in mean on V4: HumanEva −2.46
  [−3.71, −1.30], HDM05 −2.08 [−3.24, −0.91], SFU −0.27 [−1.41, +1.07], MoSh +0.30 mm [−1.03, +1.60]. The gain comes
  from two datasets of four. Trial 18 against trial 0 shows the same two at both seeds
  ([regularization report](2026-12-12_regularization.md)).
- **The gate's second seed could not catch this**, as both seeds use the same 1000 poses. More poses of the same
  datasets would not either: that report puts the spread of such a difference between datasets at 1-2 mm. Before
  another search among cascades, the validation needs more datasets, and poses away from AMASS.
- **Not settled:** pc3 (kx123's own experts, mixed) gained 0.97 mm in mean on V4 and was not run on the test. "Apart
  beats jointly" rests on V4 alone, though its margin there is above 1 mm in mean (1.29 and 2.00 mm).

## Conclusions

- A second network for small noise changes completion a lot on the test and little on validation. Fine-tuning
  the base on narrower bands of small t helps more on the test (cascade of three below 0.06), and the band, not the
  extra training, is the cause.
- Validation does not see this, and at t14 it says the opposite. Validation and test are different pose sets
  (different datasets that barely overlap in pose space); the same sampler setting behaves differently on them. The raw
  validation mean would not have chosen the cascade at either point.
- **Decision.** The cascade does not enter the main table as a chosen model; it is reported as a test finding. The
  generation and denoising rows do not change.
- **Next, if the line continues:** a validation that ranks this line like the test (S is a partial answer, right at
  t91r5, wrong at t14), and seeds s11 and s12 of the cascade.

After the grid and 3DPW (2026-12-12):

- **Negative: the cascade's gain does not transfer.** It is a gain on AMASS-like poses bought with a fit to the
  training poses at small noise; outside AMASS it costs 20 mm. The cascade stays out of the main table, and s10 is
  the RSGM row on both test sets.
- **Positive for RSGM:** s10 is the best learned prior on 3DPW and loses the least from AMASS to 3DPW, together with
  DPoser at the authors' settings. Settings tuned more closely to AMASS transfer worse.
- **For every prior:** a retrieval baseline beats all learned priors on 3DPW. A claim about completion outside AMASS
  has to show it.
- **For the method:** a validation drawn from AMASS (PoseD-Flow's or V4) cannot see this failure. The denoising loss
  on 3DPW's validation split does see it (+9-13% of s10's loss at t 0.006-0.012, against under 1% on the AMASS
  test) and costs minutes; it is proposed as a gate before any completion run of a new score model (not yet agreed).
- **Open:** why the cascade completes AMASS better while its denoising loss there is level; whether a cheap
  retrieval start with s10's tail keeps retrieval's robustness (the non-parametric fork's line).

## Related work

A literature review of noise-level experts is on `dev` (`docs/research/reports/Noise level experts for pose
priors.md`, not committed yet). In short: experts per band of noise are known in image and video diffusion (eDiff-I,
Decouple-Then-Merge, the SDXL refiner, Wan 2.2); no published pose prior uses them (the closest, B2A-HDM, splits the
range of a text-to-motion model in equal halves); no work evaluates such experts on an inverse problem such as
completion.

## What it does not show

- **Seen after the fact.** All cascade test rows were run outside a rule, with the test order known for the one-expert
  row. Seven rows and a known test order make the Kendall check of S mild data snooping.
- **One seed** of the base and of every expert.
- **Settings of s10.** The inpainting points t91r5 and t14 were tuned for s10 and not re-tuned for any composite; the
  cascade changes APD differently on the two splits, so a point comparison mixes gain and diversity.
- **No mechanism.** Why the test gains and validation does not is not explained: not distance to the training poses
  (step 0a), not regularization (the expert fits the training poses more closely).
- **One expert on the test generation** was not run (its composite was not on workstation1).
- **Memorization is not ruled out.** The expert fits the training poses more closely and the validation poses
  slightly worse (section 2). The review above notes that this is the known signature of memorization at low noise
  (Bonnaire et al., NeurIPS 2025). Checked on 2026-12-11 (section "check on 3DPW"): the completions do not land
  closer to the training poses; the overfit shows in the denoising loss, not as copying.
- **3DPW: one setting, one data source.** Every RSGM row ran at t14, chosen for s10 on validation; the other rows at
  their own settings. 3DPW is SMPL fitted to video and IMUs, so its poses differ from AMASS in style (stiff ankles,
  abducted shoulders) as well as in content; a second marker-based set (BMLmovi) was left for later.
- **The kNN baseline** uses all 1.86M c10 training poses and the true visible joints; it is a reference, not a prior.
- **The continuum phase (2026-12-16)** has one seed per joint training. ct3 and the three separate experts saw the same
  number of samples, but ct3 had 10k optimizer steps and the experts 10k each. The intervals on the test
  cover the choice of poses, not the training seed or the choice of datasets. Trial 0 was not run on the test, so a
  difference of the studies' training path that only the test sees is not excluded. No row of the phase has a
  completion result on 3DPW.
- **The denoising checks** are one seed of each model and 3000 poses per set; the 3DPW validation split was built by
  the continuum session and only used here as a diagnostic.

## Where things are

- Plan with every rule and the full numbers: [docs/noise_expert_plan.md](../noise_expert_plan.md).
- Experts and composites: `~/data/experiments/noise_expert/` (runs of the experts, composites in `band/`, e.g.
  `band/expert_ft_t0.03`, `band/kx123`); logs there (`control_ft_full.log`, `kx_stage.log`, `kx_test_*.log`,
  `kx_valid_t14.log`, `generation_{valid,test}_kx.log`, `denoising_test.log`).
- Completion caches: `~/data/experiments/completion/cache/<row>_T_<point>` (test) and `cache/valid/<row>_S1_<point>`
  (validation), rows `s10`, `ft_t0.03`, `ftfull_t0.03` (test only on the Mac), `kx12`, `kx123`, `kx123b`, `kx1234`,
  `kxp`.
- Scripts: `explore/noise_expert/{gain_vs_distance,loss_by_log_t,band_loss,front_gap}.py`; V4 and its calibration
  `{valid_labels,valid_calibration,v4_valid}.py`, the grid `scripts/expert_grid.py`; 3DPW
  `{fresh_3dpw,energy_score,knn_completion,transfer_dsm,transfer_landing}.py`.
- 3DPW: poses `~/data/AMASS_rotations_3dpw` (test) and `~/data/AMASS_rotations_3dpw_valid` (validation, built by the
  continuum session); completion cache `~/data/experiments/completion/cache_3dpw/<row>`; run logs on workstation2
  (`~/data/experiments/noise_expert/3dpw_{rsgm,refs}.log`); the Mac logs of the analyses
  `~/data/experiments/noise_expert/transfer_{summary,detail,energy,dsm,landing,knn}.log`.
- V4 caches: `~/data/experiments/completion/cache/valid/<row>_V4_<setting>`.
- Continuum phase: `scripts/continuum_experts.py summary` (ct1, ct16, pc3, ct3), `scripts/posthoc_continuum.py summary`
  and `gate` (the 16 rows, J, the gate), `explore/noise_expert/posthoc_tables.py` (differences per number, the test
  table, its intervals, V4 per dataset and the check of the procedure). Trained runs on workstation1 in
  `~/data/experiments/noise_expert/continuum/`. The 16 rows in
  `~/data/experiments/noise_expert/posthoc/`: `results/`, `eval/`, `test.json` and the per-pose test
  metrics (`eval/completion/posthoc_pc_c18_l0.5_t14/*_metrics.pt`) also on the Mac, `models/` and the test completions
  on workstation1 only. Logs `continuum_ws1.log`,
  `posthoc_ws2.log`, `ct3_ws1.log`, `ct3_l0.5_ws1.log` and `posthoc_gate.log`. The evaluation chain of the 16 rows was
  started twice and the second start overwrote its logs; the stored numbers agree with the per-pose metrics.
- Slides: `docs/slides/noise_cascade_slides.py` and `noise_cascade_figs.py` in the main checkout on `dev` (three
  slides: completion, fronts and per occlusion, generation).
