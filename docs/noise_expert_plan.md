# A second network for small noise (an expert below t_s) (plan)

Status: implemented and tested, 2026-12-02; nothing trained yet. Branch `experimental/noise-expert`.

**Decision on validation (2026-12-03, written before any test run).**

- **Stage 1 passed the rule.** At t91: mean −1.51 mm, best of 10 −0.74 mm. At t14: mean −0.63 mm.
- **The gain is a shift along the front.** The composite lowers the APD at t91 from 6.43 to 6.26 cm. s10 itself,
  at the same APD with stronger guidance (trial 9: g 0.0599, r 5), reaches 86.16 / 47.64 / 6.25. The composite
  reaches 86.82 / 47.83 / 6.26, which is 0.66 mm worse.
- **The line stops at stage 1;** stage 2 is not run.
- **The test is for the report only.** It runs once: the composite at t91r5 and t14, and s10 at t91r5. Whatever it
  shows, it does not reopen the line.

**Reopened on the user's decision (2026-12-06), after the test** (t14: −4.69 mm mean, −2.85 mm best of 10). Next
idea: k experts on overlapping bands of noise, blended. Denoising (40 mm, test: equal) and generation (valid: equal)
showed nothing, and the selection put the gain at t < 0.03, so more experts would split the low band. Before that,
step 0 answers two questions. Its rules are written before any of its runs.

- **0a. Can a part of the validation see the test gain?** Validation and test are equally far from the c10 training
  poses (median RMS angle of the whole pose: 10.6° and 9.8°; coverage.log), so "test is out of domain" is not a
  distance to the training set at the level of the pose. On the cached rows (stage 1 on valid, 1000 poses; the T rows
  on test, 5000), the paired gain per pose (ft − s10, the mean over 10 hypotheses, t14 and t91r5) is set against the
  distance of the hidden part to its nearest c10 training pose. If on the test the gain in the farthest quarter is at
  least twice the overall gain, the farthest quarter of the valid poses (per occlusion) becomes the out-of-domain
  validation of the next plan. Otherwise distance is dropped as the proxy, and the next plan needs another one.
- **0b. Is it the band or just more steps?** Control `ft_full`: the fine-tuning of (c) on all t (the same 10k steps,
  lr 5e-4, start from s10; only `loss_t_max` differs). It enters the composite as the expert at t_s = 0.03, so it
  differs from ft t0.03 only in the training range of the network below 0.03. Valid, 1000 poses, t91r5 and t14,
  `--together`. The control repeats the gain if its mean at t91r5 beats s10 by at least half of what ft t0.03 gains
  (−1.51 mm). Then the band is not the cause, and k experts are not pursued.

**Step 0 results (2026-12-06).**

- **0b passes: the band, not the steps.** The control at t91r5: 87.86 / 48.25 / 6.40 against s10 88.33 / 48.57 /
  6.43 (workstation1; s10 reproduces the workstation2 row exactly), −0.47 mm, below half of ft's −1.51. At t14:
  82.23 against 82.39, −0.16 (ft −0.63).
- **0a fails its rule.** On the test the gain grows little with distance: the far quarter gains 1.2 times the
  average (t91r5 −4.43 against −3.65 mm, t14 −5.60 against −4.68); even the nearest quarter gains −2.7 / −3.1 mm.
  So by the rule distance is dropped as the proxy.
- **Seen after the rule, not part of it.** On validation the gain sits in the far quarter: t91r5 −3.52 [−4.11,
  −2.93] mm, t14 −4.05 [−5.14, −2.96]. The nearest quarter shows none at t91r5 (−0.17) and a loss at t14 (+1.65
  [+0.88, +2.42]). The far quarter of validation shows a gain of the test's size. Whether to use it as the
  validation of the next plan is a new decision. It was found by looking at ft's gain, so it cannot judge ft itself.
  Script: `explore/noise_expert/gain_vs_distance.py`.

**The loss on a log grid of t (2026-12-06; validation and training poses, no test;
`explore/noise_expert/loss_by_log_t.py`).**

- **Where the gap peaks.** The gap of s10 between validation and training poses peaks at t ≈ 0.016-0.04 (+11.9). It
  falls on both sides, about symmetrically in log t: +3.2 at t 0.002, +2.5 at t 0.15. The structure spans about one
  decade, [0.005, 0.05].
- **ft fits more, not less.** It fits the training poses much better than s10 (down to −2.75 at t ≈ 0.013) and the
  validation poses a little worse at every t below 0.1 (+0.3 to +0.8). So ft memorizes more, and completion still
  gains; with dNN this goes against the idea that the gain is regularization.
- **ft's draws are spent mostly elsewhere.** It drew t uniform on [0.002, 0.15]: two thirds of the draws above 0.05,
  3% below 0.006.

## k experts on log-spaced bands (plan, 2026-12-06, agreed with the user; written before any of its runs)

**Experts.** Fine-tuned as ft: from s10, 10k steps, lr 5e-4, seed 10, about 1 minute each. Half-decade bands with
an overlap of ×1.5 on each side:

| expert | trained on t | used on t (hard switch) |
|---|---|---|
| E1 | [0.002, 0.009] | below 0.006 |
| E2 | [0.004, 0.03] | [0.006, 0.02) |
| E3 | [0.013, 0.09] | [0.02, 0.06) |
| E4 | [0.04, 0.3] | [0.06, 0.2) |
| P | [0.002, 0.15], dropout 0.3 | below 0.03 (the user's t-dependent dropout; the loss grid predicts no gain) |

**Composites** (s10 above the last expert):

1. E1, E2, up to 0.02.
2. E1, E2, E3, up to 0.06.
3. As 2, blended: across each edge e the weight moves linearly in log t over [e/1.5, e·1.5].
4. E1 to E4, up to 0.2.
5. P, up to 0.03.

The blend $w(t)\,s_i + (1-w(t))\,s_j$ is an estimate of the same score at t, so the sampler, the likelihood and the
divergence stay valid.

**Selection** (a grid of 5 settings, announced): inpainting t91r5 on the 1000 validation poses, `--together --batch
250`, against ft t0.03 (in the cache).

- Metric: the mean on the far quarter of the validation (by the distance of the hidden part, per occlusion; as in
  0a). The quarter was found by looking at ft's gain. So it compares new composites with ft, and it does not judge ft
  against s10.
- A composite beats ft t0.03 if its far-quarter mean is better by more than 1 mm, its APD is at least 5.0 cm, and its
  mean on all 1000 poses is not worse by more than 1 mm. The best such composite is chosen.
- Check: the chosen one at t14 (it gives no second chance). Then the test, once: t91r5 and t14.
- If none beats ft, the k experts are closed as negative.

**Result (2026-12-06; validation, 1000 poses, t91r5, workstation1; far quarter as in 0a).** None passes: the k
experts are closed as negative.

| composite | mean, all | mean, far quarter | all − ft | far − ft [95%] | APD |
|---|---|---|---|---|---|
| s10 | 88.33 | 130.29 | +1.51 | +3.52 [+2.93, +4.11] | 6.43 |
| ft t0.03 | 86.82 | 126.77 | 0 | 0 | 6.26 |
| 1. E1, E2 | 87.82 | 128.15 | +1.00 | +1.38 [+0.83, +1.93] | 6.39 |
| 2. E1, E2, E3 | 87.75 | 126.22 | +0.93 | −0.55 [−1.23, +0.13] | 6.40 |
| 3. as 2, blended | 87.67 | 126.18 | +0.85 | −0.58 [−1.26, +0.09] | 6.40 |
| 4. E1 to E4 | 87.94 | 126.40 | +1.12 | −0.37 [−1.11, +0.38] | 6.44 |
| 5. P (dropout 0.3) | 88.60 | 130.94 | +1.78 | +4.17 [+3.62, +4.73] | 6.47 |

- **Narrow bands lose the gain on all poses.** Every k-expert composite is 0.85-1.12 mm worse than ft on all 1000
  poses. On the far quarter, E3 (0.02-0.06) brings 1.9 mm (composite 1 against 2). The best composites only match
  ft there, within the 1 mm band.
- **The blend changes nothing** (−0.08 mm against the hard switch).
- **Dropout removes the gain.** P is worse than s10 on all poses (+0.27 mm) and on the far quarter (+0.65 mm). With
  the loss grid (ft fits the training poses more closely than s10), regularization at small noise is the wrong
  direction.
- **Seen after the rule, not part of it.** The k-expert composites keep s10's APD (6.40 against ft's 6.26). On s10's
  front, 0.14 cm of APD costs about 0.4 mm, so at equal APD composites 2-3 would be about level with ft, not better.

**The composites on the test, outside the rule (the user's decision, 2026-12-06).** Validation and test disagree on
this line (ft: −1.5 mm on validation, −3.7 to −4.7 on test). The user chose to run the composites on the test as an
investigation of that disagreement, not as a selection.

- Runs: composites 1-5 and ft_full at t91r5, 5000 test poses, `--together --batch 250`, the same as the s10 and ft
  T rows.
- Whatever these rows show, they are test numbers seen after the fact. A composite that looks best on them is not a
  chosen model. Adopting it needs a validation that agrees with the test.

**Result on the test (2026-12-07; 5000 poses, t91r5, paired, 95% intervals; workstation2):**

| row | mean | best of 10 | APD | mean − s10 | mean − ft | best of 10 − ft |
|---|---|---|---|---|---|---|
| s10 | 87.76 | 47.60 | 6.54 | 0 | +3.65 [+3.56, +3.74] | +1.93 [+1.82, +2.04] |
| ft t0.03 | 84.10 | 45.67 | 6.27 | −3.65 [−3.74, −3.56] | 0 | 0 |
| ft_full t0.03 | 86.73 | 47.02 | 6.47 | −1.03 [−1.08, −0.97] | +2.63 [+2.55, +2.70] | +1.35 [+1.26, +1.44] |
| 1. E1, E2 | 83.11 | 44.10 | 6.37 | −4.65 [−4.77, −4.53] | −1.00 [−1.09, −0.90] | −1.57 [−1.68, −1.45] |
| 2. E1, E2, E3 | 82.06 | 43.63 | 6.33 | −5.69 [−5.85, −5.53] | −2.04 [−2.15, −1.93] | −2.04 [−2.17, −1.91] |
| 3. as 2, blended | 82.09 | 43.66 | 6.33 | −5.66 [−5.82, −5.50] | −2.01 [−2.12, −1.90] | −2.01 [−2.14, −1.88] |
| 4. E1 to E4 | 82.15 | 43.59 | 6.38 | −5.61 [−5.77, −5.44] | −1.95 [−2.07, −1.84] | −2.08 [−2.22, −1.94] |
| 5. P (dropout 0.3) | 87.16 | 47.18 | 6.51 | −0.59 [−0.68, −0.51] | +3.06 [+2.97, +3.15] | +1.51 [+1.41, +1.62] |

- **On the test the cascade beats the single expert.** Composite 2 is 2.0 mm better than ft in mean and in best of
  10, at a higher APD (6.33 against 6.27 cm), and 5.7 mm better than s10. On validation the order was reversed (+0.93
  mm against ft on all poses; −0.55 on the far quarter, the right sign).
- **The pattern holds on the test:**
  - E3 (0.02-0.06) adds 1.0 mm (1 → 2);
  - E4 and the blend add nothing;
  - the control gains a third of ft's gain (−1.0 against −3.65), so the band, not the steps, is confirmed on the test;
  - dropout removes most of the gain.
- **Validation ranks this line wrongly** (ft above the cascade). These are test numbers seen after the fact, so
  composite 2 is not a chosen model. Adopting it needs a validation that agrees with the test.

**Composite 2 at t14 on the test (2026-12-07; 5000 poses, `--together --batch 250`, workstation2; paired over
poses, 95% intervals; MPVPE in mm, APD in cm):**

| row | left_leg | legs | arms | trunk | mean | best of 10 | APD |
|---|---|---|---|---|---|---|---|
| s10 | 80.09 | 100.50 | 103.90 | 42.29 | 81.70 | 47.89 | 5.50 |
| ft t0.03 | 73.48 | 93.62 | 101.62 | 39.33 | 77.01 | 45.04 | 5.24 |
| 2. E1, E2, E3 | 68.98 | 89.06 | 101.42 | 38.20 | 74.41 | 41.89 | 5.46 |

- Against ft: mean −2.60 [−2.85, −2.35], best of 10 −3.15 [−3.38, −2.91], at a higher APD (5.46 against 5.24 cm).
- Against s10: mean −7.28 [−7.60, −6.96], best of 10 −6.00 [−6.29, −5.70], at about the same APD.
- The gain is larger than at t91r5 (−2.0 against ft) and appears in all four occlusions, least in arms.
- These are test numbers seen after the fact, as above; the t14 point itself was chosen for s10, not re-tuned.

**Composite 2 at t14 on validation (2026-12-07; 1000 poses, `--together --batch 250`, workstation2, 21 min;
paired, 95% bootstrap intervals; `noise_expert/kx_valid_t14.log`, row `cache/valid/kx123_S1_t14`).** Run after
the test, to fill the validation cell.

| row | left_leg | legs | arms | trunk | mean | best of 10 | APD |
|---|---|---|---|---|---|---|---|
| s10 | 80.53 | 100.95 | 104.00 | 44.08 | 82.39 | 48.61 | 5.37 |
| ft t0.03 | 79.41 | 100.47 | 104.05 | 43.11 | 81.76 | 48.60 | 5.31 |
| 2. E1, E2, E3 | 83.85 | 103.29 | 105.37 | 44.42 | 84.23 | 49.17 | 5.72 |

- Against s10: mean +1.84 [+1.05, +2.65], best of 10 +0.56 [−0.14, +1.28], at a higher APD (5.72 against 5.37 cm).
  On s10's validation front 0.35 cm of APD is worth about 1 mm, so at equal APD the composite is still worse.
- Against ft: mean +2.47 [+1.89, +3.06], best of 10 +0.57 [−0.03, +1.15].
- The legs lose most (+3.3 and +2.3 mm against s10), where the test gains most (−11.1 and −11.4 mm).
- At t14 validation and test disagree in sign: +1.84 against −7.28 mm against s10. This is the strongest case of
  the valid/test gap on this line.

**Generation (2026-12-07; reported, decides nothing).** Validation: Heun 25 steps, 8601 samples, `--quick`, on the
Mac (`noise_expert/generation_valid_kx.log`). Test: the protocol of the main table, 54200 samples, own sampler 100
steps (`--like own`), log-likelihood on 15000 test poses, workstation1 (`noise_expert/generation_test_kx.log`; ft
t0.03 was not on workstation1 and is missing there). W, recall and precision in deg per joint, APD in cm.

| split | row | FID | FID own | APD | dNN | W | recall | precision | log-lik. |
|---|---|---|---|---|---|---|---|---|---|
| valid | s10 | 0.0327 | 0.0097 | 16.04 | 0.0822 | 15.24 | 11.98 | 12.99 | - |
| valid | ft t0.03 | 0.0326 | 0.0089 | 15.76 | 0.0810 | 15.22 | 11.94 | 12.73 | - |
| valid | 2. E1, E2, E3 | 0.0326 | 0.0089 | 15.76 | 0.0803 | 15.21 | 11.91 | 12.73 | - |
| test | s10 | 0.0121 | 0.0086 | 14.92 | 0.0734 | 16.34 | 11.57 | 12.47 | 144.53 |
| test | 2. E1, E2, E3 | 0.0121 | 0.0087 | 14.94 | 0.0720 | 16.33 | 11.51 | 12.49 | 146.75 |

- **Sampling quality does not change.** The s10 test row reproduces the main table exactly. The cascade differs from
  it by at most 0.06 deg in W, recall and precision, and not at all in FID.
- **Likelihood rises.** The test log-likelihood is 2.2 higher with the cascade. The density is shaped at small t,
  where the experts act. This is one run without an interval.

**Validation metric: the gap to s10's front (written 2026-12-07, before it was computed for any row; agreed with
the user).** On validation the composites move along s10's own front: one expert gains 1.5 mm in mean by losing
0.17 cm of APD, about what s10's settings give for that APD. Mean alone rewards such moves. This metric measures
what a model gains *beyond* moving along the front of the base.

- **Reference fronts.** All trials of the Optuna studies `rsgm_inpaint_mean_apd_rdw_b0` and `..._wide`: s10, the
  same 1000 validation poses, the same inpainting sampler as the rows. `..._tc` is a different sampler (resampling
  only above t_c) and is left out. F is the front of (mean ↓, APD ↑) and G the front of (best of 10 ↓, APD ↑). Both
  are linear in APD between front points and constant below the lowest APD of the front: there s10 has no setting
  that does better.
- **Anchor.** a0 is the APD of the s10 trial whose settings the row uses: t91 is trial 91 of the first study
  (88.47 / 6.442), and t14 is trial 14 of `..._wide` (82.41 / 5.374). Δm, Δb and Δa are the paired differences of
  the row against the s10 cache row at the same point (mean, best of 10, APD). Then:
  $\text{gap}_m = \Delta m - [F(a_0 + \Delta a) - F(a_0)]$, $\text{gap}_b = \Delta b - [G(a_0 + \Delta a) - G(a_0)]$,
  score $S = (\text{gap}_m + \text{gap}_b)/2$ in mm. Negative is better than s10 can reach by changing its settings.
- **Interval.** A 95% paired bootstrap over poses: Δm, Δb and Δa are recomputed per resample, and the fronts stay
  fixed.
- **Use.** A lower S ranks higher. "Better than s10" means the upper end of the interval is below 0. A row whose
  a0 + Δa falls between front points more than 0.25 cm apart is flagged "sparse front".
- **Check, after this was written.** The check is Kendall τ between S on validation and the test mean, and the test
  best of 10. It uses the rows that have both: s10, ft, kx12, kx123, kx123b, kx1234 and kxp at t91r5 (ft_full has
  no per-pose validation row on the Mac). The comparison is with τ of the raw validation mean. It informs and is not
  a gate. Its known weakness: kxp. Seven rows and a known test order are mild data snooping, accepted by the user.
  After the check, S is the validation metric of this line.

**The check (2026-12-07; `explore/noise_expert/front_gap.py`; validation, 1000 poses, t91r5; mm, cm).** The
test-front gap is a rough check, not part of the rule. It compares with a test front of s10 made from the 12
trials of `rsgm_inpaint_testfit_rdw_b0` (2000 test poses) and the s10 test rows at t91r5 and t14 (5000 poses).

| row | Δ mean | Δ best10 | Δ APD | gap mean | gap best10 | S [95%] | test mean | test gap to s10's test front |
|---|---|---|---|---|---|---|---|---|
| s10 | 0 | 0 | 0 | 0 | 0 | 0 | 87.76 | 0 |
| ft t0.03 | −1.51 | −0.75 | −0.165 | +0.52 | +0.09 | +0.30 [+0.04, +0.58] | 84.10 | −1.40 |
| 1. E1, E2 | −0.51 | −0.53 | −0.039 | −0.21 | −0.41 | −0.31 [−0.65, +0.08] | 83.11 | −3.23 |
| 2. E1, E2, E3 | −0.58 | −0.47 | −0.028 | −0.44 | −0.41 | −0.42 [−0.81, +0.09] | 82.06 | −3.94 |
| 3. as 2, blended | −0.66 | −0.51 | −0.033 | −0.44 | −0.43 | −0.43 [−0.83, +0.08] | 82.09 | −3.91 |
| 4. E1 to E4 | −0.39 | −0.48 | +0.006 | −0.54 | −0.49 | −0.51 [−1.03, −0.04] | 82.15 | −4.27 |
| 5. P (dropout 0.3) | +0.27 | +0.06 | +0.037 | −0.54 | +0.03 | −0.25 [−0.47, −0.03] | 87.16 | −0.35 |

Kendall τ over the 7 rows, at t91r5:

| validation metric | test mean | test best of 10 | test front gap |
|---|---|---|---|
| raw mean | +0.33 | +0.14 | – |
| gap mean only | +0.14 | +0.33 | – |
| S | +0.52 | +0.71 | +0.71 |

- **S ranks the cascades above the single expert, as the test does.** The single expert's validation gain is a
  move along s10's front (S +0.30). The cascades lie below it (−0.31 to −0.51).
- **The test agrees once APD is accounted for.** Against s10's test front, the cascades gain 3.2-4.3 mm and the
  single expert 1.4 mm at t91r5. Most of ft's raw −3.65 mm there is its loss of APD. At t14, kx123 (APD 5.46) is
  6.5 mm below the best s10 setting tuned on test poses (80.96 at APD 5.91).
- **What S gets wrong.** It places ft below s10 (+0.30), while on the test ft is 1.4 mm below s10's front. kxp
  ranks above ft on S, and the two are swapped on the test. S stays small: no more than 0.5 mm on validation
  against 3-4 mm on test, with intervals of about ±0.4 mm. It ranks, but it cannot measure the size of the gain.
- **At t14 the validation front is too short.** Its lowest APD is 5.374 (s10 t14 itself). Rows with less APD are
  compared with s10 t14 alone. ft at t14: S −0.32 [−0.78, +0.12].

**Composite 2 at t14 on validation (2026-12-07; 1000 poses; `noise_expert/kx_valid_t14.log`).** The row is
84.23 / 49.17 / 5.72 (mean / best of 10 / APD), against s10 82.39 / 48.61 / 5.37 and ft 81.76 / 48.60 / 5.31. The
paired differences against s10 are mean +1.84 [+1.00, +2.69] and best of 10 +0.56 [−0.12, +1.29], at an APD
0.35 cm higher. On S: the gap mean is +0.71, the gap best of 10 +0.56, and S +0.63 [−0.14, +1.33]. The row is
flagged "sparse front", but a0 + Δa = 5.727 lies 0.006 cm from the front point 5.721, so the gap is read off the
front itself. Between 5.37 and 5.72 the front is shallow (about 2.9 mm per cm), so the extra APD buys little.
**At t14, S does not agree with the test.** On validation the cascade at t14 raises APD by 0.35 cm and loses
0.7 mm against the front. On the test its APD stays at s10's (5.46 against 5.50) and the mean falls by 7.3 mm.
At t91r5, S and the test agree. The disagreement is one of points and data: the same sampler setting behaves
differently on the two pose sets.

This reopens one item of the deferral of 2026-11-27 ([rsgm_state_and_growth.md](rsgm_state_and_growth.md),
section 5: experts per band of noise), on the user's decision of 2026-12-02. Post-hoc mixtures and products of
separately trained models stay deferred. Here the two networks never mix: each time t has exactly one network.

## Expert grid (plan, 2026-12-07; the grid agreed with the user, the selection rule not)

**Status of the rule (corrected 2026-12-07).** The user agreed to train the grid and to decide how to measure it
while it trains. The rule below is a proposal of the assistant, not agreed; it was mislabelled as agreed in
3530202. Which validation chooses (S on PoseD-Flow's validation, a validation over more held-out AMASS datasets,
or a split of the test) is open. Nothing has been chosen on the grid.

**Question.** Which expert size, dropout and number of log-spaced bands make the best composite with s10, chosen on
validation by the front-gap metric S.

**Grid** (announced; `scripts/expert_grid.py`, configs `g{k}_{i}_{size}_{d}` in `scripts/train_rsgm_posedflow.py`):

- Expert sizes, each fine-tuned from the factorial run of its size (10k steps, lr 5e-4, seed 10, skip connections
  on): 512x2 from fact_RD s10, 512x5 from fact_d5_RD s10, 1024x2 from fact_RDW s10 (= s10).
- Dropout 0 or 0.1.
- k = 2, 3, 5, 7 bands equally spaced in log t on [0.002, 0.06] (`hp.models.band.log_bands`): edges
  $0.002 \cdot 30^{i/k}$ to 2 significant figures, training ranges ×1.5 on each side; s10 above 0.06, hard switches.
- 24 composites, 102 expert trainings; and the seed control: 1024x2, k = 3, both dropouts, seed 11 (6 trainings).
- Workstation1 (shard 0, all 512x5 and the seed control, 55 experts) and workstation2 (shard 1, 53 experts), about
  50 minutes of training and 35 minutes of evaluation each.

**Measured per composite, on validation only:**

- Inpainting at t91r5 (`--like` s10 t14 point with resample 5, guidance 0.0333), the first 500 of the 1000
  validation poses, 4 occlusions, 10 hypotheses; cache `completion/cache/valid_first500/<name>_G_t91r5`.
- S against s10's validation front (section "Validation metric: the gap to s10's front"), paired with s10's first
  500 poses, 95% bootstrap interval. On 500 poses S ranks with a median τ of 0.90 against 1000 poses.
- Log-likelihood of 3000 validation poses (seed-0 draw), Δ against s10 (`noise_expert/grid/loglik`).

**Proposed rule (not agreed):**

1. Gate: Δ log-likelihood against s10 above +1.0 nats per pose. Composites below it are out.
2. Rank those through the gate by S (lower is better).
3. The top 3 are run on all 1000 validation poses at t91r5 and t14. The winner has the lowest S at t91r5 on 1000
   poses; t14 is reported, not used (at t14, S disagreed with the test for composite 2).
4. The seed control sets the noise floor: |S(seed 10) − S(seed 11)| for the two 1024x2 k = 3 composites. Winners
   closer than that are tied; a tie goes to the smaller k, then the smaller expert.
5. The winner is tested once, at t91r5 and t14 (5000 test poses). After that: the upper edge 0.1 and 30k steps,
   on the winner only, then the per-band mixing study (Optuna, announced separately).
6. If no composite passes the gate, or none has S below that of composite 2 (E1, E2, E3) on the same 500 poses,
   the grid is reported as negative and composite 2 stays the reference.

## Validation for the grid (2026-12-08)

**Agreed with the user:** option (a): AMASS's recommended validation datasets (HumanEva, HDM05, SFU, MoSh) with equal
weight per dataset, checked on how it orders the rows whose test results we know. The check is a calibration that
uses the test; the report must say so. Not yet decided: which fits of those datasets (below).

**Literature (two reading passes of the papers and their code, 2026-12-08).** The split is the "recommended" one of
the AMASS repository (notebook `02-AMASS_DNN.ipynb`), not of the AMASS paper; its only stated reason is to keep
marker layouts apart, so validation and test differ by design. DPoser (code), NRDF and Pose-NDF use it; PoseD-Flow
inherits it from DPoser. HuMoR moves HumanEva to the test; VPoser v2 (released) uses a split inside BMLrub; BABEL and
HumanML3D split at random by sequence. None of DPoser, DPoser-X, PoseD-Flow, NRDF, Pose-NDF, GFPose, MOPED or
HuProSO3 states that completion settings were chosen on validation; validation serves training (checkpoint, LR
schedule, early stopping) at most. DPoser's evaluation code defaults to the test split, and its ablations are on
"AMASS with left leg occlusion" (inferred, not stated, to be the test).

**PoseD-Flow's validation file is 87% HDM05 and has no MoSh** (`explore/noise_expert/valid_labels.py`: nearest
SMPL-X frame of the four datasets, median margin to the second dataset 6.3°, 2.6% of poses below 1°). Of the 8601
poses: HDM05 7446, HumanEva 586, SFU 567, MoSh 2. Of the 1000 poses we validate on: HDM05 865, SFU 68, HumanEva 67.

**Calibration on the known rows** (`explore/noise_expert/valid_calibration.py`; 7 rows at t91r5 and 3 at t14; a
pair counts when its test difference has a 95% paired bootstrap interval excluding 0; the set agrees when its point
difference has the same sign):

| set | rows | agree / significant test pairs | Kendall τ (info) |
|---|---|---|---|
| S1 raw: PoseD-Flow validation, 1000 poses | 10 | 36 / 45 | +0.60 |
| S1 macro: same poses, equal weight HumanEva, HDM05, SFU | 10 | 37 / 45 | +0.64 |
| H raw: held-out SMPL-X, 1000 poses incl. WEIZMANN | 7 | 20 / 21 | +0.90 |
| H macro4: held-out SMPL-X, 200 each of the four datasets | 7 | 19 / 21 | +0.81 |

Equal weights alone fix the sign of kx123 at t14 against s10 (+1.84 → −1.31 mm; test −7.28) but still put ft_t0.03
level with the cascades (test: the cascades 2.0-2.6 mm ahead). The set with MoSh agrees on 19-20 of 21 pairs; MoSh
and SFU are where the cascades gain most (held-out: −8.8 and −6.5 mm for kx123).

**Decided (user, 2026-12-08): the SMPL+H fits.** V4 (`explore/noise_expert/v4_valid.py`,
`~/data/AMASS_rotations_v4`): 250 poses each of HumanEva, HDM05 and SFU from PoseD-Flow's validation file (by the
labels above) and of MoSh from AMASS's SMPL+H G release (downloaded by the user, `~/data/amass_smplh/MPI_mosh`, 30 Hz,
the middle 80% of each sequence), seed 0, equal weight. Median angle to the nearest training pose (c10): HumanEva
11.6°, HDM05 10.3°, SFU 10.7°, MoSh 11.5°.

**V4 calibration (2026-12-08; ws2, `noise_expert/v4_valid.log`, cache `valid/<row>_V4_<setting>`).** V4 agrees with
the test on 43 of 45 significant pairs (τ +0.91, information only), against 36-37 for PoseD-Flow's validation. The
two misses are near-ties: kxp against s10 at t91r5 (test 0.59 mm, V4 0.06) and kx123 against kx123b (test 0.03, V4
0.04). Paired Δ mean against s10 at the same setting (mm):

| row | test | HumanEva | HDM05 | SFU | MoSh | V4 |
|---|---|---|---|---|---|---|
| ft_t0.03 t91r5 | −3.65 | −1.41 | −1.55 | −3.40 | −5.01 | −2.84 |
| kx12 t91r5 | −4.65 | −1.73 | −0.42 | −3.86 | −7.06 | −3.27 |
| kx123 t91r5 | −5.69 | −1.36 | −0.77 | −4.82 | −8.41 | −3.84 |
| kx123b t91r5 | −5.66 | −1.45 | −0.82 | −4.84 | −8.39 | −3.88 |
| kx1234 t91r5 | −5.61 | −1.10 | −0.68 | −4.82 | −8.06 | −3.66 |
| kxp t91r5 | −0.59 | −0.60 | +0.00 | +0.34 | +0.51 | +0.06 |
| ft_t0.03 t14 | −4.68 | −0.44 | −1.07 | −3.47 | −6.43 | −2.85 |
| kx123 t14 | −7.28 | +0.43 | +2.66 | −5.78 | −10.51 | −3.30 |

HDM05 alone makes the cascade at t14 look worse than s10 (+2.66 mm), which is what PoseD-Flow's validation (87%
HDM05) reported; MoSh and SFU carry the gain the test shows. V4 sees about 60-70% of the test's differences.

**V4 is frozen** as the validation for the grid and the steps after it (dataset weights equal, set as built). The
test was used once, for this calibration of 10 rows; the report says so.

## Grid on V4 and rule B (plan, 2026-12-08, agreed with the user: all points, and s10's front on V4)

**Runs** (`scripts/expert_grid.py v4`, `front`; written before any of them):

- All 26 composites (d0 and d01, with the seed-11 controls) on the 1000 V4 poses at t91r5 and t14; cache
  `valid/<name>_V4_<setting>`. d0 is measured too: its exclusion rested on PoseD-Flow's validation only.
- s10 on V4 at the 15 points of its validation front with APD 5.3-7.0 cm (`config/noise_expert/v4_front.json`, two
  of them are t14 and t91r5, already run); s10's V4 front for mean and best of 10 is built from these.
- Cost (minutes per occlusion on 1000 poses: t91r5 3.2, t14 9.5): grid 26 × (13 + 38) min ≈ 22 GPU-hours, front
  ≈ 2.7 GPU-hours; on one GPU of each workstation about 12 hours, t91r5 first.

**Where rule B comes from.** On V4 the APD of a row matters as much as its mean: near t91r5 s10's front falls about
22 mm per cm of APD, so 0.1 cm of APD is worth about 2 mm, as large as the differences inside the grid, and a
composite that only narrows its hypotheses would win on the mean. Two ways to account for it were weighed with the
user on 2026-12-08: (A) rank by (Δ mean + Δ best of 10) / 2 against s10 and drop rows with Δ APD below −0.2 cm (cheap,
but the threshold is arbitrary); (B) keep the front-gap S of section "Validation metric: the gap to s10's front",
which compares a row with s10's own front at the row's APD, but measure that front on V4 instead of carrying it over
from PoseD-Flow's validation. B was chosen. It is the earlier rule with the validation and the front replaced: the
old rule ranked by S on PoseD-Flow's validation behind a log-likelihood gate, both of which V4 replaces.

**Rule B** (the rule of the grid, agreed in its form; whether it works is checked first, below):

1. S on V4: the mean of the gaps of mean and of best of 10 to s10's V4 front at the row's APD, against s10 at the
   same setting (as `explore/noise_expert/front_gap.py`, with the V4 front and V4 anchor).
2. The check before the ranking: S on V4 of the 8 known rows against the test's (Δ mean + Δ best of 10) / 2
   (`summary-v4`). If S on V4 orders them as the test does (the cascades ahead of ft_t0.03, kxp level with s10),
   rule B ranks the grid; if not, we discuss before anything is chosen.
3. The winner has the lowest S at t14; t91r5 is reported. The seed control sets the noise floor (|S(s10) − S(s11)|
   of g3_1024x2 at the same setting); closer than that is a tie, which goes to the smaller k, then the smaller expert.
4. The winner must be below kx123's S on V4 at t14 by more than the noise floor; otherwise kx123 stays.
5. Log-likelihood (PoseD-Flow's validation) is reported, not used.

**Result of the grid on V4 (2026-12-09; validation, 1000 V4 poses; `summary-v4`).**

- **The check of item 2 passes.** S on V4 puts the cascades ahead of ft_t0.03 (−2.90 to −3.47 against −2.27 at
  t91r5) and kxp level with s10 (−0.02 [−0.22, +0.17]). Kendall τ against the test on the 8 rows is +0.64 (the swaps
  are among kx123, kx123b and kx1234, which the test also barely separates); of the 14 pairs the test separates, V4
  orders 13 the same way.
- **At t14 s10's V4 front is flat** (t14 is its leftmost point), so S there is close to the raw
  (Δ mean + Δ best of 10) / 2; at t91r5 the front is steep and the APD counts fully.
- **Rule B keeps kx123.** Noise floor at t14: |S(s10) − S(s11)| of g3_1024x2_d01 = 0.087 (at t91r5: 0.011). The
  lowest S at t14 is g3_1024x2_d01_s11, −3.432 against kx123's −3.357: 0.075 lower, under the floor (paired 95%
  interval of the gap [−0.24, +0.09]). g3_1024x2_d01_s10, the grid's near copy of kx123, is +0.012 [−0.03, +0.06].
- **What the grid shows** (S on V4 at t14): 1024x2 d01 −3.29 to −3.43; 512x2 and 512x5 d01 −2.61 to −2.89; d0
  worse than s10 at every size (+1.3 to +4.0). Dropout 0.1 is needed, the 1024x2 experts fine-tuned from s10 beat the
  smaller ones by about 0.5 mm (size and initialization are confounded), and k = 2 to 7 differ by 0.1-0.15.

## After the grid (plan, 2026-12-09, agreed with the user; written before any of its runs)

**1. The test checks V4's ranking (not a selection).** Five grid composites on the 5000 test poses at t14
(`expert_grid.py test`, `--together --batch 250`, as the kx123 test row): V4 ranks 1-3 at t14
(g3_1024x2_d01_s11, g7_1024x2_d01_s10, g3_1024x2_d01_s10) and two drawn with seed 0 from ranks 4-10 (ranks 8 and 9:
g5_512x5_d01_s10, g3_512x2_d01_s10). With s10, ft_t0.03 and kx123, already on the test at t14, that makes 8 rows.

- Reported (`summary-v4`): V4 S against the test's (Δ mean + Δ best of 10) / 2, Kendall τ, and how many of the
  pairs the test separates (95%) V4 orders the same way.
- Expected before the run: the 1024x2 rows ahead of the 512 rows on the test (V4 gap about 0.5 mm); inside the top
  three V4 claims nothing (gaps under the noise floor).
- These test numbers choose nothing: kx123 stays whatever they show. If V4 orders wrongly a pair that the test
  separates, we discuss V4 before it is used again.
- Each row is run once. Cost: about 44 min per occlusion, 3 h per row; workstation2, two GPUs, about 9 h.

**2. Width and depth of the experts** (three composites, each one setting, not a search). The grid's best setting
(k = 3, dropout 0.1, 10k steps at lr 5e-4) with experts fine-tuned from the existing 2048-wide factorial runs:
`fact_RDW_w2048` s10 (2048 × 2 blocks) and `fact_b3_RDW` s10 (2048 × 3 blocks), s10 above 0.06 as before. Against
g3_1024x2_d01 this changes the width, then the depth at width 2048.

**3. The upper edge 0.1.** kx123 with E3 used on [0.02, 0.1) instead of [0.02, 0.06): a new E3 (`kx_e3w`, trained on
[0.013, 0.15], the ×1.5 overlap), E1 and E2 of kx123. kx1234 (an E4 up to 0.2) gained nothing on V4 (−3.36 against
−3.44 at t91r5) nor on the test, so a gain here is not expected; the run closes the question.

**Rule for 2 and 3** (rule B, items 3-4): S on V4 at t14 against kx123, with the noise floor 0.087; t91r5 reported.
A composite below kx123 by more than the floor becomes the candidate and gets its own test once (t14 and t91r5);
otherwise kx123 stays. Cost: 7 experts (minutes each), then V4 at t91r5 and t14, about 1 h per composite on a free
GPU; one GPU of workstation1, which has kx123's E1 and E2 (the two 2048 bases are copied there from workstation2).

**Result of 2 and 3 (2026-12-09; validation, V4, t14; S minus kx123's S, paired 95%).** kx123 stays: g3_2048x2
−0.043 [−0.60, +0.50], kx123w (edge 0.1) −0.035 [−0.17, +0.10], g3_2048x3 +0.539 [−0.05, +1.15]. g3_2048x2 has a lower
mean (−1.00 mm) with a higher best of 10 (+0.92 mm) and a lower APD (−0.39 cm).

**Result of 1 (2026-12-10; test, 5000 poses, t14).** Of the 21 pairs of the 7 rows without s10, all separated by the
test, V4 orders 19 the same way, and all 14 pairs whose V4 gap is above the floor 0.087. Both misses are inside the
top four: kx123 against g3_1024x2_s10 (test 0.04 mm) and g7_1024x2 against g3_1024x2_s10 (test 0.20 mm). The 1024x2
rows are 1.6-2.9 mm ahead of the 512 rows, as expected. A tie on V4 is not a tie on the test: g5_512x5 and g3_512x2
differ by 0.004 mm on V4 and by 0.89 mm [0.70, 1.08] on the test. Agreed with the user (2026-12-10): V4 decides
clear gaps (about 0.5 mm or more in S); closer rows count as not distinguishable.

**4. g3_2048x2 on the test at t14, outside the rule (user, 2026-12-10; written before the run).** Rule B gave it no
test. The run asks one thing: is width worth more work, given that V4's interval is ±0.5 mm and V4's best of 10 has
missed a test gap before (512x2 against 1024x2). It chooses nothing: the leader stays whatever it shows, and the
report says that this row was not selected on validation. Run once.

**Result of 4 (2026-12-10; test, 5000 poses, t14).** g3_2048x2: mean 76.07, best of 10 44.27 mm, APD 5.23 cm. Against
kx123 (74.41 / 41.89 / 5.46) it is worse by 2.02 mm [1.78, 2.25] in (Δ mean + Δ best of 10) / 2: mean +1.66
[+1.39, +1.91], best of 10 +2.38 [+2.14, +2.63]. V4 had them level (−0.04) and its mean had the opposite sign
(−1.00 [−1.60, −0.41]). Width 2048 is not continued (one seed).

**5. kx123w (upper edge 0.1) on the test at t91r5, outside the rule (user, 2026-12-10; written before the run).** V4
has it level with kx123 (+0.03 [−0.08, +0.13] at t91r5), so rule B gave it no test. The run fills the missing cell
between the edges 0.06 (kx123) and 0.2 (kx1234, level with kx123 on the test). Expected: level. It chooses nothing;
in particular it must not enter a later choice of the edges, which would be made on validation only. Run once.

**Result of 5 (2026-12-10; test, 5000 poses, t91r5; seen after the rule of the edges was pushed).** kx123w: 82.15 /
43.64 / 6.35 (mean / best of 10 / APD). Against kx123 (0.06): (Δ mean + Δ best of 10) / 2 = +0.05 [+0.00, +0.09] mm,
mean +0.09 [+0.04, +0.13], best of 10 +0.01 [−0.06, +0.06]. The upper edge on the test, same measure against kx123:
0.02 (kx12) +0.76, 0.06 (kx123) 0, 0.1 (kx123w) +0.05, 0.2 (kx1234) +0.02. Above 0.06 the experts add nothing.

## The edges of kx123 (plan, 2026-12-10, agreed with the user; written before any of its runs)

**Question.** Do the positions of the three edges matter? Step 1 moves them without training.

**Step 1: a grid of 6 settings on V4** (`expert_grid.py edges`; validation, 1000 poses, t91r5). kx123 with one edge
moved at a time to the ends of what its experts were trained for, the other two as they are:

| edge | kx123 | lower | higher | sampler steps below the edge (kx123 / lower / higher) |
|---|---|---|---|---|
| t1 | 0.006 | 0.004 | 0.009 | 2 / 1 / 3 |
| t2 | 0.02 | 0.013 | 0.03 | 7 / 5 / 11 |
| t3 | 0.06 | 0.04 | 0.09 | 23 / 15 / 35 |

The last column counts the 400 uniform steps of the sampler (t from 1 to 0.0002, each resampled). Moving t1 changes
the network of one step, so little is expected from t1.

**Rule.** S on V4 at t91r5 minus kx123's S, paired bootstrap over poses, with intervals of 99.2% (5% over 6 settings).
A setting is better when its whole interval is below 0.

- None is better: the edges do not matter within these ranges as far as V4 can tell; 0.006 / 0.02 / 0.06 stay and the
  question is closed.
- One or more are better: the one with the lowest S goes to step 2.

**Step 2, only after a better setting.** Experts trained for the new bands (×1.5 on each side, 1024x2, dropout 0.1,
10k steps) with seeds 10 and 11, on V4 at t14 against g3_1024x2_d01 of the same seed. The new edges are taken only if
S is lower with both seeds. No test belongs to this plan.

**What it cannot give.** V4 was itself chosen by its agreement with the test, so edges chosen on it are not chosen on
an independent validation.

**Result of step 1 (2026-12-11; validation, V4, 1000 poses, t91r5; workstation2; `summary-edges`).** No setting is
better: the rule keeps 0.006 / 0.02 / 0.06 and closes the question. S minus kx123's S [99.2%]:

| edge moved | lower | higher |
|---|---|---|
| t1 (0.006) | 0.004: −0.037 [−0.088, +0.016] | 0.009: +0.134 [+0.061, +0.207] |
| t2 (0.02) | 0.013: −0.022 [−0.143, +0.100] | 0.03: +0.134 [+0.013, +0.259] |
| t3 (0.06) | 0.04: +0.013 [−0.100, +0.127] | 0.09: +0.118 [+0.009, +0.231] |

Moving an edge down changes nothing within ±0.04 mm; moving it up costs 0.12-0.13 mm, outside the interval for all
three. So the lower expert is at least as good as the next one at the times where both were trained, and kx123's
edges sit at or just above the best place. Step 2 is not run.

## Check on 3DPW (plan, 2026-12-11, agreed with the user; written before any of its runs)

**Why.** The cascade was found with the AMASS test: the first validation rejected it, the test brought it back, and
V4 was chosen by its agreement with the test. So no number of this line comes from a selection on an independent
validation. This check runs the frozen models once on poses that no part of the line has seen.

**Data.** The body poses of 3DPW's test split (24 sequences, every person and frame with a valid camera pose,
`explore/noise_expert/fresh_3dpw.py`, `~/data/AMASS_rotations_3dpw`), under PoseD-Flow's protocol unchanged: every
10th pose, whole batches of 500, so 3500 poses. SMPL joints 1-21 are those of SMPL+H. Their median angle to the
nearest training pose is 13.3° (quartiles 11.1-15.8°), against 9.7° (7.9-13.1°) for the AMASS test: farther from
training. BMLmovi, the second set proposed, is left for later (user, 2026-12-11).

**Rows** (each once, 4 occlusions, 10 hypotheses, `--together --batch 250`, cache `completion/cache_3dpw`):

- s10, kx123 and g3_1024x2_d01_s11 (the cascade's seed control) at t14, the setting chosen for s10 on validation;
- DPoser full with the authors' settings, and its point t3 (tuned, labelled as such);
- PoseD-Flow, the authors' checkpoint and settings.

**Rule.** kx123 is confirmed on 3DPW if (Δ mean + Δ best of 10) / 2 against s10 has its paired 95% interval
entirely below 0. g3_1024x2_d01_s11 should go the same way (reported). The comparison with DPoser and PoseD-Flow and
the APD are reported and choose nothing. The result goes into the report whatever it is, and no setting is changed
after it.

**Result (2026-12-11; test, 3500 poses, workstation2; `fresh_3dpw.py --summary`).** Not confirmed: kx123 against
s10, (Δ mean + Δ best of 10) / 2 = +20.20 [+19.58, +20.81] mm; g3_1024x2_d01_s11 +21.20 [+20.57, +21.85]. s10
138.54 / 88.26 / 7.65 (mean / best of 10 / APD), kx123 162.38 / 104.82 / 8.95; DPoser (authors' settings) +2.06
[+1.26, +2.88], DPoser t3 +11.46, PoseD-Flow +5.68 against s10. The cascade is not adopted. Diagnostics (denoising
loss per t, where completions land, a retrieval baseline, the energy score) are in the
[report](experiments/2026-12-02_small_noise_expert.md).

## A continuum of experts (plan, 2026-12-11; the idea agreed with the user, the grid and the rule not yet; written before any of its runs)

**Question.** kx123 gives the score network three sets of parameters on three bands of t, and the number of bands
saturated (k = 3, 5 and 7 within 0.06 of S on V4; on the test 7 bands are 0.2 mm worse than 3). Does one network
whose parameters are a smooth function of log t do as well, and on what scale must they vary for the gain? The idea
is the limit of infinitely many experts, as a Gaussian process is the limit of infinitely many basis functions.

**Diagnostics before the plan** (on the Mac, 3000 poses of each set, the same noise for every model; scratch scripts,
to be kept in `explore/noise_expert/` if they go into the report):

- *DSM loss, kx123 − s10, per t.* On training poses −3.7, −5.4, −6.3, −5.9, −5.0, −3.1, −2.0 at t = 0.002 to 0.052
  (8 log-spaced times); on validation poses +0.7, +0.5, +0.3, +1.3, +0.5, +0.7, +0.4. The experts fit the training
  poses closer and held-out poses worse at every t: the gain in completion does not come from a better estimate of
  the score on held-out poses, and it comes with memorisation at small noise. (The training logs of the experts show
  the same: validation loss up from 54.34 to 54.94 while the training loss falls.)
- *Weight space.* Each expert lies 47-56% of |θ_s10| away from s10. The cosine between the offsets θ_E − θ_s10 of
  neighbours is 0.65 (E1-E2 and E2-E3) and 0.32 (E1-E3). The loss along the straight line between neighbouring
  experts is monotone, with no barrier. So the offsets change smoothly with log t, on a scale of about 1 in log t
  (one band); one seed and one order of the data for all three experts may add to that correlation.

**Model** (`hp.models.continuum`, registered as `rsgm_continuum`):

    θ(t) = θ_s10 + e(t) Σ_j w_j(t) A_j,    w_j(t) = softmax_j( −(log t − c_j)² / (2 l²) )

M centres c_j evenly in log t on [0.002, 0.09], offsets A_j of every linear layer, θ_s10 frozen, the envelope e = 1 up
to 0.06 and falling linearly in log t to 0 at 0.09 (from 0.09 on the model is s10). l → 0 gives M hard bands, l → ∞
one offset for all t (one expert), and for fixed l and growing M a continuum, so l replaces k. A batch with one t (the
samplers) runs one network with mixed parameters, at the cost of s10.

**Training** (configs `ct*` of `scripts/train_rsgm_posedflow.py`, run root `noise_expert/continuum`): from s10 with
the offsets at zero, on the times of kx123's three experts (a band with equal probability, then t uniform in it),
dropout 0.1, lr 5e-4, 10k steps of batch 12288: as many samples as the three experts together and as many optimizer
steps as each of them.

**Step 1: a grid of 4 settings**, one training and one V4 row each (seed 10, t14, 1000 poses):

| row | M | l (log t) |
|---|---|---|
| ct1 | 1 | ∞ (one expert on the cascade's times) |
| ct16_l0.25 | 16 | 0.25 (about the spacing of the centres; near 16 hard bands) |
| ct16_l0.5 | 16 | 0.5 |
| ct16_l1.0 | 16 | 1.0 (about the correlation length of kx123's offsets) |

**Step 2** (only if the chosen row has a finite l and is not worse than kx123): ct32 at the chosen l.

**Rule.**

1. The chosen row is the one with the lowest S on V4 at t14 among step 1.
2. Against kx123: better if S − S(kx123) < −0.087 (rule B's floor), worse if > +0.087, level otherwise.
3. If it is level or better, it runs once on the test at t14 (5000 poses); if worse, no test and no step 2.
4. Step 2: |S(ct32) − S(ct16)| ≤ 0.087 means the limit in M is reached at M = 16.
5. Reported whatever they are: S against l (the curve from 16 near-hard bands to one expert), Δ mean, Δ best10 and
   APD against kx123, and the DSM loss on training and validation poses of every row (memorisation).

**Expectations** (written now, not part of the rule): ct16 at l = 0.25-0.5 level with kx123; ct1 worse; if the gain
needs capacity that is local in t (the memorisation above), S rises with l.

**What it cannot show.** One seed per row. The settings of t14 are tuned for s10. The budget matches the cascade's
in samples and optimizer steps, but AdamW's weight decay pulls the offsets towards s10, not the weights towards 0,
and the envelope fades over [0.06, 0.09] instead of switching at 0.06 (moving kx123's upper edge from 0.06 to 0.1
changed nothing on the test). A level result says that sharing parameters across t smoothly does not hurt, not that
the continuum is needed.

**Checks done** (on the Mac): 11 tests in `tests/test_continuum.py` and the model contract; built from kx123's experts
with l = 1e-3 and centres whose midpoints are 0.006 and 0.02, the continuum gives kx123's score below 0.06 (largest
difference 4.6e-4 at scores up to 767, float32); the one-t path (mixed parameters kept per time in eval mode) costs s10 plus 9% in a completion run (20 poses, t14, MPS: 347 s against 317 s; without keeping them 762 s, as resampling repeats each time 15 times); a training step at M = 16
costs 12 times s10's (MPS); a 30-step training runs end to end (the base stays s10, the model loads).

**Result of step 1** (2026-12-12, workstation1 GPU0; V4 at t14, 1000 poses; `scripts/continuum_experts.py summary`;
Δ against kx123, S against s10's V4 front, paired 95% intervals):

| row | l (log t) | Δ mean | Δ best10 | Δ APD | S | S − kx123 [95%] | against kx123 |
|---|---|---|---|---|---|---|---|
| kx123 | (3 hard bands) | 0 | 0 | 0 | −3.357 | 0 | |
| ct16_l0.25 | 0.25 | +0.77 | −0.41 | +0.256 | −3.177 | +0.180 [−0.095, +0.455] | worse |
| ct16_l0.5 | 0.5 | +1.07 | −0.09 | +0.252 | −2.866 | +0.491 [+0.194, +0.786] | worse |
| ct16_l1.0 | 1.0 | +1.16 | +0.09 | +0.244 | −2.731 | +0.626 [+0.291, +0.963] | worse |
| ct1 | ∞ (one offset) | +0.96 | +0.72 | +0.070 | −2.517 | +0.840 [+0.459, +1.225] | worse |

By the rule the chosen row is ct16_l0.25, worse than kx123 by 0.180 (above the floor 0.087, though its interval
holds 0): no step 2 and no test. Every row is better than s10 (S < 0), and S rises steadily with l, from the most local
offsets (near 16 hard bands) to one offset for all t. On V4 the gain needs parameters that differ on short ranges of
log t; sharing them smoothly across t gives part of it back. This fits the diagnostics above: what V4 rewards here is
a closer fit to training-like poses at small noise, and smoothing in t limits it. The continuum rows also have an APD
higher by 0.25 cm than kx123. Read with the 3DPW check, where kx123 is 20 mm worse than s10: V4 cannot say whether
smoothing would help on poses far from training, and that was not tested (the user kept the V4 rule, 2026-12-12).

Run note: the log looks like a second start of the chain on GPU0 while the first still ran. The second start
truncated the log (the training lines are lost; `history.json` of each run keeps the losses), and both seem to have
computed the V4 row of ct16_l1.0, with the same numbers.

**Check on 3DPW validation (plan, 2026-12-12, asked by the user; written before its completion runs).** How the
continuum behaves on poses far from training. It is descriptive: it chooses nothing, and the V4 decision above stands.
Data: the 12 validation sequences of 3DPW (`explore/noise_expert/fresh_3dpw.py --split validation`,
`~/data/AMASS_rotations_3dpw_valid`; 10413 poses, 1000 under PoseD-Flow's protocol). Their median angle to the
nearest training pose is 14.9° (quartiles 12.4-18.2°), against 9.7° for the AMASS test. The 3DPW test split is not
used.

First, the denoising loss per band (Mac, `explore/noise_expert/dsm_bands.py`): the row minus s10, paired on the same
noise, the mean of 4 log-spaced t per band, 95% bootstrap intervals over the poses, % of s10's loss. 3DPW
validation, 1000 poses:

| row | [0.002, 0.006) | [0.006, 0.02) | [0.02, 0.06) |
|---|---|---|---|
| s10 (loss) | 71.89 | 75.78 | 62.48 |
| kx123 | +1.51 [+0.53, +2.99] (+2.1%) | +7.98 [+7.33, +8.60] (+10.5%) | +5.35 [+4.93, +5.72] (+8.6%) |
| ct16_l0.25 | +10.66 [+2.42, +26.11] (+14.8%) | +10.33 [+7.53, +15.57] (+13.6%) | +7.13 [+6.68, +7.54] (+11.4%) |
| ct16_l0.5 | +7.83 [+1.02, +20.89] (+10.9%) | +8.86 [+7.66, +10.75] (+11.7%) | +6.89 [+6.45, +7.30] (+11.0%) |
| ct16_l1.0 | +8.43 [+1.16, +22.72] (+11.7%) | +7.82 [+7.18, +8.46] (+10.3%) | +5.32 [+4.87, +5.72] (+8.5%) |
| ct1 | +2.53 [+2.08, +2.96] (+3.5%) | +1.47 [+0.76, +2.14] (+1.9%) | −0.81 [−1.29, −0.40] (−1.3%) |

On 3000 training poses every row fits closer than s10, by 8-15% of its loss; the ct16 rows fit closer than kx123 in
the two upper bands (−14 to −15% against −13.6% and −11.4%). On the AMASS test (2000) and V4 (1000) all differences
stay within ±1.6%. On 3DPW the ct16 rows are worse than kx123, and their band 1 is heavy-tailed: a few poses get very
large losses, hence the wide intervals. ct1, one offset shared by all t, fits training poses almost as closely
(−8.4 / −14.1 / −9.6%) yet is only +3.5 / +1.9 / −1.3% from s10 on 3DPW. Among the ct16 rows a longer length helps
a little (band 2: +13.6% at 0.25, +10.3% at 1.0). ct1 is far from all of them, and this grid cannot tell whether
that comes from the infinite length or from having one offset the size of the network instead of 16.

Then completion, once per row: s10, kx123, ct1, ct16_l0.25, ct16_l0.5 and ct16_l1.0 at t14, 4 occlusions, 10
hypotheses, `--split test --together --batch 250 --rotations ~/data/AMASS_rotations_3dpw_valid`, cache
`completion/cache_3dpw_valid`, workstation1; table with `fresh_3dpw.py --split validation --summary`. Expected from
the loss above: ct1 close to s10, the ct16 rows at or beyond kx123's +20 mm (kx123 on the 3DPW test).

### A continuum from the trained experts (plan, 2026-12-13; post hoc, opened by the user)

**Question.** Every ct16 row is worse than kx123 on V4 (+0.18 to +0.63 in S). Does smoothing the weights in log t
cost by itself, or does the loss come from how ct16 was trained (16 offsets of the network's size, trained jointly)?
The two differ from kx123 in both. This step keeps kx123's trained experts and changes only the mixing: the continuum
with M = 3 centres and offsets $A_j = \theta_{E_j} - \theta_{s10}$ from kx123's E1, E2, E3, with no training
(`hp.models.continuum.from_cascade`). The centres are 0.00329, 0.01095 and 0.03651 (their midpoints in log t are the
edges 0.006 and 0.02; spacing 1.21 in log t), the envelope a step at 0.06 as in kx123, so a short length is kx123
exactly (checked on 64 V4 poses: relative score difference below 6e-7 at five times). This is a post-hoc mixture of
experts, a line deferred until now; the user opened it for this check (2026-12-13).

Before the plan, a check on the Mac (1024 V4 poses, one time per edge, denoising loss): the network with the averaged
weights of two neighbouring experts denoises as well as the average of their scores (54.05 against 54.07 at 0.006,
42.14 against 42.20 at 0.02, 25.13 against 24.95 at 0.06 with s10), although the experts' weights differ from s10's
by 47-56% of its norm and the two scores differ by 27-35% of the experts' own difference. kx123b, the score blend over
[e/1.5, e·1.5], was level with the hard switch (above).

**Grid (2 settings, validation only, no training).** pc3_l0.5 and pc3_l1.0: the lengths of ct16_l0.5 and ct16_l1.0,
so each has a trained twin. With M = 3 a length of 0.5 gives each centre 90-95% of the weight at its own time (79% in the
first version of this plan was a slip) and mixes neighbours over about [e/1.9, e·1.9]; 1.0 mixes all three strongly. V4 at t14, 1000 poses, 4 occlusions, K = 10,
`scripts/continuum_experts.py build` then `v4 --only pc3_l0.5 pc3_l1.0`; workstation2 GPU1; about 20-25 min per row
(estimate from the ct16 rows), about 45 min in all.

**Rule (written now).** S of each row against kx123 (−3.357) with rule B's floor 0.087, read by
`continuum_experts.py summary`:

- both level with kx123 (|S − S(kx123)| ≤ 0.087): smooth mixing of trained experts costs nothing at these lengths, so
  ct16's loss comes from its training; the next proposal is M = 3 trained jointly (one training, then V4);
- a row worse than kx123 by more than 0.087: smoothing costs even with experts trained apart; with ct16 this closes
  the continuum on V4;
- a row better than kx123 by more than 0.087: a candidate for the test (t14, 5000 poses), once, after the user's yes.

The S of ct16 at the same length is shown beside each row for comparison; it does not enter the rule. No 3DPW and no
test in this step.

**Result** (2026-12-15; workstation2 GPU1, log `noise_expert/posthoc_ws2.log`; V4 at t14, 1000 poses; S − kx123 with
paired 95% intervals; h = (Δ mean + Δ best of 10) / 2 against kx123, mm):

| row | l | mean | best of 10 | APD | S | S − kx123 [95%] | h vs kx123 [95%] | S of ct16 at that l |
|---|---|---|---|---|---|---|---|---|
| kx123 | hard | 81.95 | 46.80 | 5.66 | −3.357 | 0 | 0 | |
| pc3_l0.5 | 0.5 | 81.52 | 46.75 | 5.61 | −3.601 | −0.244 [−0.350, −0.139] | −0.24 [−0.36, −0.14] | −2.866 |
| pc3_l1.0 | 1.0 | 80.98 | 46.64 | 5.55 | −3.922 | −0.565 [−0.803, −0.326] | −0.56 [−0.80, −0.33] | −2.731 |

By the rule both rows are better than kx123: smoothing the weights in log t helps when the experts are trained apart,
and ct16's loss came from its training (16 offsets of the network's size, trained jointly), not from the smoothing.
S falls with l. The gain is mostly in the mean (−0.97 mm at l = 1.0), with an APD lower by 0.11 cm. Per dataset (looked
at after the result): h of pc3_l1.0 against kx123 is −0.71 on HumanEva, −1.53 on HDM05, −0.39 on SFU and +0.38 on
MoSh (not significant), so the gain is largest where kx123 was weakest against s10. One possible reading, not tested:
averaging the weights of experts fine-tuned from one start (as in model soups) gives back part of each expert's fit to
its training poses.

### Trained jointly or apart (plan, 2026-12-15, agreed with the user; written before its runs)

**Question (the user's).** pc3 beats ct16 at the same length (S −3.92 against −2.73 at l = 1.0), but the two differ in
two ways: pc3's experts were trained apart, each on its band, and mixed afterwards, while ct16's offsets were trained
jointly with the mixing inside the training; and pc3 has 3 offsets, ct16 16. Is training apart better, or was ct16's
loss its 16 offsets?

**Rows.** ct3_l0.5 and ct3_l1.0: the continuum of pc3 exactly (M = 3 at kx123's centres 0.00329, 0.01095, 0.03651;
the envelope a step at 0.06; lengths 0.5 and 1.0), trained jointly as ct16 was (`scripts/train_rsgm_posedflow.py`,
configs `ct3_l0.5`, `ct3_l1.0`): from s10 with the offsets at zero, on the times of kx123's experts, dropout 0.1, 10k
steps of batch 12288 at lr 5e-4, as many samples as the three experts together. The samples above 0.06 (13%) reach no
offset, as E3 was not used there either. At l = 0.5 a centre has 90-95% of the weight at its own time, at l = 1.0
51-65%. Each is compared with pc3 at the same length, paired on the same V4 poses.

**Grid (2 settings, validation only).** Two trainings and two V4 rows at t14 (1000 poses, 4 occlusions, K = 10),
workstation2 GPU0: about 40 min per setting (an estimate from ct16), about 1.5 h in all. Read with
`scripts/continuum_experts.py summary`.

**Rule (written now).** ct3 − pc3 in S at each length, rule B's floor 0.087:

- ct3 worse than pc3 at both lengths: training apart is better (the hypothesis holds);
- level at both: at M = 3 the training does not matter, and ct16's loss came from its 16 offsets;
- ct3 better at both: joint training is better at M = 3, and ct16's loss came from its 16 offsets;
- the lengths disagree: reported per length, no conclusion.

No test and no 3DPW in this step. Parked until it is answered: more lengths of pc3 (2.0 and 100), the choice of rows
for the test (the top 3 and 2 at random of the top 10 of the line on V4), and the check on 3DPW validation.

**Result** (2026-12-15; workstation1 GPU0, commit 055607f; logs `noise_expert/ct3_ws1.log` and
`noise_expert/ct3_l0.5_ws1.log`; V4 at t14, 1000 poses, validation). Each training took about 6.4 min. ct3_l0.5 was
trained into `run_0002`, because a `run_0001` without weights already stood there from an aborted start; it was
renamed to `run_0001` (the old one to `run_0001_aborted`) and evaluated alone.

| row | l | mean | best of 10 | APD | S | ct3 − pc3 [95%] | against pc3 |
|---|---|---|---|---|---|---|---|
| ct3_l0.5 | 0.5 | 82.81 | 46.97 | 5.86 | −2.846 | +0.755 [+0.464, +1.043] | worse |
| ct3_l1.0 | 1.0 | 82.98 | 46.91 | 5.89 | −2.787 | +1.135 [+0.758, +1.512] | worse |
| pc3_l0.5 | 0.5 | 81.52 | 46.75 | 5.61 | −3.601 | | |
| pc3_l1.0 | 1.0 | 80.98 | 46.64 | 5.55 | −3.922 | | |

By the rule ct3 is worse than pc3 at both lengths: with the same three centres, envelope and lengths, offsets trained
apart and mixed afterwards beat offsets trained jointly. ct3 lands where ct16 did (−2.73 to −2.87) and below the hard
cascade kx123 (−3.36), with a higher APD (5.9 cm against 5.6), so the number of offsets did not cause ct16's loss.

What it does not show: one seed; and the budgets match in samples (10k × 12288 = 3 × 10k × 4096) but not in optimizer
steps: each of kx123's experts had 10k steps of its own, ct3 10k shared steps in all.
The user judged both enough (2026-12-15): one seed is enough here, and more steps would not change it (the trainings
of this line gain little after about 12k steps). No control run.

### Post-hoc continua of the regularized cascades (plan, 2026-12-15, agreed with the user; written before its runs)

**Why.** Two results point the same way: the experts gain from more regularization. The study "cascade"
(`scripts/tune_regularization.py`, branch experimental/regularization) adopted a dropout of about 0.2 for the experts
and 8.6k steps (trial 18, J −4.57% against kx123's settings −4.01%, the sign held with seed 11), and mixing the weights
of experts trained apart (pc3) beat their hard switches. Do the two add up? And does the continuum gain with more
experts? Everything here is post hoc: the experts exist, nothing is trained.

**Rows (16), each `from_cascade` at the cascade's edges** (`scripts/posthoc_continuum.py`):

- A, smoothing on the regularized cascades: the composites of the 10 best trials of study cascade by J (18, 17, 12,
  14, 15, 19, 13, 11, 16, 7) and of trial 0 (kx123's settings), length 1.0: `pc_c<trial>_l1.0`, 11 rows;
- B, the length on trial 18: 0.5, 2.0 and 100 (at 100 the three weights are equal, one averaged network below 0.06):
  `pc_c18_l<length>`, 3 rows;
- C, more experts: the grid cascades g5_1024x2_d01_s10 and g7_1024x2_d01_s10 (dropout 0.1, fine-tuned from s10),
  length 1.0: `pc_g5_l1.0`, `pc_g7_l1.0`, 2 rows. Wider or deeper experts (2048 × 2, 2048 × 3, 512 × 5) were trained
  from scratch, so their weights cannot be mixed with s10's.

**Evaluation**, as a trial of the regularization studies (`tune_regularization.evaluate_model`, validation):
completion on V4 at t14 (1000 poses, K = 10, four occlusions), generation (W, the own sampler, --quick), denoising
("ours", 40 and 100 mm); J = the mean of 100 ln(value / leader) over mean, best of 10, W and den100. About 14 min per
row; workstation1, both GPUs (`eval --part 0/2` and `1/2`), about 2 h.

**Rule (written now).**

- A: ΔJ = J(pc_c<k>_l1.0) − J(cascade trial k) for the 11 cascades. Smoothing helps the regularized cascades if ΔJ < 0
  for at least 9 of 11 (a sign test at one-sided p = 0.033), hurts them if for at most 2, else no consistent effect.
  The mean ΔJ and the four numbers are reported.
- B and C are descriptive (one row each): ΔJ against pc_c18_l1.0 for B, against pc_c0_l1.0 for C.
- The test: the pool is every model with J on the V4 validation, the 16 trials of study net, the 20 of study cascade
  and the 16 rows here (52). Ranked by J: ranks 1-3 and 2 drawn with numpy `default_rng(0)` from ranks 4-10 (ranks 8
  and 9, as rule 2 of the regularization studies). A row already on the test is not run again (study cascade's own
  test rows, trials 18, 17, 12, 11 and 16, run on workstation2 since 2026-12-15); the others are run once with every
  protocol of the test (completion on the 5000 test poses at t14, generation with 54200 samples and the
  log-likelihood, denoising at 40 and 100 mm), after the user's yes. The test reports; it chooses nothing.
- Afterwards, descriptive and not a rule: the test rows on 3DPW validation beside s10 and kx123, to show what the
  gain on AMASS costs under a shift of the poses.

The earlier rows of this line (the expert grid, kx123, pc3, ct) have only completion numbers (S), no J; they are not
in the pool. kx123's settings are in it as cascade trial 0 and as pc_c0_l1.0.

**Result (validation, 2026-12-15; workstation1, both GPUs, 16 of 16 rows).** `posthoc_continuum.py summary`; J and
ΔJ in %, completion in mm (V4 t14, 1000 poses, K = 10), APD in cm, W at --quick, den100 in mm.

| row | J | mean | best of 10 | APD | W | den100 | J of the hard cascade | ΔJ |
|---|---|---|---|---|---|---|---|---|
| pc_c0_l1.0 | −4.09 | 81.09 | 46.57 | 5.53 | 14.67 | 30.79 | −4.01 (trial 0) | −0.07 |
| pc_c18_l1.0 | −4.35 | 80.64 | 46.03 | 5.51 | 14.73 | 30.87 | −4.57 (trial 18) | +0.21 |
| pc_c17_l1.0 | −4.27 | 80.73 | 46.10 | 5.51 | 14.74 | 30.87 | −4.56 | +0.29 |
| pc_c12_l1.0 | −4.34 | 80.71 | 46.28 | 5.49 | 14.69 | 30.77 | −4.55 | +0.21 |
| pc_c14_l1.0 | −4.42 | 80.57 | 46.33 | 5.46 | 14.66 | 30.75 | −4.51 | +0.09 |
| pc_c15_l1.0 | −4.33 | 80.69 | 46.37 | 5.48 | 14.66 | 30.78 | −4.45 | +0.12 |
| pc_c19_l1.0 | −4.14 | 80.97 | 46.18 | 5.53 | 14.75 | 30.85 | −4.45 | +0.30 |
| pc_c13_l1.0 | −4.14 | 81.13 | 46.29 | 5.56 | 14.71 | 30.81 | −4.43 | +0.29 |
| pc_c11_l1.0 | −4.24 | 80.92 | 46.35 | 5.52 | 14.68 | 30.78 | −4.42 | +0.19 |
| pc_c16_l1.0 | −4.49 | 80.41 | 46.37 | 5.43 | 14.63 | 30.75 | −4.41 | −0.08 |
| pc_c7_l1.0 | −4.03 | 81.17 | 46.24 | 5.55 | 14.76 | 30.86 | −4.38 | +0.34 |
| pc_c18_l0.5 | −4.66 | 80.83 | 45.80 | 5.59 | 14.60 | 30.83 | −4.57 | −0.09 |
| pc_c18_l2.0 | −3.21 | 81.54 | 46.71 | 5.53 | 14.93 | 31.06 | −4.57 | +1.35 |
| pc_c18_l100 | −2.23 | 82.16 | 47.19 | 5.55 | 15.07 | 31.44 | −4.57 | +2.34 |
| pc_g5_l1.0 | −3.95 | 81.15 | 46.69 | 5.56 | 14.71 | 30.76 | | |
| pc_g7_l1.0 | −3.92 | 81.23 | 46.65 | 5.58 | 14.73 | 30.76 | | |

- A, by the rule: ΔJ < 0 for 2 of 11 cascades (trial 0, kx123's settings, and trial 16), mean ΔJ +0.17%: smoothing at
  length 1.0 hurts the regularized cascades by J. The effect is small and is a trade-off, not a loss everywhere. Over
  the 11 pairs, continuum minus hard cascade: mean −0.71 mm (lower in 11 of 11), best of 10 +0.19 mm (higher in 10 of
  11), APD −0.15 cm (lower in 11 of 11), W +0.17 (higher in 11 of 11), den100 +0.00 mm (lower in 4 of 11). In J the
  mean gives −0.22, best of 10 +0.11, W +0.28, den100 0.00. The mixing makes the samples closer to the visible joints
  and less diverse: the mean improves as with pc3, the spread (APD, best of 10, W) pays for it. S, the measure of pc3,
  compared at equal APD; J does not.
- B, length on trial 18, against pc_c18_l1.0 (−4.35%): 0.5 −0.31, 2.0 +1.14, 100 +2.12. Short lengths stay close to
  the hard switch (0.5 is −0.09 against trial 18 itself); long ones lose on every number,
  the mean included. The experts gain from staying apart.
- C, more experts with kx123's settings, against pc_c0_l1.0 (−4.09%): g5 +0.14, g7 +0.17. Five or seven experts do
  not beat three after the post-hoc mixing.
- The pool (52 models) by J, top 10: pc_c18_l0.5 −4.66, cascade trials 18 −4.57, 17 −4.56, 12 −4.55, 14 −4.51,
  pc_c16_l1.0 −4.49, cascade trials 15 −4.45, 19 −4.45, 13 −4.43, pc_c14_l1.0 −4.42. Test rows by the rule:
  pc_c18_l0.5 (rank 1), trials 18 and 17 (ranks 2, 3; on the test since 2026-12-15), trials 19 and 13 (ranks 8, 9).
  To run once on the test: pc_c18_l0.5, cascade trial 19, cascade trial 13. The first three ranks differ by 0.11% of
  J; how much J moves with the seed is not measured, so the test reports them and does not rank them.

**The test, changed before it ran (2026-12-15, with the user; written before the seed check).** Meanwhile the test of
study cascade came back negative: all five of its rows were 0.50-0.87 mm worse in mean than kx123 on the AMASS test,
trial 18 included (75.07 / 41.99 against 74.41 / 41.89 at t14), after gaining 0.79 / 0.89 mm on V4 at seeds 10 / 11.
The regularization studies then added a gate before any test (`MIN_TEST_GAIN` in `scripts/tune_regularization.py`):
the gain over trial 0 on V4, h = (Δ mean + Δ best of 10) / 2, at least 1 mm at seeds 10 and 11. Applied here:

- cascade trials 19 and 13 (h −0.61 and −0.53 mm at seed 10) do not pass and are dropped; they are of the family that
  lost on the test;
- pc_c18_l0.5 has h −1.03 mm at seed 10. Its seed-11 check is the same continuum built from study cascade's seed
  check of trial 18 (`seed11/trial_0018/composite`, row `pc_c18s11_l0.5`, not in the pool), against trial 0 at seed
  11 (`cascade/seed11.json`). If h ≤ −1.0 mm there too, pc_c18_l0.5 runs once on the test with every protocol; if
  not, nothing of this line goes to the test.
- The chain on workstation1 GPU 0: `build`, `eval --only pc_c18s11_l0.5`, `gate`, `test --only pc_c18_l0.5` (the
  test refuses a row whose gate fails); about 20 min to the gate, then 1-2 h for the test.
- Reading of the test, descriptive (one row, one seed): against kx123 (74.41 / 41.89 / 5.46, W 16.33°, log-likelihood
  146.75 nats) and trial 18 (75.07 / 41.99 / 5.53, 16.37°, 146.46 nats). Completion paired against kx123 per pose with
  95% bootstrap intervals (`completion/cache/kx123_T_t14`, the same 5000 poses). If pc_c18_l0.5 is better than kx123
  in mean and best of 10, the post-hoc mixing has added something the test sees; 3DPW validation would then follow
  before any adoption, since kx123 itself lost 20 mm there.

**Result of the gate and the test (2026-12-16; workstation1 GPU 0, fea13bf, log `noise_expert/posthoc_gate.log`).**
The gate passed: h −1.03 mm at seed 10 and −1.08 mm at seed 11 (`pc_c18s11_l0.5`: 80.81 / 45.73, J −4.71%). On the
test pc_c18_l0.5 is worse than kx123 in mean and level in best of 10. Test, 5000 poses, t14; mean / best of 10 and the
mean per occlusion in mm, APD in cm, W in deg, log-likelihood in nats:

| row | mean / best of 10 | APD | left leg | legs | arms | trunk | W | log-lik. |
|---|---|---|---|---|---|---|---|---|
| kx123 | 74.41 / 41.89 | 5.46 | 68.98 | 89.06 | 101.42 | 38.20 | 16.33 | 146.75 |
| its near copy from the grid, seed 10 (g3_1024x2_d01_s10) | 74.39 / 41.85 | 5.46 | 69.03 | 89.10 | 101.26 | 38.17 | | |
| the same, seed 11 (g3_1024x2_d01_s11) | 74.07 / 41.72 | 5.43 | 68.28 | 89.37 | 100.68 | 37.96 | | |
| cascade trial 18 (hard switches) | 75.07 / 41.99 | 5.53 | 69.36 | 89.53 | 101.24 | 40.15 | 16.37 | 146.46 |
| **pc_c18_l0.5** | 74.83 / 42.02 | 5.47 | 69.08 | 89.12 | 100.97 | 40.16 | 16.42 | 146.33 |

- Against kx123: mean +0.42, best of 10 +0.13 mm; it is behind kx123 and its two near copies, which span 0.34 mm
  in mean and 0.17 mm in best of 10. Paired over the poses: mean +0.42 [+0.27, +0.57], best of 10
  +0.13 [−0.02, +0.28], so worse in mean and level in best of 10; the interval does not cover the training seed.
- The evaluation was the same for both rows: their hypotheses' errors within a pose correlate at 0.88-0.93
  (`explore/noise_expert/posthoc_tables.py`). Trial 0 was not run on the test, so the studies' training path is
  checked on V4 only.
- The loss is on the trunk (+1.96 mm [+1.78, +2.16]; legs and left leg +0.1, arms −0.45). On V4 the same row was
  better than kx123 on every occlusion, the trunk included (−0.63 mm).
- Against trial 18 the mixing gives −0.24 mm in mean and +0.03 mm in best of 10 (V4: −0.42 and −0.06). It takes back
  part of what the regularized experts lose, not all of it.
- Denoising at 40 / 100 mm 17.68 / 28.60 mm, level with trial 18 (17.73 / 28.61).
- The gate of 1 mm on V4 at two seeds did not prevent a wrong call: both seeds share the same 1000 poses, so they
  repeat V4's bias. By the reading above, nothing is adopted and no 3DPW run follows. pc3, the same mixing on kx123's
  own experts (V4 mean −0.97 mm), has not been on the test.

## Why

**Completion is decided at small noise.** The coarse pose is fixed for t between 0.02 and 0.1; below, the sampler
only refines it, and the precision there depends on the score. The energy-head line measured this directly
([2026-11-28_energy_head.md](experiments/ace/2026-11-28_energy_head.md)). In inpainting t81 (200 poses, paired), a
different network R used:

| R used | inpainting mean |
|---|---|
| only at s < 0.04 | +4.15 mm |
| only at s ≥ 0.04 | −0.13 mm |

Here s is the Brownian time, $s(t) = \beta_0 t + \tfrac12(\beta_f - \beta_0)t^2$. At $\beta_f = 7.5$:

| t | 0.02 | 0.05 | 0.1 |
|---|---|---|---|
| s | 0.0015 | 0.009 | 0.038 |

So s = 0.04 is t ≈ 0.1.

**A weighting of the loss gives one network no more resources; a second network does.** Under the std weighting
only about 10% of the training draws fall at t < 0.1, and the network shares its 4.4M parameters with all t. An
expert trained only there gets every draw and every parameter for the band.

**Why "the same loss with more capacity" may not be enough.** The record says the loss in this band does not predict
completion:

- R matched or beat the network's loss in every band, −0.54 at s < 0.001, and lost 4 mm.
- `attn` ended at the same validation loss as `fact_RDW` (5.847) and lost 7 mm
  ([2026-12-01_attention_score_network.md](experiments/2026-12-01_attention_score_network.md)).
- What fails is the score away from $p_t$, where DPS and resampling take the sampler.
- At s < 0.004 the network already fits the training poses more closely than the validation poses. A network with
  more capacity there may memorize more (`attn` overfits).

So the plan also tries an expert trained for queries off $p_t$, not only one with more room. The expert is the
natural place for it: the large-t network stays as it is.

## Model

**Composite** (`hp.models.band.BandRSGM`, a subclass of `RSGM`):

- The base is `fact_RDW` (all t). A second `RSGM`, the expert, is a submodule.
- The score is the expert's for t < t_s and the base's otherwise. A switch by `torch.where` keeps `torch.func`
  working, so the exact divergence of `log_prob` still works. A step that crosses t_s uses each network on its side.
- Both must have the same noise: beta_0, beta_f, eps, isotropic. The constructor checks it.
- It saves and loads as one model: `build_args` hold the expert's arguments and t_s, the state dict both networks.
- Every protocol then runs unchanged: `evaluate.py`, inpainting, D-Flow, SDS, generation and likelihood. A call
  costs as much as for `fact_RDW`. t_s is a build argument: `scripts/make_band_model.py` writes one composite
  folder per t_s from the two runs in seconds, so choosing it needs no training.

**Training the expert.** A new argument of RSGM, `loss_t_max` (default 1): t uniform on [loss_t_min, loss_t_max]
under the std weighting. The expert trains on t ∈ [0.002, 0.15], above every t_s tried, with the settings of
`fact_RDW`: TimeResNet 1024×2, dropout 0.1, AdamW lr 2e-3, wd 1e-5, the step schedule, EMA 0.999, 30k × 4096, c10,
seed 10.

**Three variants:**

- **(a) Scratch.** The expert as above, from random weights. It tests capacity alone.
- **(b) Input perturbation** (DDPM-IP, Ning et al. 2023), as (a) otherwise:
  - The network sees $x_t \exp(\gamma\, \mathrm{std}(t)\, \xi)$, with $\xi$ standard normal in each joint's tangent
    space. The target is the conditional score of the unperturbed $x_t$.
  - The transport of the target to the perturbed frame is ignored: its error is $O(\gamma\,\mathrm{std})$.
  - $\gamma = 0.1$, DDPM-IP's default. It is not tuned.
  - New argument: `loss_input_noise` (default 0).
- **(c) Fine-tuned.** The expert starts from the weights of `fact_RDW` s10 and is trained on t ∈ [0.002, 0.15] for
  10k steps at lr 5e-4. It is the cheapest way to more steps in the band.

## Tests (before any training)

- **`loss_t_max`:** the loss draws t only in [loss_t_min, loss_t_max].
- **`loss_input_noise`:** 0 gives the old loss, bit for bit; > 0 changes the inputs and not the targets.
- **`BandRSGM`:**
  - it equals the base for t ≥ t_s and the expert for t < t_s;
  - the exact divergence matches finite differences on both sides;
  - save and load work;
  - different noise processes are refused.
- **Through the protocol.** Base and expert both `fact_RDW` s10: the composite gives the same inpainting as
  `fact_RDW` (a regression check of the wrapper on 20 poses).

## Steps and cost (workstation2, one GPU)

0. **Calibration, no training** (about 10 minutes). The composite with `fact_RDW` s10 above and s11 below
   (t_s = 0.1), inpainting t91, the first 500 validation poses, paired against s10. A different network of equal
   quality below t_s should move the mean by no more than the seed spread (about 0.7 mm). This is the scale for
   step 2.
1. **Training** (a grid of 3 trainings, announced before it starts). Variants (a), (b), (c), seed 10. Each takes a
   few minutes; `fact_RDW` trains in 3.4 minutes on workstation2. Also reported, not used for any choice: the paired
   validation loss of expert and base by band of s below 0.04.
2. **Selection** (validation, announced before it starts; 9 settings).
   - Each variant × t_s ∈ {0.03, 0.05, 0.1}, inpainting at t91, the first 500 validation poses, paired against
     `fact_RDW` s10. One run takes about 5 minutes.
   - Choice: the lowest mean whose APD is at least 5.0 cm.
   - **Stop:** the line ends here unless the chosen setting beats s10 by more than $\max(1\ \text{mm},
     2|\Delta_0|)$, where $\Delta_0$ is the shift of step 0.
3. **Stage 1** (validation, one seed, 1000 poses).
   - The gate: inpainting at t91 and at the low-APD point t14 (resampling 15), paired against `fact_RDW` s10.
   - For information only: `scripts/evaluate.py all` for the chosen setting, about 15 minutes.
4. **Stage 2.** Experts on `fact_RDW` s11 and s12 (`rdw_s12`) with the same setting (2 trainings), then the rule on
   the means of 3 seeds.
5. **Test.** Only if the rule passes, once.

At most 7 trainings, all short. The longest item is `evaluate.py all`.

## Rule (to be fixed before the first training)

**Scope.** The composite is a model for completion. Generation and denoising keep `fact_RDW`, which is unchanged
above t_s, so the gate is completion alone.

**Metrics.** Validation only, MPVPE in mm, all with a band of 1.0 mm (the band of the attention plan):

| metric | role |
|---|---|
| inpainting mean at t91 | the gain, counted only at an APD of at least 5.0 cm |
| inpainting best of 10 at t91 | must not be worse |
| inpainting mean at t14 | must not be worse |

The gain is counted at t91 alone, the point where step 2 chose. t14 checks that it holds at low APD, and it gives no
second chance to pass.

**Stage 1** (against `fact_RDW` s10, which shares the network above t_s). Stage 2 is trained if:

- the mean at t91 is better by more than 1 mm;
- neither of the other two is worse by more than 1.5 mm.

**Stage 2** (the means over three seeds of the composite against the three seeds of `fact_RDW`). The composite
passes if:

- the mean at t91 is better by more than 1 mm;
- neither of the other two is worse by more than 1 mm.

**Reported, not part of the rule:**

- the paired 95% interval of each difference;
- APD;
- generation, denoising at 40 and 100 mm, and the likelihood of the composite.

SDS works at t ≤ 0.06, so for t_s ≥ 0.06 denoising is the expert's alone. Its numbers show whether the expert is
worth trying there, which would need its own rule.

## What it cannot show

- **Tuned for fact_RDW.** The settings of the samplers are tuned for `fact_RDW`. The expert changes only the end
  of the path, so they should hold, but they are not re-tuned.
- **Selection bias.** The 9 settings of step 2 are chosen on the 500 poses that are also in stage 1. With a band of
  1 mm this bias is small but not zero; stage 2 (new seeds) does not share it.
- **Completion only.** The rule judges the composite as a model for completion. A gain or a loss in generation or
  denoising is reported but decides nothing.
- **One γ, one size.** One γ for the input perturbation, and one size of expert (as `fact_RDW`). A larger expert is
  a new plan if (a) shows capacity helps.
- **Diagnosis if negative.** A negative result says that a separate score for t < t_s, trained by DSM with or
  without input perturbation, does not move completion. It does not say why.

## Code (on this branch)

- `src/hp/models/rsgm.py`: `loss_t_max` and `loss_input_noise`.
- `src/hp/models/band.py`: `BandRSGM`, registered as `rsgm_band`; `hp.evaluation.references` takes it as an RSGM
  of its base's architecture.
- `src/hp/training/trainer.py`: `init_weights` (fine-tuning, variant (c)); also in `config/train.yaml`.
- `scripts/train_rsgm_posedflow.py`: the configs `expert`, `expert_ip` and `expert_ft`.
- `scripts/make_band_model.py`: a composite folder from a base run, an expert run and t_s.
- `tests/test_noise_expert.py`, and `rsgm_band` in `tests/test_model_contract.py`.
- Checked on the Mac: the composite of `fact_RDW` s10 with itself gives the same scores, samples and inpainting
  (10 poses through `evaluate.py completion`) as s10.
