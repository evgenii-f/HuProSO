# Does a start from the Fisher model's completions help RSGM inpainting?

Part of the ACE line ([overview](README.md)). Branch `experimental/fisher-residual`.

## Summary

- **Question.** The ML matrix-Fisher energy completes poorly alone (112.87 mm) but with diverse completions
  (APD 9.53 cm). Can it choose the mode of the hidden joints, with RSGM inpainting finishing them from a late start
  (SDEdit-like), as a cheap "linear model + inpainting" method?
- **Answer: no.** No start passes the rule fixed before the run (validation, 200 poses, K = 10). A late start at
  t_start 0.02 is 6.39 mm worse in the mean; at 0.1 and 0.4 the network wipes out most of the start and lands at the
  baseline: +0.82 and +0.57 mm mean (n.s.), APD +0.11 and +0.02 cm, best of 10 within 0.2 mm.
- **What it gives:** close to the baseline with fewer network calls (1541 against 3181 at t_start 0.1). That is a
  saving, not a gain, and mostly not the Fisher model's. A control started from the mean pose does nearly as well at
  0.1 (+1.10 mm) and identically at 0.4. At 0.1 the Fisher draws beat the mean pose only in best of 10 (−1.40 mm) and
  APD (+0.16 cm); the mean is −0.28 mm, n.s.
- The Fisher energy has now failed as a completion judge, as a refiner of the network's hypotheses, as a score base
  and as a start. Its information about the hidden joints is worse than the network's at every noise level where it
  could act.
- **When the sampler chooses the mode** (2026-12-02, [section below](#2026-12-02-when-does-the-sampler-choose-the-mode)).
  Ten continuations branched from one state x_tau of the sampler's own trajectory are as diverse as ten runs from
  t = 1 down to tau = 0.1 (APD ratio 0.99). The diversity falls only below: 0.92 at tau = 0.05, 0.76 at 0.02 (arms
  0.57, trunk 0.96). With t34 the mode of the hidden joints is chosen at t < 0.05, under the resampling, not at high
  noise. A start distribution above t = 0.1, multimodal or not, retrained or not, cannot steer this sampler.
- **Does the loss at small noise predict inpainting?** (2026-12-02,
  [section below](#2026-12-02-does-the-loss-at-small-noise-predict-inpainting)). Over 9 older RSGM models at one
  inpainting point with resampling, the validation loss in the bands t < 0.1 ranks the inpainting mean (Spearman
  0.63–0.75, n = 9). The bands above 0.1 do not (−0.35 to −0.12), and the total loss does so weakly (+0.30). Training
  with more weight at small noise (section 14 of the architectures report) does not lower that loss: the std
  weighting has the lowest loss in every band. The band loss is a diagnostic, not a lever.

## Setup

- **Starts.** Exact Gibbs draws of the conditional of the ML Fisher energy (D^{2,3}, 3000 sweeps):
  `~/data/experiments/ace/pl/inpaint_bm_w123_long_3000.pt`. They cover the first 200 poses of the 1000-pose
  validation draw, K = 10 per pose and 4 occlusions. Hypothesis k starts from draw k.
- **Sampler.** `rsgm_inpaint` with a new option `start` (`src/hp/models/inpainting.py`). The loop begins at the first
  grid time t_0 <= t_start. Every joint of the start pose is noised by IGSO(3) of s(t_0).
- **Settings.** The test point `rsgm_inpaint_mean_apd_rdw_b0_tc` t34 (`config/completion_test_points.yaml`):
  `fact_RDW` s10, 400 EDM steps, r 10 above t_c 0.005, guidance 0.0544, no replacement.
- **Baseline.** The same sampler from uniform rotations at t = 1, on the same poses with the same seed. All 2000
  hypotheses of an occlusion run in one batch.
- **Grid** (announced before the run): t_start ∈ {0.02, 0.1, 0.4}, that is s(t_0) = 0.0015, 0.037 and 0.59.
- **Rule** (fixed before the run): a start passes if, over the 4 occlusions, either
  - its mean MPVPE is lower than the baseline's at an APD that is not lower; or
  - its APD is higher at a mean at most 0.5 mm above the baseline's.
- **Control** (run after the probe, at the user's request): the same late starts at t_start 0.1 and 0.4. The start
  pose keeps the observed visible joints and puts the hidden joints at the mean pose of the training data (axis-angle
  mean over 200,000 poses, `pose_statistics`). It is the same for all K hypotheses (`--init mean`).
- **Script and cost.** `explore/ace_energy/fisher_start.py`, run on the Mac (MPS), 0.2–0.8 min per occlusion.

## Results

Validation, 200 poses, K = 10, mean over the 4 occlusions. MPVPE is in mm, APD in cm. The difference to the
baseline is a per-pose mean with a 95% bootstrap interval.

| start | network calls / hypothesis | mean | best of 10 | APD | mean against baseline | left leg | legs | arms | trunk |
|---|---|---|---|---|---|---|---|---|---|
| from noise (t = 1), baseline | 3181 | 83.11 | 46.23 | 6.00 | | 81.83 | 99.30 | 109.11 | 42.18 |
| Fisher, t_start 0.02 | 681 | 89.49 | 49.19 | 6.64 | +6.39 [+4.66, +8.11] | 85.41 | 103.47 | 125.40 | 43.69 |
| Fisher, t_start 0.1 | 1541 | 83.93 | 46.06 | 6.11 | +0.82 [−0.26, +1.89] | 83.39 | 99.85 | 110.19 | 42.28 |
| Fisher, t_start 0.4 | 2461 | 83.67 | 46.14 | 6.02 | +0.57 [−0.42, +1.56] | 83.31 | 99.73 | 109.70 | 41.96 |
| Fisher's own completions (the starts) | – | 112.87 | 60.08 | 9.53 | | 120.97 | 129.67 | 145.41 | 55.42 |

- **Low start (0.02).** The network keeps the Fisher mode; the arms lose most (+16.3 mm).
- **Higher starts (0.1, 0.4).** The result comes back to the baseline. The left leg stays 1.5 mm worse in both.
- **Check of the baseline.** It agrees with t34 on all 1000 validation poses (84.23 mm, APD 6.02 cm). The control
  run repeats it to the last digit.

### Control: a start from the mean pose

Same poses, settings and seed. The first comparison is against the baseline; the second is the Fisher start minus the
mean-pose start, as a per-pose difference with a 95% bootstrap interval.

| start | mean | best of 10 | APD | mean against baseline | Fisher − mean pose: mean | best of 10 | APD |
|---|---|---|---|---|---|---|---|
| mean pose, t_start 0.1 | 84.21 | 47.46 | 5.94 | +1.10 [−0.06, +2.29] | −0.28 [−1.31, +0.68] | −1.40 [−2.50, −0.44] | +0.16 [+0.10, +0.24] |
| mean pose, t_start 0.4 | 83.67 | 46.15 | 6.02 | +0.56 [−0.42, +1.56] | +0.00 [−0.01, +0.02] | −0.01 [−0.04, +0.00] | −0.00 [−0.01, +0.00] |

- **At t_start 0.4** the start is forgotten completely: the Fisher and mean-pose starts give the same completions to
  0.02 mm. The steps above t = 0.4 cost 720 calls per hypothesis and change the mean by 0.57 mm (n.s.); a start there
  needs no model at all.
- **At t_start 0.1** the Fisher draws carry a little information, in best of 10 and in diversity, but both starts
  stay behind the start from noise.

## Conclusions

- **Negative.** A start from the Fisher model does not improve inpainting. The completion session's prior expectation
  holds: the mode is chosen at high noise, and there the Fisher draws carry nothing the network keeps.
- **The option stays.** `start` stays in `rsgm_inpaint` (tested). It is not wired into `hp.evaluation.completion`.
- **Line status.** No further use of the Fisher energy in completion is planned.

## 2026-12-02: when does the sampler choose the mode?

**Question.** The Fisher start tests how late the sampler can still repair a poor *foreign* start. A different
question is when the sampler's *own* trajectory commits to a mode of the hidden joints. It decides whether a better
start distribution (for instance a multimodal one, with a retrained model) could help completion.

**Setup.**
- Same model, settings (t34), 200 validation poses, 4 occlusions and K = 10 as above.
- **Parent.** One trajectory per pose from uniform rotations at t = 1. Its state x_tau is kept at the grid times
  tau ∈ {0.8, 0.4, 0.2, 0.1, 0.05, 0.02}. It is not re-noised.
- **Children.** From each x_tau, 10 continuations with fresh noise run to the end: `rsgm_inpaint(start=tau,
  renoise=False)`. The option `stop` cuts the parent at tau; a test checks that the pieces equal one run.
- **Measure.** The APD of the 10 continuations against the APD of 10 independent runs from t = 1 (the baseline, the
  same sampler).
  - If x_tau carries nothing about the final mode, the ratio is 1. This follows from the law of total variance: the
    spread within a branch is then the whole spread.
  - If the mode is already chosen, the ratio falls toward 0.
- **Script and cost.** `explore/evaluation/completion_branching.py`, Mac (MPS), 15 minutes.

**Noise below tau.** s is the Brownian time of IGSO(3), so the RMS angle per joint is sqrt(3 s). Above t_c = 0.005
the resampling repeats every step 10 times, with the noise added back each time. This makes the noise injected below
tau about sqrt(10) times larger in angle than one pass.

| tau | s(tau) | RMS angle, one pass | RMS angle injected below tau with r = 10 |
|---|---|---|---|
| 0.4 | 0.594 | 76° | uniform |
| 0.2 | 0.150 | 38° | 120° |
| 0.1 | 0.037 | 19° | 60° |
| 0.05 | 0.0091 | 9.5° | 30° |
| 0.02 | 0.0015 | 3.8° | 12° |

**Results.** APD ratio per occlusion; APD in cm and MPVPE in mm, means over the 4 occlusions. The difference of APD is
a per-pose mean with a 95% bootstrap interval.

| tau | left leg | legs | arms | trunk | APD | ratio | APD against baseline | mean | best of 10 |
|---|---|---|---|---|---|---|---|---|---|
| 1 (baseline) | 1.00 | 1.00 | 1.00 | 1.00 | 6.00 | 1.00 | | 83.11 | 46.23 |
| 0.8 | 1.00 | 1.02 | 1.01 | 1.00 | 6.07 | 1.01 | +0.07 [−0.04, +0.17] | 83.41 | 45.64 |
| 0.4 | 1.02 | 1.00 | 1.01 | 1.00 | 6.06 | 1.01 | +0.06 [−0.04, +0.16] | 83.76 | 46.86 |
| 0.2 | 1.01 | 1.00 | 0.99 | 0.98 | 6.00 | 1.00 | −0.01 [−0.11, +0.10] | 83.02 | 46.04 |
| 0.1 | 1.00 | 1.00 | 0.97 | 0.99 | 5.95 | 0.99 | −0.05 [−0.16, +0.06] | 83.66 | 47.30 |
| 0.05 | 0.99 | 0.93 | 0.82 | 0.98 | 5.51 | 0.92 | −0.49 [−0.62, −0.38] | 84.11 | 49.28 |
| 0.02 | 0.87 | 0.78 | 0.57 | 0.96 | 4.55 | 0.76 | −1.45 [−1.60, −1.30] | 84.89 | 56.01 |

- **Down to tau = 0.1 the state is forgotten.** The continuations are as diverse as independent runs.
- **The mode is chosen at t < 0.05**, and not finished at 0.02. The arms commit first. The trunk, with the least
  diversity, stays open.
- **Check.** The mean of the continuations stays at the baseline at every tau (83.0–84.9 mm). Mixed over the parents,
  they are draws of the same sampler. The parents' own completions have a mean of 83.90 mm (one per pose).
- **Agreement with the Fisher start.** It agrees: a foreign start at 0.1 is repaired, one at 0.02 is not.

**Conclusions.**
- With t34, completion chooses the mode at small noise, inside the resampling: an annealed, Langevin-like search at
  t ∈ [0.005, 0.05]. At these times the DPS guidance sees a sharp x0_hat. The expectation that the mode is chosen at
  high noise, where DPS is weakest, does not hold for this sampler.
- **A start distribution cannot help this sampler.** Neither a multimodal source with a retrained model nor any other
  start above t = 0.1 can steer it. The idea is dropped for RSGM with resampling.
- **For the score network,** what matters for completion is the score at t < 0.05, on the states that resampling
  re-noises. This is the band in which to compare networks: `attn` against `fact_RDW`, and the validation loss by
  band against the protocol.
- **For the completion line** (unverified): the steps above t = 0.1 (1640 of 3181 calls per hypothesis) hardly
  decide anything. They are a candidate for saving.

**What it does not show.**
- **Scope.** One seed, 200 poses, one setting of the sampler. With r = 1 or another t_c the window may move.
- **Diversity is not identity.** APD measures spread, not whether the branches reach the same modes as the baseline.
- **No split of the error.** The error is not split per pose into "wrong mode" and "poor refinement".

## 2026-12-02: does the loss at small noise predict inpainting?

**Question.** The branching test puts the choice of the mode at t < 0.05, inside the resampling. If the score there
is what matters, the models with the lowest validation loss at small noise should inpaint best. The loss averaged
over all noise, which section 19 of the [architectures report](../2026-11-14_score_network_architectures.md) found a
poor predictor, would hide it.

**Setup.**
- **Models.** The 9 isotropic RSGM runs evaluated at the same inpainting points on the same 100 validation poses,
  K = 10 (`~/data/experiments/completion/inpaint_valid_mac.jsonl`). They are older networks (small, abl_residual,
  abl_norm, res_norm, deep, search, small_lik, dposer_like full; small with two seeds).
- **Points.** `replace-dps0.2-edm200-r5`: replacement, DPS 0.2, resampling r 5 at every step, 200 EDM steps. Two
  points without resampling: `dps0.1-edm200` and `dps0.2-edm200`.
- **Loss.** The error of `RSGM.loss`, std(s)^2 |score − target|^2, in 8 bands of the Brownian time s, with s
  log-uniform inside a band.
  - Bands are set in s, not t, because the runs may differ in schedule. The edges are s(t) of `fact_RDW` at
    t = 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.
  - The same 8192 validation poses and noise draws for every model.
- **Prediction, written before the run.**
  - With resampling, the inpainting mean correlates with the loss at t < 0.05 more than with the loss at larger t.
  - Without resampling, the larger bands matter more.
- **Script.** `explore/evaluation/loss_band_vs_completion.py`, Mac, minutes.

**Results.** Spearman rho between the loss in a band and the inpainting mean or best of 10, n = 9 models:

| band | with resampling r 5: mean | best of 10 | no resampling, DPS 0.1: mean | best of 10 | no resampling, DPS 0.2: mean | best of 10 |
|---|---|---|---|---|---|---|
| t 0.002–0.005 | +0.70 (p 0.04) | +0.75 | −0.30 | −0.28 | +0.05 | +0.67 |
| t 0.005–0.01 | +0.75 (p 0.02) | +0.68 | +0.07 | −0.08 | +0.32 | +0.87 |
| t 0.01–0.02 | +0.67 (p 0.05) | +0.63 | +0.05 | +0.07 | +0.37 | +0.87 |
| t 0.02–0.05 | +0.63 (p 0.07) | +0.72 | −0.18 | +0.12 | +0.27 | +0.68 |
| t 0.05–0.1 | +0.67 (p 0.05) | +0.77 | −0.38 | −0.13 | +0.03 | +0.57 |
| t 0.1–0.2 | −0.12 | −0.08 | +0.00 | +0.05 | +0.02 | +0.15 |
| t 0.2–0.5 | −0.20 | −0.15 | −0.17 | −0.08 | −0.17 | −0.10 |
| t 0.5–1 | −0.35 | −0.35 | +0.00 | −0.15 | −0.12 | −0.05 |
| all bands, std weighting | +0.30 | +0.37 | +0.12 | +0.30 | +0.42 | +0.58 |

- **With resampling** the first half of the prediction holds. The bands t < 0.1 rank the mean; the larger bands and
  the total do not. Leaving out any one model keeps rho at +0.48 or above in the small bands.
- **APD.** The mean of this point is not driven by APD: rho of mean against APD is +0.28 (APD 4.70–5.32 cm).
- **Without resampling** the second half fails. No band predicts the mean. At DPS 0.2, best of 10 follows the small
  bands too.
- **Dependence.** The five small bands rank the models almost alike. They are one finding, not five.

**Training toward small noise.** The 4 weighting variants of `abl_residual` (section 14 of the architectures report:
std, likelihood, log-normal N(−3, 2²) and N(−4, 2²), seed 10), with the same bands and poses. The inpainting columns
are copied from section 14 (point `residual-t81`, 1000 validation poses).

| run | t 0.005–0.01 | t 0.02–0.05 | t 0.5–1 | inpainting mean (mm) / APD (cm) |
|---|---|---|---|---|
| abl_residual (std) | **54.63** | **37.08** | **0.86** | 88.56 / 6.45 |
| abl_residual_lik | 56.53 | 37.24 | 1.10 | 91.99 / 6.71 |
| abl_residual_ln_m3 | 58.75 | 38.08 | 1.23 | 87.90 / 5.97 |
| abl_residual_ln_m4 | 58.24 | 38.64 | 2.07 | 89.43 / 6.09 |

The variants that put more of the training at small noise have a *higher* loss there. The std weighting is lowest in
every band (all 8 bands in `weighting.log`). A guess, not checked: the target grows as 1/s at small s, so the
gradient there is noisy.

**Conclusions.**
- **As a diagnostic,** the loss at t < 0.1 ranks the models for inpainting with resampling far better than the total
  loss. It is worth reporting next to the rule, for instance for `attn` against `fact_RDW`, but not as part of it.
  Section 19 is a counterexample across families: `mace_g_x` had the lowest loss in every band and inpainted 13 mm
  worse.
- **Reweighting the loss toward small noise is not a lever.** It does not lower the loss there, and it did not improve
  inpainting in section 14. A better score at small noise has to come from the network or the budget.

**What it does not show.**
- **Scope.** 9 models and 100 poses at one point. These are older networks of one family; the current `fact_RDW` and
  its seeds are not among them.
- **Correlation, not cause.** The models differ in many things at once.

## What it does not show

- **Scope.** One seed, 200 poses and one setting of the sampler (t34). The sampler's other settings were not re-tuned
  for a late start.
- **Skipping the high steps.** Whether skipping the steps above t = 0.4 is free in general (other settings, 1000
  poses, the test) was not checked. That belongs to the completion line, not to this one.
- **Denoising.** Not tested here.

## Where things are

- **Results.**
  - Logs: `~/data/experiments/ace/fisher_start/probe.log` and `probe_mean.log` (the control).
  - Per-pose metrics: `~/data/experiments/ace/fisher_start/results.pt` and `results_mean.pt`.
  - Branching: `~/data/experiments/completion/branching/run.log` and `results.pt` (per-pose metrics of the baseline,
    of the children at every tau and of the parents).
  - Band losses: `~/data/experiments/completion/loss_bands/run.log`, `loss_bands.json` (the 9 models with their
    inpainting numbers) and `weighting.log` (the 4 weighting variants).
- **Code.**
  - Scripts: `explore/ace_energy/fisher_start.py`, `explore/evaluation/completion_branching.py` and
    `explore/evaluation/loss_band_vs_completion.py`.
  - Sampler options: `rsgm_inpaint(start=..., renoise=..., stop=...)`, `resample_calls(start=...)`.
  - Tests: `tests/test_inpainting.py`.
