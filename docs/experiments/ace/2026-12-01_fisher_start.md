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
- **Code.**
  - Scripts: `explore/ace_energy/fisher_start.py` and `explore/evaluation/completion_branching.py`.
  - Sampler options: `rsgm_inpaint(start=..., renoise=..., stop=...)`, `resample_calls(start=...)`.
  - Tests: `tests/test_inpainting.py`.
