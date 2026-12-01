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
- **Code.**
  - Script: `explore/ace_energy/fisher_start.py`.
  - Sampler option: `rsgm_inpaint(start=...)`, `resample_calls(start=...)`.
  - Tests: `tests/test_inpainting.py`.
