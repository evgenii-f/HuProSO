# A diffusion time per joint: clean visible joints stay behind DPS guidance in completion

Plan of the second phase (criteria, predictions, the per-mask tables):
[attention_joint_time_plan.md](../attention_joint_time_plan.md). The code is on the branches
`experimental/joint-time` (commit 66c357f) and `experimental/attn-joint-time` (commit e661b1f), not merged into dev.
All numbers are on validation; no test was run.

## Summary

- **The idea.** An RSGM whose joints each have their own diffusion time (`time_per_joint`). A visible joint is given
  clean (time 0), and completion is the reverse process of the hidden joints alone: no guidance term, no backward
  pass, the conditional score comes from the network.
- **The prior survives the training** (MLP `fact_RDW_jt`, seed 10). The denoising loss at equal times is level above
  t = 0.02 and up to 1.0 higher at t = 0.002 (59.50 against 58.49); generation is level; with the protocol's DPS
  procedure the new model has the mean of `fact_RDW` (−0.12 [−0.72, +0.48] mm) and an energy score (ES) 1.32 mm worse.
- **The network uses clean joints**, at medium noise and not at the smallest: the loss on a hidden left leg falls from
  1.30 to 0.85 at t = 0.2 and from 9.63 to 9.53 at t = 0.002.
- **Completion with clean visible joints is behind DPS.** One pass (r 1): ES 45.88 against 42.48 mm (+3.40 [+2.79,
  +4.02]), the mean 110.51 against 86.61 mm at an APD of 9.76 against 6.29 cm. Five repeats (r 5) recover 1.37 mm of
  ES; 2.03 [1.42, 2.70] mm remain, most of it on the legs.
- **Three changes of the training or the path do not close the gap:** the order in which the hidden joints are decided
  (worse in ES and in the bound), a learned noise schedule (not better than its control with a fixed path), and the
  recipes log s per joint and connected masks (both lower the bound and ES; the first recipe stays).
- **Attention with a time per token (`attn_jt`, one seed)** gains 2.21 nats of the likelihood bound and 0.87 [0.17,
  1.60] mm of ES over the MLP: below the 1 mm fixed before the run. Against DPS it is 1.45 [0.77, 2.13] mm behind in ES
  and, contracted to the APD of DPS, 3.08 [2.18, 3.99] mm behind in the mean. Both questions of the plan are not met
  as fixed.
- **`attn_jt` under the protocol's sampler (2026-12-31, one setting, not tuned):** ES 43.42 mm, 0.93 [0.41, 1.45] mm
  behind `fact_RDW` and level with the MLP with a time per joint under the same sampler (−0.39 [−1.04, +0.27]). The
  guidance hardly moves it: against its own clean row ES −0.51 [−1.10, +0.07] mm, the APD stays at 7.67 cm and the
  mean at 95.49 mm. The legs stay behind with guidance as well (+3.28 and +2.63 mm), so the clean procedure is not
  what holds them back.
- **State.** Of step 4 of the plan only that item was run; the second seed and the 3DPW checks were not. `fact_RDW`
  with DPS guidance stays the procedure in use. The user stopped the line on 2027-01-02 on this result.

## Setup

**Model** (`hp.models.rsgm`, module doc). Joint j is noised by its own Brownian motion up to s(t_j); the network gets
the 19 times and returns the score per joint. A joint at t_j = 0 is an input without noise, has no term in the loss
and score 0. With the visible joints clean and the others at t, the scores of the others are those of
p_t(hidden | visible). With all times equal it is the model with one time.

- Training loss: a pose is one of three kinds with equal probabilities (`time_mix`): all joints at one time; a random
  part of the joints clean and the others at one time; every joint at its own time.
- `fact_RDW_jt` is `fact_RDW` (TimeResNet 1024×2, 30k steps × 4096, the PoseD-Flow split c10) with
  `time_per_joint=true`: 4,452,409 parameters against 4,433,977. Seed 10 was trained on the Mac (29.0 min).
- Completion: `hp.models.inpainting.rsgm_inpaint` with `clean=True`.

**Poses.** The PoseD-Flow validation split through `valid_poses()`: the first 1000 poses for the completions
(K = 10, the four occlusions, 400 steps on the EDM grid), `valid_poses(n=2000)[1000:]` for the gate of the second
phase (recipes and checkpoints are chosen there). The losses use all 8601 validation poses.

**Procedures** (`joint_time_check.py`):

| name | what |
|---|---|
| `clean_r1` | visible joints clean, reverse process of the hidden joints, 400 network calls per hypothesis |
| `clean_r5` | the same with 5 RePaint repeats per step (2000 calls) |
| `near_l50`, `far_l50` | `clean_r1` with the hidden joints going down in noise one rank after the other, 50 steps apart: those next to a visible joint first, or last |
| `learned` | the hidden joints along the path of a model with a learned noise schedule |
| `dps_r5` | the protocol's inpainting at equal times: DPS guidance 0.0493, no replacement, 5 repeats |

**Baseline.** The cached row of `fact_RDW` seed 10 with `dps_r5` (`cache/valid/fact_RDW_s10`), same poses, paired.

**Metrics**, on the hidden part (mm; APD in cm): MPVPE mean and best of 10 (the protocol); APD; ES, the energy score,
MPJPE mean − APD / 2; rms centre, the error of the centre of the hypotheses without the bias of K
(`center_error.py`); spread / centre, 1 for a calibrated spread. Intervals: 95% paired bootstrap over the poses, the
four occlusions kept together.

**The bound.** The gain over a zero score of the likelihood bound of the hidden joints given the visible ones along a
path, in nats (larger is better). It needs no sampler: 13 s per MLP on the Mac.

**Readings.** The criteria of the second phase were fixed before its step 1 and are in the plan. The docstring of
`joint_time_check.py` says the readings of the first phase were fixed before the run in this report; that text was
not kept, so the first phase is reported as measured.

## Results

### 1. Is the prior intact? (2026-12-14)

Denoising loss std(t)² |score − score of the kernel|² at equal times, per pose, both models on the same noised poses
(8601 validation poses):

| t | 0.002 | 0.005 | 0.01 | 0.02 | 0.05 | 0.1 | 0.2 | 0.5 | 1.0 |
|---|---|---|---|---|---|---|---|---|---|
| `fact_RDW` | 58.49 | 55.97 | 51.48 | 43.51 | 28.84 | 17.32 | 8.47 | 2.34 | 0.03 |
| `fact_RDW_jt` | 59.50 | 56.64 | 51.77 | 43.54 | 28.85 | 17.35 | 8.54 | 2.35 | 0.06 |
| difference | +1.01 | +0.67 | +0.28 | +0.03 | +0.01 | +0.02 | +0.06 | +0.01 | +0.02 |

The new model is level from t = 0.02 up and worse below it.

Generation (8601 samples, the rows of `scripts/evaluate_factorial.py`, both on the Mac):

| model | FID_val | FID_own | APD | dNN | Wasserstein (deg) | recall (deg) | precision (deg) | log-lik. (nats) |
|---|---|---|---|---|---|---|---|---|
| `fact_RDW` s10 | 0.0384 | 0.0091 | 14.77 | 0.0733 | 14.57 | 11.91 | 11.92 | 137.07 |
| `fact_RDW_jt` s10 | 0.0417 | 0.0101 | 14.58 | 0.0746 | 14.55 | 11.95 | 11.82 | 135.97 |

Generation is level (FID_val 0.0417 ± 0.0027 against 0.0384 ± 0.0024); the log-likelihood is 1.1 nats lower.

### 2. Does the network use clean joints?

The same loss on the hidden joints of an occlusion: `fact_RDW` with all joints noised / `fact_RDW_jt` with all joints
noised / `fact_RDW_jt` with the visible joints clean.

| t | left leg | legs | arms | trunk |
|---|---|---|---|---|
| 0.002 | 9.49 / 9.63 / 9.53 | 18.68 / 18.99 / 18.86 | 24.63 / 25.03 / 24.92 | 15.16 / 15.48 / 15.36 |
| 0.01 | 8.59 / 8.56 / 8.29 | 16.86 / 16.85 / 16.51 | 22.32 / 22.50 / 22.08 | 12.36 / 12.51 / 12.12 |
| 0.05 | 4.54 / 4.53 / 4.18 | 8.85 / 8.87 / 8.25 | 14.05 / 14.06 / 13.21 | 6.02 / 6.05 / 4.88 |
| 0.2 | 1.28 / 1.30 / 0.85 | 2.53 / 2.56 / 1.99 | 4.63 / 4.64 / 4.04 | 1.59 / 1.61 / 0.89 |
| 0.5 | 0.37 / 0.37 / 0.24 | 0.74 / 0.74 / 0.56 | 1.31 / 1.32 / 1.13 | 0.45 / 0.46 / 0.27 |

Clean visible joints lower the loss of the new model at every level up to t = 0.5: by 13% (arms) to 45% (trunk) at
t = 0.2, by about 1% at t = 0.002, where it stays above that of `fact_RDW`.

### 3. Completion with clean visible joints, and the order of the hidden joints

Validation, 1000 poses × 4 occlusions, K = 10.

| model, procedure | MPVPE mean | best of 10 | APD (cm) | ES | rms centre | ES against the last row |
|---|---|---|---|---|---|---|
| `fact_RDW_jt`, `clean_r1` | 110.51 | 55.48 | 9.76 | 45.88 | 105.4 | +3.40 [+2.79, +4.02] |
| `fact_RDW_jt`, `near_l50` | 111.09 | 58.93 | 9.03 | 49.65 | 115.1 | +7.17 [+6.36, +7.98] |
| `fact_RDW_jt`, `far_l50` | 112.44 | 56.76 | 9.94 | 46.88 | 108.0 | +4.39 [+3.75, +5.00] |
| `fact_RDW_jt`, `dps_r5` | 86.49 | 48.60 | 6.00 | 43.80 | 99.4 | +1.32 [+0.83, +1.79] |
| `fact_RDW`, `dps_r5` (cached) | 86.61 | 47.80 | 6.29 | 42.48 | 96.6 | |

- `clean_r1` is 3.40 mm behind in ES and 23.90 [23.00, 24.78] mm in the mean, with hypotheses 3.5 cm wider. The gap
  of the centre is largest on the legs (centre K +11.61 mm left leg, +10.91 legs, +7.58 arms, +2.41 trunk).
- Deciding the joints one rank after the other is worse than all together, in either order.
- The same sampler on both priors (`dps_r5`) gives the same mean; ES is 1.32 mm worse on the new model.

The bound along the same paths (nats, 1000 poses, one noise draw):

| path | left leg | legs | arms | trunk | all | against `clean_r1` |
|---|---|---|---|---|---|---|
| `clean_r1` | 20.53 | 41.23 | 48.88 | 41.18 | 37.95 | |
| `near_l50` | 19.36 | 38.21 | 40.64 | 40.57 | 34.69 | −3.26 [−3.38, −3.14] |
| `far_l50` | 19.25 | 37.87 | 37.18 | 40.36 | 33.66 | −4.29 [−4.44, −4.14] |

The bound has `clean_r1` first, as ES does; it orders the two staggered paths the other way round than ES.

### 4. A learned noise schedule (2026-12-15)

`fact_RDW_sched`: `time_schedule=32` (log s of each joint is a monotone piecewise linear function of a path
parameter on 32 bins, learned with the network by the likelihood bound along the path), `time_mix=[1,1,0]`.
`fact_RDW_sched_fixed`: the same loss with the path kept at its start (all joints together). Both seed 10, trained
on a server (4.5 and 2.6 min).

| model | procedure | MPVPE mean | APD (cm) | ES | bound of the hidden joints (nats) |
|---|---|---|---|---|---|
| `fact_RDW_sched` | `learned` | 129.80 | 12.17 | 50.29 | 37.16 |
| `fact_RDW_sched` | `clean_r1` | 140.61 | 13.54 | 50.82 | 35.19 |
| `fact_RDW_sched` | `dps_r5` | 86.61 | 6.38 | 42.03 | |
| `fact_RDW_sched_fixed` | `learned` (= all together) | 125.23 | 11.45 | 49.68 | 36.87 |
| `fact_RDW_sched_fixed` | `dps_r5` | 86.84 | 6.30 | 42.77 | |
| `fact_RDW_jt` | `clean_r1` | 110.51 | 9.76 | 45.88 | 37.95 |

- **The learned path.** Spine 3, 2, 1 and the collars are decided first (mean lead −0.142 to −0.050 of the path),
  elbows and wrists last (+0.055 to +0.088); hips, knees, ankles, neck, shoulders and head stay within ±0.03.
- **On its own model the learned path is better than all joints together:** +1.97 [1.90, 2.04] nats, on arms and
  trunk (+3.49 and +4.05), ES 50.29 against 50.82 mm.
- **Against the control with a fixed path it is not:** ES 50.29 against 49.68 mm, and the bound of the whole pose
  along each model's own path (8601 poses, 8 noise draws, lower is better) is 186.51 against 186.93 nats, a
  difference of 0.42 [−0.06, +0.89].
- Both schedule models are 3.8 to 4.4 mm of ES behind `fact_RDW_jt` with clean joints. Their training differs from
  that of `fact_RDW_jt` in two more ways: no poses with every joint at its own time (`time_mix=[1,1,0]`), and the
  loss is the bound, which weights the noise levels differently.
- With DPS at equal times `fact_RDW_sched` is level with `fact_RDW` (ES −0.45 [−1.01, +0.12] mm); the control has
  ES 42.77 mm.

### 5. Repeats with clean visible joints (step 0, 2026-12-16)

| model, procedure | ES | rms centre | spread / centre | MPVPE mean | APD (cm) |
|---|---|---|---|---|---|
| `fact_RDW_jt`, `clean_r1` | 45.88 | 105.4 | 1.06 | 110.51 | 9.76 |
| `fact_RDW_jt`, `clean_r5` | 44.52 | 101.8 | 0.87 | 95.42 | 7.45 |
| `fact_RDW`, `dps_r5` | 42.48 | 96.6 | 0.79 | 86.61 | 6.29 |

Repeats gain 1.37 [0.85, 1.89] mm of ES. Against DPS 2.03 [1.42, 2.70] mm remain: 3.60 [2.32, 4.95] on the legs and
2.56 [1.18, 4.02] on the left leg. Every later clean row is r 5.

### 6. The recipe, on the MLP (step 1, 2026-12-17)

Five trainings on workstation1, seeds 10 and 11. B: the network gets log s / 4 per joint instead of t
(`net_level=log_s`). C: B, and half of the poses with clean joints hide one or two connected parts of the body
(`time_parts=0.5`). Rule (before the run): a recipe replaces the simpler one if the bound on the gate poses rises by
more than 0.2 nats and by more than the two seeds differ.

| recipe | gate s10 / s11 (nats) | control masks (nats) | ES | rms centre | MPVPE mean | best of 10 | APD (cm) |
|---|---|---|---|---|---|---|---|
| A `fact_RDW_jt` | 38.05 / 38.18 | 43.5 | 44.80 | 102.5 | 95.36 | 51.28 | 7.37 |
| B `fact_RDW_jtl` | 37.00 / 36.70 | 42.1 | 47.18 | 106.3 | 92.50 | 52.94 | 6.33 |
| C `fact_RDW_jtl_tree` | 36.76 / 36.42 | 42.1 | 47.03 | 105.5 | 92.98 | 52.85 | 6.45 |
| A contracted to the APD of B | | | 46.00 | 103.9 | 90.79 | 51.29 | 6.34 |

Gate: the best checkpoint of each run on the gate poses. Completion: `clean_r5`, final weights, the mean of the two
seeds, the 1000 completion poses.

- **A stays.** B − A: −1.27 [−1.36, −1.17] nats and ES +2.38 [+1.99, +2.76] mm. C − B: −0.26 [−0.31, −0.20] nats and
  ES −0.15 [−0.40, +0.11] mm.
- **The lower mean of B is its smaller spread.** With the 10 hypotheses of A contracted towards their mean rotation
  to the APD of B (one factor, no model run), A is better in the mean as well: −1.71 [−2.12, −1.26] mm.
- B − A per band of t (nats): −0.47 below 0.002, −0.33 at 0.002 to 0.01, −0.34 at 0.01 to 0.05, −0.10 at 0.05 to 0.2,
  −0.06 above.

### 7. Attention with a time per token (steps 2 and 3, 2026-12-17)

`attn_jt`: the transformer of the [attention report](2026-12-01_attention_score_network.md) (19 tokens, width 256,
4 blocks, tree bias) with AdaLN per token from its own level and a learned embedding for a clean joint; recipe A,
seed 10, 30k steps, 2.43 h on workstation2. Checkpoint by the rule: the highest bound on the gate poses.

| checkpoint (steps) | 5k | 10k | 15k | **20k** | 25k | 30k | MLP A (mean of 2 seeds) |
|---|---|---|---|---|---|---|---|
| gate (nats) | 39.53 | 40.07 | 40.29 | **40.33** | 40.30 | 40.32 | 38.12 |

Against the MLP the bound is +2.21 [+2.08, +2.34] nats; +1.61 of it lies below t = 0.002, where no model is trained.

| model, procedure | ES | rms centre | spread / centre | MPVPE mean | best of 10 | APD (cm) |
|---|---|---|---|---|---|---|
| `attn_jt` s10, `clean_r5` | 43.93 | 99.9 | 0.92 | 95.28 | 50.85 | 7.52 |
| MLP A, `clean_r5` (mean of 2 seeds) | 44.80 | 102.5 | 0.85 | 95.36 | 51.28 | 7.37 |
| `fact_RDW`, `dps_r5` | 42.48 | 96.6 | 0.79 | 86.61 | 47.80 | 6.29 |
| `attn_jt` contracted to the APD of DPS | 45.22 | 101.4 | 0.76 | 89.69 | 50.80 | 6.29 |
| MLP A contracted to the APD of DPS | 46.06 | 104.0 | 0.72 | 90.62 | 51.31 | 6.29 |

- **Question 1 (does attention help in this training?) is not met as fixed:** ES −0.87 [−1.60, −0.17] mm, the
  threshold was 1 mm. The interval excludes 0 and the legs are not worse.
- **Question 2 (does it reach the procedure in use?) is not met:** ES +1.45 [+0.77, +2.13] mm against DPS. Per mask:
  left leg +2.91, legs +3.95, arms −0.32, trunk −0.75.
- **At the APD of DPS** the mean is 89.69 against 86.61 mm: +3.08 [+2.18, +3.99].
- **The gate had the sign and overstated the size:** +2.21 nats went with −0.87 mm of ES, and in step 1 −1.27 nats
  with +2.38 mm. The levels below the training floor move the bound and not the completions.

### 8. `attn_jt` under the protocol's sampler (step 4, one item, 2026-12-31)

Is the gap of `attn_jt` the network as a prior, or the procedure with clean joints? The checkpoint of section 7
(20k steps) under `dps_r5` at equal times: the setting of the cached row of `fact_RDW` (guidance 0.0493, 5 repeats),
one setting, not tuned for this network. 49 min on workstation2 (a shared GPU). The reading was fixed before the run:
level with `fact_RDW` if the upper end of the interval of ES is below +1 mm, better if below 0.

| model, procedure | ES | rms centre | spread / centre | MPVPE mean | best of 10 | APD (cm) |
|---|---|---|---|---|---|---|
| `attn_jt` s10, `dps_r5` | 43.42 | 98.7 | 0.94 | 95.49 | 49.91 | 7.67 |
| `attn_jt` s10, `clean_r5` | 43.93 | 99.9 | 0.92 | 95.28 | 50.85 | 7.52 |
| MLP A s10, `dps_r5` | 43.80 | 99.4 | 0.74 | 86.49 | 48.60 | 6.00 |
| MLP A s10, `clean_r5` | 44.52 | 101.8 | 0.87 | 95.42 | 51.22 | 7.45 |
| `fact_RDW`, `dps_r5` | 42.48 | 96.6 | 0.79 | 86.61 | 47.80 | 6.29 |
| `attn_jt` `dps_r5` contracted to the APD of DPS | 44.92 | 100.3 | 0.77 | 89.25 | 49.79 | 6.29 |

Paired differences of `attn_jt` with `dps_r5` (mm; APD in cm):

| masks | − `fact_RDW` DPS: ES | MPVPE mean | APD | − MLP A DPS: ES | − its clean row: ES | APD |
|---|---|---|---|---|---|---|
| all | +0.93 [+0.41, +1.45] | +8.88 [+8.24, +9.55] | +1.38 [+1.31, +1.45] | −0.39 [−1.04, +0.27] | −0.51 [−1.10, +0.07] | +0.15 [+0.08, +0.23] |
| left leg | +3.28 [+2.16, +4.44] | +10.62 [+9.26, +11.90] | +1.34 [+1.22, +1.46] | +2.03 [+0.57, +3.39] | +0.37 [−0.84, +1.66] | −0.10 [−0.22, +0.03] |
| legs | +2.63 [+1.66, +3.65] | +14.84 [+13.63, +16.12] | +2.26 [+2.14, +2.39] | +0.39 [−0.92, +1.70] | −1.32 [−2.41, −0.23] | +0.32 [+0.17, +0.47] |
| arms | −1.30 [−2.09, −0.48] | +7.29 [+6.02, +8.50] | +1.39 [+1.29, +1.48] | −2.73 [−3.83, −1.64] | −0.98 [−2.24, +0.17] | +0.34 [+0.17, +0.49] |
| trunk | −0.88 [−1.37, −0.38] | +2.79 [+2.05, +3.51] | +0.53 [+0.49, +0.57] | −1.23 [−1.78, −0.70] | −0.12 [−0.50, +0.25] | +0.05 [+0.02, +0.09] |

- **Not level by the reading fixed before the run:** ES +0.93 mm against `fact_RDW`, the upper end is +1.45 mm.
- **Level with the MLP with a time per joint under the same sampler** (−0.39 [−1.04, +0.27] mm; that MLP is +1.32
  [+0.78, +1.88] mm behind `fact_RDW`). Both networks trained with a time per joint are about 1 mm behind as priors.
- **The guidance hardly acts on `attn_jt`.** Against its clean row the APD moves by +0.15 cm and the mean by +0.21
  [−0.62, +1.00] mm. On the MLP the same change of procedure narrows the APD by 1.45 cm and lowers the mean by 8.93
  mm (ES −0.71 [−1.13, −0.28]). The transformer with one time did not respond to more repeats either
  ([attention report](2026-12-01_attention_score_network.md)).
- **The legs are behind with guidance as well** (left leg +3.28, legs +2.63 mm against `fact_RDW`), arms and trunk
  are better (−1.30 and −0.88 mm). The clean procedure is not what holds the legs back.
- **At the APD of DPS** the mean is 89.25 against 86.61 mm: +2.64 [+2.01, +3.28] (left leg +4.29, legs +6.34, arms
  −0.53, trunk +0.46). At the APD of the MLP under DPS (6.01 cm) it is +1.58 [+0.76, +2.39] mm behind that MLP.

## Conclusions

- A model with a time per joint is a working conditional: it completes poses without guidance and without a backward
  pass, with a wider and better calibrated spread (spread / centre 0.85 to 1.06 against 0.79). Its centre is worse
  than that of `fact_RDW` with DPS guidance, on the legs most, with the MLP and with attention.
- The protocol's mean follows the spread; at the APD of DPS the mean is still 3.1 mm (`attn_jt`) and 4.0 mm (MLP)
  behind.
- The order of the joints, a learned schedule, log s per joint and connected masks did not help. The likelihood
  bound is a usable cheap gate for the sign of a change, not for its size.
- As priors under the protocol's sampler both networks trained with a time per joint are about 1 mm of ES behind
  `fact_RDW` (MLP +1.32, `attn_jt` +0.93), and the clean procedure costs 0.5 to 0.7 mm more. The gap of the legs is
  there with either procedure.
- `fact_RDW` with DPS guidance stays the procedure in use. The user stopped the line on 2027-01-02: no further runs
  are planned. What was left untried is listed below.

## What it does not show

- **One seed** of `fact_RDW_jt` in the first phase, of the schedule models and of `attn_jt`; two seeds of the MLP
  recipes.
- **Validation only**, and the criteria of the first phase are not on file (Setup). Validation and the AMASS test have
  disagreed in sign for gains of this size.
- **Cost was not compared at equal budget.** `clean_r1` uses 400 network calls without a backward pass, `dps_r5` 2000
  with one; `clean_r5` uses 2000 without.
- **Not tried:** the connected masks without log s; a transformer of another size or with more dropout; body-part
  tokens; local attention on the tree; of step 4 of the plan the second seed and the 3DPW checks; a guidance or a
  number of repeats tuned for `attn_jt` (section 8 is one setting, that of `fact_RDW`); a factorial over the training
  factors of the model with a time per joint (share of clean joints, masks, floor of the levels, loss weight), which
  was considered on 2026-12-31 and not run.
- **Not rerun for this report:** `joint_time_tables.py bands --recompute`, `run2` and `run4` (they need the models on
  a GPU; the run of section 8 was made by the launcher `run_step4_dps.py`, of which `run4` is the copy);
  the tables of the second phase were recomputed from the stored completions and bounds and agree with the stored
  ones.

## Where things are

- **Code:** `src/hp/models/rsgm.py` (`time_per_joint`, `time_mix`, `time_parts`, `time_schedule`),
  `src/hp/models/inpainting.py` (`clean`, `order`, `lag`, `path`), `scripts/train_rsgm_posedflow.py` (the configs
  named above).
- **Scripts** (`explore/evaluation/completion_diagnostics/`): `joint_time_check.py` (sections 1 to 4),
  `joint_time_gate.py` (the bound on the gate poses and the control masks), `joint_time_tables.py` (sections 5 to 8:
  `step0`, `rule1`, `pairs1`, `dial1`, `bands`, `gate2`, `pairs2`, `run4`, `pairs4`), `center_error.py`,
  `clean_visible_probe.py` (the probe without training that preceded the line).
- **First phase:** `~/data/experiments/joint_time/` on the Mac: the runs `rsgm_posedflow_fact_RDW_jt_s10`,
  `rsgm_posedflow_fact_RDW_sched_s10`, `rsgm_posedflow_fact_RDW_sched_fixed_s10`; `checks/` (completions, logs and
  `summary_*.json`), `checks_fact_RDW_sched*/`, `check_sched*.log`, `responses*.jsonl`.
- **Second phase:** `~/data/experiments/attn_joint_time/` on the Mac: the runs `rsgm_posedflow_fact_RDW_jt_s11`,
  `rsgm_posedflow_fact_RDW_jtl_s1?`, `rsgm_posedflow_fact_RDW_jtl_tree_s1?`, `rsgm_posedflow_attn_jt_s10`; `step0/`,
  `step1/`, `step2/`, `step4/` (completions and the stored tables), `gate/` (the bounds per checkpoint). The scratch
  scripts next to the tables there (`pairs.py`, `dial.py`, `bands.py`, `rule.py`, `gate_rule.py`, `run_step2.py`,
  `run_step4_dps.py`) are replaced by `joint_time_tables.py`. Section 8 also reads
  `~/data/experiments/joint_time/checks/dps_r5` (the MLP under DPS, first phase).
- **Baseline:** `~/data/experiments/completion/cache/valid/fact_RDW_s10`.
