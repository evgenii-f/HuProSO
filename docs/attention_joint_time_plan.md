# A joint transformer trained with a time per joint (`attn_jt`, plan)

Status: agreed 2026-12-16; steps 0 to 3 done (2026-12-17). Question 1 is not met as fixed (ES −0.87 mm, the threshold
was 1 mm), question 2 is not met. Of step 4 one item was run on 2026-12-31 at the user's request (DPS r 5 at equal
times: +0.93 mm of ES behind `fact_RDW`); the second seed and the 3DPW checks were not. The user stopped the line on
2027-01-02. Earlier lines it joins:
[attention over the joints](experiments/2026-12-01_attention_score_network.md) (branch `experimental/attention-score`)
and the time per joint (branch `experimental/joint-time`, commit 66c357f). Report of both phases:
[time per joint](experiments/2026-12-14_time_per_joint.md).

## Question

Does self-attention over the joints complete poses better than the MLP once the training fits it: every token has its
own noise level, and the visible joints are given clean instead of through DPS guidance and repeats?

## Why now

Validation, 1000 poses, K = 10. ES is the energy score, rms centre the error of the centre without the bias of K.

| model and procedure | ES (mm) | rms centre (mm) | spread / centre | APD (cm) |
|---|---|---|---|---|
| `fact_RDW`, DPS r 5, guidance 0.049 (the row to reach) | 42.48 | 96.65 | 0.79 | 6.29 |
| `fact_RDW`, DPS r 5, t91 | 43.19 | 99.99 | 0.79 | 6.43 |
| `attn`, DPS r 5, t91 | 43.56 | 100.99 | 0.94 | 7.76 |
| `fact_RDW_jt` (MLP, time per joint), clean visible joints, r 1 | 45.88 | 105.44 | 1.06 | 9.76 |

- **`attn` was level in ES, not worse** (+0.37 [−0.24, +0.96] mm at t91). It lost where conditioning goes through
  repeats: at r 15 it is 2.29 mm worse, and it is worse on the legs at both points.
- **`fact_RDW_jt` learned a calibrated conditional with a worse centre.** It is 3.4 mm behind in ES.
- **Two weak points of that training**, neither tested:
  1. The MLP gets the raw t_j. A clean joint (0) and a joint at t = 0.01 differ by 0.01 in an input next to 171 rotation
     entries. In log s / 4 they are −3.72 and −1.97. (`attn` was trained on t as well, but through a sinusoidal
     embedding of 1000 t, which separates the two.)
  2. Its clean joints are drawn independently, so connected hidden parts are almost never seen. Of the 41M training
     poses with clean joints (Monte Carlo, approximate; each column as if all masks were drawn that way):

     | hidden: the whole group and at most 2 more joints | independent masks | 1 or 2 connected parts |
     |---|---|---|
     | left leg | 32k | 640k |
     | legs | 2k | 520k |
     | arms | 3k | 165k |
     | trunk | 6k | 11k |

## The gate: a likelihood bound, no sampler

`joint_time_check.py` has it: the gain over a zero score, in nats, of log p(hidden | visible) along the reverse path with
clean visible joints. Larger is better.

- **It ordered the three existing models as their completions did:** 37.95, 36.87, 35.19 nats against ES 45.88, 49.77,
  50.82 mm. Three models only, two of them trained with another loss.
- **It is cheap and quiet:** 13 s per MLP on the Mac, about 2 min per checkpoint of `attn_jt` (so on the server).
  Another noise draw moves it by −0.03 [−0.10, +0.05] nats.
- **The poses matter more:** `fixed` against `jt` is −1.08 nats on the completion poses and −0.83 [−1.08, −0.60] on the
  gate poses below.

**Gate poses:** `valid_poses(n=2000)[1000:]`, disjoint from the 1000 completion poses. Recipes and checkpoints are
chosen on them. `fact_RDW_jt` s10 (EMA weights, as everywhere here) has 38.05 nats there
(left leg 20.59, legs 41.32, arms 49.13, trunk 41.18).

**Control masks:** the same bound on four masks outside the protocol (right arm; left arm and right leg; head, neck and
spine; 8 joints drawn once). Reported, not used to choose: they show whether a recipe only fits the protocol's masks.

## Steps

**0. Is it the sampler?** Done 2026-12-16 on the Mac, no training: 5 repeats with clean visible joints (`clean_r5`) on
`fact_RDW_jt`, the 1000 completion poses.

| procedure | ES (mm) | rms centre (mm) | spread / centre | MPVPE mean (mm) | APD (cm) |
|---|---|---|---|---|---|
| `fact_RDW_jt`, clean, r 1 | 45.88 | 105.4 | 1.06 | 110.51 | 9.76 |
| `fact_RDW_jt`, clean, r 5 | 44.52 | 101.8 | 0.87 | 95.42 | 7.45 |
| `fact_RDW`, DPS r 5 | 42.48 | 96.6 | 0.79 | 86.61 | 6.29 |

- Repeats gain 1.37 [0.85, 1.89] mm of ES, so part of the gap is the sampler.
- 2.03 [1.42, 2.70] mm remain, most on the legs (3.60 [2.32, 4.95]) and the left leg (2.56 [1.18, 4.02]).
- **The clean row of every later model is r 5.**

**1. The recipe, on the MLP.** A grid of 5 trainings, 2.6 to 4.5 min each on a server (measured on the two schedule
models), about 20 min in all:

| config | change | seeds to train |
|---|---|---|
| A `fact_RDW_jt` | none | 11 (10 exists) |
| B `fact_RDW_jtl` | `net_level=log_s`: log s / 4 per joint, for a noisy joint not below its value at t = 0.002 | 10, 11 |
| C `fact_RDW_jtl_tree` | B, and half of the masks hide 1 or 2 connected parts of random size | 10, 11 |

Rule: B replaces A, then C the winner, if the bound on the gate poses (mean of the two seeds, four occlusions) rises by
more than 0.2 nats and by more than the two seeds differ. Otherwise the simpler one stays.

Why the level of a noisy joint has a floor: the training starts at t = 0.002, the sampler goes down to 0.0002. Below
0.002 the network has only seen clean joints, and their outputs are not trained.

Result (2026-12-17, trained on workstation1, evaluated on the Mac): **A stays**, both changes lower the bound.

| recipe | gate s10 / s11 (nats) | control masks | ES (mm) | rms centre (mm) | MPVPE mean (mm) | best of 10 (mm) | APD (cm) |
|---|---|---|---|---|---|---|---|
| A `fact_RDW_jt` | 38.05 / 38.18 | 43.5 | 44.80 | 102.5 | 95.36 | 51.28 | 7.37 |
| B `fact_RDW_jtl` | 37.00 / 36.70 | 42.1 | 47.18 | 106.3 | 92.50 | 52.94 | 6.33 |
| C `fact_RDW_jtl_tree` | 36.76 / 36.42 | 42.1 | 47.03 | 105.5 | 92.98 | 52.85 | 6.45 |
| A contracted to the APD of B | | | 46.00 | 103.9 | 90.79 | 51.29 | 6.34 |

Gate: the best checkpoint of each run (30k steps, B s11 20k). Completion: clean r 5 with the final weights, the mean of
the two seeds, the 1000 completion poses.

- **B − A:** −1.27 [−1.36, −1.17] nats, ES +2.38 [+1.99, +2.76] mm. Of the 1.30 nats between the final weights
  0.47 lie below t = 0.002, where no model is trained; the rest is spread over the trained levels, most of it below
  t = 0.05 (angles of a few degrees and less). So it is not an artefact of the floor.
- **C − B:** −0.26 [−0.31, −0.20] nats, ES −0.15 [−0.40, +0.11] mm. The connected masks move the bound between the
  masks (trunk +0.97, arms −0.99, legs −0.65, left leg −0.35) and do not help the legs, for which they were made. The
  connected masks without log s were not trained.
- **The lower MPVPE mean of B is its smaller spread.** With the 10 samples of A contracted towards their mean rotation
  (one factor for all poses and masks, no model run) to the APD of B, A is better in the mean as well: −1.71 [−2.12,
  −1.26] mm, ES −1.18 [−1.55, −0.80]. Not on the left leg alone (mean +3.79 mm, where its APD stays 1.27 cm higher).
- **The gate ordered the recipes as ES does:** A before B and C, and B and C close.
- **Evidence missed when B was planned:** log s at the input had not helped the model with one time either
  ([score networks](experiments/2026-11-14_score_network_architectures.md), sections 6 and 25).

**2. `attn_jt`, seed 10.** One training, the recipe of step 1 (A: `attn_jt`).

- The network of `attn` (19 tokens, width 256, 4 blocks, dropout 0.1, tree bias, lr 1e-3, 1000 warmup steps, 30k x
  4096). New: AdaLN per token from its own level, and a learned embedding for a clean joint.
- About 1.3 h on workstation2: 1.23 h of `attn` times 1.09, the ratio of a prototype on the Mac. Not measured on CUDA.
- Checkpoint: of the EMA weights every 5k steps, the one with the highest bound on the gate poses. The same for the
  MLPs. (`attn` overfitted from 7-18k steps on.)

Result (2026-12-17, trained on workstation2 in 2.43 h, not the 1.3 h estimated; gate and completion on workstation1:
70 s per checkpoint and 21 min). The validation loss is flat from 19k steps on (5.13 to 5.14), no overfitting.

| checkpoint (steps) | 5k | 10k | 15k | **20k** | 25k | 30k | MLP, recipe A (mean of 2 seeds) |
|---|---|---|---|---|---|---|---|
| gate, protocol masks (nats) | 39.53 | 40.07 | 40.29 | **40.33** | 40.30 | 40.32 | 38.12 |
| control masks (nats) | 44.98 | 45.78 | 46.11 | 46.13 | 46.15 | 46.15 | 43.52 |

- **Chosen: 20k**, by the rule. 15k to 30k lie within 0.04 nats.
- **Against the MLP: +2.21 [+2.08, +2.34] nats** (left leg +1.86, legs +2.70, arms +2.76, trunk +1.52; control masks
  +2.61).
- **Most of it lies where no model is trained.** Per band of t: below 0.002 +1.61 [+1.53, +1.69]; 0.002 to 0.01
  +0.48; 0.01 to 0.05 −0.22 [−0.29, −0.16]; 0.05 to 0.2 +0.12; 0.2 to 1 +0.22. Above t = 0.01 the two networks differ
  by +0.12 nats. Below 0.002 the MLP is worse than a zero score (−1.91 nats), the attention network less so (−0.30).

**3. Completion, validation.** The clean row of `attn_jt` and of the best MLP on the 1000 completion poses, whatever the
gate says: it is cheap (an estimate from the speed of `attn`: 5 min per model at r 1, 20 at r 5), and it tests the
gate itself.

Result (2026-12-17; `attn_jt` s10 at 20k steps, the MLP with its final weights, clean r 5, 1000 completion poses):

| model and procedure | ES (mm) | rms centre (mm) | spread / centre | MPVPE mean (mm) | best of 10 (mm) | APD (cm) |
|---|---|---|---|---|---|---|
| `attn_jt` s10, clean r 5 | 43.93 | 99.9 | 0.92 | 95.28 | 50.85 | 7.52 |
| MLP recipe A, clean r 5 (mean of 2 seeds) | 44.80 | 102.5 | 0.85 | 95.36 | 51.28 | 7.37 |
| `fact_RDW`, DPS r 5 | 42.48 | 96.6 | 0.79 | 86.61 | 47.80 | 6.29 |
| `attn_jt` contracted to the APD of DPS | 45.22 | 101.4 | 0.76 | 89.69 | 50.80 | 6.29 |
| MLP recipe A contracted to the APD of DPS | 46.06 | 104.0 | 0.72 | 90.62 | 51.31 | 6.29 |

Paired differences, mm (APD in cm):

| masks | `attn_jt` − MLP: ES | MPVPE mean | APD | `attn_jt` − DPS: ES | at equal APD: MPVPE mean |
|---|---|---|---|---|---|
| all | −0.87 [−1.60, −0.17] | −0.07 [−1.05, +0.87] | +0.14 [+0.05, +0.24] | +1.45 [+0.77, +2.13] | +3.08 [+2.18, +3.99] |
| left leg | +0.38 [−0.97, +1.67] | −5.57 [−7.31, −3.93] | −1.13 [−1.30, −0.95] | +2.91 [+1.50, +4.27] | +4.94 [+3.35, +6.55] |
| legs | +0.11 [−1.24, +1.44] | +3.76 [+2.22, +5.33] | +0.67 [+0.51, +0.85] | +3.95 [+2.65, +5.21] | +7.11 [+5.52, +8.69] |
| arms | −2.35 [−3.96, −0.72] | +2.71 [+0.20, +5.05] | +0.88 [+0.68, +1.08] | −0.32 [−1.74, +1.21] | −0.20 [−2.45, +2.21] |
| trunk | −1.61 [−2.18, −1.04] | −1.20 [−2.00, −0.44] | +0.15 [+0.10, +0.20] | −0.75 [−1.28, −0.24] | +0.47 [−0.30, +1.23] |

- **Question 1 is not met as fixed:** ES is lower by 0.87 mm, the threshold was 1 mm. The interval excludes 0 and the
  legs are not worse. Against the single seeds of the MLP: −0.59 [−1.33, +0.11] (s10) and −1.15 [−1.89, −0.42] (s11).
  One seed of `attn_jt`.
- **Question 2 is not met:** +1.45 mm of ES behind DPS, the upper end is above +1 mm. On arms and trunk it is level or
  better, on the legs 3 to 4 mm behind.
- **The legs are the gap, with either network.** The MLP is 2.5 and 3.8 mm behind DPS there, the attention network 2.9
  and 4.0. Attention gains on arms and trunk, where `attn` was already better with DPS (−1.5 and −1.2 mm).
- **The mean follows the spread, mask by mask:** where the APD of `attn_jt` is lower than the MLP's (left leg) its mean
  is lower, where it is higher (legs, arms) its mean is higher. At the APD of DPS the mean is 0.93 [−0.01, 1.90] mm
  below the MLP's and 3.08 mm above that of DPS.
- **The gate had the sign and overstated the size.** +2.21 nats went with −0.87 mm of ES; in step 1, −1.27 nats went
  with +2.38 mm. The bound below t = 0.002 (angles far below a degree) moves it and not the completions, and per mask
  the bands do not follow ES either (legs gain 0.4 nats above t = 0.05 and nothing in ES). A later gate should leave
  out the levels below the training floor.
- Step 4 was not run then; one item of it followed on 2026-12-31 (below), and the user stopped the line on
  2027-01-02.

**4. Only if question 1 below holds.** Seed 11 (1.3 h); DPS r 5 at equal times, to see whether the prior is intact
(about 45 min); the bound and the denoising loss per band on the 3DPW validation poses, against `fact_RDW` s10 and the
MLP. The cascade kx123 gained 7 mm on the AMASS test and lost 20 mm on 3DPW, so this comes before any test.

Result of the one item run (2026-12-31, at the user's request although question 1 was not met; `attn_jt` s10 at 20k
steps, DPS r 5 at equal times with the guidance of the `fact_RDW` row, 0.0493, not tuned; 49 min on workstation2).
Reading fixed before the run: level with `fact_RDW` if the upper end of the interval of ES is below +1 mm.

| model, procedure | ES (mm) | MPVPE mean (mm) | best of 10 (mm) | APD (cm) |
|---|---|---|---|---|
| `attn_jt` s10, DPS r 5 | 43.42 | 95.49 | 49.91 | 7.67 |
| `attn_jt` s10, clean r 5 | 43.93 | 95.28 | 50.85 | 7.52 |
| MLP recipe A s10, DPS r 5 | 43.80 | 86.49 | 48.60 | 6.00 |
| `fact_RDW`, DPS r 5 | 42.48 | 86.61 | 47.80 | 6.29 |

- **Not level:** ES +0.93 [+0.41, +1.45] mm against `fact_RDW` (left leg +3.28, legs +2.63, arms −1.30, trunk −0.88).
- **Level with the MLP with a time per joint under the same sampler:** −0.39 [−1.04, +0.27] mm.
- **The guidance hardly acts on it:** against its own clean row ES −0.51 [−1.10, +0.07] mm, APD +0.15 cm, mean +0.21
  mm (the MLP: APD −1.45 cm, mean −8.93 mm). At the APD of DPS its mean is +2.64 [+2.01, +3.28] mm behind.
- So the clean procedure is not what holds `attn_jt` back; the tables are in section 8 of the report.

No test run is part of this plan.

## Criteria (fixed before step 1)

Paired over the poses, 95% bootstrap over the poses with the four occlusions kept together.

| question | comparison | holds if |
|---|---|---|
| 1. Does attention help in this training? | clean row, `attn_jt` against the best MLP | ES lower by at least 1 mm, the interval excludes 0, and neither left leg nor legs is worse by more than 1 mm |
| 2. Does it reach the procedure in use? | clean row of `attn_jt` against `fact_RDW`, DPS r 5, guidance 0.049 | level: the upper end of the interval below +1 mm; better: below 0 |

- **Why 1 mm:** two seeds of `fact_RDW` differ by 0.10 mm in ES (0.6 on one occlusion), and the interval of the poses
  is about ±0.6 mm.
- **Why the legs apart:** `attn` was worse there (+3.0 and +1.2 mm) and better on arms and trunk (−1.5 and −1.2), and
  the average hid both.
- **The protocol's mean is reported, not used.** A calibrated posterior has a wide APD, so its mean is high (110.5 mm
  for `fact_RDW_jt`) whatever its centre. A row for the table would need the spread dial of the completion report.
- If question 1 does not hold, the result is recorded as measured. Whether the idea stays open is the user's decision.

## Predictions (Claude, 2026-12-16)

- Step 0: r 5 improves ES by about 1 mm, so most of the 3.4 mm is the network.
- Step 1: B +0.2 nats, C +0.5 nats, mostly on the legs.
- Step 3: `attn_jt` better than the MLP on arms and trunk, level on the legs; ES about 44 mm, short of 42.5.

User (2026-12-16, before step 0): the APD may fall and the mean may rise because of the connectedness.

Outcome so far:

- Step 0: as predicted (1.37 mm).
- Step 1, Claude: wrong in sign for both changes.
- Step 1, user: for the connected masks (C − B) the APD did not fall (+0.11 [+0.09, +0.13] cm); the mean rose by 0.48
  [0.19, 0.77] mm, about as much as two seeds differ (0.33 to 0.40).
- Step 3, Claude: as predicted (ES 43.93 mm; arms and trunk better, the legs level; short of 42.5). The odds given
  before the run for a gain of at least 1 mm were 30%.
- Step 3, user: against the MLP the APD of the attention network did not fall over all masks (+0.14 [+0.05, +0.24]
  cm) and the mean did not move (−0.07 [−1.05, +0.87] mm). It fell on the left leg alone (−1.13 cm), and the mean fell
  with it (−5.57 mm).
- Step 4, DPS r 5 on `attn_jt` (no number predicted; three readings named before the run): between the second and
  the third. It is level with the MLP with a time per joint under the same sampler, and the guidance does not narrow
  its samples.

## Code

- **Branch** `experimental/attn-joint-time` from `experimental/joint-time`, with `experimental/attention-score` merged
  in. A dry run of the merge conflicts only in the attention report (dev's version is taken).
- **Network:** `AttentionScoreNet` takes a level [B] or [B, J]. With [B] its output must not change.
- **Model:** `time_per_joint` for `net="attn"`; an option for the connected masks in `loss_time_kinds`.
- **Tests:** one level equals J equal levels; a clean joint has score 0 and no term in the loss; the exact divergence;
  the connected masks are connected and never hide every joint.
- **Scripts:** the bound for several runs and checkpoints on the gate poses and the control masks; `center_error.py
  --split valid` for ES and rms centre.

## What it cannot show

- **One size and one budget** for the transformer, and one seed until step 4. The recipe is chosen on the MLP and may not
  be the best one for attention.
- **Only completion.** Motion denoising and HMR do not observe joint rotations, so they keep guidance or SDS.
- **Validation and the AMASS test have disagreed** in sign for gains of this size, so passing is a reason for a test
  plan, not a result.
- **Not tried here:** body-part tokens, local attention on the tree, a smaller network or more dropout.
