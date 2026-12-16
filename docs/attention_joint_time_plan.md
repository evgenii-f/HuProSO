# A joint transformer trained with a time per joint (`attn_jt`, plan)

Status: agreed 2026-12-16; step 0 done, the code for steps 1 and 2 written, nothing trained yet. Earlier lines it joins:
[attention over the joints](experiments/2026-12-01_attention_score_network.md) (branch `experimental/attention-score`)
and the time per joint (branch `experimental/joint-time`, commit 66c357f, no report yet).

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

**2. `attn_jt`, seed 10.** One training, the recipe of step 1.

- The network of `attn` (19 tokens, width 256, 4 blocks, dropout 0.1, tree bias, lr 1e-3, 1000 warmup steps, 30k x
  4096). New: AdaLN per token from its own level, and a learned embedding for a clean joint.
- About 1.3 h on workstation2: 1.23 h of `attn` times 1.09, the ratio of a prototype on the Mac. Not measured on CUDA.
- Checkpoint: of the EMA weights every 5k steps, the one with the highest bound on the gate poses. The same for the
  MLPs. (`attn` overfitted from 7-18k steps on.)

**3. Completion, validation.** The clean row of `attn_jt` and of the best MLP on the 1000 completion poses, whatever the
gate says: it is cheap (an estimate from the speed of `attn`: 5 min per model at r 1, 20 at r 5), and it tests the
gate itself.

**4. Only if question 1 below holds.** Seed 11 (1.3 h); DPS r 5 at equal times, to see whether the prior is intact
(about 45 min); the bound and the denoising loss per band on the 3DPW validation poses, against `fact_RDW` s10 and the
MLP. The cascade kx123 gained 7 mm on the AMASS test and lost 20 mm on 3DPW, so this comes before any test.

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
