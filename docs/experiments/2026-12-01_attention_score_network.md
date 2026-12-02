# Self-attention over the joints as RSGM's score network

Plan: [attention_score_plan.md](../attention_score_plan.md). The code (network, tests, speed and summary scripts)
is only on the branch `experimental/attention-score` (commit b01b9bd), not merged into dev. All numbers are on
validation; no test was run.

## Summary

- **Negative at stage 1.** A transformer over the 19 joints (`net="attn"`, 5.0M parameters, DiT-style with AdaLN-zero
  and a tree-distance bias) fails the rule written before training, in every variant. The cause is completion: its
  inpainting mean is 7.3–8.6 mm worse than the mean of the three seeds of `fact_RDW` (89.07 mm), against a band of
  1 mm. By the plan the line stops here; seeds 11 and 12 are not trained.
- **Generation is better.** Wasserstein 14.82 against 15.28 deg, precision 12.26 against 13.03 deg, recall 11.75
  against 11.98 deg (2–4 bands). The log-likelihood is lower: 135.65 against 137.01 nats.
- **Denoising is level.** MPJPE 18.66 / 31.05 mm against 18.65 / 30.85 mm at 40 / 100 mm.
- **Not a sampler setting.** At a low-APD point (resampling 15, 500 poses, paired) `attn` stays 13.4 mm behind:
  95.50 mm at APD 7.31 cm against 82.08 mm at 5.39 cm. Moving from the t91 point to this one lowers the mean of
  `fact_RDW` by 6.4 mm and of `attn` by 0.9 mm. The gap grows with the hidden part: +3.9 mm for the trunk, +21.4 mm
  for both legs.
- **It overfits.** Its training loss is 4.6–4.7 against 5.24 for `fact_RDW`, at the same final validation loss
  (5.847). Its validation loss bottoms out at 7–18k steps. The best checkpoint by validation loss is not better in
  the protocol than the final weights.
- **The global rotations as extra token inputs (`attn_G`) change nothing.**
- **Cost.** A training step is 22–24 times slower than for `fact_RDW`, a guided call of inpainting 6–8 times slower.
  One training took 1.23 h instead of 3.4 minutes.

## Setup

**Network** (`hp.models.attention_nets.AttentionScoreNet`, `net="attn"`):

- 19 joint tokens; each token is a linear map of vec(x_j), the local rotation, plus a learned embedding of the joint.
  `attn_G` (`net_tokens=local+global`) also takes vec(G_j), the rotation relative to the root.
- 4 blocks, width 256, 4 heads. Each block: pre-LN self-attention, then an MLP of width ×4 with SiLU, dropout 0.1.
- The time enters by AdaLN-zero in every block. The attention logits get a learned bias per head and per distance on
  the kinematic tree.
- Readout: 3 numbers per token (the scaled score), initialized at 0.
- 5.01M parameters, against 4.43M of `fact_RDW` (timeres 1024×2).
- The attention is written with einsum, so the exact divergence of `log_prob` works (tested against finite
  differences in `tests/test_attention_nets.py`).

**Training.** The settings of `fact_RDW`: AMASS c10 (the PoseD-Flow split), 30k steps × 4096, AdamW (weight decay
1e-5), the step schedule (halved at 21k), EMA 0.999, `loss_t_min` 0.002, weighting std, isotropic noise, seed 10. In
addition: 1000 warmup steps. Run by `scripts/train_rsgm_posedflow.py` on workstation2 (RTX 6000 Ada).

**lr check.** lr ∈ {3e-4, 1e-3, 2e-3}. The rule chose the lowest final validation loss: lr 1e-3. `attn_G` was then
trained at lr 1e-3.

**Stage 1.** `scripts/evaluate.py all` on validation, as for the three seeds of `fact_RDW`:

- generation: 8601 samples, heun;
- inpainting: 1000 poses, K = 10, at the point t91 of `fact_RDW` (resampling 5, guidance 0.033, 400 steps);
- denoising: 100 sequences at 40 and 100 mm.

The rule of the plan compares 7 metrics with the mean of the three seeds of `fact_RDW`, as d = (attn − fact_RDW) /
band. Bands: 1 mm for completion, 0.2 deg for generation, 0.2 mm for denoising. The soft gate for one seed: no
metric worse than 1.5 bands.

Besides the final weights, each variant was also evaluated at its best checkpoint by validation loss. Checkpoints were
saved every 5k steps. For `attn` it is lr 2e-3 at 10k, the lowest of all three runs; for `attn_G` it is 15k.

**Low-APD point.** `scripts/evaluate.py completion`, first 500 validation poses, the point `wide t14` of `fact_RDW`
(resampling 15, guidance 0.060, 400 steps), the same for both models. Only r 15 was computed. The planned r 10 and r 25
calls were skipped: the completion cache keeps one row per model label and occlusion, and leaves a row made with
other settings in place without `--recompute`. A loop over settings needs one label per setting.

**Tables.** `python explore/attention/summary.py` prints every table below from the runs, the logs and the reports.

## Results

### Speed

`python explore/attention/speed.py --device cuda:1`, commit a9b17c6. Both numbers are the median of 20 calls.
`~/data/experiments/attention/speed_ws1.md` holds both machines.

| model | params (M) | training step, 4096 (ms) | × fact_RDW | guided call, 2000 hypotheses (ms) | × fact_RDW |
|---|---|---|---|---|---|
| fact_RDW, ws2 (RTX 6000 Ada) | 4.43 | 5.5 | 1.0 | 5.6 | 1.0 |
| attn, ws2 | 5.01 | 131.5 | 23.9 | 46.7 | 8.3 |
| attn_G, ws2 | 5.01 | 134.2 | 24.4 | 48.4 | 8.6 |
| fact_RDW, ws1 (RTX 4090, shared) | 4.43 | 4.4 | 1.0 | 6.0 | 1.0 |
| attn, ws1 | 5.01 | 97.4 | 22.0 | 37.0 | 6.2 |
| attn_G, ws1 | 5.01 | 93.2 | 21.0 | 38.4 | 6.4 |

Measured on workstation2:

- One training: 1.23 h for `attn` and 1.58 h for `attn_G`, which shared its GPU. `fact_RDW` s10 took 0.06 h
  (3.4 minutes).
- One `evaluate.py all`: about 50 minutes. Inpainting takes 4 × 9.3 minutes of that, the likelihood 6.1 minutes.

### Trainings

Validation loss on EMA weights, at random t. It is noisy by about 0.002–0.005 between evaluations.

| run | lr | valid 5k | valid 10k | valid min (step) | valid final | train, last 1000 steps | hours | valid LL at the end (500 poses) |
|---|---|---|---|---|---|---|---|---|
| fact_RDW s10 | 2e-3 | 5.965 | 5.919 | 5.845 (27k) | 5.847 | 5.24 | 0.06 | - |
| attn s10 | 3e-4 | 5.895 | 5.853 | 5.840 (14k) | 5.860 | 4.68 | 1.23 | 135.93 ± 0.82 |
| **attn s10** | **1e-3** | 5.852 | 5.841 | 5.838 (18k) | **5.847** | 4.62 | 1.23 | 135.94 ± 0.80 |
| attn s10 | 2e-3 | 5.825 | 5.824 | 5.815 (7k) | 5.850 | 4.60 | 1.23 | 136.00 ± 0.80 |
| attn_G s10 | 1e-3 | 5.881 | 5.855 | 5.844 (14k) | 5.863 | 4.61 | 1.58 | 135.55 ± 0.80 |

What the table shows:

- **Fast early learning.** `attn` reaches at 5k steps what `fact_RDW` reaches at 27k.
- **The validation loss then rises.** By the end it is no better than `fact_RDW`'s, while the training loss is 0.6
  lower: the network fits the training poses.
- **The lr choice is inside the noise.** The three final losses differ by 0.013, and 1e-3 beats 2e-3 by 0.003.

### Stage 1

Validation, values with d in bands in brackets (positive: worse). Completion in mm, APD in cm. Generation in deg per
joint, log-likelihood in nats. Denoising MPJPE in mm.

| model | inpainting mean | best of 10 | W | recall | precision | MPJPE 40 | MPJPE 100 | APD | to the front | log-lik. |
|---|---|---|---|---|---|---|---|---|---|---|
| fact_RDW (mean of s10, s11, s12) | 89.07 | 49.14 | 15.28 | 11.98 | 13.03 | 18.65 | 30.85 | 6.49 | 0.09 | 137.01 |
| attn s10 (lr 1e-3, final) | 96.36 (+7.3) | 49.58 (+0.4) | 14.82 (−2.3) | 11.75 (−1.2) | 12.26 (−3.9) | 18.66 (+0.0) | 31.05 (+1.0) | 7.76 | −1.94 | 135.65 |
| attn s10 best (lr 2e-3, 10k) | 97.72 (+8.6) | 50.28 (+1.1) | 14.66 (−3.1) | 11.73 (−1.3) | 11.97 (−5.3) | 18.67 (+0.1) | 31.09 (+1.2) | 7.98 | −1.23 | 135.69 |
| attn_G s10 (final) | 96.59 (+7.5) | 50.13 (+1.0) | 14.78 (−2.5) | 11.73 (−1.3) | 12.19 (−4.2) | 18.64 (−0.1) | 30.95 (+0.5) | 7.70 | −1.64 | 135.31 |
| attn_G s10 best (15k) | 97.48 (+8.4) | 49.99 (+0.8) | 14.72 (−2.8) | 11.74 (−1.2) | 12.07 (−4.8) | 18.65 (−0.0) | 31.04 (+1.0) | 7.98 | −1.36 | 135.50 |

What the table shows:

- **No variant passes,** not even the soft gate: the inpainting mean is 7–9 bands worse in every row.
- **Generation is better in every row,** by 1.2–5.3 bands.
- **Denoising is within the band,** except +1.2 for `attn s10 best` at 100 mm.
- **The "to the front" column is negative (−1.2 to −1.9 mm).** At the APD of `attn` (7.7–8.0 cm), the reference
  front is about 98 mm, so `attn` is a little below it. But it sits at a much higher APD than any reference row, and
  at the APD of the published points (5–6.5 cm) it was not seen.

### Low-APD point (resampling 15)

The first 500 validation poses, K = 10, the same setting for both models. MPVPE in mm, APD in cm.

| model | left_leg | legs | arms | trunk | mean | best of 10 | APD |
|---|---|---|---|---|---|---|---|
| fact_RDW s10 | 81.40 | 99.23 | 104.00 | 43.71 | 82.08 | 48.20 | 5.39 |
| attn s10 | 97.98 | 120.58 | 115.78 | 47.65 | 95.50 | 51.86 | 7.31 |
| attn − fact_RDW | +16.58 | +21.35 | +11.78 | +3.94 | +13.42 | +3.66 | +1.92 |

- **The subset is representative.** On all 1000 poses this point of `fact_RDW` gives 82.41 mm at 5.37 cm
  (`config/completion_test_points.yaml`, `wide t14`).
- **attn barely responds to the sampler.** From the t91 point (resampling 5, guidance 0.033) to this one:

  | model | mean, mm | APD, cm |
  |---|---|---|
  | fact_RDW | 88.47 → 82.08 | 6.44 → 5.39 |
  | attn | 96.36 → 95.50 | 7.76 → 7.31 |

  Resampling does not pull its hypotheses together.
- **Times on workstation2.** `attn` took 14.7 minutes per occlusion and `fact_RDW` 4.7.

## Conclusions

- **The line stops at stage 1, by the rule fixed before training.** Self-attention over the joints, at the size and
  budget of `fact_RDW`, does not improve RSGM as a prior for completion. Its unconditional samples are better.
- **Completion fails through the hypotheses.** They stay wide (APD 7.3–8 cm) and far from the truth, and resampling,
  the knob that narrows them for `fact_RDW`, hardly acts. The larger the hidden part, the larger the loss. The network
  ties the hidden joints to the visible ones worse than the dense MLP does, at least through the score along a
  sampler.
- **The same pattern as before.** As with the graph network `mace_g_x`
  ([section 19 of the score report](2026-11-14_score_network_architectures.md)), a structured network wins somewhere
  else (there the denoising loss, here generation) and loses completion. The validation loss does not tell them
  apart: `attn` and `fact_RDW` end at the same 5.847.
- **`fact_RDW` stays the network.** `attn` is 6–24 times more expensive and helps only generation, which is not the
  bottleneck.

## What it does not show

- **One seed, one size and one budget.** One seed per variant; d 256, L 4, 5.0M parameters; 30k steps. A smaller
  model, more dropout or weight decay (against the overfitting), or a longer schedule at a lower lr were not tried.
- **Sampler settings were not tuned for `attn`.** Two points of `fact_RDW` were used: t91 and t14. With a slope of
  0.9 mm for this step, no reasonable resampling is likely to close a 13 mm gap, but a search over its own settings
  was not run.
- **Not the alternatives.** Body-part tokens instead of joints (fewer, larger tokens) and a masked completion model
  (an observed/hidden bit per token, trained on random masks) are untested. A masked model is the natural use of a
  token network for completion and would need a new plan.
- **No test.** By the plan a test is run only if the rule passes.

## Where things are

- **Code.** Network: `src/hp/models/attention_nets.py`. Tests: `tests/test_attention_nets.py`. Speed:
  `explore/attention/speed.py`. Tables of this report: `explore/attention/summary.py`.
- **Runs.** `~/data/experiments/attention/rsgm_posedflow_attn_lr{00003,0001,0002}_s10/run_0001` and
  `rsgm_posedflow_attn_G_s10/run_0001`, with checkpoints every 5k steps (`checkpoint_*/metric.json` holds their
  validation loss). Copies are on workstation2 under the same path.
- **Logs.** `~/data/experiments/attention/lr_check.log`, `attn_G.log`, `stage1.log`, `low_apd.log`; the speed
  numbers are in `speed_ws1.md`.
- **Reports of stage 1.** `~/data/experiments/attention/valid/*.md`. Those of the three seeds of `fact_RDW` are in
  `~/data/experiments/seeds_rdw/valid/`.
- **Caches on workstation2.**
  - Stage 1, under the labels `attn s10`, `attn s10 best`, `attn_G s10` and `attn_G s10 best`:
    - inpainting: `~/data/experiments/completion/cache/valid`;
    - denoising: `~/data/experiments/denoising/cache`;
    - generation: `~/data/experiments/posedflow_comparison/cache/valid`.
  - Low-APD point: `~/data/experiments/completion/cache/valid_first500`, rows `fact_RDW s10` and `attn s10` made at
    resampling 15.
