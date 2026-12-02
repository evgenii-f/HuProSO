# Self-attention over the joints as the score network of RSGM (plan)

Status: carried out to stage 1 and stopped there by the rule (negative), 2026-12-02. Branch
`experimental/attention-score`. Results: [the report](experiments/2026-12-01_attention_score_network.md).

## Why

The score is shared by every task: generation, completion (inpainting) and motion denoising. A better score network is
the only lever that can help all three at once.

**Where the score fails.** It fails away from the data: at small noise, along the path of a sampler, and on hard
poses.

- The validation loss does not predict the protocol. The graph network `mace_g_x` had the lowest loss in every noise
  band and was still 13 mm worse in completion (section 19 of
  [the score report](experiments/2026-11-14_score_network_architectures.md)).
- The hard poses are 1.7–2.3 times farther from the training data. Often each joint is ordinary; the combination of
  joints is what is rare.

**The claim to test.** A dense MLP takes the 171 numbers of the pose as one vector, and it can learn combinations it
has seen. A token network applies the same weights to every joint and models the interactions by attention. That may
generalize better to new combinations. If it does, all three tasks gain.

**Why MACE-lite (negative) does not settle it.** Three of its weaknesses are removed here:

| MACE-lite (`mace_x`, `mace_g_x`) | here |
|---|---|
| local messages over fixed edges, 3 layers; far joints barely seen (the virtual node alone took half the gap: 104.9 → 93.4 mm) | global attention from the first layer, with weights that depend on the pose; the tree enters only as a learned bias |
| the time as an input of the nodes | AdaLN-zero (DiT, Peebles & Xie 2023): the time modulates every block |
| 2–3M parameters, one size, lr not tuned, per-axis noise, compared with `wide_RAD_x` | parameters matched to `fact_RDW` (4.4M), isotropic noise, c10, a short lr check, compared with the three seeds of `fact_RDW` |

**Expected effect.** Modest. The loss is not the problem, and section 19 showed that a structured network can be best
in loss and worse in the protocol. The point is to settle a question that has been open since the start.

## Model: `net="attn"` (`hp.models.attention_nets.AttentionScoreNet`)

- **Tokens.** The 19 joints. Each token's input is linear in the features of its joint, plus a learned embedding of the
  joint:
  - `attn`: the local rotation, vec(x_j) (9 numbers);
  - `attn_G` (the ablation): also the rotation relative to the root, vec(G_j) (9 more). The relations
    G_i^T G_k are then dot products that attention can form. The pairs as plain rotations were the one positive signal
    of the line of inputs (section 18).
- **Time.** A sinusoidal embedding of t, followed by an MLP, gives c. Every block takes from c a scale, a shift and a
  gate (AdaLN-zero, gates initialized at 0).
- **Block** (L = 4, width d = 256, 4 heads):
  - pre-LN multi-head self-attention, then an MLP with ×4 width and SiLU;
  - dropout 0.1 on both outputs (dropout helped `fact_RDW`);
  - residual connections.
- **Tree bias** (on from the start). Attention logits get a learned bias b_h[dist(i, k)], one value per head and per
  distance on the kinematic tree (the pelvis counts as a node, though it is not a token), as Graphormer's spatial
  encoding. The structure of the body is suggested, not imposed. About 4 × 12 numbers.
- **Readout.** A shared linear map gives 3 numbers per token, the scaled score, initialized at 0. Then RSGM's
  `_unscale`, as now.
- **Size.** d 256, L 4, 4 heads: 4.8M parameters (the Mac prototype), against 4.4M of `fact_RDW`.
- **Implementation.** Attention is written out (einsum and softmax), not with `nn.MultiheadAttention` or SDPA.
  `torch.func` (vmap, jacfwd) must go through it for the exact divergence of `log_prob`.

## Tests (before any training)

- **Shapes and size:** the parameter count matches.
- **Equivariance of the tokens.** Permuting the joints together with their embeddings and the bias table permutes the
  output.
- **Initialization.** With the gates at 0 the output is 0.
- **Exact divergence.** `log_prob` divergence equals the finite differences.
- **One training step:** finite loss and gradients.
- **Saving.** Save and load through `build_model` and `save_model`.

## Steps and cost

0. **Speed** (workstation2, one GPU, a few minutes). Measure the time of a training step (4096) and of one guided call
   of inpainting (2000 hypotheses), for `fact_RDW` and `attn` side by side. The ratio sets the cost of all that
   follows.
   - On the Mac (MPS) the prototype is about 40 times slower than `fact_RDW` per training step (1.18 s against
     28 ms). A GPU should be closer, but it must be measured.
   - If one training of 30k steps would take over 2 h, or the inpainting protocol over 3 h per seed, I come back with
     a smaller model before training anything.
1. **lr check** (a grid of 3 trainings, to be announced before it starts). `attn`, seed 10, lr ∈ {3e-4, 1e-3, 2e-3},
   1000 warmup steps, otherwise the training of `fact_RDW` (c10, 30k × 4096, AdamW, wd 1e-5, the step schedule, EMA
   0.999, `loss_t_min` 0.002, weighting std).
   - Choice: the lowest validation loss at the end. Inside one architecture the loss is a fair guide to the lr; across
     architectures it is not.
   - A run that diverges is out.
2. **Ablation of G_j.** `attn_G` at the chosen lr, seed 10 (1 training).
3. **Stage 1** (validation, one seed). `scripts/evaluate.py all` for `attn` and `attn_G` (seed 10), as for the seeds
   of `fact_RDW`:
   - generation: 8601 samples, heun;
   - inpainting: 1000 poses, K = 10, the point t91;
   - denoising: 100 sequences, 40 and 100 mm.

   Each variant is compared with the mean of the three seeds of `fact_RDW` by the metrics of the rule below, but with
   a softer gate, since one seed is noisier:
   - a variant goes on if no metric is worse by more than 1.5 bands;
   - if both go on, the one with more metrics better beyond the band goes on; at equal counts, the lower inpainting
     mean;
   - if neither goes on, the line stops here, and no further trainings are spent.
4. **Stage 2.** Seeds 11 and 12 of the variant that goes on (2 trainings), then the rule on the means of 3 seeds
   against 3 seeds.
5. **Test.** Only if the rule passes, once.

At most 6 trainings and 4 runs of `evaluate.py all` on validation, all on workstation2.

## Rule (to be fixed before the first training)

Validation only, the means over the three seeds against the three seeds of `fact_RDW`
(`factorial/rsgm_posedflow_fact_RDW_s10`, `_s11`, `rdw_s12`; reports `~/data/experiments/seeds_rdw/valid/`). The same
commands and settings for both. The completion point is tuned for `fact_RDW`, not for `attn`, and that favours the
reference.

Seven metrics. For each, d_m = (attn − fact_RDW) / band_m (positive: worse).

| task | metric | band |
|---|---|---|
| completion | inpainting mean | 1.0 mm |
| completion | inpainting best of 10 | 1.0 mm |
| generation | Wasserstein | 0.2 deg |
| generation | recall | 0.2 deg |
| generation | precision | 0.2 deg |
| denoising | MPJPE at 40 mm | 0.2 mm |
| denoising | MPJPE at 100 mm | 0.2 mm |

**`attn` passes** if at least one metric is better beyond its band (d_m < −1) and none is worse beyond its band
(d_m > 1 for no m). The inpainting mean counts as better only at an APD of at least 5.0 cm (the range of the
published points: DPoser's defaults 5.36, PoseD-Flow's protocol 4.61 cm on the test). The "to the front" column of
`evaluate.py`, the mean against the front at the same APD, is reported next to it.

The rule asks for "better somewhere, worse nowhere", which is the claim of the plan. It sums nothing, so the metrics of
one task that move together (inpainting mean and best of 10, the three of generation, the two of denoising) do not
weigh the tasks unequally: they only show the same effect twice.

What to do with a model that passes (adopt it, or only for some tasks, or train more seeds of a variant) is decided
with the combination in hand. The report then says which metrics carried the pass. The gate itself is fixed here.

The band is the same in both directions. It is about three times the spread of the means of three seeds of
`fact_RDW` for completion, and wider than that for generation and denoising (spread 0.02–0.07), where 0.2 is the
smallest difference worth a change of network. The spread of the three seeds of `fact_RDW`:

| | inpainting mean | best of 10 | APD | W | recall | precision | MPJPE 40 / 100 |
|---|---|---|---|---|---|---|---|
| fact_RDW s10 / s11 / s12 | 88.77 / 88.96 / 89.49 | 48.85 / 48.96 / 49.61 | 6.47 / 6.50 / 6.49 | 15.24 / 15.30 / 15.30 | 11.98 / 11.97 / 12.00 | 12.99 / 13.06 / 13.05 | 18.66 / 18.62 / 18.68, 30.84 / 30.84 / 30.86 |

Also reported, but not part of the rule: the validation loss by noise band, FID, APD and the log-likelihood.

## What it cannot show

- **One training setup.** One size (d 256, L 4) and the budget of `fact_RDW` (30k steps). A transformer may need more
  steps; the loss curve will say whether it was still falling. A larger model or budget would be a new plan.
- **Sampler settings.** They are tuned for `fact_RDW`. A model with wider or narrower hypotheses may do better at its
  own point; the "to the front" column of `evaluate.py` shows part of that.
- **Diagnosis if negative.** It will not say why. Section 19 left the same question open: a better loss with a worse
  protocol may come from generalization away from the training pairs.

## Open questions

- **Literature.** Transformer score networks for single poses (not motion sequences), before any write-up.
- **The masked completion model.** If `attn` passes, the same network gets an input bit per token, "observed or
  hidden", for a completion model trained with random masks. That is a separate plan.
