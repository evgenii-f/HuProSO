# Score and flow networks of the pose priors, and a DPoser-like score network for RSGM

Why this note: in pose completion RSGM loses to DPoser with DPoser's own optimization (score distillation at small
noise), also when the optimization is copied one to one and only the denoiser is swapped (the "hybrid" diagnostic,
see below). The heat kernel, the noise geometry and the noise of a single step are ruled out; what remains is how the
network behaves off the data at small noise, which training does not pin down and the architecture does. This note
puts the three networks side by side and proposes the one to try.

## Summary

Updated 2026-12-20 (sections 6-28). Validation numbers only, except the tests of sections 26 and 27.

- **Skip connections or LayerNorm in the score network remove the drift of SDS at the smallest noise** and improve the
  hybrid (DPoser's optimization with the RSGM denoiser) by 15-17 mm on the legs and 10-14 mm on the arms over a plain
  MLP of the same size (section 6). Which of the two is needed, and whether they add up, one training seed does not
  resolve: both together were not better than either alone.
- **The time in every layer, a sinusoidal time embedding, log s as the time input and a zero-initialized last layer
  have no measurable effect** (within about ±5 mm, the size of the differences between nearly identical runs). The
  claim of section 5 that the time conditioning is what helps is wrong: timeres helped through its residual blocks and
  LayerNorm.
- **The slow first phase of SDS does not move** with any network: 13.2-14.3 deg on the left leg at step 100 for every
  RSGM with the isotropic noise, 10.8 deg for DPoser. It moves only with the noise (section 10).
- **DPoser's size and training budget do not close the gap** (section 7): a 7.3M network trained 200k steps x 5120 on
  all frames is in the hybrid where the 1.2M networks with residual or LayerNorm are (94.8 / 124.0 / 125.5 / 42.6 mm
  against DPoser's 79.4 / 103.3 / 110.6 / 43.5), and in D-Flow it is not better than the 512x4 MLP (94.35 / 52.46 mm
  against 93.33 / 52.43, section 8).
- **The input representation does not move it either** (section 9): z-scored tangent coordinates around each joint's
  mean next to the matrices (as DPoser's input) leave the first phase at 13.2 and 14.2 deg; the hybrid on the left leg
  is 106.0 / 108.0 mm, above the networks with residual or LayerNorm. With DPoser's network and budget
  (`dposer_like_z`) it changes nothing either, and it breaks the exact likelihood of 4% of the poses.
- **Per-joint noise is what was missing** (section 10): with the Brownian time c_j s(t), c_j proportional to the
  squared spread of the joint (every joint at the same signal-to-noise ratio, as DPoser's noise in z-scored
  coordinates), the first phase moves from 13.2-14.3 to 12.1-12.3 deg (seed 10 and 11 agree), and it adds up with
  residual or LayerNorm. `abl_norm_aniso` (1.2M, 30k steps, c10) reaches 87.0 / 105.2 / 108.0 / 44.0 mm in the
  hybrid against DPoser's 79.4 / 103.3 / 110.6 / 43.5: better on the arms, 1.9 mm behind on the legs, 7.6 mm on the
  left leg. The APD is lower than without it (5.8-6.8 against 7.3-9.5 cm). It does not carry over to the completion
  protocols: in D-Flow the mean drops by 1-4 mm with less diversity (APD 5.5-5.8 against 6.4-6.5 cm, best of 10 1-2
  mm worse), and in inpainting at equal APD it is worse (2-3 mm on c10, 0.2-1.1 mm on full data; the completion
  report, section 14).
- **The full 2^5 factorial of residual, LayerNorm, per-joint noise, dropout and width** (section 13, 32 runs, all
  responses on validation): per-joint noise is the largest effect in the hybrid (-12 to -15 mm, first phase -1.2
  deg) and hurts inpainting (best of 10 +1.3 mm) and, a little, generation. Its large penalty in generation with the
  model's own sampler (FID_val +0.021, Wasserstein +3.0 deg) is mostly the sampler: with Heun on the EDM grid it is
  +0.008 and +0.2 deg. Width 1024 and residual help inpainting (-2.0 and -1.3 mm) and generation; residual and
  LayerNorm together are worse than their sum (+2.0 mm in inpainting, +7 mm in the hybrid). Second seeds of two
  cells reproduce every response (inpainting within 0.1-0.6 mm, FID_val within 0.001).
- **No single network is the best for all three uses** (section 13, 2026-11-19): inpainting wants no per-joint
  noise, the hybrid wants it, generation wants width and residual. The rule of the plan picks the isotropic LayerNorm
  cell (`fact_N` = `abl_norm`, 88.92 / 49.64 / 6.50), but the next four cells are within 0.9 mm, less than twice the
  spread of its two seeds. `fact_RADW` is the best compromise (hybrid 84.4 mm on average over the four occlusions
  against 94.7 for `fact_N`, FID_val with Heun 0.0349 against 0.0347, inpainting mean 88.08) but its hypotheses are
  narrower (inpainting APD 5.87 cm, hybrid APD 4.3 against 6.2).
- Two fixes of the generation of per-joint noise were tried and fail the criterion fixed before (FID_val with Heun
  <= 0.038): a smaller minimal training time for the wide joints (0.0432) and likelihood weighting (0.0446; both
  0.0751).
- **Where the loss is evaluated does not matter** (section 14, negative): moving 21-51% of the loss to s < 0.01
  (likelihood weighting, log-normal noise levels) leaves the first phase at 13.2-13.5 deg and improves neither the
  hybrid, inpainting nor denoising of `abl_residual`.
- Decision: per-joint noise helps score distillation at small noise (the first phase), not the whole reverse
  process; the best completion of RSGM stays inpainting with isotropic networks. Next: an inpainting study at equal
  APD of `fact_N`, `fact_RDW` and `fact_RADW`, since the fixed point of the rule cannot compare networks of
  different spread.
- **The shape of the noise within a joint is a part of it** (section 15): per-axis noise (`fact_NA_x`, the noise of
  each joint on its principal axes at the same signal-to-noise ratio, as DPoser's per-coordinate z-scoring) lowers the
  first phase by a further 0.50 / 0.51 deg (two seeds; 12.08 to 11.57, DPoser on c10 10.94) and the hybrid by 3.9 mm
  on average (85.5 to 81.7, DPoser's own 84.2), with a lower APD (4.37 against 4.70 cm). In the family c_j ~
  sigma_j^(2 alpha), shape lambda^alpha, alpha = 1 (the rule from the data) is the best of 0, 0.5, 1 and 1.5; 1.5
  is not better and narrower, 0.5 (where the denoising loss would put the noise) is 4.3 mm worse in the hybrid. The
  left leg stays 0.6 deg (3.5 mm) behind DPoser.
- **The reverse test: the noise acts the same in DPoser, and it is not the whole gap** (section 16): DPoser trained
  with RSGM's noise geometry (isotropic within a joint, or one scale for all) loses what RSGM gains, step for step:
  1.09 deg (RSGM 1.23) for the scale per joint, 0.53 deg (RSGM 0.51) for the shape within a joint. At equal noise
  RSGM's first phase stays 0.8-0.9 deg behind on the left leg, none on the arms; in the hybrid RSGM is level with
  DPoser on the mean of four occlusions at per-joint noise and 2.5 mm better at per-axis noise, 3.6-5.0 mm behind on
  the left leg. That remainder is in the model, not in the noise. By the rule written before, `joint` (11.31 deg) is
  in the middle band and called for a second seed; it was dropped after seeing the result, since section 15 measures
  the same step on RSGM with two seeds.
- **Most of that remainder is the network** (section 17): with the noise of `fact_NA_x`, a wide residual network
  (`wide_RAD_x`: 1536 x 3 blocks, 14.5M parameters, residual, dropout 0.1) lowers the first phase from 11.57 to
  11.21-11.24 deg (two seeds on the full data and one on c10 agree within 0.03 deg, so it is the network, not the
  data), 0.30 deg behind DPoser on c10 (10.94); at step 199 it is level with DPoser (11.48-11.58 against 11.52). In
  the hybrid the left leg comes within 1.0-1.9 mm of DPoser; the mean of four occlusions barely moves (80.9-81.5
  against 81.7 mm, DPoser 84.2), with narrower hypotheses than DPoser's (APD 4.2 against 5.3 cm).
- **Harmonics of SO(3) at the input do not help, and their pair products hurt** (section 18, negative): the Wigner
  D-matrices D^2, D^3 of every joint next to the matrices, and in addition the contracted products of the harmonics of
  joint pairs (the two-body terms of the atomic cluster expansion), on `wide_RAD_x`. On c10 the one-body harmonics
  gave 10.93 deg (one seed), on the full data 11.41 against 11.24 without them; the pairs 11.37. Every richer input
  has a worse validation loss (1.639, 1.657, 1.698), narrower hypotheses (hybrid APD 4.21, 3.68, 3.36 cm) and a worse
  best of 10 (53.9, 55.6, 59.1 mm): a more confident score, not a more accurate one. In the quick completion protocol
  (RSGM's own SDS on SO(3) with DPoser's default settings) every RSGM is at 102-110 mm against DPoser's 84, and there
  the per-joint and per-axis noise that helps the hybrid is worse than the isotropic noise (106.9 and 104.2 against
  102.3 mm). (Revised in section 26: that was DPoser's settings; tuned, the per-axis noise is the better one.)
- **The relations of the joints help, as plain rotations** (section 18, the control with l = 1): the rotations of the
  same joints and pairs without the higher harmonics (441 inputs instead of 4067) lower the first phase from 11.24 to
  11.00 deg and the end of SDS from 11.51 to 11.21 (DPoser 11.52), with the spread kept (6.13 against 6.17 deg) and
  the best of 10 unchanged (54.0 against 53.9 mm); the left leg in the hybrid is 79.1 mm, level with DPoser's 79.4.
  So the harm of the pair harmonics was the higher degrees and the size of the input, not the relations. One seed.
  The rotations relative to the root alone (`local+global`) do not do it (11.27 deg): the 11 left-right and sibling
  pairs do.
- **A graph score network on the joints does not work here** (section 19, negative): MACE-lite (`net="mace"`, the
  joints as nodes, the tree and the same pairs as edges with their relative rotations, 2.2M parameters) is 24 mm
  worse than `local+pairs` in completion (hybrid, 200 validation poses: 104.9 against 80.4 mm) and worse in
  generation (Wasserstein 19.13 against 18.34 deg). A virtual node connected to every joint halves the loss in
  completion (93.4 mm) and has the best validation loss of all networks, in every band of noise levels, yet its
  completion and generation stay worse (precision 17.66 against 16.73 deg): a better fit of the denoising loss that
  does not carry over to where the score is used.

- **The pairs do not help the completion protocol of the best isotropic network** (section 20, negative): `local+pairs`
  on `fact_RDW` (c10, isotropic noise), with and without data weighting (beta 3.3), two seeds each, at ready settings of
  the fronts without pairs (1000 validation poses): 0 of 3 methods pass the rule at either beta. The means move by -0.65
  to +0.49 mm against a threshold of -1.0 mm, and by -0.41 to +0.37 mm once the shift of the APD is taken out. The
  weighting alone lowers the mean in the same runs by 3.4 mm in D-Flow (two seeds agree), 1.7 mm in SDS and 0.4 mm in inpainting.
  Decision: the pairs are closed for the protocol. The settings were not tuned for the pairs, so the negative result
  means "pairs do not help at these settings".

- **The pairs are neutral in generation and in motion denoising too** (section 22): by the rule neither gain nor harm
  at beta 0 or 3.3 (harness changes of at most 0.12 deg, log-likelihood -0.06 to -0.13 nats, MPJPE within 0.05 mm; two
  seeds, validation). "Not better" was not "worse", and the pairs stay closed, since they cost a larger input.
- **The pairs checked again on V4 (section 28, 2026-12-19, negative):** on the validation we trust now and at the
  current settings of every protocol, 0 of 6 rules pass in either seed (inpainting, D-Flow, denoising at two noise
  levels, mesh recovery with SDS and D-Flow). The closest, D-Flow, is 0.25-0.48 mm lower in the mean against a
  threshold of 1.0 mm, with a network 2.4 times slower. The closure holds.
- **Take-away of the input line (harmonics, pairs, graphs; sections 18-21): closed.** No richer input improved the
  completion protocol; the limit we see is generalization at small noise, not the input, and neither the denoising loss
  nor the diagnostics (phase, hybrid) predicts the protocol. The list is in section 21.
- **Depth does not help** (section 23, 17 cells at 5 blocks against their twins at 2): the findings of the factorial
  hold (dropout, per-joint noise, the cost of LayerNorm: +2.00 mm on eight pairs, at the edge of its rule), the gain
  of width in the inpainting mean disappears, depth itself moves nothing (+0.25 mm on 16 cells), and RDW at 5 blocks
  (10.7M) is level with RDW at 2 (4.4M: 87.94 against 87.63 mm). Without residual the 5-block network does not train
  (FID_val 0.42; at lr 1e-3 worse, still falling). In motion denoising at 40 mm every isotropic network is within
  18.58-18.80 mm. Decision: `fact_RDW` at 2 blocks stays the network.
- **The input in every layer does not help** (section 24, a quick probe, negative): `fact_RDW` with a shared embedding
  of the rotations added to every layer is level in the inpainting mean (87.65 against 87.63 mm) and slightly worse
  in best of 10 (+0.46 mm) and FID_val (+0.0015). One seed; the line is closed by its rule.
- **A richer time does not help either** (section 25, a quick probe, negative): `fact_RDW` with log s, the DPoser
  sinusoidal embedding and the time in every layer is level (inpainting mean 87.52 against 87.63 mm, best of 10
  +0.19 mm). An embedding with frequencies fitted to the training range of log s breaks inpainting and Heun
  (478.6 mm) because the samplers go below the smallest training time (t = 2e-4 against 0.002); with the level held
  at the training minimum below it (section 25.1) it works and is worse (89.16 mm, +1.53). t as one number at the
  input stays; the line of the time conditioning is closed.
- **RSGM's own SDS with the per-axis noise, tuned, does not reach DPoser** (section 26, validation and test). With the
  hybrid's settings own SDS reproduces the hybrid (`fact_NA_x` 80.3 mm at APD 3.98 cm against 81.1 at 4.36, 500
  validation poses), so the 102-110 mm of the quick protocol were its settings, not the chart. A front of 120 trials is
  on par with DPoser c10 on validation (band mean 90.93 against 90.72 mm) and 4.0 mm better than the isotropic
  `fact_RDW`; on the test its 9 points give 93.71 mm against 86.85 for DPoser's own optimization (best of 10
  hypervolume 54.39 against 82.04) and 96.67 for `fact_RDW`. Every own-SDS front of RSGM is worse on the test than on
  validation (+0.9 to +4.6 mm per point), unlike the other procedures; why is open.
- **Wide networks at the depth of the 1536 x 6 MLP, and validation against test** (section 27). On validation the
  factorial's findings hold at width 1536-2048 (dropout -1.8 to -2.0 mm in best of 10, LayerNorm worse, width 2048
  and a third block not better); the winner `fact_b3_RD` (1536 x 3) is on par with the plain MLP on the test at t34
  (80.04 / 44.66 mm, APD 5.96 cm against 80.86 / 44.41 / 6.30). Its 4-5 mm lead on validation holds on 2000 new
  validation poses but not on the test, and is not the difficulty of the poses: validation (HumanEva, HDM05, SFU,
  MoSh) and test (Transitions, SSM) barely overlap in pose space. Differences below about 5 mm on validation do not
  decide between networks. Decision: the MLP 1536 x 6 stays the network.

## 1. The three networks

### RSGM (ours, `hp/models/rsgm.py`)

```
features = [x_1 ... x_J (9 numbers each, the local rotation matrices)                       9J
            (inputs="local+global": the root-relative rotations of the forward kinematics)  +9J
            t                                                                                 +1
            (time_features=K: sin, cos of pi 2^k t, k < K)                                    +2K
            (a condition: the features of the condition MLP)]                                +F
h = MLP(features): Linear -> act, repeated len(hidden) times, then Linear -> 3J
score(x, t) = h / std(t)          (std trick, std = sqrt(1 - exp(-s(t)))), tangent coordinates in the frame of x
```

- **Time enters once**, as one scalar next to 171 rotation numbers. Every later layer sees t only through what the
  first layer made of it. Small times (t = 0.002 ... 0.03, where completion works) differ by hundredths in that input.
- No normalization, no residual connections, activation silu (sin in the JAX original).
- `small`: hidden 4 x 512, 0.9M parameters. `search`: 6 x 1536, 12.2M.
- Trained with `weighting="std"` (t uniform on [0.002, 1]), 30k steps x 4096, lr 2e-3, AdamW; chosen by an Optuna
  search on the validation log-likelihood.

### PoseRFM (PoseD-Flow, `hp/models/posedflow.py`, their tMLP of manifm)

```
for every layer:  h <- ConcatLinear(h, t) = W h + b + w t        (the time in EVERY layer)
                  h <- TimeSwish(h, t) = h sigmoid(beta(t) h)      (a time-dependent activation, beta(t) a small MLP)
4 layers of 512 on the 21 rotation matrices; the output is the velocity (ambient, projected onto the tangent space)
```

- The same size as RSGM `small`, but **every layer is conditioned on t**, additively and through the activation.

### DPoser (`hp/models/dposer.py`, their TimeFC)

```
temb = SiLU(Linear(sinusoidal_embedding(999 t, 512)))                       a shared time embedding
h    = Dropout(SiLU(GroupNorm(Linear(x) + Linear(temb))))                   x: the z-scored axis-angle, 3J
2 residual blocks:  h <- h + [Dropout(SiLU(GroupNorm(Linear(h) + Linear(temb)))) twice]
out  = Linear(h) / sigma_table(t)    -> the noise prediction; score = -out / std(t)
```

- **Every layer gets its own projection of a rich time embedding** (a 512-dim sinusoidal embedding of 999 t, which
  resolves small times finely), GroupNorm(32) in every layer, residual blocks, dropout 0.1.
- hidden 1024, 2 blocks, embed 512: 7.2M parameters. Trained 200k steps x 5120, lr 2e-4 (our full run); the
  c10 run with RSGM's budget (30k x 4096) is nearly as good in completion (left leg 81.6 mm vs 76.3).
- The input is z-scored per coordinate, so every joint is seen in units of its own spread.

### Side by side

| | RSGM small | PoseRFM | DPoser |
|---|---|---|---|
| parameters | 0.9M | ~0.8M | 7.2M |
| input | rotation matrices, 9J | rotation matrices, 9J | z-scored axis-angle, 3J |
| time conditioning | one scalar at the input | every layer (ConcatLinear + TimeSwish) | every layer (projected 512-dim sinusoidal embedding) |
| resolution of small t | t itself (0.002 vs 0.03) | t itself, but in every layer | sin/cos of 999 t at many frequencies |
| normalization | none | none | GroupNorm in every layer |
| residual | no | no | yes (2 blocks of 2) |
| dropout | no | no | 0.1 |
| output | score / std(t), tangent coordinates | velocity | noise prediction |
| loss weighting | std (likelihood option) | flow matching | DSM with t ~ U(1e-5, 1) |

## 2. What the completion diagnostics say

On validation poses, one-step denoising, RSGM small (std) against DPoser (full), noise matched by its mean angle:

- **Clean poses plus noise**: RSGM denoises as well or better at every noise level and for every joint group.
- **Implausible poses** (the hidden joints at the start of score distillation): the expected step of RSGM points less
  toward the truth (cosine with the direction to the truth about 0.1 lower in the coordinates the optimizer uses).
- **Along the 200 steps of the optimization** (identical for both): RSGM descends slower in the first phase (2-3 deg
  behind at step 100) and drifts away in the second (the smallest noise): +3.2 deg on the left leg against +0.7.
- **The likelihood weighting** (about 34% of training at t <= 0.025 instead of 2%) halves the drift, not the slow first
  phase: the hybrid improves by 3-16 mm and stays 13-29 mm behind DPoser. The c10 run overfits (validation loss rises
  after ~5k steps, train/valid gap 20 vs 25): at small noise the optimal score of finite data points at the nearest
  training pose.

- **A larger RSGM** (`search`, 6 x 1536, 12.2M, std weighting, c10): the hybrid improves by 7-25 mm over the small
  one (98.3 / 122.4 / 130.3 / 46.1 mm against 123.7 / 143.7 / 137.1 / 49.1; DPoser 79.4 / 103.3 / 110.6 / 43.5), and
  the drift on the left leg nearly vanishes (+0.7 deg, as DPoser). The slow first phase stays (2.3 deg behind at step
  100). So the network matters, and capacity alone fixes the drift but not the pull from implausible poses.

Both strong baselines condition every layer on time; ours does not. The two failures (slow pull from implausible
poses, drift at the smallest noise) are both about how the score changes with t at small t, which a scalar t at the
input represents poorly.

## 3. Proposed: a time-conditioned residual score network on SO(3) ("timeres")

The model and its training stay those of RSGM (the IGSO(3) forward process, denoising score matching against the
exact heat kernel, the std trick, the samplers, the likelihood); only the network changes, behind a `net` option:

```
input   x_j as rotation matrices (9J) [+ the root-relative rotations of the forward kinematics, 9J]
noise   c = log(s(t)) / 4          (the log of the Brownian time: small times are spread out; EDM's c_noise)
temb    = SiLU(Linear(sinusoidal_embedding(c, E)))                             shared, E = 256
h       = SiLU(Norm(Linear(input) + Linear_t(temb)))
B residual blocks:  h <- h + Dropout(SiLU(Norm(Linear(h) + Linear_t(temb)))) twice
out     = Linear(h) -> 3J;  score = out / std(t)   (the std trick as now, so the DSM target is unchanged)
```

- **Time in every layer**, from an embedding of log s (the noise level), which separates t = 0.002 and t = 0.02 as
  clearly as t = 0.2 and t = 1.
- **Normalization**: LayerNorm (no batch statistics; GroupNorm(32) is the same up to the grouping). Residual blocks.
- **Size**: hidden 1024, B = 2, about 5-7M parameters, close to DPoser; a `small` variant (512, B = 2) to separate the
  architecture from the size.
- **Dropout** 0.1 as DPoser: a regularizer against the memorization at small noise that the likelihood weighting
  showed.
- **Output last layer initialized to zero**, so the score starts at 0 (a common choice for residual diffusion nets).

Not changed on purpose: the rotation-matrix input (the geometry of RSGM), the std trick and the target, so that the
comparison isolates the network.

## 4. Experiment plan

| run | network | weighting | data | question |
|---|---|---|---|---|
| A | timeres 1024 x 2 | std | c10 | does time in every layer fix completion (both phases)? |
| B | timeres 1024 x 2 | likelihood | full | the network and the training together |
| C | timeres 512 x 2 | std | c10 | the architecture or the size? |

Evaluation, all on validation poses: the hybrid (DPoser's optimization with the RSGM denoiser), the trajectories of
the 200 steps, one-step denoising, and the validation log-likelihood (so that the density is not lost on the way);
then D-Flow and score distillation on the test set with the settings chosen on validation.

Training budget as RSGM (30k x 4096) for A and C, so that a change is the network's; DPoser trains 200k steps, so a
longer run is the next question if A helps.

## 5. Results (c10, std weighting, 30k x 4096)

Hybrid on 500 validation poses (DPoser's optimization, the denoiser swapped), MPVPE mean / APD / best of 10 (mm, cm):

| denoiser | params | left_leg | legs | arms | trunk | valid loss (best) |
|---|---|---|---|---|---|---|
| DPoser | 7.2M | **79.4** / 6.31 / **39.7** | **103.3** / 7.16 / **66.2** | **110.6** / 5.61 / **74.1** | **43.5** / 1.96 / **24.0** | – |
| RSGM MLP small | 0.9M | 123.7 / 10.15 / 60.3 | 143.7 / 11.74 / 85.3 | 137.1 / 8.03 / 88.1 | 49.1 / 2.30 / 25.9 | 5.871 |
| RSGM MLP small, likelihood | 0.9M | 108.0 / 8.97 / 52.2 | 132.6 / 10.57 / 78.5 | 128.3 / 7.58 / 82.8 | 46.4 / 2.10 / 26.1 | (other scale) |
| RSGM MLP large | 12.2M | 98.3 / 8.04 / 49.5 | 122.4 / 9.19 / 74.5 | 130.3 / 7.45 / 83.8 | 46.1 / 1.80 / 27.3 | 5.861 |
| RSGM timeres 512 x 2 | 1.9M | 97.9 / 7.96 / 49.9 | 123.2 / 8.98 / 77.0 | 121.2 / 5.78 / 84.7 | 44.5 / 1.83 / 26.0 | 5.936 |
| RSGM timeres 1024 x 2 | 5.8M | 98.7 / 7.65 / 50.6 | 121.3 / 8.71 / 76.6 | 121.1 / 6.26 / 80.9 | 44.2 / 1.76 / 26.1 | **5.854** |

Hidden-joint error along the 200 steps (deg; step 100 -> 199):

| denoiser | left_leg | arms |
|---|---|---|
| DPoser | 10.8 -> 11.5 | 21.7 -> 22.1 |
| RSGM MLP small | 13.8 -> 17.0 | 24.1 -> 29.1 |
| RSGM MLP large | 13.1 -> 13.8 | 23.8 -> 26.6 |
| RSGM timeres 512 x 2 | 13.4 -> 13.9 | 23.1 -> 24.1 |
| RSGM timeres 1024 x 2 | 13.4 -> 13.7 | 23.3 -> 24.6 |

- **timeres works** (the attribution to the time in every layer is wrong, see section 6: it is the residual blocks or
  LayerNorm): 1.9M parameters match the 12.2M MLP (better on the arms by 9 mm), the drift at the smallest noise is
  gone (as DPoser), the spread of the hypotheses is DPoser's.
- **Size does not help further**: 5.8M is the same as 1.9M in completion, but it has the best validation loss of all
  RSGMs (the density does not suffer from the new network; the small one is slightly worse).
- **The slow first phase stays** (about 2.6 deg on the left leg at step 100): the rest of the gap to DPoser
  (18-20 mm on the legs, 10 mm on the arms, 1 mm on the trunk). Neither the time conditioning nor the size moves it.
  Candidates: the hybrid is DPoser's own optimization in its own coordinates (its schedule, lr and weights are tuned
  for DPoser, and the start of the hidden joints is a typical input of DPoser at large t but an unusual one for RSGM
  at small t); the input (rotation matrices against z-scored axis-angle).

## 6. 2026-11-15: Ablation of the network

Which component of timeres helps? Every component can be switched off (`hp.models.score_nets.TimeResNet`, RSGM's
`net_*` options). `abl_base` has all of them off: a plain MLP of 1 + 2 x 2 layers of 512 with t as one number at the
input, lr 2e-3 as the MLPs (about 1.2M parameters). Every `abl_<component>` turns on exactly one component of
timeres_small; `res_norm` turns on two. Configs in `scripts/train_rsgm_posedflow.py` (`ABL_BASE`, `ABLATION`,
`deep`, `deep_nores`, `res_norm`); all c10, weighting std, 30k steps x 4096, seed 10, trained on workstation1
(about 17 min each on an RTX 4090).

Hybrid on 500 validation poses (MPVPE mean, mm), validation loss of the run, and the hidden-joint error of the
trajectory at steps 100 and 199 (deg, 300 validation poses):

| run | left_leg | legs | arms | trunk | valid loss best / last | left_leg 100 -> 199 | arms 100 -> 199 |
|---|---|---|---|---|---|---|---|
| DPoser (control) | **79.4** | **103.3** | **110.6** | **43.5** | – | 10.8 -> 11.5 | 21.7 -> 22.1 |
| abl_base | 112.2 | 138.7 | 133.6 | 48.2 | 5.884 / 5.885 | 13.6 -> 15.8 | 24.1 -> 28.2 |
| + time in every layer | 117.7 | 136.2 | 132.9 | 47.2 | 5.894 / 5.905 | 14.3 -> 16.6 | 24.0 -> 27.9 |
| + sinusoidal embedding | 114.6 | 140.0 | 136.0 | 47.0 | 5.902 / 5.905 | 13.6 -> 16.0 | 24.2 -> 28.9 |
| + log s instead of t | 117.3 | 143.8 | 134.2 | 47.7 | 5.890 / 5.897 | 13.9 -> 16.4 | 24.1 -> 28.4 |
| + zero init | 114.0 | 139.6 | 134.9 | 47.7 | 5.884 / 5.888 | 13.8 -> 15.7 | 24.5 -> 29.1 |
| + lr 1e-3 | 129.7 | 151.0 | 141.2 | 51.6 | 5.927 / 5.927 | 13.8 -> 18.2 | 24.0 -> 29.1 |
| + dropout 0.1 | 108.9 | 125.4 | 127.5 | 48.5 | 6.027 / 6.027 | 13.7 -> 14.8 | 23.3 -> 24.8 |
| + residual | 96.6 | 121.7 | 123.3 | 45.4 | 5.906 / 5.913 | 13.2 -> 14.1 | 23.4 -> 24.8 |
| + LayerNorm | 97.4 | 121.4 | 119.5 | 44.4 | 5.903 / 5.903 | 13.2 -> 13.6 | 23.4 -> 24.5 |
| + residual + LayerNorm (`res_norm`) | 102.8 | 130.0 | 128.2 | 46.7 | 5.908 / 5.927 | 14.0 -> 14.6 | 24.0 -> 26.2 |
| timeres_small (all on, dropout 0.1, lr 1e-3) | 97.9 | 123.2 | 121.2 | 44.5 | 5.936 | 13.4 -> 13.9 | 23.1 -> 24.1 |
| deep: 256 x 8 blocks, all on | 99.6 | 121.8 | 120.4 | 45.0 | 5.945 / 5.951 | 13.6 -> 14.3 | 23.1 -> 24.3 |
| deep without residual | 248.4 | 261.2 | 192.2 | 93.7 | 20.996 / 20.996 | 27.2 -> 30.6 | 35.5 -> 40.4 |

- Two groups: every network with residual and/or LayerNorm (5 runs) is at 97-103 mm on the left leg and drifts by
  0.4-1 deg in the second phase; every network without them (6 runs) is at 109-130 mm and drifts by 2-2.4 deg. This
  gap of 10-20 mm is larger than any difference inside a group.
- Inside a group the differences are of the size of the noise of one training seed: `abl_base` and `+ zero init`
  are nearly the same network and differ by 1-2 mm; `res_norm` is 5-9 mm worse than each of its components alone,
  which an additive effect cannot explain. The validation loss of `res_norm` rises at the end (5.908 -> 5.927).
- The validation loss does not predict completion: residual and LayerNorm are slightly worse in it than `abl_base`
  (5.90 against 5.88) and much better in completion. Dropout helps completion a little and costs density (6.03).
- Depth (256 x 8) adds nothing to 512 x 2; without skip connections the 17-layer network does not train.
- The first phase (step 100) is 13.2-14.3 deg for every network.

## 7. 2026-11-15: DPoser's size and training budget (`dposer_like`)

Config `dposer_like`: timeres with DPoser's TimeFC size (1024 x 2 blocks, a 512-dim time embedding, dropout 0.1,
7.3M parameters; DPoser 7.2M) and DPoser's training (200k steps x 5120, lr 2e-4, cosine with 5k warm-up, EMA
0.9999) on all frames (`--rotations ~/data/AMASS_rotations_posedflow`), as DPoser's full run; LayerNorm instead of
GroupNorm, rotation matrices and IGSO(3) as every RSGM. Trained on workstation1 (about 4.2 h on an RTX 4090).

| denoiser | left_leg | legs | arms | trunk | valid loss best / last | left_leg 100 -> 199 | arms 100 -> 199 |
|---|---|---|---|---|---|---|---|
| DPoser (control) | **79.4** | **103.3** | **110.6** | 43.5 | – | 10.8 -> 11.5 | 21.7 -> 22.1 |
| RSGM dposer_like | 94.8 | 124.0 | 125.5 | **42.6** | 5.986 / 6.010 | 13.4 -> 13.6 | 24.0 -> 25.5 |

The same hybrid and trajectory as section 6: `dposer_like` is in the group of the networks with residual or
LayerNorm, the first phase is unchanged. Eight times the training samples, ten times the data and DPoser's size do
not close the gap. Its validation loss is worse than the c10 runs', as with dropout in section 6.

## 8. 2026-11-15: D-Flow on validation (partial)

D-Flow (PoseD-Flow's lr 0.1 and running weight 1e-3, Heun on the EDM times with 50 network calls, the best RSGM
setting of [the completion report](2026-11-13_pose_completion_rsgm_vs_dposer.md)) on 1000 validation poses, K = 10,
MPVPE mean (mm) / APD (cm) / best of 10 (mm), `dflow_valid.py` on workstation2 (RTX 6000 Ada):

| model | left_leg | legs | arms | trunk | mean / best of 10 |
|---|---|---|---|---|---|
| RSGM 512x4 MLP, c10, 30k | 95.2 / 7.65 / 46.2 | 113.0 / 8.76 / 67.1 | 117.8 / 7.12 / 69.4 | 47.4 / 2.06 / 27.0 | **93.33** / 52.43 |
| RSGM dposer_like, full, 200k | 94.7 / 7.56 / 46.3 | 116.1 / 9.24 / 67.9 | 119.8 / 7.33 / 69.1 | 46.8 / 2.03 / 26.6 | 94.35 / 52.46 |

In D-Flow, too, DPoser's size and budget give nothing over the 512x4 MLP. The validation numbers are higher than the
test numbers of the completion report (512x4, Heun EDM 50: 88.32 / 49.92 on the test): other poses; compare rows
within a table only. The other rows of the plan (PoseD-Flow on validation, the 512x4 seeds 11 and 12, the networks of
section 6) were not run to the end; the plan and its rule for the test are below.

## 9. 2026-11-16: z-scored tangent input (`abl_z`, `res_norm_z`)

Question: does the score network fail at small noise because it sees raw rotation matrices, in which joints of small
spread (the spine, the shoulders) barely change their 9 numbers? DPoser sees z-scored axis-angle.

`inputs="local+z"` (`hp/models/rsgm.py`) gives the network, next to the 9J matrix entries, z_j = log(M_j^T x_j) /
sigma_j (3J numbers): M_j is the Karcher mean of joint j over the 1,861,105 training poses of c10, sigma_j the std of
each coordinate of the log (`z_statistics`, kept as buffers and model arguments). The matrices stay, so the input is
continuous where the log jumps (angle pi from M_j, at large t). The spread ranges from 0.04-0.08 rad (Spine2) to 0.5
rad (elbows, knees), so z magnifies the spine about 20 times relative to the knees. Diffusion, score parametrization,
loss and weighting are unchanged. Configs `abl_z` = `abl_base` + z and `res_norm_z` = `res_norm` + z: each pair
differs by the input only (30k x 4096, seed 10, c10, std weighting; workstation1, RTX 4090, 21 min each; 1.20M
parameters, 29k more than without z).

The rule, written before the runs: the input helps if the left-leg error at step 100 moves from about 13.4 deg
clearly toward DPoser's 10.8 deg and the hybrid on the left leg drops clearly below the 97-103 mm of the networks with
residual or LayerNorm.

Hybrid on 500 validation poses, K = 10, MPVPE mean (mm) / APD (cm) / best of 10 (mm); validation loss of the run;
hidden-joint error of the trajectory at steps 100 and 199 (deg, 300 validation poses); `eval_runs.sh` on the Mac:

| run | left_leg | legs | arms | trunk | valid loss best / last | left_leg 100 -> 199 | arms 100 -> 199 |
|---|---|---|---|---|---|---|---|
| DPoser (control) | **79.4** | **103.3** | **110.6** | 43.5 | – | **10.8 -> 11.5** | **21.7 -> 22.1** |
| abl_base | 112.2 / 9.52 / 54.8 | 138.7 / 11.52 / 80.0 | 133.6 / 8.09 / 84.2 | 48.2 / 2.22 / 26.1 | 5.884 / 5.885 | 13.6 -> 15.8 | 24.1 -> 28.2 |
| abl_z | 106.0 / 8.83 / 51.7 | 127.3 / 10.20 / 76.1 | 130.0 / 7.29 / 85.1 | 46.0 / 2.13 / 25.3 | 5.903 / 5.903 | 13.2 -> 14.7 | 23.8 -> 27.0 |
| res_norm | 102.8 / 7.48 / 54.1 | 130.0 / 9.26 / 80.4 | 128.2 / 6.65 / 86.5 | 46.7 / 1.63 / 28.8 | 5.908 / 5.927 | 14.0 -> 14.6 | 24.0 -> 26.2 |
| res_norm_z | 108.0 / 7.48 / 57.3 | 127.5 / 8.91 / 79.6 | 126.8 / 6.57 / 83.4 | 47.1 / 1.66 / 29.1 | 6.043 / 6.043 | 14.2 -> 15.2 | 23.8 -> 25.6 |
| RSGM dposer_like (full, 200k) | 94.8 / 7.30 / 49.3 | 124.0 / 8.75 / 78.3 | 125.5 / 6.74 / 83.0 | **42.6** / 1.69 / 25.3 | 5.986 / 6.010 | 13.4 -> 13.6 | 24.0 -> 25.5 |

Neither part of the rule holds: the first phase stays in the band of every other network (13.2-14.3 deg), and the
hybrid on the left leg is 106.0 and 108.0 mm. Against `abl_base` the input gains 2-11 mm on every occlusion and less
drift; against `res_norm` the sign changes from occlusion to occlusion (left leg 5 mm worse, legs and arms 1-3 mm
better), within the spread of one seed seen in section 6. The validation loss of `res_norm_z` is worse (6.043 against
5.908). The representation of the input is not the cause of the slow first phase.

Added the same day: `dposer_like_z` (`dposer_like` + z, full data, 200k x 5120, 2.97 h on workstation1) against
`dposer_like`, same hybrid and trajectory:

| run | left_leg | legs | arms | trunk | valid loss best / last | left_leg 100 -> 199 | arms 100 -> 199 |
|---|---|---|---|---|---|---|---|
| RSGM dposer_like (full, 200k) | 94.8 / 7.30 / 49.3 | 124.0 / 8.75 / 78.3 | 125.5 / 6.74 / 83.0 | 42.6 / 1.69 / 25.3 | 5.986 / 6.010 | 13.4 -> 13.6 | 24.0 -> 25.5 |
| dposer_like_z | 94.2 / 7.23 / 49.5 | 122.3 / 8.98 / 75.0 | 124.5 / 6.50 / 82.7 | 42.7 / 1.71 / 25.1 | 6.065 / 6.066 | 13.2 -> 13.3 | 24.1 -> 25.6 |

The rule fixed before it (left leg at step 100 at most 12.5 deg and the hybrid on the left leg at most 90 mm) does
not hold: the two differ by 0-2 mm and 0.2 deg.

The z input breaks the exact likelihood. Validation log-likelihood of the 500 poses of the quick check (EMA weights,
nats relative to uniform on SO(3)^19, `loglik_valid.py` on the Mac):

| run | mean +- s.e.m. | median | min / 1% / 5% | poses below 0 |
|---|---|---|---|---|
| abl_base | 135.88 +- 0.81 | 136.6 | 72.8 / 97.2 / 106.5 | 0 |
| abl_z | 130.35 +- 5.34 | 138.4 | -2019 / -14.0 / 102.5 | 6 |
| dposer_like | 136.58 +- 0.78 | 137.1 | 80.7 / 98.6 / 107.4 | 0 |
| dposer_like_z | -1.13 +- 59.46 | 140.2 | -20595 / -2163 / 89.5 | 19 |

The median is as good or better, but a few percent of the poses get thousands of nats wrong (and `abl_z` a maximum of
766): the log jumps at angle pi from M_j, the probability flow passes there at large t, and the exact divergence there
is meaningless. A smooth feature (vee(M_j^T x_j - x_j^T M_j) / 2 = sin(angle) axis) would avoid it; not done, since the
input does not help completion.

## 10. 2026-11-16: Per-joint noise (`abl_aniso`, `abl_residual_aniso`, `abl_norm_aniso`)

Question: is the slow first phase the isotropic noise? DPoser adds its noise to z-scored coordinates, so in radians
the noise of a joint is proportional to its spread, and at every noise level every joint has the same
signal-to-noise ratio. RSGM's IGSO(3) noise has one angle for all joints: at a t where the knees (spread about 0.5 rad)
are still clear, the spine and the shoulders (0.04-0.2 rad) are drowned.

`joint_scale` = c (`hp/models/rsgm.py`): joint j diffuses with the Brownian time s_j(t) = min(c_j s(t), 20), beta_j =
d s_j / dt, so x_t | x_0 is still IGSO(3) per joint and the target of the loss stays exact; the std trick, the
weighting std_j(t)^2, the samplers and the likelihood work joint by joint, and the network still gets one t.
c_j = sigma_j^2 / min_k sigma_k^2 with sigma_j the RMS spread of joint j around its Karcher mean (`fit_joint_scale` of
the z statistics of section 9): 1 (Spine2) to 42.8 (right elbow), about 35 for the knees. The cap at 20 (uniform to
exp(-20)) keeps the IGSO(3) numerics finite, which fail above about 30 (c_j s(1) reaches 160). In the hybrid the RSGM
time is chosen with s(t_r) = mean_j s_j^DPoser / c_j and the noise of joint j is IGSO(3) of c_j s(t_r): close to
DPoser's own noise of every joint; for c = 1 it is the old matching (`abl_base` reproduces its numbers exactly).

Configs `abl_aniso` = `abl_base` + c, `abl_residual_aniso` and `abl_norm_aniso` = `abl_residual` and `abl_norm` + c;
each pair differs by the noise only (30k x 4096, c10, std weighting). `abl_aniso` seed 10 was trained with the CPU
noise of the loss (workstation1, 21 min); seed 11 and the other two with the noise drawn on the GPU (branch
`experimental/igso_gpu`, 11-14 min each on a loaded workstation1; section 11).

The rule, written before the runs (as section 9): the left-leg error at step 100 moves from about 13.4 deg clearly
toward 10.8 deg, and the hybrid on the left leg drops clearly below the 97-103 mm of the networks with residual or
LayerNorm.

Hybrid on 500 validation poses, K = 10, MPVPE mean (mm) / APD (cm) / best of 10 (mm); validation loss of the run;
hidden-joint error of the trajectory at steps 100 and 199 (deg, 300 validation poses); `eval_runs.sh` on the Mac:

| run | left_leg | legs | arms | trunk | valid loss best / last | left_leg 100 -> 199 | arms 100 -> 199 |
|---|---|---|---|---|---|---|---|
| DPoser (control) | **79.4** | **103.3** | 110.6 | 43.5 | – | **10.8 -> 11.5** | **21.7 -> 22.1** |
| abl_base | 112.2 / 9.52 / 54.8 | 138.7 / 11.52 / 80.0 | 133.6 / 8.09 / 84.2 | 48.2 / 2.22 / 26.1 | 5.884 / 5.885 | 13.6 -> 15.8 | 24.1 -> 28.2 |
| abl_residual | 96.6 / 7.27 / 50.9 | 121.7 / 8.72 / 76.6 | 123.3 / 6.37 / 83.0 | 45.4 / 1.86 / 26.2 | 5.906 / 5.913 | 13.2 -> 14.1 | 23.4 -> 24.8 |
| abl_norm | 97.4 / 7.89 / 47.8 | 121.4 / 9.10 / 74.6 | 119.5 / 6.04 / 81.8 | 44.4 / 1.79 / 26.0 | 5.903 / 5.903 | 13.2 -> 13.6 | 23.4 -> 24.5 |
| RSGM dposer_like (full, 200k) | 94.8 / 7.30 / 49.3 | 124.0 / 8.75 / 78.3 | 125.5 / 6.74 / 83.0 | **42.6** / 1.69 / 25.3 | 5.986 / 6.010 | 13.4 -> 13.6 | 24.0 -> 25.5 |
| abl_aniso, seed 10 | 93.4 / 6.68 / 51.4 | 116.3 / 8.02 / 74.4 | 121.6 / 6.12 / 82.2 | 47.8 / 2.06 / 26.5 | 1.539 / 1.539 | 12.3 -> 13.9 | 23.1 -> 25.5 |
| abl_aniso, seed 11 | 93.0 / 6.83 / 49.6 | 114.1 / 7.92 / 71.6 | 121.7 / 5.92 / 82.1 | 47.3 / 1.97 / 26.8 | 1.549 / 1.549 | 12.2 -> 13.5 | 23.1 -> 25.4 |
| abl_residual_aniso | 89.6 / 6.03 / 50.4 | 107.6 / 6.66 / 71.3 | 115.7 / 4.96 / 82.6 | 46.6 / 1.74 / 28.7 | 1.550 / 1.551 | 12.3 -> 12.8 | 22.7 -> 23.1 |
| abl_norm_aniso | 87.0 / 5.81 / 49.3 | 105.2 / 6.40 / 70.6 | **108.0** / 4.87 / 75.0 | 44.0 / 1.61 / 26.5 | 1.556 / 1.556 | 12.1 -> 12.3 | 22.4 -> 22.6 |

Both parts of the rule hold. The first phase leaves the band of all isotropic networks (13.2-14.3 deg) for the first
time: 12.1-12.3 deg, about half of the way to DPoser, and the two seeds of `abl_aniso` agree within 0.1 deg and
0.4-2 mm. The noise adds up with residual and LayerNorm (7-16 mm on the left leg, the legs and the arms in each pair);
with LayerNorm the drift of the second phase nearly vanishes (12.1 -> 12.3 deg) and the hybrid is within 2 mm of
DPoser on the legs and better on the arms. The APD drops with the noise (left leg 5.8-6.8 against 7.3-9.5 cm): part of
the gain in the mean may be less diversity. The validation losses with c are not comparable to those without (the
weighting std_j^2 differs per joint).

Added the same day: `dposer_like_aniso` (`dposer_like` + c, full data, 200k x 5120; c from the z statistics of the
full data), trained twice on workstation1: with the DataLoader and with `train.data_on_device` (section 12; the same
seed, other order of the poses, so in effect two seeds). Hybrid and trajectory as above:

| run | left_leg | legs | arms | trunk | valid loss best / last | left_leg 100 -> 199 | arms 100 -> 199 |
|---|---|---|---|---|---|---|---|
| RSGM dposer_like (full, 200k) | 94.8 / 7.30 / 49.3 | 124.0 / 8.75 / 78.3 | 125.5 / 6.74 / 83.0 | 42.6 / 1.69 / 25.3 | 5.986 / 6.010 | 13.4 -> 13.6 | 24.0 -> 25.5 |
| dposer_like_aniso, DataLoader | 97.3 / 6.45 / 54.4 | 121.0 / 7.48 / 81.6 | 109.6 / 5.22 / 74.5 | 43.9 / 1.59 / 27.3 | 1.613 / 1.616 | 11.9 -> 13.1 | 22.4 -> 22.9 |
| dposer_like_aniso, data on device | 97.4 / 6.28 / 55.5 | 122.9 / 7.57 / 81.7 | 115.0 / 5.07 / 80.5 | 44.8 / 1.57 / 27.9 | 1.610 / 1.612 | 12.0 -> 13.2 | 22.6 -> 23.4 |

The two runs agree within 2 mm except the arms (5.4 mm). Against `dposer_like` the first phase moves the most of all
networks (11.9 deg, 1.1 deg from DPoser) and the arms gain 10-16 mm, but the left leg and the trunk are 1-3 mm worse
and the drift of the second phase is back (+1.2 deg): DPoser's size, data and budget do not beat `abl_norm_aniso`.

D-Flow (Heun EDM 50, `dflow_valid.py` on workstation1) on the 1000 validation poses of section 8, MPVPE mean (mm) /
APD (cm) / best of 10 (mm):

| model | left_leg | legs | arms | trunk | mean / best of 10 | APD |
|---|---|---|---|---|---|---|
| RSGM 512x4 MLP, c10 (isotropic) | 95.2 / 7.65 / 46.2 | 113.0 / 8.76 / 67.1 | 117.8 / 7.12 / 69.4 | 47.4 / 2.06 / 27.0 | 93.33 / 52.43 | 6.40 |
| RSGM dposer_like, full (isotropic) | 94.7 / 7.56 / 46.3 | 116.1 / 9.24 / 67.9 | 119.8 / 7.33 / 69.1 | 46.8 / 2.03 / 26.6 | 94.35 / 52.46 | 6.54 |
| abl_norm_aniso | 96.0 / 6.98 / 51.7 | 110.6 / 7.64 / 69.9 | 112.5 / 6.46 / 68.5 | 49.4 / 2.15 / 27.6 | 92.12 / 54.42 | 5.81 |
| dposer_like_aniso, data on device | 91.7 / 6.53 / 49.4 | 110.2 / 7.55 / 68.6 | 110.8 / 5.95 / 68.3 | 49.3 / 2.02 / 27.9 | 90.49 / 53.54 | 5.51 |

The mean drops by 1-4 mm, but the APD drops too (5.5-5.8 against 6.4-6.5 cm) and the best of 10 is 1-2 mm worse:
less diversity, which D-Flow cannot trade back, so no gain at equal APD can be read from it.

Inpainting with per-joint noise: worse than isotropic, 2-3 mm on c10 (norm), 0.2-1.1 mm on full (dposer_like); see
[the completion report](2026-11-13_pose_completion_rsgm_vs_dposer.md), section 14.

## 11. 2026-11-16: The IGSO(3) noise on the GPU

Not a change of method: the seed-11 and GPU-noise runs of section 10 drew the noise of the loss on the GPU
(`experimental/igso_gpu`). A training step is 6-10x faster on an RTX 4090, and the loss, the validation loss and
inpainting are unchanged. The separate report is
[2026-11-16_igso3_noise_on_gpu.md](2026-11-16_igso3_noise_on_gpu.md).

## 12. 2026-11-16: Training throughput (data on the device, TF32, batch size)

Section 11 left the DataLoader as the suspect: it collates a batch pose by pose on the CPU and copies it. Two options
of the trainer (`hp.training.trainer`, branch `experimental/aniso-models`): `train.data_on_device` keeps the training
poses on the device and slices batches of a permutation drawn there every pass (the same sampling: every pose once
per pass); `train.tf32` allows TF32 matrix products on cuda. The EMA update became one foreach call.
`scripts/benchmark_training_throughput.py`: 20 warm-up and 200 timed training steps on the c10 training poses, per
network, batch size, loader and TF32; workstation1, one RTX 4090 shared with other users' jobs, so single rows can be
off (e.g. dposer_like, DataLoader, TF32, batch 20480). Thousands of poses per second (ms per step in brackets):

| network | loader | TF32 | 5120 | 10240 | 20480 | 40960 | 81920 |
|---|---|---|---|---|---|---|---|
| abl_norm_aniso (1.2M) | DataLoader | off | 374 (13.7) | 376 (27.2) | 357 (57.4) | 340 (120.5) | 309 (265.0) |
| abl_norm_aniso | DataLoader | on | 390 (13.1) | 387 (26.5) | 354 (57.8) | 344 (119.2) | 308 (265.8) |
| abl_norm_aniso | device | off | 1740 (2.9) | 2125 (4.8) | 2178 (9.4) | 2176 (18.8) | 2089 (39.2) |
| abl_norm_aniso | device | on | 1681 (3.1) | 2476 (4.1) | **2736** (7.5) | 2533 (16.2) | 2413 (34.0) |
| dposer_like_aniso (7.3M) | DataLoader | off | 331 (15.5) | 318 (32.2) | 298 (68.8) | 290 (141.4) | 268 (306.2) |
| dposer_like_aniso | DataLoader | on | 325 (15.8) | 298 (34.4) | 242 (84.7) | 296 (138.5) | 272 (300.7) |
| dposer_like_aniso | device | off | 588 (8.7) | 613 (16.7) | 613 (33.4) | 628 (65.2) | 632 (129.5) |
| dposer_like_aniso | device | on | 773 (6.6) | 783 (13.1) | 790 (25.9) | **794** (51.6) | 791 (103.5) |

- The DataLoader was the bottleneck: it caps every network at 300-390 thousand poses per second, whatever the batch
  and TF32. With the data on the device a step at batch 5120 is 4.7x faster for the 1.2M network (2.9 against 13.7 ms)
  and 1.8x for the 7.3M one (8.7 against 15.5 ms).
- A larger batch helps only the small network (up to 2.2-2.7 million poses per second from 10240-20480 on); the 7.3M
  network is saturated at 5120 already (588-632 and 773-794 thousand). The batch of the pairs (4096 and 5120) can stay.
- TF32 gives 1.3x for the 7.3M network, little for the 1.2M one. It changes the precision of the network's products,
  so runs that are paired with float32 runs keep it off.
- Memory: the c10 poses on the device take about 1.3 GB, all frames (18.6M poses) about 13 GB in float32.

## 13. 2026-11-17: Plan of a full factorial study of five components (written before any run)

Question: which of the components of sections 6-10 matter, alone and together, for completion and for generation,
and do the noise (first phase) and the stabilization of the network (drift) add up or interact? So far each component
was changed alone on `abl_base`, one seed each; `res_norm` being worse than residual and LayerNorm alone was left
open, and per-joint noise helped the hybrid but not inpainting.

Design: a full 2^5 factorial, one run per cell (32 runs, seed 10). With one run per cell every main effect, every
2-way and every 3-way interaction is estimated without aliasing, each as a difference of two means of 16 runs (its
standard error 2 sigma / sqrt(32), about 1 mm for sigma = 3 mm per run); the six 4- and 5-way interactions estimate
the noise, next to the spread of seeds known from sections 10-11 (about 2 mm with LayerNorm or residual, up to 7 mm
for the plain MLP). A half fraction with two seeds would cost the same and alias the pairs with the triples. Two cells
(the base and the predicted best) get a second seed as a direct check of the noise.

| factor | low (-1) | high (+1) |
|---|---|---|
| R: residual blocks | off | on |
| N: LayerNorm | off | on |
| A: noise | isotropic | per joint (joint_scale, section 10) |
| D: dropout | 0 | 0.1 |
| W: width | 512 | 1024 |

Everything else is `abl_base` (timeres with 2 blocks, the time as a scalar at the input, no zero init, lr 2e-3, 30k x
4096, c10, std weighting), trained with the GPU noise and `train.data_on_device` (sections 11-12). Left out: the time
conditioning and zero init (no effect alone, section 6), the z input (section 9), the size of DPoser and full data
(section 7, later for the chosen cell).

Responses of every run, on validation only:
- completion: inpainting at one fixed point, the rule point of the isotropic `abl_norm` study (200 steps, guidance
  0.095, resample 5, no replacement), 1000 validation poses, K = 10, four occlusions: MPVPE mean, best of 10, APD.
  One point favours networks like `abl_norm`; the effects on the APD at this point show how the trade-off moves.
- generation (the PoseD-Flow protocol on validation instead of test): 20 sets of 500 samples, FID against the joint
  statistics of the validation poses (FID_val) and of the training poses (FID own), APD, dNN; the harness against
  the validation poses: Wasserstein, recall, precision, log-likelihood of 1000 validation poses.
- diagnostics: the hybrid (500 validation poses) and the trajectory (first phase at step 100, drift to step 199).

Rule for the choice, fixed now: among the cells with an inpainting APD of at least 6.40 cm (as the rules of the
completion studies) and an FID_val not worse than that of the cell R-N+A-D-W- (isotropic `abl_norm`) by more than the
half-width of its 95% interval, the cell with the lowest inpainting mean. It and the cell R-N+A-D-W- get a second
seed; the chosen cell is then tuned by an inpainting study (as section 14 of the completion report) and only its
final point goes to the test.

### Results (2026-11-18)

The 32 cells trained on workstation2 (GPU noise, data on the device), all responses by
`scripts/evaluate_factorial.py` on workstation1 (cuda; one hybrid call failed once, likely out of GPU memory next to
another job, and went through on the second try), effects by `explore/evaluation/factorial_effects.py`. The standard
errors come from the six 4- and 5-way interactions; they imply a spread of about 0.7 mm per run in inpainting and 2.4
mm in the hybrid, as the seeds of sections 10-11. Main effects (the change from off to on, averaged over the other
factors):

| response | R residual | N LayerNorm | A per-joint noise | D dropout | W width 1024 | SE |
|---|---|---|---|---|---|---|
| inpainting mean (mm) | **-1.34** | +0.34 | +0.60 | +0.77 | **-1.96** | 0.25 |
| inpainting best of 10 (mm) | -0.01 | +0.37 | **+1.38** | -0.61 | -0.73 | 0.13 |
| inpainting APD (cm) | -0.33 | 0.00 | -0.25 | +0.34 | -0.28 | 0.03 |
| FID_val | -0.002 | -0.001 | **+0.021** | +0.004 | -0.003 | 0.001 |
| sample APD (cm; validation poses 16.43) | -0.14 | -0.11 | **+2.40** | +0.35 | -0.16 | 0.05 |
| Wasserstein (deg) | -0.25 | -0.05 | **+3.04** | +0.58 | -0.35 | 0.03 |
| precision (deg) | -0.32 | -0.04 | **+3.75** | +0.73 | -0.42 | 0.04 |
| recall (deg) | -0.07 | -0.06 | **+2.22** | +0.21 | -0.15 | 0.01 |
| log-likelihood (nats) | +0.43 | -0.47 | +0.10 | -0.73 | **+1.14** | 0.09 |
| first phase (deg, left leg at step 100) | +0.06 | +0.08 | **-1.21** | +0.06 | -0.35 | 0.04 |
| drift (deg, step 100 -> 199) | -0.22 | -0.29 | -0.29 | -0.54 | -0.18 | 0.09 |
| hybrid left leg (mm) | -2.4 | -1.8 | **-11.7** | -2.8 | -4.2 | 0.8 |
| hybrid legs (mm) | +0.3 | -0.7 | **-14.9** | -4.1 | -2.7 | 0.4 |
| hybrid arms (mm) | -1.6 | -2.4 | **-12.5** | -1.8 | -1.6 | 0.9 |

The largest 2-way interactions: residual x LayerNorm in every completion response (inpainting mean +1.98, |t| 7.9;
hybrid legs +7.5; drift +0.72), residual x dropout (inpainting mean -1.68) and dropout x width (-1.22): dropout
helps only together with residual or width. Per-joint noise interacts little (|AD|, |NA|, |RA| <= 0.5 mm in
inpainting). The 3-way interactions are at most 0.5 mm in inpainting; main effects and pairs describe the cells.

- Per-joint noise does two things: it moves the first phase of score distillation (as in section 10) and it spreads
  the samples. The generated poses get wider than the data (sample APD 17.2-17.4 against 16.4 cm; the isotropic
  networks are at about 15.0, narrower than the data) and farther from it (FID_val, Wasserstein, precision, dNN all
  worse by large margins), and inpainting loses accuracy at its best hypothesis. So the gain in the hybrid is not a
  better prior: it is a prior whose score pulls harder at small noise. (Corrected 2026-11-19: the spread of the
  samples is mostly the sampler, 100 uniform Euler-Maruyama steps, which leaves noise on the joints of large
  joint_scale; with Heun on the EDM grid the sample APD of the per-joint cells without dropout is 14.4-15.0 cm, as
  the isotropic cells, and the FID_val penalty of per-joint noise drops from +0.021 to +0.008. See the next
  subsection.)
- Width and residual are the components that help inpainting and generation together; LayerNorm helps the hybrid
  and does little elsewhere; residual and LayerNorm should not be combined.
- The rule picks `fact_N`, the isotropic LayerNorm cell, which is `abl_norm` itself. 12 of 32 cells pass the
  conditions (inpainting APD >= 6.40, FID_val <= 0.0384):

| cell | inpainting mean / best of 10 / APD | FID_val | Wasserstein | log-likelihood |
|---|---|---|---|---|
| fact_N (LayerNorm) | **88.63** / 49.22 / 6.49 | 0.0364 | 14.55 | 135.64 |
| fact_RNDW | 89.57 / 49.32 / 6.64 | 0.0335 | 14.74 | 136.65 |
| fact_RD | 89.64 / 49.51 / 6.62 | 0.0351 | 14.87 | 135.45 |
| fact_R | 89.73 / 49.89 / 6.47 | 0.0357 | 14.54 | 136.21 |
| fact_0 (abl_base, for reference) | 91.28 / 50.24 / 6.76 | 0.0350 | 14.63 | 136.00 |

Cells outside the rule: `fact_RDW` has the lowest inpainting mean (87.40) at an APD of 6.30, and `fact_DW` the
lowest FID_val (0.0326) at an inpainting APD of 7.08; both are candidates for an inpainting study, which compares at
equal APD, unlike the one fixed point.

### Sampler check, second seeds and extra cells (2026-11-19)

All 32 cells were evaluated a second time on workstation2 (three hybrid calls on workstation1), now with a fourth
part, generation with Heun on the EDM grid (50 steps, 100 network calls; `generation_ode` of
`scripts/evaluate_factorial.py`), next to the six runs below. This evaluation replaces the one above in
`responses.jsonl` and in [the effects file](2026-11-14_score_network_architectures_factorial.txt). Generation is
reproduced (FID_val within 0.0003); inpainting is 0.1-0.3 mm higher than in the first evaluation (another GPU; the main effects move
by at most 0.1 mm: inpainting mean R -1.34, N +0.36, A +0.51, D +0.81, W -2.01, SE 0.24). The tables above keep the
numbers of the first evaluation.

**The sampler.** The model's sampler (Euler-Maruyama, 100 uniform steps) leaves noise on the joints of large
joint_scale, whose Brownian time is up to 42.8 times larger. `explore/evaluation/factorial_sampler_check.py` (Mac, 10
sets of 500 samples):

| cell | sampler | network calls | FID_val | sample APD (cm) |
|---|---|---|---|---|
| fact_N | Euler-Maruyama, 100 uniform | 100 | 0.0375 | 14.79 |
| fact_N | Euler-Maruyama, 1000 uniform | 1000 | 0.0420 | 14.46 |
| fact_N | Euler-Maruyama, 200 EDM | 200 | 0.0370 | 14.79 |
| fact_N | Heun, 50 EDM | 100 | **0.0353** | 15.16 |
| fact_NA | Euler-Maruyama, 100 uniform | 100 | 0.0505 | 17.13 |
| fact_NA | Euler-Maruyama, 1000 uniform | 1000 | 0.0461 | 14.19 |
| fact_NA | Euler-Maruyama, 200 EDM | 200 | **0.0431** | 14.29 |
| fact_NA | Heun, 50 EDM | 100 | 0.0446 | 14.27 |

The too wide samples of per-joint noise are the sampler; its FID_val stays 0.004-0.013 above the isotropic cell with
every sampler. In the factorial with Heun (main effects; SE 0.001 for FID_val, 0.06 for Wasserstein):

| effect | FID_val, model's sampler | FID_val, Heun | Wasserstein, model's sampler | Wasserstein, Heun |
|---|---|---|---|---|
| A per-joint noise | +0.021 | +0.008 | +3.04 | +0.19 |
| D dropout | +0.004 | +0.008 | +0.58 | +1.53 |
| W width 1024 | -0.003 | -0.007 | -0.35 | -0.66 |
| R residual | -0.002 | -0.005 | -0.25 | -0.54 |
| D x W | -0.003 | -0.007 | -0.21 | -0.52 |

With Heun dropout is the component that hurts generation, unless with width 1024 or residual.

**Second seeds** (seed 11; the plan asked for the chosen cell and `fact_N`, the same cell here, so the second one
went to `fact_RDW`, the lowest inpainting mean):

| cell | seed | inpainting mean / best / APD | FID_val (Heun) | first phase (deg) | hybrid mean of 4 (mm) |
|---|---|---|---|---|---|
| fact_N | 10 | 88.92 / 49.64 / 6.50 | 0.0347 | 13.31 | 94.7 |
| fact_N | 11 | 89.56 / 49.82 / 6.53 | 0.0356 | 13.50 | 94.8 |
| fact_RDW | 10 | 87.63 / 48.82 / 6.31 | 0.0327 | 12.93 | 92.9 |
| fact_RDW | 11 | 87.73 / 48.67 / 6.34 | 0.0327 | 12.74 | 93.1 |

The seeds agree within the SE of the factorial; one hybrid occlusion moves by up to 3 mm between seeds, the mean of
four by 0.2.

**The rule** (inpainting APD >= 6.40, FID_val <= 0.0384) passes 13 cells and picks `fact_N` again (88.92); the
next are `fact_NW` 89.65, `fact_RNDW` 89.72, `fact_RD` 89.78, `fact_R` 89.80, within 0.9 mm, while the two seeds of
`fact_N` differ by 0.64 mm. The rule does not separate them.

**Per-joint noise with a smaller minimal noise for the wide joints** (written before the runs: it passes if FID_val
with Heun <= 0.038 with the first phase about 12.1 deg). The hypothesis: the smallest training noise is in t
(loss_t_min), so the wide joints never see noise as small as the narrow ones, by sqrt(c_j). Three runs on `fact_NA`:
`fact_NA_tmin` (loss_t_min 2.2e-4 instead of 0.002, where the widest joint gets the smallest noise of the
isotropic networks), `fact_NA_lik` (likelihood
weighting, which weights the small noise more) and both:

| cell | FID_val (Heun) | first phase (deg) | inpainting mean / best / APD | log-likelihood |
|---|---|---|---|---|
| fact_NA | 0.0439 | 12.12 | 91.03 / 51.91 / 6.33 | 135.64 |
| fact_NA_tmin | 0.0432 | 12.24 | 92.48 / 51.20 / 6.79 | 137.48 |
| fact_NA_lik | 0.0446 | 11.87 | 94.32 / 53.19 / 6.67 | 132.81 |
| fact_NA_tmin_lik | 0.0751 | 11.85 | 99.66 / 54.78 / 7.50 | 135.38 |

All three fail: the small noise of the wide joints is not why per-joint noise generates worse.

**Width 2048** (`fact_RDW_w2048`): inpainting 85.80 / 48.73 / 5.98, FID_val with Heun 0.0333,
hybrid mean 92.4, first phase 13.36. The mean drops by 1.8 mm against `fact_RDW` with the APD by 0.33 cm; at the
fixed point the two cannot be told apart from a narrower prior.

**What each use wants.** The hybrid ranks the cells by per-joint noise: the 18 best of the 38 runs all have it
(hybrid mean 84.3-91.7 mm against 92.4-106.4 without; only `fact_A` alone, 96.2, falls among the isotropic ones),
with narrower hypotheses (hybrid APD 4.3-6.2 against 5.2-7.6 cm). Candidates side by side:

| cell | inpainting mean / best / APD | FID_val (Heun) | Wasserstein (Heun) | first phase | hybrid mean / APD |
|---|---|---|---|---|---|
| fact_N | 88.92 / 49.64 / 6.50 | 0.0347 | 14.87 | 13.31 | 94.7 / 6.22 |
| fact_RDW | 87.63 / 48.82 / 6.31 | 0.0327 | 15.19 | 12.93 | 92.9 / 5.66 |
| fact_RDW_w2048 | 85.80 / 48.73 / 5.98 | 0.0333 | 15.04 | 13.36 | 92.4 / 5.24 |
| fact_RADW | 88.08 / 50.65 / 5.87 | 0.0349 | 15.49 | 11.96 | 84.4 / 4.29 |
| fact_NAW | 89.53 / 51.32 / 6.14 | 0.0406 | 14.64 | 11.74 | 84.3 / 4.60 |
| fact_0 | 91.45 / 50.61 / 6.77 | 0.0334 | 14.97 | 13.52 | 106.4 / 7.56 |

- Inpainting: residual and width help, per-joint noise and residual with LayerNorm hurt.
- The hybrid: per-joint noise, then width and dropout; residual with LayerNorm hurts.
- Generation (Heun): width and residual help, per-joint noise (+0.008) and dropout without width hurt.

No cell is the best in all three. `fact_RADW` comes closest: it is among the best two in the hybrid, as `fact_N` in
FID_val with Heun, and 0.8 mm better in the inpainting mean, but at an APD of 5.87. Whether `fact_RDW`, its width
2048 or `fact_RADW` beat `fact_N` in inpainting can only be told at equal APD: the next step is the inpainting study
of section 14 of the completion report for these cells.

## 14. 2026-11-18: Where the loss is evaluated (noise levels of training)

Question: is the slow first phase of SDS, and the gap at small noise, a matter of how little of the training sees small
noise? With the std weighting t is uniform and s(t) is about 3.75 t^2, so 6% of the loss falls at s < 0.01 and 42% at
s > 1. The likelihood weighting moved the loss to small noise and helped SDS but hurt D-Flow (pose completion report,
sections 6-7); EDM's log-normal noise levels are the usual compromise.

`weighting="lognormal"` (`hp/models/rsgm.py`, `loss_times`): log s(t) ~ N(loss_log_s_mean, loss_log_s_std^2),
truncated to [s(0.002), s(1)] by the inverse CDF; the std(t)^2 weighting stays, only where the loss is evaluated
changes. Configs of `scripts/train_rsgm_posedflow.py`, all `abl_residual` (30k x 4096, c10, seed 10, branch
`experimental/denoising-aniso`, workstation1, 11.8-11.9 min each):

| config | time distribution | loss at s < 0.01 | loss at s > 1 |
|---|---|---|---|
| `abl_residual` | std (t uniform) | 6% | 42% |
| `abl_residual_lik` | likelihood (about log-uniform s at small s) | 51% | 16% |
| `abl_residual_ln_m3` | log-normal N(-3, 2^2) | 21% | 5% |
| `abl_residual_ln_m4` | log-normal N(-4, 2^2) | 38% | 2% |

A first choice N(-4, 1.5^2) was dropped before training: 0.4% at s > 1 would starve the large noise that inpainting
starts from. The rule, written before the runs: a variant is better if it improves the hybrid on the left leg and SDS
denoising at 100 mm, and loses at most 1 mm in the mean of inpainting. All evaluation on workstation1 (`DEVICE=cuda:0`),
validation only.

Hybrid (500 validation poses, K = 10, MPVPE mean (mm) / APD (cm) / best of 10 (mm)) and the hidden-joint error of the
trajectory (300 validation poses, deg); `eval_runs.sh`:

| run | left_leg | legs | arms | trunk | left_leg 100 -> 199 | arms 100 -> 199 |
|---|---|---|---|---|---|---|
| abl_residual | **96.6** / 7.27 / 50.9 | **121.6** / 8.72 / 76.6 | **123.3** / 6.37 / 83.0 | 45.4 / 1.86 / 26.2 | **13.2** -> 14.1 | **23.4** -> 24.8 |
| abl_residual_lik | 99.3 / 8.07 / 48.7 | 121.7 / 9.42 / 73.2 | 126.0 / 6.89 / 83.5 | 48.0 / 2.02 / 27.5 | 13.5 -> 14.1 | 23.6 -> 25.3 |
| abl_residual_ln_m3 | 97.7 / 6.43 / 54.9 | 128.6 / 8.25 / 83.7 | 128.1 / 6.64 / 83.2 | **43.6** / 1.46 / 28.1 | 13.4 -> 14.2 | 24.2 -> 26.2 |
| abl_residual_ln_m4 | 102.2 / 6.99 / 56.6 | 123.3 / 8.17 / 80.0 | 130.2 / 6.68 / 86.1 | 47.4 / 1.56 / 30.5 | 13.5 -> 14.1 | 23.9 -> 26.1 |

Inpainting at the test point of `abl_residual` (`residual-t81`: 400 EDM steps, guidance 0.049, resample 5, no
replacement), 1000 validation poses, K = 10, means over the four occlusions (`inpaint_valid.py`):

| run | mean (mm) | best of 10 (mm) | APD (cm) |
|---|---|---|---|
| abl_residual | 88.56 | **49.04** | 6.45 |
| abl_residual_lik | 91.99 | 50.87 | 6.71 |
| abl_residual_ln_m3 | **87.90** | 50.82 | 5.97 |
| abl_residual_ln_m4 | 89.43 | 51.72 | 6.09 |

SDS motion denoising (100 validation sequences, the SDS settings tuned for RSGM 512x4 c10, MPJPE / MPVPE in mm;
`scripts/evaluate_denoising.py`):

| run | 40 mm | 100 mm |
|---|---|---|
| abl_residual | 18.63 / 37.97 | **30.81** / 51.26 |
| abl_residual_lik | **18.61** / 37.90 | 30.88 / 51.27 |
| abl_residual_ln_m3 | 18.73 / 37.95 | 30.83 / 51.34 |
| abl_residual_ln_m4 | 18.76 / 38.00 | 30.85 / 51.24 |

No variant meets the rule; a negative result. The likelihood weighting is worse in the hybrid and 3.4 mm worse in the
mean of inpainting. `ln_m3` has a 0.7 mm lower inpainting mean only with less diversity (APD 5.97 against 6.45 cm) and
a 1.8 mm worse best of 10, and is worse in the hybrid on the left leg; `ln_m4` is worse everywhere. The first phase
stays at 13.2-13.5 deg whether 6% or 51% of the loss is at small noise: it moved only with per-joint noise (section
10, 12.1-12.3 deg), so it is the geometry of the noise, not the amount of training at small noise. Denoising hardly
depends on the prior here (all within 0.15 mm). The validation losses are not comparable across time distributions.
Keep `weighting="std"`.

Added the same day: the three aniso runs of section 10 trained with the same configs and seeds on both paths
(workstation1; CPU path in `~/data/experiments/cpu_noise/`, GPU path in `igso_speed/`), evaluated as in section 10
(hybrid on 500 validation poses, MPVPE mean / APD / best of 10; trajectory on 300; `eval_runs.sh` on the Mac). The
same seed is not the same random stream on the two paths (CPU and CUDA generators), so a pair differs by the seed as
well. The rule written before: the paths are equivalent if a pair differs by at most 1-2 mm in the hybrid and about
0.1 deg in the first phase.

| run | noise | left_leg | legs | arms | trunk | valid loss | left_leg 100 -> 199 | arms 100 -> 199 |
|---|---|---|---|---|---|---|---|---|
| abl_aniso s11 | CPU | 99.6 / 7.11 / 52.9 | 120.1 / 8.24 / 75.8 | 115.7 / 6.13 / 76.3 | 47.1 / 2.05 / 26.0 | 1.547 | 12.6 -> 14.5 | 23.1 -> 25.7 |
| abl_aniso s11 | GPU | 93.0 / 6.83 / 49.6 | 114.1 / 7.92 / 71.6 | 121.7 / 5.92 / 82.1 | 47.3 / 1.97 / 26.8 | 1.549 | 12.2 -> 13.5 | 23.1 -> 25.4 |
| abl_residual_aniso | CPU | 89.1 / 5.95 / 50.2 | 109.5 / 6.91 / 72.7 | 113.3 / 4.81 / 81.4 | 46.1 / 1.83 / 27.4 | 1.541 | 12.2 -> 12.7 | 22.6 -> 23.1 |
| abl_residual_aniso | GPU | 89.6 / 6.03 / 50.4 | 107.6 / 6.66 / 71.3 | 115.7 / 4.96 / 82.6 | 46.6 / 1.74 / 28.7 | 1.551 | 12.3 -> 12.8 | 22.7 -> 23.1 |
| abl_norm_aniso | CPU | 86.3 / 5.58 / 50.3 | 103.5 / 6.31 / 69.0 | 107.9 / 4.84 / 75.3 | 43.4 / 1.68 / 25.8 | 1.552 | 12.1 -> 12.3 | 22.1 -> 22.4 |
| abl_norm_aniso | GPU | 87.0 / 5.81 / 49.3 | 105.2 / 6.40 / 70.6 | 108.0 / 4.87 / 75.0 | 44.0 / 1.61 / 26.5 | 1.556 | 12.1 -> 12.3 | 22.4 -> 22.6 |

With residual or LayerNorm the paths agree (0.1-2.4 mm, at most 0.1 deg). The plain MLP `abl_aniso` differs by up to
6.6 mm and 0.5 deg, with signs that change between the occlusions (the legs better on the GPU path, the arms on the
CPU path): the spread of one seed of a network whose second phase drifts, not a shift of the path. So the agreement of
`abl_aniso` seeds 10 and 11 in section 10 (0.4-2 mm) was partly luck; its spread between runs is up to about 7 mm.
The validation losses of the GPU path are 0.002-0.01 higher in all three pairs, too few pairs to tell.

## 15. 2026-11-19: Per-axis noise within a joint (`fact_NA_x`) and the alpha family

(Section 14, the noise levels of training, is on dev.)

**Question.** Per-joint noise (section 10) gives every joint one Brownian time, so its noise is isotropic within the
joint, while DPoser z-scores each axis-angle coordinate on its own. The spread of a joint is far from isotropic:
`explore/evaluation/joint_covariance_spectrum.py` on the 1,861,105 c10 training poses (stds along the principal axes
of log(M_j^T x_j), deg):

| joint | c_j | std 1 / 2 / 3 (deg) | lambda1 / lambda3 | share of axis 1 |
|---|---|---|---|---|
| knees (LeftLeg, RightLeg) | 35 | 31.2 / 9-10 / 4.0 | 61-62 | 0.89-0.91 |
| hips (LeftUpLeg, RightUpLeg) | 21 | 23-24 / 8-9 / 4-5 | 24-35 | 0.84-0.87 |
| Spine0 | 8.8 | 15.3 / 5.0 / 3.7 | 17 | 0.86 |
| elbows | 38-43 | 30-32 / 15-16 / 8-9 | 12-14 | 0.75-0.76 |
| neck, head, hands, Spine1, Spine2 | 1-22 | | 3-8 | 0.47-0.71 |

With one std per joint (19 deg for a knee) the noise is too small along the flexion axis (31 deg) and up to about 20
times too large in variance along the two others. The first axis of the knees, hips and spine is close to the x axis
of the joint's frame and that of the elbows to the y axis, so DPoser's per-coordinate z-scoring gives its noise
nearly this shape.

**Method** (`joint_cov` of `hp.models.rsgm`, aniso_x; commit 08b02f7). Below a Brownian time S_ANISO = 0.05 the noise of
joint j is x0 exp(eps), eps ~ N(0, s_j K_j) in the frame of x0, K_j with the principal axes of the covariance and its
eigenvalues over their mean; between 0.05 and S_ISO = 1 the shape goes log-linearly to isotropic; from 1 on it is the
exact IGSO(3) (the wrapped normal of a large variance is singular at the identity). The target is the score of the
wrapped normal (a sum over the preimages of exp, by autograd); the network outputs it in whitened coordinates. The
tests check Stein's identity on samples of the kernel in all three regimes and the IGSO(3) and Gaussian limits. These
kernels are not the transitions of one SDE: no exact likelihood, approximate samplers, no inpainting yet. The SDS
denoising is x_t exp(s_j K_j score); the hybrid draws the noise of the model. `fact_NA_x` is `fact_NA` (LayerNorm and
per-joint noise) with `joint_cov`, so the pair differs by the shape within the joints only. Training: c10, 30k x 4096
as all cells; seed 10 on workstation2 (8.7 min), seed 11 on the Mac (about 60 min with the noise on the CPU).

**Rule, written before the run:** the left leg at step 100 of `fact_NA_x` against `fact_NA`: lower by >= 0.6 deg, an
effect; by < 0.3, none; in between, a second seed.

**DPoser's reference.** The 10.8 deg of DPoser so far was DPoser on the full data with the paper's budget. DPoser on c10
with the budget of the RSGM runs (`dposer_posedflow_rsgm_budget_s10`, measured now for the first time) is at 10.94:
for DPoser, data and budget hardly matter. It is the fair reference for the c10 cells.

**Phase diagnostics** (`trajectory.py`, 300 validation poses, K = 10, hidden-joint error in deg; Mac, where
`fact_N` and `fact_NA` reproduce their server values to 0.01 deg):

| model | seed | left_leg 100 | left_leg 199 | arms 100 | arms 199 | spread left_leg 100 |
|---|---|---|---|---|---|---|
| fact_NA | 10 | 12.12 | 12.42 | 22.18 | 22.27 | 7.38 |
| fact_NA | 11 | 12.03 | 12.23 | 21.91 | 22.01 | 7.23 |
| fact_NA_x | 10 | 11.62 | 11.99 | 21.00 | 21.23 | 6.47 |
| fact_NA_x | 11 | 11.52 | 11.91 | 21.40 | 21.79 | 6.53 |
| DPoser c10, RSGM budget | | 10.94 | 11.78 | 21.12 | 21.69 | 6.63 |
| DPoser full, paper budget | | 10.78 | 11.52 | 21.73 | 22.13 | 6.39 |

Per-axis noise lowers the left leg at step 100 by 0.50 and 0.51 deg (seed 10, 11), at step 199 by 0.43 and 0.32, the
arms by 0.51-1.18; the seeds of one model differ by about 0.1 deg. By the rule the effect is in the middle band; the
second seed reproduces it, so it is real but smaller than the 0.6 deg the rule asked for (what to conclude after the
second seed was not written down). Of the gap to DPoser c10 it closes 45% at step 100 (1.14 to 0.63 deg) and 69% at
step 199 (0.55 to 0.17 deg); the arms are on par with DPoser at step 100 and better at step 199. The hypotheses are
narrower (spread -0.8 deg), as DPoser's.

**Hybrid** (`hybrid.py`, 500 validation poses, K = 10, mean of the four occlusions: MPVPE mean (mm) / APD (cm) / best
of 10 (mm); per occlusion in [the output file](2026-11-14_score_network_architectures_peraxis.txt)):

| model | seed | left_leg | legs | arms | trunk | mean of 4 |
|---|---|---|---|---|---|---|
| fact_NA | 10 | 87.9 | 105.5 | 107.7 | 43.5 | 86.2 / 4.74 / 55.1 |
| fact_NA | 11 | 85.7 | 105.6 | 104.9 | 43.5 | 84.9 / 4.65 / 55.1 |
| fact_NA_x | 10 | 82.8 | 100.1 | 98.4 | 43.1 | 81.1 / 4.36 / 53.1 |
| fact_NA_x | 11 | 83.1 | 99.3 | 102.6 | 44.1 | 82.3 / 4.38 / 54.1 |
| DPoser full (own denoiser) | | 79.4 | 103.3 | 110.6 | 43.5 | 84.2 / 5.26 / 51.0 |

The mean of four drops by 3.9 mm (5.1 and 2.7 for the two seeds), best of 10 by 1.5 mm, the APD by 0.33 cm. Against
DPoser the hybrid of `fact_NA_x` is 2.5 mm lower on average (the arms -10 mm, the legs -3.6 mm) and still 3.5 mm
behind on the left leg, with a lower APD and a worse best of 10.

**The alpha family** (commit 2a8946c). One exponent sets both the size and the shape: c_j ~ sigma_j^(2 alpha) and the
eigenvalue ratios lambda^alpha (`fit_joint_scale(z_std, alpha)`, `joint_cov_power`). alpha = 1 is `fact_NA_x` (the
same signal-to-noise ratio everywhere), alpha = 0 the isotropic `fact_N` (with IGSO(3) instead of the wrapped normal
at small noise), 0.5 is where a Gaussian estimate puts the optimum of the denoising loss itself if the shape were
learned with it (noise ~ sigma rather than sigma^2), 1.5 beyond. At 1.5 the widest joints reach S_CAP = 20 at t
about 0.13. **Rule, written before the runs:** the best alpha has the lowest left leg at step 199; a neighbour within
0.2 deg (the spread of seeds) is not told apart. One seed for 0.5 and 1.5 (workstation1), two for 1:

| alpha | cell | c_j | knee shape | left_leg 100 | left_leg 199 | arms 199 | hybrid mean / APD / best of 10 |
|---|---|---|---|---|---|---|---|
| 0 | fact_N | 1 | isotropic | 13.31 | 13.43 | 24.14 | 94.7 / 6.22 / 56.4 |
| 0.5 | fact_NA_x_a05 | 1-6.5 | 0.26 / 0.67 / 2.07 | 11.54 | 12.04 | 22.92 | 86.0 / 4.96 / 54.5 |
| 1 | fact_NA_x (2 seeds) | 1-43 | 0.04 / 0.28 / 2.68 | 11.57 | 11.95 | 21.51 | **81.7** / 4.37 / **53.6** |
| 1.5 | fact_NA_x_a15 | 1-280 | 0.006 / 0.10 / 2.90 | 11.84 | **11.79** | 20.70 | 82.3 / 4.03 / 56.1 |

By the rule 1.5 is the lowest at step 199 and 1 is within 0.2 deg of it: the two are not told apart, 0.5 is 0.25 deg
above 1.5. The hybrid separates them: alpha = 1 has the lowest mean and best of 10; 1.5 has the same mean within the
spread of seeds (1.2 mm) but a best of 10 2.5 mm worse (the trunk 30.9 mm against 26-28) and the lowest APD; 0.5 is
4.3 mm worse in the mean. The APD falls monotonically with alpha (6.22, 4.96, 4.37, 4.03 cm), the mean does not: at
1.5 the hypotheses are narrower than at 1 and the mean is not lower, so the gain of alpha = 1 over 0 and 0.5 is not
only narrower hypotheses.

**What it says.** The shape of the noise within a joint is a part of DPoser's advantage in score distillation: with it
the hybrid of RSGM beats DPoser's on average, and the first phase moves 0.5 deg further. The rule from the data
(alpha = 1, every axis of every joint at the same signal-to-noise ratio) is at the optimum of this one-parameter
family; where the denoising loss itself would put the noise (alpha about 0.5) is worse, so learned noise coefficients
would need the likelihood, not that loss. About 0.6 deg of the first phase and 3.5 mm on the left leg remain; the
reverse test on DPoser (section 16: its noise made isotropic within a joint and over all joints, full data) finds
that the rest is not the noise: at equal noise geometry DPoser stays 0.8 deg ahead on the left leg.
Not tried here: the completion
protocols (inpainting has no per-axis noise yet; D-Flow and generation would use the approximate sampler).

## 16. 2026-11-20: The reverse test: DPoser with RSGM's noise

**Question.** Sections 10 and 15 make RSGM's noise more like DPoser's and the first phase of SDS moves toward
DPoser's. The reverse test makes DPoser's noise like RSGM's: if DPoser then lands where RSGM is, the noise is the
whole gap; if it stays ahead, the rest is in the model.

**Method** (`noise_scale` of `hp.models.dposer`, commit bbca8a2). DPoser's noise in its z-scored axis-angle space
becomes std(t)^2 diag(d^2) instead of std(t)^2 I, everywhere: the loss, the score, the sampler, the likelihood, the
one-step denoising of SDS. `noise_scale_of(std, level)` sets d_k = sigma / std_k, so that the noise in axis-angle is
isotropic: `joint` with sigma the RMS of the three stds of the joint (one scale per joint, isotropic within it, as
`fact_NA`), `iso` with sigma the RMS over all 57 coordinates (one scale for everything, as `fact_N`). d = 1 is the
published DPoser bit for bit (a test). Training: `scripts/train_dposer_posedflow.py --config joint` and `--config iso`,
the paper's budget (200k steps x 5120) on the full data, seed 10, as the DPoser control of the hybrid; workstation2,
76 and 75 minutes. `trajectory.py` and `hybrid.py` take the DPoser run from `DP_RUN` and draw its noise with d.

**Rule, written before the run:** the left leg at step 100 of `joint`: >= 11.8 deg, the shape within a joint is what
RSGM lacks (confirmed); <= 11.2, it is not (rejected); in between, a second seed. `iso` for information.

**Phase diagnostics** (`trajectory.py ... -`, 300 validation poses, K = 10, hidden-joint error in deg; Mac):

| DPoser | noise in axis-angle | left_leg 100 | left_leg 199 | arms 100 | arms 199 | spread left_leg 100 |
|---|---|---|---|---|---|---|
| control (published) | per coordinate | 10.78 | 11.52 | 21.73 | 22.13 | 6.39 |
| joint | per joint, isotropic within | 11.31 | 11.63 | 22.08 | 22.28 | 7.04 |
| iso | one scale | 12.40 | 12.30 | 23.20 | 23.38 | 7.75 |

`joint` is at 11.31 deg, in the middle band of the rule. The second seed was not trained: the question it would
settle, whether the shape within a joint matters, section 15 answers directly on RSGM (0.50 / 0.51 deg, two seeds),
and the size of the step here is the same. So by the rule as written the result is open; the decision not to
resolve it was taken after seeing it.

**Each step of the noise costs the same in both models** (left leg at step 100, deg; RSGM: the mean of two seeds
where there are two):

| noise | DPoser (full data, paper budget) | RSGM (c10, 30k x 4096) | RSGM - DPoser |
|---|---|---|---|
| one scale | 12.40 (iso) | 13.31 (fact_N) | 0.91 |
| per joint | 11.31 (joint) | 12.08 (fact_NA) | 0.77 |
| per axis / per coordinate | 10.78 (control) | 11.57 (fact_NA_x) | 0.79 |
| step: one scale -> per joint | -1.09 | -1.23 | |
| step: per joint -> per axis | -0.53 | -0.51 | |

At step 199 the remainder is 1.13, 0.70 and 0.43 deg (DPoser 12.30 / 11.63 / 11.52, RSGM 13.43 / 12.33 / 11.95). On
the arms at step 100 there is none: 23.20 / 22.08 / 21.73 against 23.22 / 22.05 / 21.20.

**Hybrid** (`hybrid.py 500 dposer`, DPoser's own completion optimization and denoiser, 500 validation poses, K = 10;
MPVPE mean (mm) / APD (cm) / best of 10 (mm)):

| DPoser | left_leg | legs | arms | trunk | mean of 4 |
|---|---|---|---|---|---|
| control | 79.4 | 103.3 | 110.6 | 43.5 | 84.2 / 5.26 / 51.0 |
| joint | 81.8 | 104.7 | 110.3 | 45.1 | 85.5 / 5.54 / 50.6 |
| iso | 87.2 | 114.4 | 118.1 | 43.3 | 90.8 / 5.91 / 54.2 |

The control reproduces DPoser's numbers of the earlier sections. Against the RSGM hybrids at the same noise (section
15): one scale, DPoser 90.8 against `fact_N` 94.7 mm; per joint, 85.5 against `fact_NA` 85.5 (mean of two seeds); per
axis, 84.2 against `fact_NA_x` 81.7. On the left leg alone: 87.2 / 81.8 / 79.4 against 94.3 / 86.8 /
83.0. The output lines are in [the output file](2026-11-14_score_network_architectures_reverse.txt).

**What it says.** The noise is a part of the gap and acts the same way in both models: about 1.1-1.2 deg for the
scale per joint and 0.5 deg for the shape within a joint, with DPoser and with RSGM. It is not all of it: at equal
noise geometry RSGM's first phase stays 0.8-0.9 deg behind on the left leg (0.6 deg against DPoser on c10, 10.94),
and none of it on the arms. In the hybrid's millimetres the remainder is on the left leg only (3.6-5.0 mm at per-joint
and per-axis noise); on the mean of four occlusions RSGM is level with DPoser at per-joint noise and 2.5 mm better at
per-axis noise. That remainder is in the model, not in the noise: the network, its input, or score against noise
prediction, while sections 6-9 ruled out the network size, the budget, the data and the z input taken one at a time.

## 17. 2026-11-21: A wide residual network with the per-axis noise (`wide_RAD_x`)

**Question.** At equal noise RSGM's first phase stays 0.8-0.9 deg behind DPoser's (section 16). Sections 6-9 found
that the network alone does not move the first phase, but with the isotropic noise, where the noise was the larger
part of the gap. With the noise of `fact_NA_x`, is the network the rest?

**Method** (commit 232562a). `wide_RAD_x` of `scripts/train_rsgm_posedflow.py`: the noise of `fact_NA_x` (per joint
and per axis, alpha = 1) with TimeResNet 1536 x 3 blocks (1 + 6 layers, 14.5M parameters against 1.17M), residual
on, LayerNorm off, dropout 0.1, the time t at the input; lr 1e-3, otherwise the budget of the factorial (30k x 4096,
AdamW, EMA 0.999). Residual and dropout without LayerNorm as `fact_RADW`, the best hybrid of the factorial, since
residual with LayerNorm was worse than their sum (section 13). Trained on workstation2 (RTX 4090, cuda:1), 11.5-11.7
minutes per run: seed 10 on the full data, then seed 11 on the full data and seed 10 on c10.

**Prediction, written before the run:** the first phase moves by at most 0.2 deg (the network did not move it in
section 7), the hybrid gains 1-3 mm from the residual blocks. **Rule:** the network is a part of the remainder if
the left leg at step 100 is <= 11.3 deg or the hybrid mean <= 79.7 mm (2 mm below `fact_NA_x`, more than the spread
of its seeds); then a second seed and the run on c10, to tell the network from the data. The first run was on the
full data, so the rule's reference (`fact_NA_x`, c10) differs from it in the data too.

**Phase diagnostics** (`trajectory.py`, 300 validation poses, K = 10, hidden-joint error in deg; Mac):

| model | data | left_leg 100 | left_leg 199 | arms 100 | arms 199 |
|---|---|---|---|---|---|
| fact_NA_x (1.2M), mean of 2 seeds | c10 | 11.57 | 11.95 | 21.20 | 21.51 |
| wide_RAD_x s10 | full | 11.24 | 11.51 | 21.21 | 21.35 |
| wide_RAD_x s11 | full | 11.21 | 11.58 | 21.02 | 21.04 |
| wide_RAD_x s10 | c10 | 11.24 | 11.48 | 21.06 | 21.18 |
| DPoser c10 (paper budget) | c10 | 10.94 | 11.78 | | |
| DPoser full | full | 10.78 | 11.52 | 21.73 | 22.13 |

**Hybrid** (`hybrid.py 500 rsgm`, 500 validation poses, K = 10; MPVPE mean (mm) / APD (cm) / best of 10 (mm)):

| model | left_leg | legs | arms | trunk | mean of 4 |
|---|---|---|---|---|---|
| fact_NA_x, mean of 2 seeds | 83.0 | 99.7 | 100.5 | 43.6 | 81.7 / 4.37 / 53.6 |
| wide_RAD_x s10, full | 81.3 | 100.2 | 101.5 | 43.1 | 81.5 / 4.21 / 53.9 |
| wide_RAD_x s11, full | 80.6 | 100.5 | 100.4 | 42.8 | 81.1 / 4.20 / 53.8 |
| wide_RAD_x s10, c10 | 80.4 | 98.7 | 99.6 | 44.7 | 80.9 / 4.21 / 53.6 |
| DPoser full | 79.4 | 103.3 | 110.6 | 43.5 | 84.2 / 5.26 / 51.0 |

The validation losses: 1.639 and 1.645 (full, two seeds; `fact_NA_x` 1.657 and 1.658), 1.641 on c10. The output
lines are in [the output file](2026-11-14_score_network_architectures_wide.txt).

By the rule the network is a part of the remainder: the left leg at step 100 is at 11.21-11.24 deg in all three runs
(the first by 0.06 deg below the threshold), the hybrid criterion is not met (80.9-81.5 mm). The prediction was wrong
for the first phase: 0.33 deg, not at most 0.2. The second seed agrees within 0.03 deg, and the run on c10 is where
those on the full data are, so at this budget the gain is the network, not the data.

**What it says.** With the noise right, the network matters at small noise, which it did not with the isotropic
noise (section 7): of the 0.63 deg between `fact_NA_x` and DPoser on c10 about half goes, and the end of SDS (step
199) is level with DPoser's, with a second phase that drifts less (+0.24-0.37 deg against +0.74). On the arms RSGM was
already ahead. In the hybrid's millimetres the gain is on the left leg (1.7-2.6 mm, now 1.0-1.9 mm behind DPoser),
while the mean of four occlusions stays at about 81 mm, 3 mm below DPoser's at a lower APD and a 2.6-2.9 mm higher
best of 10: narrower hypotheses, as with every per-joint noise. Which part of the network does it (width, depth,
residual or dropout) these runs do not separate.

## 18. 2026-11-21: Harmonics of SO(3) at the input, and their pair products (negative)

**Question.** The matrices at the input are the Wigner D-matrices D^1 of the joints in the real basis. Do the
harmonics of higher degree (D^2, D^3), as Fourier features on SO(3), help the score at small noise, where the first
phase of SDS still lags DPoser's by 0.3 deg? And the products of the harmonics of pairs of joints, the two-body terms
of the atomic cluster expansion (ACE): a basis of the functions of two rotations, which a plain MLP has to build from
its nonlinearities?

**Method** (branch `experimental/wigner-inputs`, commits 98754db and 55b6ac8). `hp.models.rsgm.wigner_d`: the real
D^l(R) = Y_l(R p) Y_l(p)^+ on 32 fixed points p of the sphere, with the orthonormal real spherical harmonics Y_l
(exact polynomials of degree l in R; tests: D^l(R1 R2) = D^l(R1) D^l(R2), orthogonality, D^1 = R in the order y, z, x,
Schur orthogonality over the Haar measure, the exact divergence). Two inputs, on `wide_RAD_x` (the network and noise
of section 17), each pair of configs differing by the input only:

- `inputs="local+wigner"` (`wide_RAD_x_wigner`): D^2(x_j), D^3(x_j) of every joint next to the matrices, 74 numbers
  per joint, 1577 inputs instead of 171 (16.7M parameters).
- `inputs="local+wigner+pairs"` (`wide_RAD_x_wigner_pairs`): and the contracted products D^l(G_i^T G_k) =
  D^l(G_i)^T D^l(G_k), l = 1, 2, 3, with G the rotations relative to the root, for every joint with the root (19) and
  for 11 pairs that are not parent and child (7 left-right: hips, knees, feet, collars, shoulders, elbows, hands; 4
  siblings: both hips with Spine0, the neck with both collars); 4067 inputs (20.5M parameters). For a parent and a
  child the relative rotation is x_j, already in the input.

Trained on workstation2: `wide_RAD_x_wigner` on c10 (12.9 min) and on the full data (19 min), the pairs on the full
data (37 min), seed 10.

**Prediction and rules, written before the runs.** One-body harmonics (on c10, against `wide_RAD_x` c10, 11.24 deg):
the left leg at step 100 <= 11.0 deg, they help; >= 11.15, they do not; in between, a second seed. Pairs (against the
one-body harmonics on the full data): a gain of >= 0.2 deg at step 100 with a best of 10 in the hybrid not more than 1
mm worse, they help; a gain < 0.1 deg or a best of 10 more than 1 mm worse, they do not. Predicted: 0 to 0.3 deg for
the one-body harmonics, 0.1-0.3 deg for the pairs, both with a lower APD.

**Phase diagnostics** (`trajectory.py`, 300 validation poses, K = 10, deg; Mac):

| inputs | data | valid loss | left_leg 100 | spread 100 | left_leg 199 | arms 100 |
|---|---|---|---|---|---|---|
| local (`wide_RAD_x`) | c10 | 1.641 | 11.24 | 6.27 | 11.48 | 21.06 |
| local+wigner | c10 | 1.661 | 10.93 | 5.56 | 11.06 | 20.37 |
| local (`wide_RAD_x`) | full | 1.639 | 11.24 | 6.17 | 11.51 | 21.21 |
| local+wigner | full | 1.657 | 11.41 | 5.74 | 11.47 | 20.93 |
| local+wigner+pairs | full | 1.698 | 11.37 | 5.40 | 11.35 | 21.02 |

**Hybrid** (`hybrid.py 500 rsgm`, 500 validation poses, K = 10; MPVPE mean (mm) / APD (cm) / best of 10 (mm)):

| inputs | data | left_leg | legs | arms | trunk | mean of 4 |
|---|---|---|---|---|---|---|
| local | c10 | 80.4 | 98.7 | 99.6 | 44.7 | 80.9 / 4.21 / 53.6 |
| local+wigner | c10 | 77.7 | 97.0 | 101.2 | 43.4 | 79.8 / 3.59 / 55.8 |
| local | full | 81.3 | 100.2 | 101.5 | 43.1 | 81.5 / 4.21 / 53.9 |
| local+wigner | full | 80.3 | 98.0 | 100.7 | 42.9 | 80.5 / 3.68 / 55.6 |
| local+wigner+pairs | full | 79.4 | 99.4 | 104.2 | 43.9 | 81.7 / 3.36 / 59.1 |

By the rules: the one-body harmonics on c10 met the first (10.93 deg), but the same input on the full data is 0.17 deg
above the network without it, so the gain on c10 is not reproduced and rests on one run; it is not counted. The pairs
fail both criteria: 0.04 deg against the one-body harmonics, and a best of 10 3.5 mm worse.

**Quick completion protocol** (`scripts/evaluate.py completion --quick --like "DPoser: their full, DPoser method"`:
200 validation poses, K = 10, DPoser's method with its default settings, no tuning; dev 6bd960c with this branch merged
locally). For an RSGM the method is RSGM's own SDS on SO(3) (`rsgm_complete`), not the hybrid of the diagnostics,
which optimizes in DPoser's z-scored variable with RSGM as the denoiser. MPVPE (mm), APD (cm):

| model | left_leg | legs | arms | trunk | mean | best of 10 | APD |
|---|---|---|---|---|---|---|---|
| fact_N c10 (isotropic) | 106.6 | 123.3 | 132.1 | 47.2 | 102.3 | 62.8 | 6.17 |
| fact_NA c10 (per joint) | 111.8 | 117.8 | 132.0 | 55.0 | 104.2 | 72.2 | 4.72 |
| fact_NA_x c10 (per axis) | 116.7 | 121.0 | 133.4 | 56.8 | 106.9 | 71.7 | 5.29 |
| wide_RAD_x c10 | 116.0 | 120.9 | 133.6 | 57.0 | 106.9 | 71.6 | 5.34 |
| wide_RAD_x full | 116.4 | 121.0 | 133.4 | 57.0 | 107.0 | 71.0 | 5.37 |
| local+wigner c10 | 117.4 | 121.9 | 134.1 | 57.5 | 107.7 | 72.3 | 5.35 |
| local+wigner full | 117.6 | 121.8 | 133.6 | 57.5 | 107.6 | 72.0 | 5.36 |
| local+wigner+pairs full | 120.2 | 124.2 | 135.7 | 58.9 | 109.8 | 73.2 | 5.69 |
| DPoser full, its own method | 80.1 | 101.9 | 111.6 | 42.8 | 84.1 | 50.5 | 5.37 |
| DPoser c10, its own method | 83.4 | 102.1 | 110.3 | 44.1 | 85.0 | 50.8 | 5.58 |

With 200 poses the paired difference of two means is known to about 1.4 mm (one sd, the protocol's documentation):
the one-body harmonics are within it (+0.6-0.8 mm), the pairs 2.8 mm worse. The output lines are in [the output
file](2026-11-14_score_network_architectures_wigner.txt).

**What it says.** The harmonics make the score more confident, not more accurate: each richer input has a worse
validation loss (on the full data too, so it is not the small data alone), narrower hypotheses and a worse best of
10, with the mean about unchanged. The prediction was wrong for the pairs: the explicit relation of the left and the
right leg did not help the hidden left leg. Two things this does not rule out: a graph network with weights shared
over the edges (MACE-like), a different model than features in one dense MLP; and the higher degrees D^l with l = 3
have a scale of about 20 deg, coarser than the score at small noise, so they are nonlinear features of the matrices
rather than finer resolution.

The quick protocol shows a larger problem: in RSGM's own SDS with DPoser's settings every RSGM is about 20 mm behind
DPoser, and the per-joint and per-axis noise of sections 10-17, which help the hybrid, are worse there than the
isotropic noise (104.2 and 106.9 against 102.3 mm, the trunk 55-57 against 47 mm). A likely cause, not checked: those
settings (t from 0.15 to 0.05, the step size in radians) are DPoser's, while with c_j up to 43 the Brownian time of
the wide joints reaches about 1 at t = 0.15, nearly uniform noise, and the step does not follow the scale of a joint;
in the hybrid the variable is z-scored and the scales match. So the gains of sections 15-17 exist in the hybrid only,
and reaching the test with them needs the hybrid as a method of the protocol, or RSGM's SDS tuned for per-joint noise.
(Checked in section 26: the cause was the settings; tuned, own SDS is the hybrid, and on the test it stays 6.9 mm
behind DPoser's front.)

**The control with l = 1** (2026-11-23, commit 6392672). The pairs changed three things at once: the relations of the
joints, the higher harmonics and the size of the input (1577 to 4067). `inputs="local+pairs"`
(`wide_RAD_x_pairs_l1`) keeps the relations only: the rotations G_j (every joint with the root) and G_i^T G_k (the
same 11 pairs), that is D^1 of them, next to the matrices; 441 inputs. Full data, seed 10, 27 minutes on
workstation2. **Rule, written before the run** (against `wide_RAD_x` on the full data, 11.24 deg): the relations
help if the left leg at step 100 is <= 11.04 deg with a best of 10 in the hybrid not more than 1 mm worse; they do
not if the gain is < 0.1 deg or the best of 10 more than 1 mm worse; in between, open (no second seed this time, the
user's decision before the run). Predicted: 0 to 0.2 deg.

| inputs | n | valid loss | left_leg 100 | spread 100 | left_leg 199 | arms 100 | hybrid mean / APD / best of 10 | hybrid left_leg |
|---|---|---|---|---|---|---|---|---|
| local (`wide_RAD_x`) | 171 | 1.639 | 11.24 | 6.17 | 11.51 | 21.21 | 81.5 / 4.21 / 53.9 | 81.3 |
| local+pairs, l = 1 | 441 | 1.646 | 11.00 | 6.13 | 11.21 | 20.74 | 81.2 / 4.06 / 54.0 | 79.1 |
| local+wigner+pairs | 4067 | 1.698 | 11.37 | 5.40 | 11.35 | 21.02 | 81.7 / 3.36 / 59.1 | 79.4 |
| DPoser full | | | 10.78 | 6.39 | 11.52 | 21.73 | 84.2 / 5.26 / 51.0 | 79.4 |

By the rule the relations help: 0.24 deg (0.04 above the threshold; the spread of seeds of this network is 0.03 deg)
with the best of 10 0.1 mm worse. Unlike the harmonics they keep the spread and the best of 10: a more accurate score,
not only a more confident one. The end of SDS is 0.3 deg below DPoser's, the arms 0.5 deg lower, the first phase 0.22
deg behind DPoser on the full data. In the quick protocol it is where the others are (107.1 mm against 107.0 for
`wide_RAD_x`): RSGM's own SDS does not see these gains either. For the graph view (the joints as nodes, the relative
rotations as edges) this is the first positive signal: the relations are useful as plain rotations, which a graph
network with weights shared over the edges would take as its edge features.

**Which part helps: the chains to the root or the pairs** (2026-11-23). `local+pairs` gives the rotations of every
joint relative to the root (G_j) and of the 11 pairs. `inputs="local+global"` (an option of RSGM from before: the
matrices and G_j only, 342 inputs) on `wide_RAD_x`, full data, seed 10 (`model.args.inputs=local+global` on the
command line, run root `~/data/experiments/full_global`; 21 minutes on workstation2). **Rule, written before the
run:** the chains to the root carry the effect if `local+global` is <= 11.08 deg at step 100 (within 0.08 of
`local+pairs`); the pairs carry it if it is >= 11.16 (within 0.08 of `local`); in between, both.

| inputs | n | valid loss | left_leg 100 | spread 100 | left_leg 199 | arms 100 | hybrid mean / APD / best of 10 | hybrid left_leg |
|---|---|---|---|---|---|---|---|---|
| local | 171 | 1.639 | 11.24 | 6.17 | 11.51 | 21.21 | 81.5 / 4.21 / 53.9 | 81.3 |
| local+global (G_j) | 342 | 1.646 | 11.27 | 6.01 | 11.61 | 21.12 | 81.0 / 4.11 / 53.9 | 79.1 |
| local+pairs (G_j and 11 pairs) | 441 | 1.646 | 11.00 | 6.13 | 11.21 | 20.74 | 81.2 / 4.06 / 54.0 | 79.1 |

By the rule the pairs carry it: with the chains to the root alone the first phase is where it is without them (11.27
against 11.24), and the end of SDS is not lower either (11.61). The hybrid does not tell the two apart: the left leg
is at 79.1 mm in both, 2.2 mm below `local`; only the phase diagnostics do. In the quick protocol it is at 107.2 mm,
as the others. For a graph network: the tree alone is not enough, the edges between left and right and between
siblings are where the relations help.

## 19. 2026-11-23: A graph score network on the joints (MACE-lite, negative)

**Question.** The relations of the joints help as plain rotations (section 18), but in a dense network every relation
is an input number with its own weights. A graph network sees them as edges of one kind with shared weights, as MACE
(Batatia et al. 2022) does for atoms. Does it do as well or better with far fewer parameters? The plan, written
before the code, is [docs/mace_lite_plan.md](../mace_lite_plan.md).

**Method** (branch `experimental/wigner-inputs`, commits 28dc827 and a58f84f). `hp.models.graph_nets.GraphScoreNet`,
RSGM's `net="mace"`:

- nodes: the 19 joints, with a learned embedding, the local rotation x_j and the time;
- edges: the 16 parent-child edges among the 19 joints and the 11 pairs of section 18, both directions (54), each
  with the relative rotation G_i^T G_k and an embedding of the edge;
- 3 layers of messages A_i = sum_k phi(R_ik) * W h_k, channel-wise products (U A_i)(V A_i) (body order 3), and a
  residual update; the score of each joint read from its node; no equivariance (there is no symmetry to keep);
- `mace_x`: 256 channels, dropout 0.1 (2.2M parameters); `mace_g_x`: and a virtual node connected to every joint,
  fed the whole pose (3.1M), so that a joint sees all of it in one layer instead of one edge per layer;
- tests: the edges, the locality (with one layer a joint does not see one two edges away, with two it does; with the
  virtual node it sees one nine edges away in one layer), the exact divergence, finite gradients.

The noise, data and budget of `wide_RAD_x` (per-axis noise, full data, 30k x 4096, seed 10); 37 and 39 minutes on
workstation2, 3.7 times slower per step than the dense network on MPS.

**Rule** (docs/mace_lite_plan.md, fixed before the runs, 2026-11-23): a staged evaluation on validation against
`local+pairs`. Stage 0, the validation loss: stop if worse by > 0.03. Stage 1, completion (`hybrid.py 200`): stop if
the mean or the best of 10 is worse by > 3 mm or the APD lower by > 0.8 cm. Stage 2, generation (the harness): the
decision with stage 1. Stage 3 (phase diagnostics, quick protocol) only for the models that pass. Its thresholds come
from the same panel on `local` (two seeds) and `local+pairs`.

| model | params | valid loss | completion mean / APD / best of 10 | Wasserstein | recall | precision |
|---|---|---|---|---|---|---|
| local (`wide_RAD_x`) s10 | 14.5M | 1.639 | 81.7 / 4.27 / 53.2 | 18.64 | 14.03 | 17.03 |
| local s11 | 14.5M | 1.645 | 81.4 / 4.25 / 53.7 | 18.56 | 14.05 | 16.98 |
| local+pairs | 14.9M | 1.646 | 80.4 / 4.14 / 52.4 | 18.34 | 13.92 | 16.73 |
| mace_x | 2.2M | 1.661 | 104.9 / 6.76 / 62.6 | 19.13 | 14.31 | 17.41 |
| mace_g_x | 3.1M | 1.620 | 93.4 / 6.07 / 55.6 | 19.26 | 14.26 | 17.66 |
| real training poses | | | | 14.75 | 11.78 | 12.15 |

Completion per occlusion (mean, mm): `mace_x` 104.2 / 135.9 / 130.7 / 48.9, `mace_g_x` 99.3 / 113.9 / 113.0 / 47.5,
`local+pairs` 78.7 / 99.5 / 102.0 / 41.4 (left leg, legs, arms, trunk).

By the rule both stop at stage 1: completion 24.5 and 13.0 mm worse, best of 10 10.2 and 3.2 mm worse. Their
generation is also worse than the tolerance (Wasserstein +0.8 and +0.9 deg, precision +0.7 and +0.9 deg). Stage 3
was not run.

**The validation loss by noise level** (`explore/evaluation/loss_by_noise_level.py`: 8192 validation poses, the same
poses and noise for every model; lower is better). `mace_g_x` has the lowest loss of all at once, so the first guess,
a worse score at the small noise where SDS works, was checked:

| t | 0.002-0.01 | 0.01-0.03 | 0.03-0.06 | 0.06-0.1 | 0.1-0.2 | 0.2-0.5 | 0.5-1 |
|---|---|---|---|---|---|---|---|
| local | 47.17 | 28.10 | 11.78 | 4.87 | 1.454 | 0.117 | 0.005 |
| local+pairs | 47.41 | 28.17 | 11.79 | 4.87 | 1.456 | 0.120 | 0.005 |
| mace_g_x | 46.61 | 27.93 | 11.71 | 4.76 | 1.396 | 0.109 | 0.004 |
| mace_x | 48.04 | 29.21 | 12.11 | 4.84 | 1.400 | 0.109 | 0.004 |

It is not that: `mace_g_x` is the best in every band, the smallest noise included. Without the virtual node the graph
is worse exactly at small noise (48.04), and better at large noise.

**What it says.** Local messages are not enough for completion: without the virtual node the joints far from the
visible ones (both legs, the arms) are worst, and the hypotheses are spread wider (APD 6.8 cm), as a score that knows
little about the rest of the pose. The virtual node fixes half of it. But the best denoising loss of all, at every
noise level, does not give the best completion or generation: the score is evaluated in SDS at the current
hypotheses and in generation along the sampler's path, not at the noised data points the loss averages over, and
the graph network does worse there. That this is a matter of generalization away from the training pairs is a
guess, not checked. For the staged rule it means that the validation loss is a poor predictor and stays a loose gate
only. The dense network with the pairs (`local+pairs`) remains the best of this line.

## 20. 2026-11-25: The pairs on the best isotropic network, with and without data weighting (negative)

Sections 18 and 19 measured the pairs on `wide_RAD_x` (per-axis noise, full data) with the phase diagnostics and the
hybrid, one seed. Does `inputs="local+pairs"` (l = 1: the matrices, the rotations G_j and 11 rotations G_i^T G_k; 441
inputs, 442 with the time, against 172) help the completion protocol of `fact_RDW`, the best isotropic network of RSGM,
and does it add up with the data weighting (sampling weights, beta = 3.3)?

**Setup.** `fact_RDW`: timeres 1024 x 2 blocks, residual, dropout 0.1, isotropic IGSO(3) noise, c10 (1,861,105
poses), 30k steps x 4096, AdamW lr 2e-3. Cells: inputs `local` / `local+pairs` x beta 0 / 3.3 x seeds 10, 11 = 8
models. Four with pairs and the beta 3.3 control of seed 11 were trained for this (about 4 minutes each for the four
with pairs); the other three existed. 1000 validation poses, K = 10, four occlusions, the means over them; the test was
not touched. The numbers come from `scripts/tune_completion.py` with fixed points, so it searches nothing.

**Settings.** No new fronts (about 20 hours per model). Each model is evaluated at 8 points of the ready fronts of
`fact_RDW` seed 10 without pairs at the same beta: the lowest mean at APD >= 4 / 5 / 6 / 7 cm (inpainting 2 points, SDS
= RSGM + DPoser method 4, D-Flow 2). The control of seed 10 is read from the fronts; it was selected on these poses,
the control of seed 11 was not. Beta 3.3 itself was chosen by the data-weighting study on 300 validation poses.

**Reproduction.** One stored point per method (SDS t28, inpainting t111, D-Flow t53 of seed 10, beta 0) recomputed with
the merged code gives the stored mean and APD to 0.01 (89.24 / 4.27, 92.67 / 7.19, 89.00 / 5.16).

**Prediction, written before the runs** (`PLAN.md`): D-Flow and SDS better by 1-2 mm, mainly on the legs; inpainting at
most 1 mm; the interaction with beta about 0. **Rule, per beta:** pairs - control, averaged over the points of a method
(seed 10 against seed 10, 11 against 11); a method passes if the mean of the two seeds has d mean <= -1.0 mm, d APD >=
-0.2 cm, d best of 10 <= +0.3 mm, and d mean is negative in both seeds. Pairs pass if two of three methods do;
otherwise they are closed for the protocol.

**Result.** Validation, pairs - control (mm, APD in cm; negative d mean and d best are better):

| beta | method | d mean s10 | d mean s11 | d mean | d best of 10 | d APD | d mean left_leg / legs / arms / trunk | control s11 - s10, d mean |
|---|---|---|---|---|---|---|---|---|
| 0 | inpainting | +0.32 | +0.29 | +0.31 | +0.35 | -0.01 | -0.0 / +0.4 / +0.7 / +0.1 | +0.04 |
| 0 | SDS | -0.12 | -1.15 | -0.63 | -0.25 | -0.09 | -1.0 / -1.9 / -0.3 / +0.7 | +0.62 |
| 0 | D-Flow | -0.13 | -0.59 | -0.36 | -0.21 | -0.01 | -0.8 / -0.3 / -0.2 / -0.2 | -0.04 |
| 3.3 | inpainting | -0.50 | -0.79 | -0.65 | -0.27 | -0.08 | -0.9 / -0.2 / -0.9 / -0.6 | +0.34 |
| 3.3 | SDS | +0.75 | +0.23 | +0.49 | -0.04 | +0.12 | +0.1 / +1.8 / -0.1 / +0.1 | +1.42 |
| 3.3 | D-Flow | +0.53 | +0.35 | +0.44 | -0.11 | +0.13 | -0.3 / +0.5 / +1.2 / +0.3 | +0.30 |

By the rule the pairs do not pass: 0 of 3 methods at beta 0 and 0 of 3 at beta 3.3. The largest gain is 0.65 mm; the
threshold is 1.0. The spread of the two control seeds in SDS (0.62 and 1.42 mm) is as large as the effect or larger.

*The APD moves with the mean* (post hoc, not a part of the rule): a higher APD by itself raises the mean. With the slope
of the control between its first and last point (2.4-3.6 mm/cm in SDS and D-Flow, 6.9-8.3 in inpainting) taken out, d
mean is +0.37 / -0.41 / -0.34 mm (inpainting / SDS / D-Flow) at beta 0 and -0.02 / +0.17 / -0.03 at beta 3.3. So the
+0.4 to +0.5 mm of SDS and D-Flow at beta 3.3 are mostly the wider hypotheses: the pairs are neutral there, they do not
harm.

The 2 x 2 cells (mean / best of 10 / APD over the points of a method, the two seeds averaged):

| method | beta 0, local | beta 0, pairs | beta 3.3, local | beta 3.3, pairs |
|---|---|---|---|---|
| inpainting | 89.44 / 48.51 / 6.73 | 89.74 / 48.86 / 6.72 | 89.00 / 47.63 / 6.82 | **88.35 / 47.36** / 6.75 |
| SDS | 92.71 / 56.97 / 5.67 | 92.08 / 56.72 / 5.59 | **90.97** / 55.26 / 5.66 | 91.46 / **55.22** / 5.78 |
| D-Flow | 90.59 / 52.98 / 5.77 | 90.23 / 52.77 / 5.76 | **87.23** / 49.88 / 5.84 | 87.67 / **49.77** / 5.98 |

The means of a method average its points, not a band of APD, and the points of the two betas are not at the same APD,
so a column pair compares models, not a single operating point. Along the columns:

| method | beta 3.3 - beta 0, local: s10 / s11 / both, d mean | local, d best of 10 | pairs: s10 / s11 / both, d mean |
|---|---|---|---|
| inpainting | -0.59 / -0.29 / -0.44 | -0.88 | -1.41 / -1.38 / -1.39 |
| SDS | -2.14 / -1.34 / -1.74 | -1.71 | -1.28 / +0.04 / -0.62 |
| D-Flow | -3.52 / -3.18 / -3.35 | -3.10 | -2.86 / -2.25 / -2.55 |

The weighting gives by far the larger effect, seed 11, which was not selected, included: D-Flow -3.2 mm, SDS -1.3 mm.
Inpainting at beta 3.3 loses on the arms (+2.9 mm) and gains on the left leg and the legs (-1.6 to -2.5 mm). The
weighting is the subject of another line of work, which owns its fronts and its test; this table is only the component
of the 2 x 2 on validation, and no test row was used here. The interaction (effect of the pairs
at beta 3.3 minus at beta 0) is -0.96 / +1.12 / +0.80 mm (inpainting / SDS / D-Flow), and -0.39 / +0.58 / +0.31 mm with the APD taken out: without one sign, and not resolved by two seeds.

**Cost.** The larger input makes D-Flow slower: 13.2 minutes per point for the control of seed 11 and 17.7-19.3 with
pairs at beta 0, 15.5 and 22.2-33.8 at beta 3.3 (the two chains shared a machine, so these are not a benchmark).

**What it says.** The prediction was wrong in both methods it was confident about. With the isotropic noise and the
ready settings the relations of the joints change neither the trade-off nor the legs consistently (SDS legs -1.9 mm at
beta 0 in both seeds, +1.8 mm at beta 3.3); what they moved in the phase diagnostics of `wide_RAD_x` (section 18) does
not show up here. Pairs are closed for the protocol: the input of `fact_RDW` stays `local`. Whether beta 3.3 is the
base of the next steps is decided in its own line.

## 21. 2026-11-25: Is the input the limit? Train against validation loss, and the take-aways of sections 18-20

**Question.** Harmonics, pairs and a graph are richer inputs. Is a richer input what the score lacks (train loss close
to validation loss), or does the network not generalize (train loss far below)? Predicted before the check: a large gap
that grows from `local` to `wigner+pairs`.

`explore/evaluation/train_valid_gap.py`: 8192 random poses of the training and of the validation split of c10, the same
for every run, the fixed noise of the loss, the median over 16 chunks of 512; loss at time t of the noise, train /
valid / gap. The networks of sections 17-19, full data, seed 10 (and 11 for `local`). Zero score: a network that
predicts nothing (57.2 in the three bands shown).

| model | t 0.002-0.004 | t 0.004-0.007 | t 0.01-0.03 |
|---|---|---|---|
| local s10 | 45.5 / 54.2 / 8.7 | 37.0 / 48.4 / 11.4 | 19.1 / 28.2 / 9.1 |
| local s11 | 45.5 / 54.4 / 8.9 | 36.9 / 48.5 / 11.6 | 19.1 / 28.2 / 9.1 |
| local+pairs | 45.2 / 54.5 / 9.4 | 36.5 / 48.5 / 12.0 | 18.9 / 28.3 / 9.4 |
| local+wigner | 45.9 / 55.8 / 9.9 | 37.3 / 49.3 / 11.9 | 19.3 / 28.5 / 9.1 |
| wigner+pairs | 46.6 / 57.4 / 10.8 | 38.1 / 50.3 / 12.2 | 20.3 / 28.8 / 8.5 |
| mace_g_x | 46.2 / 53.0 / 6.8 | 38.1 / 47.8 / 9.8 | 19.6 / 28.0 / 8.4 |

The gap is 7-13 units up to t = 0.03; on validation the inputs differ from `local` by 0.1-3.2 units. At the smallest
noise the network removes about 20% of the zero-score loss on training poses and 5% on validation poses. The
prediction held by half: the gap is large, but it grows from `local` to `wigner+pairs` only at the smallest noise, and
the harmonics are worse on the training poses too (45.9 and 46.6 against 45.5), so they are not more expressive where
it counts. A part of the gap may be the change of subjects between the splits; the check cannot separate it.

**Take-aways of the input line** (evidence in brackets; validation numbers only):

1. *No richer input improved the completion protocol.* Harmonics of degree 2-3 and pair products: a more confident
   score, not a more accurate one (best of 10 up to 5.2 mm worse, section 18). The pairs as plain rotations (l = 1): 0 of
   3 methods pass on `fact_RDW`, two seeds (section 20). A graph: 13-25 mm worse in completion (section 19).
2. *The evidence says the limit is not the input.* The gap between train and validation loss is several times the
   difference between the inputs (the table above). What to change next is the data, the noise and the procedure, not
   the representation of the input. Part of the gap may be the change of subjects, so this is not a proof.
3. *The denoising loss does not choose a model.* `mace_g_x` has the best validation loss in every band and loses 13 mm
   in completion (section 19). It stays a loose gate, as for a broken run.
4. *The diagnostics do not predict the protocol.* The pairs take 0.24 deg of the first phase on `wide_RAD_x` (section
   18) and do not show on `fact_RDW`; the per-axis noise helps the hybrid and is worse in RSGM's own SDS at DPoser's settings (section 18;
   tuned, it is better there, section 26).
   A gain in the phase or in the hybrid is a reason to run the protocol, not a result.
5. *Compare means at equal APD.* At beta 3.3 the pairs looked 0.4-0.5 mm worse in SDS and D-Flow; with the shift of the
   APD taken out nothing was left (section 20).
6. *Two seeds and an unselected control.* Seeds differ by up to 1.4 mm in SDS, and a control chosen on the same poses is
   favoured; a difference under 1 mm is not evidence.
7. *A cheap gate at ready settings works.* 51 points instead of full fronts took about 3 hours on two GPUs against
   about 20 hours per model; it answers "no large effect at these settings", not "no effect at any".

**Not established:** that pairs cannot help at any settings (they were not tuned); that the effect of the pairs on the
first phase is real (one seed). A model with weights shared over the edges other than MACE-lite was not tried. The code
stays on the branches `experimental/wigner-inputs` and `experimental/pairs-weighting`, not merged into `dev`; the option
`inputs="local+pairs"` can be reused.

## 22. 2026-11-25: The pairs in generation and motion denoising, with and without data weighting (neutral)

Section 20 showed no gain in completion, which does not say that the pairs harm, nor that they do not help elsewhere. The
same 8 models (`fact_RDW`, inputs `local` / `local+pairs`, beta 0 / 3.3, seeds 10 and 11) were evaluated on validation in
two protocols; plan, prediction and rule in `~/data/experiments/pairs_extra/PLAN.md`, written before any run.

- Harness: `scripts/evaluate_factorial.py --parts generation generation_ode`, with the model's own sampler (Euler, 100
  steps) and Heun on the EDM grid (50 steps): Wasserstein, recall, precision (deg), and the log-likelihood of 1000
  validation poses (nats).
- Denoising: `scripts/evaluate.py denoising --like ours --split valid`, 100 validation chunks, 40 and 100 mm, SDS at the
  settings tuned for RSGM 512x4 c10 (not for these models).
- All 8 models were run, so the stored `fact_RDW` rows of section 13 are the reproduction check: differences 0.0000.

**Rule** (per beta, pairs - control, mean of two seeds): harness gain if two of {Wasserstein <= -0.15, recall <=
-0.10, precision <= -0.15 deg} with both samplers and the same sign in both seeds and none worse by these amounts, or
log-likelihood >= +0.5 nats in both seeds; harm the opposite. Denoising gain if MPJPE <= -0.10 mm at one level, the
same sign in both seeds, the other level <= +0.05; harm if >= +0.10 mm in both seeds. Reopen the pairs only by a gain
at beta 0 in one protocol and no harm in the other. Predicted: Wasserstein and precision 0.1-0.3 deg better,
likelihood level or 0.5 nats lower, MPJPE within 0.1 mm; for beta 3.3 better recall, worse precision and likelihood.

Pairs - control, mean (seed 10 / 11); "+" is worse except for the log-likelihood:

| | beta 0 | beta 3.3 |
|---|---|---|
| Wasserstein, own sampler, deg | +0.06 (+0.09 / +0.03) | -0.08 (-0.08 / -0.09) |
| Wasserstein, Heun EDM 50, deg | +0.10 (+0.13 / +0.08) | -0.12 (-0.10 / -0.15) |
| recall, own sampler, deg | +0.03 (+0.04 / +0.02) | -0.04 (-0.03 / -0.05) |
| precision, own sampler, deg | +0.08 (+0.10 / +0.06) | -0.09 (-0.09 / -0.10) |
| precision, Heun EDM 50, deg | +0.12 (+0.17 / +0.07) | -0.10 (-0.07 / -0.14) |
| log-likelihood, nats | -0.13 (-0.15 / -0.11) | -0.06 (-0.12 / -0.01) |
| MPJPE 40 mm, mm | +0.00 (-0.02 / +0.03) | -0.05 (-0.02 / -0.08) |
| MPJPE 100 mm, mm | -0.00 (-0.02 / +0.01) | -0.04 (-0.01 / -0.07) |

By the rule neither gain nor harm, in both protocols and at both betas. The signs agree in both seeds (slightly worse
at beta 0, slightly better at beta 3.3), but the sizes are 1-3 times the spread of the seeds (0.02-0.05 deg) and below
the thresholds. The prediction was wrong for the harness at beta 0 and right for denoising and the likelihood.

**Beta 3.3 against 0 without the pairs** (the same two seeds; mean), reported as a by-product of the 2 x 2, the subject
of the data-weighting line: generation is much worse (Wasserstein +2.8 / +3.2 deg with the two samplers, precision +3.2 /
+3.4, recall +0.4 / +0.5, FID_val 0.036 to 0.074, APD of the samples 14.9 to 19.0), the expected shift to the rare
poses; the log-likelihood of validation poses is 0.26 nats higher; in denoising MPVPE is 0.40 / 0.62 mm better (40 / 100
mm, both seeds), MPJPE within 0.1 mm. The predicted better recall and lower likelihood did not happen.

## 23. 2026-11-27: Do the effects of the factorial hold in a deeper network? (plan, written before any run)

Question: the factorial of section 13 used 2 blocks (5 layers, 1.2-4.4M parameters), and width was not saturated
(2048 still helped). Do its findings carry over to 5 blocks (11 layers)? The deep networks of section 6 (256 x 8) and
the 1536 x 6 MLP were not better in inpainting, but they had neither dropout nor per-joint noise.

Design: 11 cells of the factorial with `net_blocks=5`, everything else as the cell (`fact_d5_<letters>` in
`scripts/train_rsgm_posedflow.py`, lr 2e-3 as `abl_base`, seed 10, c10, 30k x 4096, data on the device), under
`~/data/experiments/factorial_depth`:

| width | cells | depth-2 twins (exist) |
|---|---|---|
| 512 | R, RD, RN, RA, RAD | fact_R, fact_RD, fact_RN, fact_RA, fact_RAD |
| 1024 | RW, RDW, RNW, RAW, RADW | fact_RW, fact_RDW, fact_RNW, fact_RAW, fact_RADW |
| 1024, control without residual | DW | fact_DW (pair at depth 5: RDW) |

Responses: all parts of `scripts/evaluate_factorial.py` (generation with both samplers, inpainting at the fixed point
INPAINT, the hybrid and the trajectory), validation only, as section 13.

Hypotheses and what each pair tests (one seed per cell, so an effect here is a difference of two runs, SE about 1 mm in
the inpainting mean, 0.15 mm in best of 10, 0.002 in FID_val with Heun, 3 mm in the hybrid):

| # | finding at depth 2 (section 13) | pairs at depth 5 |
|---|---|---|
| H1 | width helps inpainting (-2.0 mm) and generation (FID_val -0.007) | X vs XW for X in R, RD, RN, RA, RAD |
| H2 | dropout helps only with residual or width | R vs RD, RW vs RDW |
| H3 | residual with LayerNorm is worse than residual | R vs RN, RW vs RNW |
| H4 | per-joint noise: hybrid -15 mm, inpainting best of 10 +1.3 mm, FID_val +0.008 | R vs RA, RD vs RAD (and with W) |
| H5 | depth itself | every cell vs its depth-2 twin |
| H6 | residual matters more when deeper | DW vs RDW at depth 5 against the same pair at depth 2 |

Rule, fixed now: a finding holds if the effect at depth 5 has the same sign and at least half the size of the
depth-2 effect, averaged over the pairs that test it; it is reversed if the sign differs and the difference exceeds 2
mm in the inpainting mean, 0.5 mm in best of 10, 0.005 in FID_val with Heun or 6 mm in the hybrid mean; else it is
unresolved. Small effects of section 13 (N and D in inpainting, 0.4-0.8 mm) are expected to stay unresolved with one
seed. The comparisons are at the fixed inpainting point, so networks of different spread are compared at different
APD, as in section 13; the APD is reported next to every pair. A cell whose training diverges at lr 2e-3 (loss NaN or
validation loss above its depth-2 twin's at 30k) is rerun at 1e-3 and marked.

### 23.1. 2026-11-28: second round (plan, written after the first 11 cells, before these runs)

The first round showed that LayerNorm, which cost 1-2 mm in the inpainting mean at depth 2, costs little or nothing at
depth 5 (R vs RN +1.5 mm, RW vs RNW -1.3 mm). Its largest penalties at depth 2 were with dropout (RND vs RD +3.2 mm,
RNAD vs RAD +3.9 mm, RNDW vs RDW +2.0 mm), and those pairs were not run at depth 5. Six cells complete the 2^4 of N, A,
D and W with residual on at depth 5: RND, RNDW, RNAD, RNADW, RNA, RNAW (same settings as the first round).

Rule for N, fixed now: at depth 5, N does not hurt if every pair X vs XN (X in R, RD, RA, RAD and with W) is within 2
mm in the inpainting mean and 0.5 mm in best of 10, or better; the penalty of depth 2 holds if the mean of the
eight pairs is worse by more than 2 mm in the mean; else unresolved. The deciding pair for the choice of network is
RDW vs RNDW.

The lr rule above, as written, catches 7 of 11 cells: R, RA, RW, RDW, RAW, RADW by 0.3-1.3 % in the validation loss,
which is the size of the differences between seeds, and DW by 13.8 %. Only DW is rerun at lr 1e-3
(`fact_d5_DW_lr0001`): the rule is narrowed after seeing the results, to a difference above 5 %, and this is a
deviation from the plan. DW at lr 1e-3 answers whether the network without residual fails at depth 5 by its structure
or by its learning rate; H6 is judged on the better of the two.

### 23.2. 2026-11-28: motion denoising of every cell (plan, written before the runs)

Question: do the networks of the factorial differ in motion denoising (PoseD-Flow's Tab. 3 protocol, as in
docs/experiments/2026-11-16_motion_denoising_rsgm_vs_dposer.md) as they do in inpainting? All 32 cells at 2 blocks and
the 17 at 5 blocks (49 networks, seed 10), `scripts/evaluate_denoising.py --match "RSGM fact"`: 100 validation
sequences, noise 40 and 100 mm, DPoser's optimization at the settings `SDS` chosen for RSGM 512x4 (not tuned per
cell), batch 10 as every earlier row (the batch seeds the random draws: 19.92 against 19.97 mm on 10 sequences with
batch 5 and 10). Responses: MPJPE and MPVPE per noise level. Validation only, no test row; one seed, so differences
below about 0.3 mm in MPJPE are not read as effects. Reported as the tables of inpainting: depth 2 to 5 per cell, and
every cell against fact_0.

### 23.3. 2026-11-29: Results (validation, seed 10)

All numbers from `explore/evaluation/factorial_depth/results.py`, its output in
[2026-11-14_score_network_architectures_depth.txt](2026-11-14_score_network_architectures_depth.txt) (every cell at both
depths, the rule per hypothesis, the LayerNorm pairs, denoising). Inpainting: 1000 validation poses, four occlusions,
K = 10, the fixed point of section 13; generation: FID_val with Heun (50 network calls); hybrid: mean MPVPE over the
four occlusions; denoising: MPJPE on 100 validation sequences.

The leaders, inpainting mean / best of 10 (mm), APD (cm), FID_val:

| cell | parameters | mean | best of 10 | APD | FID_val |
|---|---|---|---|---|---|
| RDW, 2 blocks | 4.4M | **87.63** | **48.82** | 6.31 | 0.0327 |
| RDW, 5 blocks | 10.7M | 87.94 | 49.36 | 6.31 | **0.0318** |
| RADW, 2 blocks | 4.4M | 88.08 | 50.65 | 5.87 | 0.0349 |
| RAD, 5 blocks | 2.7M | 89.13 | 51.14 | 6.07 | 0.0414 |
| fact_0 (plain TimeResNet) | 1.2M | 91.45 | 50.61 | 6.77 | 0.0334 |

Depth does not change the best network: RDW at 5 blocks is level with RDW at 2 (0.3 mm in the mean, within the SE of
about 1 mm of one seed; 0.5 mm worse in best of 10, 0.0009 better in FID_val) with 2.4 times the parameters.

The rule of section 23 per hypothesis (mean effect over its pairs at 2 and 5 blocks; "reversed" needs the sign to
flip and the two effects to differ by more than 2 mm in the mean, 0.5 mm in best of 10, 0.005 in FID_val or 6 mm in
the hybrid):

| hypothesis | pairs | mean | best of 10 | FID_val | hybrid |
|---|---|---|---|---|---|
| H1 width | 5 | -1.52 / +0.15, unresolved | -0.18 / -0.25, holds | -0.0043 / -0.0024, holds | -2.4 / -1.6, holds |
| H2 dropout | 2 | -0.81 / -0.91, holds | -1.21 / -2.06, holds | +0.0019 / +0.0018, holds | -2.0 / -2.8, holds |
| H3 LayerNorm, 8 pairs (23.1) | 8 | +2.33 / +2.00, holds | +0.95 / +0.17, unresolved | -0.0003 / -0.0022, holds | +3.8 / +2.7, holds |
| H4 per-joint noise | 4 | +0.60 / +0.74, holds | +1.76 / +0.83, unresolved | +0.0064 / +0.0050, holds | -8.9 / -9.0, holds |
| H6 no residual (RDW to DW) | 1 | +3.89 / +10.72, holds | +0.55 / +1.64, holds | +0.0021 / +0.3920, holds | +6.9 / +11.0, holds |

(depth 2 / depth 5; inpainting in mm, hybrid in mm)

- **The findings of the factorial hold at 5 blocks**: dropout helps, per-joint noise trades the hybrid (-9 mm at both
  depths) for inpainting and generation, LayerNorm costs about 2 mm in the inpainting mean. The gain of width in the
  inpainting mean is gone at depth 5 (-1.52 to +0.15 mm); in best of 10, FID_val and the hybrid it stays.
- **LayerNorm (23.1)**: by the rule of 23.1 its penalty holds, at the edge: +2.00 mm on the mean of the eight pairs
  against a threshold of 2 mm, six of eight pairs worse by 1.5-4.2 mm, RW to RNW and RADW to RNADW better by 1.0-1.3
  mm. The two pairs of the first round alone (R, RW) looked neutral (+0.10 mm); they were the exception. With
  LayerNorm the hypotheses are wider (APD +0.43 cm on average) and FID_val is lower in five of eight pairs, so part of
  the higher mean at the fixed point is spread, not accuracy. The deciding pair, RDW to RNDW, is +3.30 mm: RDW stays.
- **H5, depth itself**: over the 16 cells with residual, 5 blocks minus 2 blocks is +0.25 mm in the mean (range -1.8
  to +4.4), -0.13 mm in best of 10, -0.0013 in FID_val, -0.7 mm in the hybrid: nothing beyond the noise of one seed.
- **H6, residual matters more when deeper**: without residual the network at 5 blocks fails (DW: FID_val 0.42,
  inpainting mean +7.1 mm over its depth-2 twin, validation loss 6.65 against 5.84). At lr 1e-3 it is far worse
  (FID_val 2.25, inpainting mean 189 mm), and its validation loss is still falling at 30k (11.08 against 6.65
  at lr 2e-3): the plain 11-layer network trains slowly, so it fails by its structure, not by a too large
  learning rate. The narrowed lr rule of 23.1 is thus answered; the other cells were not rerun.

Motion denoising (23.2), MPJPE on 100 validation sequences:

- **At 40 mm the network does not matter**: every cell without per-joint noise, at both depths, is within 18.58-18.80
  mm (fact_0 18.70, RDW 18.66 / 18.73), below the 0.3 mm the plan reads as an effect.
- **At 100 mm** the cells are within 30.79-31.06 mm except D and DW at 2 blocks (31.98, 31.78), ND (31.25) and RDW and
  DW at 5 blocks (34.57, 34.16). RDW at 5 blocks is worse on most sequences (median +2.9 mm against RDW at 2 blocks),
  not on a few; RNDW and RND at 5 blocks are not (31.00, 31.04), so it is not a rule of dropout, width and depth.
  One seed; we do not read more into it.
- **The cells with per-joint noise are 10 mm worse** (28.7-29.4 / 40.8-41.3 mm): the SDS settings are those of an
  isotropic network, and with the noise c_j s(t) the same t is up to 42 times more noise on the wide joints. Tuned,
  per-joint noise reached 19.47 mm at 40 mm (report of 2026-11-18); these rows compare the settings, not the networks.

Decision: **`fact_RDW` at 2 blocks stays the network** (it is the one of the completion fronts). Neither depth,
LayerNorm nor per-joint noise improves it in inpainting, generation or denoising; the 5-block network costs 2.4 times
the parameters and about 1.3 times the time per sample (38 / 64 against 26 / 50 us per pose at width 512 / 1024, the
sampling time of the harness: Euler-Maruyama with 100 steps, batch 2000, RTX 4090, shared GPU, the minimum over the
cells of an architecture).

## 24. 2026-11-29: The input in every layer (plan of a quick probe, written before the run)

Question: does `fact_RDW` gain when the pose reaches every layer, not only the first? `net_input_in="layers"` in
`score_nets.TimeResNet`: a shared embedding xemb = SiLU(Linear(rotations)) of size 128 is added to every layer
through its own projection, as the time with `time_in="layers"` (an input skip, as in NeRF or DenseNet).
Expectation, from sections 6, 21 and 23: small or none (the time in every layer did nothing, the network is only 5
layers deep, the limit is generalization at small noise); the probe is cheap.

Design: `fact_RDW_xin` = `fact_RDW` + `net_input_in=layers` (5.12M parameters against 4.43M), seed 10, c10, 30k x
4096, lr 2e-3, under `~/data/experiments/factorial`; responses of `scripts/evaluate_factorial.py` (inpainting at the
fixed point, generation with both samplers, the hybrid) and motion denoising (section 23.2 settings), validation only.
Control: `fact_RDW` seed 10 (87.63 / 48.82 mm, APD 6.31 cm, FID_val 0.0327, denoising 18.66 / 30.84 mm).

Rule, fixed now: one seed, so the probe decides only whether to spend a second seed and depth 5 on it. Go on if the
inpainting mean is lower by more than 1 mm (about the SE of one seed) with best of 10 not worse by more than 0.5 mm and
FID_val not worse by more than 0.003; stop (the line is closed) if the mean is not lower by 1 mm. Denoising and the
hybrid are reported, not used for the decision. The extra 0.7M parameters are a confound only if it helps.

### Result (2026-11-29, validation, seed 10): no gain, the line is closed

| network | params | mean | best of 10 | APD | FID_val Heun | FID_val EM | hybrid | denoising 40 / 100 mm | valid loss |
|---|---|---|---|---|---|---|---|---|---|
| `fact_RDW` | 4.43M | 87.63 | 48.82 | 6.31 | 0.0327 | 0.0364 | 92.9 | 18.66 / 30.84 | 5.847 |
| `fact_RDW_xin` | 5.12M | 87.65 | 49.28 | 6.24 | 0.0342 | 0.0378 | 94.0 | 18.63 / 30.78 | 5.865 |

(inpainting mean and best of 10 in mm, APD in cm, hybrid: mean MPVPE over the four occlusions in mm, denoising:
MPJPE in mm.) The inpainting mean is +0.02 mm (the rule asked for -1 mm), best of 10 +0.46 mm, FID_val +0.0015,
the validation loss slightly higher; denoising and the hybrid move within the noise of one seed. By the rule the
probe stops: the input in every layer does not help `fact_RDW`, as the time in every layer did not (section 6).
The option stays in the code (default "first", old checkpoints unchanged). Numbers from
`~/data/experiments/factorial/responses_xin.jsonl`, the run `rsgm_posedflow_fact_RDW_xin_s10` (workstation1, its
`history.json` on the Mac) and `~/data/experiments/denoising/cache_factorial/RSGM_fact_d2_RDW_xin`.

## 25. 2026-11-29: The time of the full TimeResNet in fact_RDW (plan of a quick probe, written before the run)

Question: does `fact_RDW` gain from a richer time than t as one number at the input? Section 6 switched log s, the
sinusoidal embedding and the time in every layer on one at a time in `abl_base` (no residual) and saw nothing beyond
+-5 mm in the hybrid, but with one seed, the hybrid only, and not in the network we use. The argument for it: SDS and
inpainting work at t = 0.002-0.05, which is 0.05 of the scale of t but half of the scale of c = log(s) / 4 (c
from -2.75 to -1.17 of a range from -2.75 to +0.33), where s changes 500-fold. A second question is the frequencies: the DPoser
embedding of 1000 c spans 0.016 to 160 periods per unit c, so about half of its channels either alias over the range
of c or hardly move.

Design: two cells, seed 10, c10, 30k x 4096, lr 2e-3, under `~/data/experiments/factorial`, everything else as
`fact_RDW` (2 blocks, width 1024, dropout 0.1, residual, no LayerNorm):

- `fact_RDW_time`: `net_level=log_s`, `net_time_embed=sinusoidal` (DPoser's, of 1000 c, 256 channels, shared MLP),
  `net_time_in=layers` (a projection of it in every layer): the time of the full TimeResNet.
- `fact_RDW_time_fit`: the same with `net_time_embed=fitted`, sinusoids of c itself at 128 frequencies spaced
  geometrically from 0.15 to 5 periods per unit c (`score_nets.FITTED_PERIODS`): the slowest turns about half a period
  over the range of c, the fastest half a period over 0.1 in c. Unit norm (a constant scale, as every sin/cos pair has
  norm 1).

Both have 5.81M parameters against 4.43M (the projections of the time into the five layers). Responses of
`scripts/evaluate_factorial.py` (inpainting at the fixed point, generation with both samplers, the hybrid) and motion
denoising (section 23.2 settings), validation only. Control: `fact_RDW` seed 10 (87.63 / 48.82 mm, APD 6.31 cm,
FID_val 0.0327, denoising 18.66 / 30.84 mm).

Rule, fixed now, the rule of section 24 for each cell against `fact_RDW`: go on (a second seed, then depth 5) if the
inpainting mean is lower by more than 1 mm with best of 10 not worse by more than 0.5 mm and FID_val not worse by more
than 0.003; otherwise that cell stops. If both pass, the one with the lower inpainting mean goes on. If only
`fact_RDW_time_fit` passes, the frequencies were what stopped the time embedding. If neither passes, the time
conditioning of `fact_RDW` stays as it is and the line is closed. Denoising, the hybrid and the validation loss are
reported, not used for the decision. The extra 1.4M parameters are a confound only if a cell helps; the input in every
layer (section 24, +0.7M) did not.

### Result (2026-11-29, validation, seed 10): no gain; the fitted embedding breaks below the training range

| network | params | mean | best of 10 | APD | FID_val Heun | FID_val EM | hybrid | denoising 40 / 100 mm | valid loss |
|---|---|---|---|---|---|---|---|---|---|
| `fact_RDW` | 4.43M | 87.63 | 48.82 | 6.31 | 0.0327 | 0.0364 | 92.9 | 18.66 / 30.84 | 5.847 |
| `fact_RDW_time` | 5.81M | 87.52 | 49.01 | 6.21 | 0.0333 | 0.0392 | 92.1 | 18.60 / 30.80 | 5.877 |
| `fact_RDW_time_fit` | 5.81M | 478.64 | 399.91 | 16.70 | 1.2274 | 0.0392 | 93.6 | 18.62 / 30.87 | 5.860 |

(inpainting mean and best of 10 in mm, APD in cm, hybrid: mean MPVPE over the four occlusions in mm, denoising:
MPJPE in mm.)

- `fact_RDW_time`: the inpainting mean is -0.11 mm (the rule asked for -1 mm), best of 10 +0.19 mm, FID_val Heun
  +0.0006; the hybrid -0.8 mm and denoising -0.06 / -0.04 mm are within the noise of one seed. By the rule it stops:
  log s, the sinusoidal embedding and the time in every layer do not help `fact_RDW`, as they did not help
  `abl_base` (section 6).
- `fact_RDW_time_fit` fails where the sampler goes below the smallest training time, and only there. Training
  draws t from [0.002, 1] (c from about -2.8), but the samplers stop at eps = 2e-4 (c = -3.74): 8 of the 51 times of
  Heun on the EDM grid, used by inpainting (200 EDM steps) and by FID_val Heun, lie below 0.002, while
  Euler-Maruyama on the uniform grid evaluates the network at t >= 0.01 only, and DPoser's optimization in denoising
  and the hybrid stays inside the training range. Its FID_val EM, hybrid, denoising and loss are those of the other
  cells. The fast channels of the fitted band (up to 5 periods per unit c) turn several times over the extra unit of
  c, so the network sees embeddings it never trained on; the scalar t and the DPoser embedding (whose fast channels
  alias already in training and whose slow ones extrapolate smoothly) do not have this problem. This is a fault of
  the probe (the band was fitted to the training range, not to the range of the samplers), so it does not answer
  whether fitted frequencies help.

By the rule neither cell goes on. The time conditioning of `fact_RDW` (t as one number at the input) stays. The
question of the frequencies is open only in the form "fitted to the range the samplers use" (for example, c clamped
at the smallest training level, or the band and the training range extended down to eps); that would be a new probe.
The option `time_embed="fitted"` stays in the code with a warning. Numbers from
`~/data/experiments/factorial/responses_time.jsonl`, the runs `rsgm_posedflow_fact_RDW_time{,_fit}_s10`
(workstation1, their `history.json` on the Mac) and `~/data/experiments/denoising/cache_factorial/RSGM_fact_d2_RDW_time{,_fit}`.

### 25.1. 2026-11-29: The fitted embedding held at the smallest training level (plan, written before the run)

The probe of `fact_RDW_time_fit` did not answer its question (above). Fix, in the model and only for
`time_embed="fitted"`: below `loss_t_min` = 0.002 the network gets the level c(0.002), while the scale of the score
1 / std(t) keeps the true t (`RSGM.level_t_min`, as EDM implementations clamp sigma). No new training: the same
checkpoint `rsgm_posedflow_fact_RDW_time_fit_s10/run_0001` is evaluated again with `scripts/evaluate_factorial.py
--parts inpaint generation_ode` into `~/data/experiments/factorial/responses_time_clamp.jsonl`, validation only.
Denoising, the hybrid and generation with Euler-Maruyama do not go below t = 0.002 and are unchanged (table above).

Rule, fixed now, as in section 25 against `fact_RDW`: go on if the inpainting mean is lower by more than 1 mm with
best of 10 not worse by more than 0.5 mm and FID_val Heun not worse by more than 0.003; otherwise the line of the time
conditioning is closed. Confound: the clamp is part of the fitted cell only; if it passes, the control is `fact_RDW`
evaluated with the same clamp (again no training) before anything else.

Result (2026-11-29, validation, seed 10): the clamp repairs the cell, and it is worse than `fact_RDW`.

| network | inpainting mean | best of 10 | APD | FID_val Heun | left leg / legs / arms / trunk (mean) |
|---|---|---|---|---|---|
| `fact_RDW` | 87.63 | 48.82 | 6.31 | 0.0327 | 83.7 / 107.8 / 114.5 / 44.6 |
| `fact_RDW_time` | 87.52 | 49.01 | 6.21 | 0.0333 | 83.8 / 107.3 / 114.6 / 44.3 |
| `fact_RDW_time_fit`, no clamp | 478.64 | 399.91 | 16.70 | 1.2274 | 631.9 / 563.5 / 359.9 / 359.2 |
| `fact_RDW_time_fit`, clamped | 89.16 | 49.81 | 6.40 | 0.0331 | 85.8 / 109.2 / 116.2 / 45.3 |

(mm, APD in cm.) With the level held at c(0.002) the inpainting mean is +1.53 mm against `fact_RDW` (the rule asked
for -1 mm), best of 10 +0.99 mm, worse on all four occlusions; FID_val Heun +0.0004 is level. By the rule the cell
stops, and with it the line of the time conditioning: neither DPoser's embedding nor one fitted to the range of c,
both with log s and the time in every layer, helps `fact_RDW`. The control (`fact_RDW` with the clamp) is not
needed, as the cell did not pass. Numbers from `~/data/experiments/factorial/responses_time_clamp.jsonl` and
`time_clamp.log` (the same checkpoint as above, re-evaluated on workstation1 with 0d8a0e2).

## 26. 2026-11-29: RSGM's own SDS with the per-axis noise, tuned (validation and test)

**Question.** Sections 18-21 found the per-axis noise of `fact_NA_x` helpful in the hybrid (DPoser's optimization in
its z-scored axis-angle variable, RSGM as the denoiser) and worse than the isotropic noise in RSGM's own SDS on SO(3)
(`hp.models.score_completion.rsgm_complete`) with DPoser's default settings (104.2 against 102.3 mm, quick protocol).
The cause proposed in section 18, not checked then: those settings are DPoser's, while the noise scale of
`fact_NA_x` is not. Is it the settings, and if so, does the per-axis noise carry RSGM's own SDS to DPoser's front?

### 26.1 Gate: own SDS with the hybrid's settings (validation, 500 poses)

One setting per model, no search: start from noise, the step scaled by the joint's std (`scale="std"`), lr 0.1,
2 x 100 steps, data / prior weights 100 / 0.1, and the t window that the hybrid maps DPoser's t 0.15 and 0.05 to on
each model (`fact_NA_x` and `fact_NA` 0.0068 to 0.0007, isotropic `fact_RDW` 0.0292 to 0.0035). 500 validation poses,
K = 10, the four occlusions, seed 10 of each network; Mac (MPS), about 30 s per model.

| model (seed 10) | own SDS: mean / APD / best of 10 | hybrid, same poses |
|---|---|---|
| `fact_NA_x` (per-axis) | **80.3** / 3.98 / 54.2 | 81.1 / 4.36 / 53.1 |
| `fact_NA` (per-joint) | 85.2 / 4.47 / 55.7 | 86.2 / 4.74 / 55.1 |
| `fact_RDW` (isotropic) | 91.9 / 5.28 / 58.3 | 92.9 / 5.66 / – |

(MPVPE in mm, APD in cm, means over the four occlusions.) With the hybrid's settings RSGM's own SDS reproduces the
hybrid on all three models: 0.8-1.0 mm lower in the mean at 0.27-0.38 cm lower APD. The chart (SO(3) against the
z-scored axis-angle) and the weights barely matter; the 102-107 mm of the quick protocol were its settings, as
section 18 supposed. By the rule written before the run (`fact_NA_x` mean ≤ 83 mm at APD ≥ 4.2 cm) the gate is
open: the mean passes, the APD (3.98) does not. So a front was needed, not a second gate.

### 26.2 Optuna front (validation, 1000 poses)

Study `rsgm_sds_mean_apd_na_x` (`config/completion_tuning/rsgm_sds_mean_apd_na_x.yaml`): `fact_NA_x` s10, own SDS,
two objectives (mean MPVPE, APD), the 1000 validation poses, seeds and batch of `dposer_c10_method_mean_apd` and
`rsgm_sds_mean_apd_rdw_b0`. Space: t_max 0.001-0.03 (log), t_min as a fraction 0.05-0.9 of it, lr 0.02-0.5 (log),
prior weight 0.005-1 (log), 100 or 200 steps per iteration; start from noise and `scale="std"` fixed; the gate's
setting and four neighbours first. 120 trials, 2.1 GPU hours on workstation1.

Rule, fixed in the study's file before it ran: against DPoser c10 with its own method (`dposer_c10_method_mean_apd`),
better if the band mean (115 mm - hypervolume / 4.5 cm over APD 4.0-8.5) is lower by at least 1 mm and the
hypervolume of best of 10 not lower; worse if higher by at least 1 mm; otherwise on par. Better or on par sends its
points to the test.

| front (whole study, validation) | band mean (mm) | HV best of 10 |
|---|---|---|
| DPoser c10, own optimization (`dposer_c10_method_mean_apd`) | **90.72** | **63.06** |
| `fact_NA_x`, own SDS (`rsgm_sds_mean_apd_na_x`) | 90.93 | 58.24 |
| `fact_RDW` b0, own SDS (`rsgm_sds_mean_apd_rdw_b0`) | 94.95 | 49.89 |

| lowest mean (mm) at APD ≥ a (cm), validation | 4.0 | 4.5 | 5.0 | 5.5 | 6.0 | 6.5 | 7.0 | 7.5 | 8.0 | 8.5 |
|---|---|---|---|---|---|---|---|---|---|---|
| DPoser c10, own optimization | **80.6** | 86.1 | **86.1** | **86.2** | **86.2** | **91.5** | **91.5** | **94.9** | 99.1 | **99.1** |
| `fact_NA_x`, own SDS | 81.5 | **83.7** | 87.4 | 87.4 | 89.8 | 92.5 | 93.0 | 95.6 | **98.0** | 101.0 |
| `fact_RDW` b0, own SDS | 89.2 | 90.7 | 90.7 | 91.7 | 92.8 | 94.9 | 96.8 | 98.8 | 101.2 | 103.9 |

On validation the per-axis SDS is on par with DPoser c10 by the rule (+0.21 mm), with a lower best of 10
hypervolume (58.24 against 63.06). The per-axis noise takes 4.0 mm of the band mean of own SDS against the isotropic
`fact_RDW` (reported, not a decision). The "gain" of section 15 (hybrid 81.7 mm at APD 4.37 against DPoser's 84.2 at
5.26) was a difference of diversity: at APD ≥ 4.0 DPoser c10 has 80.6 mm.

### 26.3 Test of its points (5000 poses)

The 9 points of the rule of section 15 of the completion report (`scripts/select_test_points.py`; there the front "NA_x dposer", the family `NA_x`
added on 2026-11-29 before any point ran, means `fact_NA_x` with RSGM's own SDS), each run once on the 5000 test poses, K = 10 (workstation1, about 50
minutes, `--together`):

| trial | test mean | best of 10 | APD | validation mean / best of 10 / APD |
|---|---|---|---|---|
| t0 | 85.67 | 57.39 | 4.17 | 81.50 / 55.39 / 4.00 |
| t10 | 87.95 | 55.41 | 5.01 | 83.73 / 53.66 / 4.81 |
| t3 | 90.45 | 52.89 | 6.06 | 87.44 / 52.03 / 5.86 |
| t14 | 93.11 | 53.14 | 6.58 | 89.75 / 51.91 / 6.38 |
| t26 | 95.48 | 52.68 | 7.21 | 92.49 / 52.03 / 6.98 |
| t49 | 96.04 | 52.89 | 7.27 | 93.02 / 52.13 / 7.01 |
| t27 | 98.62 | 53.12 | 7.78 | 95.59 / 52.69 / 7.53 |
| t81 | 101.43 | 54.06 | 8.19 | 97.99 / 52.62 / 8.01 |
| t118 | 103.42 | 53.81 | 8.79 | 101.01 / 53.20 / 8.57 |

Test fronts, by the measure of section 15 of the completion report (points of the rule, test values):

| front (test) | band mean (mm) | HV best of 10 | same points on validation | per point test - validation |
|---|---|---|---|---|
| DPoser, own optimization (c10 and full networks) | **86.85** | 82.04 | 89.24 | -2.14 mm |
| RSGM RDW b3p3, D-Flow | 87.76 | 81.42 | 90.91 | -5.30 mm |
| RSGM RDW b3p3, inpainting | 89.16 | **83.25** | 91.00 | -0.97 mm |
| RSGM RDW b0 (`fact_RDW`), inpainting | 90.05 | 76.43 | 91.39 | -0.45 mm |
| **`fact_NA_x`, own SDS** | **93.71** | **54.39** | 91.29 | **+3.29 mm** |
| RSGM RDW b3p3, own SDS | 96.10 | 53.75 | 93.33 | +4.60 mm |
| RSGM RDW b0 (`fact_RDW`), own SDS | 96.67 | 49.30 | 95.48 | +2.90 mm |
| RSGM family, own SDS | 96.69 | 50.14 | 97.84 | +0.94 mm |

| lowest mean (mm) at APD ≥ a (cm), test | 4.0 | 4.5 | 5.0 | 5.5 | 6.0 | 6.5 | 7.0 | 7.5 | 8.0 | 8.5 |
|---|---|---|---|---|---|---|---|---|---|---|
| DPoser, own optimization | **79.6** | **79.6** | **79.6** | **79.6** | 88.0 | 88.0 | 88.0 | **90.7** | **94.7** | – |
| `fact_NA_x`, own SDS | 85.7 | 87.9 | 87.9 | 90.5 | 90.5 | 93.1 | 95.5 | 98.6 | 101.4 | **103.4** |
| RSGM RDW b0, own SDS | 92.0 | 92.0 | 93.0 | 93.0 | 94.3 | 97.5 | 97.5 | 99.5 | 101.9 | 104.9 |
| RSGM RDW b3p3, D-Flow | 80.2 | 80.2 | 82.5 | 82.5 | **83.1** | 89.1 | 89.1 | 92.2 | 96.6 | – |

**Reading.**

1. **By the section-15 comparison on the test, the per-axis SDS is worse than DPoser's own optimization**: band mean
   +6.9 mm (93.71 against 86.85), best of 10 hypervolume 54.39 against 82.04. On par on validation became clearly
   worse on the test.
2. **The test front of DPoser is not DPoser c10.** Its best points are from the network trained on the full data (4 of
   7 points: band mean 87.00 / 82.04 by themselves); the 3 c10 points give 93.05 / 63.59, a sparse staircase (no
   point between APD 5.8 and 8.3 cm), so a lower bound of a c10 front, not a front. The rule of the study compared with
   c10 on validation; a c10-only front on the test does not exist, so the comparison at equal data cannot be read here.
3. **Own SDS of RSGM moves the other way from validation to test.** Every own-SDS front of RSGM is worse on the test
   than on validation (+0.9 to +4.6 mm per point, APD +0.2 to +0.6 cm), while DPoser's optimization, D-Flow and
   inpainting are better or level (-5.3 to +2.3 mm; the validation poses are harder, section 14 of the completion
   report). Why is not known. Two candidates, neither checked: selection of the best of 120 trials on a noisy
   objective hits own SDS harder (its fronts are steeper); or own SDS started from noise is sensitive to the test poses
   in a way DPoser's optimization is not.
4. **The per-axis noise helps within own SDS on the test as well**: 93.71 against 96.67 mm (`fact_RDW` b0) and 96.10
   (`fact_RDW` b3p3), -2.4 to -3.0 mm (validation: -4.0). One seed per network.
5. **It adds little to the RSGM fronts that lead.** United with RDW b3p3 inpainting the band mean goes from 89.16 to
   89.15 mm, with RDW b3p3 D-Flow from 87.76 to 87.37 (best of 10 hypervolume 81.42 to 83.15), with both 86.71 / 85.08,
   the same as the two without it. Unions are a reading, not a front of the rule.

**Decision.** The per-axis noise of `fact_NA_x` in RSGM's own SDS is not a path to DPoser's front: on par on
validation, 6.9 mm behind on the test. Own SDS stays the weakest procedure for RSGM. The settings, not the chart,
were the problem of the quick protocol; the per-axis noise is a real but small gain within own SDS (about 3 mm on
the test) that adds at most 0.4 mm to the fronts that lead. The hybrid as a method of the protocol (growth point 4.4 of
`docs/rsgm_state_and_growth.md`) is not needed separately: own SDS with the hybrid's settings is the hybrid.

Numbers from `explore/evaluation/completion_diagnostics/own_sds_na_x_fronts.py` (Optuna databases and the completion
cache) and `own_sds_gate.py` (its output `~/data/experiments/factorial/own_sds_gate_s10.txt`); the test log
`~/data/experiments/completion/test_na_x.log` on workstation1.

## 27. 2026-12-02: Wide networks at the depth of the 1536 x 6 MLP (plan, written before any run)

Question: the plain 1536 x 6 MLP (`rsgm_posedflow_s10`, 12.2M parameters, no residual, dropout or LayerNorm) with
the inpainting setting t34 of fact_RDW (RePaint r 10 above t_c = 0.005, DPS guidance 0.0544, EDM 400 steps) is the
best RSGM on the test (study `rsgm_inpaint_mean_apd_1536_c10_low` t2: 80.86 / 44.41 mm, APD 6.30 cm, 5000 poses,
K = 10), better than fact_RDW at the same setting (t34: 82.48 / 45.84 / 6.07), although on validation it was worse
(88.24 / 50.24 / 6.24 against 84.22 at APD 6.02). Do residual, dropout and LayerNorm help a network of that size?

Design: five cells at 3 blocks (6 layers in blocks), width 1536 or, with W, 2048 (instead of 1024 in the factorial);
everything else as the cell of the factorial (`fact_b3_<letters>` in `scripts/train_rsgm_posedflow.py`, lr 2e-3,
seed 10, c10, 30k x 4096, data on the device), under `~/data/experiments/factorial_wide`:

| cell | width x blocks | parameters |
|---|---|---|
| RD | 1536 x 3 | 14.5M |
| RW | 2048 x 3 | 25.7M |
| RDW | 2048 x 3 | 25.7M |
| RNW | 2048 x 3 | 25.7M |
| RNDW | 2048 x 3 | 25.7M |

Pairs: width 1536 to 2048 (RD to RDW); LayerNorm (RW to RNW, RDW to RNDW); dropout (RW to RDW, RNW to RNDW); their
interaction from the 2^2 of N and D at 2048; depth at width 2048 (RDW at 3 blocks against `fact_RDW_w2048` at 2).
References screened by the same protocol: fact_RDW, `fact_RDW_w2048`, and the plain 1536 x 6 MLP, which was never
screened (its row is added by `scripts/evaluate_factorial.py --run`).

Stage 1, screening (validation only): all parts of `scripts/evaluate_factorial.py` as sections 13 and 23 (generation
with both samplers, inpainting at the fixed point INPAINT, the hybrid and the trajectory). One seed per cell, so an
effect is a difference of two runs (SE about 1 mm in the inpainting mean, 0.15 mm in best of 10, 0.002 in FID_val
with Heun). Rule, fixed now: a pair differs if the inpainting mean differs by more than 2 mm or best of 10 by more than
0.5 mm; else it is not resolved. The APD is reported next to every pair (the fixed point compares networks of
different spread at different APD). The winner of the screening is the cell with the lowest inpainting mean among those
with APD >= 6.0 cm and FID_val with Heun <= 0.038. A cell whose training diverges at lr 2e-3 (loss NaN, or validation
loss above that of fact_RDW at 30k) is rerun at 1e-3 and marked.

Stage 2, test of the winner only: the setting t34 above, fixed now, run once on the 1000 validation poses and once on
the 5000 test poses, K = 10 (no Optuna study). Against the 1536 x 6 MLP at t2 on the test (80.86 / 44.41 / 6.30): the
winner is better if its mean is lower by at least 1 mm and its best of 10 not higher, worse if its mean is higher by
at least 1 mm, otherwise on par.

### 27.1. 2026-12-03: Results (screening on validation, test of the winner, validation against test)

All numbers from `explore/evaluation/factorial_wide/results.py`, its output in
[2026-11-14_score_network_architectures_wide.txt](2026-11-14_score_network_architectures_wide.txt). Every training
finished at lr 2e-3 without a non-finite value (valid log-likelihood of the training check 133.6-136.8); the harness
log-likelihood of `fact_b3_RW` (295.6) is an outlier of its estimate, the training check gives 133.63 +- 0.83.

**Screening** (validation, the fixed point INPAINT of the factorial, 1000 poses, K = 10, seed 10; mean and best of 10
MPVPE in mm, APD in cm, FID_val with Heun and with the model's ODE):

| cell | mean | best of 10 | APD | FID_val Heun | FID_val ODE | rule |
|---|---|---|---|---|---|---|
| fact_b3_RD (1536 x 3) | **86.74** | **48.67** | 6.13 | 0.0377 | 0.0338 | passes: **winner** |
| fact_b3_RDW (2048 x 3) | 87.74 | 49.66 | 6.11 | 0.0382 | 0.0344 | fails (FID) |
| fact_b3_RW | 88.74 | 51.45 | 5.94 | 0.0370 | 0.0341 | fails (APD) |
| fact_b3_RNDW | 90.16 | 49.66 | 6.67 | 0.0328 | 0.0320 | passes |
| fact_b3_RNW | 90.66 | 51.63 | 6.35 | 0.0334 | 0.0335 | passes |
| fact_RDW (1024 x 2, reference) | 87.63 | 48.82 | 6.31 | 0.0364 | 0.0327 | passes |
| fact_RDW_w2048 (2048 x 2, reference) | 85.80 | 48.73 | 5.98 | 0.0400 | 0.0333 | fails (APD, FID) |
| MLP 1536 x 6 (reference, first screened here) | 90.97 | 51.07 | 6.51 | 0.0328 | 0.0314 | passes |

| pair | d mean | d best of 10 | APD a -> b | rule |
|---|---|---|---|---|
| width 1536 -> 2048 (RD -> RDW) | +1.00 | +0.99 | 6.13 -> 6.11 | differs: wider is worse |
| LayerNorm without dropout (RW -> RNW) | +1.92 | +0.18 | 5.94 -> 6.35 | not resolved |
| LayerNorm with dropout (RDW -> RNDW) | +2.42 | +0.00 | 6.11 -> 6.67 | differs: worse, at a higher APD |
| dropout without LayerNorm (RW -> RDW) | -1.00 | -1.79 | 5.94 -> 6.11 | differs: better |
| dropout with LayerNorm (RNW -> RNDW) | -0.50 | -1.97 | 6.35 -> 6.67 | differs: better |
| depth 2 -> 3 blocks at 2048 | +1.94 | +0.93 | 5.98 -> 6.11 | differs: deeper is worse |

On validation the findings of the factorial hold at width 1536-2048: dropout helps best of 10 by 1.8-2.0 mm in both
pairs, LayerNorm costs the mean (and buys FID_val: 0.033 against 0.037-0.038), and neither width 2048 nor a third block
helps. The N x D interaction is small (the dropout effect is -1.0 / -1.8 without LayerNorm, -0.5 / -2.0 with it). The
plain MLP is the worst cell at the fixed point.

**Stage 2** (t34: r 10 above t_c = 0.005, guidance 0.0544, EDM 400 steps; K = 10; mean / best of 10 mm / APD cm). The
first 1000 of the 3000 validation poses are the draw of the studies (the same permutation, seed 0); the numbers on them
reproduce the earlier runs within 0.06 mm. The 3000-pose run of the three networks was added after the test (below):

| network | valid first 1000 | valid new 2000 | valid 3000 | **test 5000** |
|---|---|---|---|---|
| MLP 1536 x 6 (12.2M; its t2 is t34) | 88.30 / 50.07 / 6.26 | 88.47 / 50.07 / 6.28 | 88.42 / 50.07 / 6.27 | 80.86 / **44.41** / 6.30 |
| fact_b3_RD (1536 x 3, 14.5M) | 83.29 / 47.22 / 5.82 | 83.70 / 47.52 / 5.86 | 83.56 / 47.42 / 5.85 | **80.04** / 44.66 / 5.96 |
| fact_RDW (1024 x 2, 4.4M) | 84.16 / 47.02 / 6.02 | 84.80 / 47.65 / 6.10 | 84.59 / 47.44 / 6.07 | 82.48 / 45.84 / 6.07 |

By the rule of the plan fact_b3_RD is **on par** with the MLP on the test: its mean is 0.82 mm lower (the rule asks for
1 mm), its best of 10 0.25 mm higher, at an APD 0.34 cm lower. Against fact_RDW at the same setting it is better by
2.44 / 1.18 mm at nearly the same APD: width 1536 helps, the add-ons do not add to it on the test. Per occlusion RD is
better than the MLP on left_leg (-1.91) and arms (-1.80), level on legs (-0.22) and worse on trunk (+0.64).

**Validation against test.** On validation RD and fact_RDW lead the MLP by 4-5 mm; on the test RD leads by 0.8 mm and
fact_RDW trails by 1.6 mm. Paired differences of the per-pose mean over the four occlusions (mm, +- one standard error):

| difference | valid first 1000 | valid new 2000 | test 5000 |
|---|---|---|---|
| fact_b3_RD - MLP | -5.01 +- 0.37 | -4.78 +- 0.27 | -0.82 +- 0.14 |
| fact_RDW - MLP | -4.14 +- 0.38 | -3.67 +- 0.29 | +1.62 +- 0.16 |

Rule written before the 3000-pose run: if the lead on the new 2000 poses fell below 2 mm, the first draw was to blame;
if it stayed, validation and test differ as samples. It stayed: the gap is not the draw of 1000 poses. Three checks of
what it is (all on the caches above, no new runs):

- **Not the difficulty of the poses.** Validation is harder on average (mean error of the three networks 85.5 against
  81.1 mm), but the lead holds in every quintile of difficulty (RD - MLP -3.3 to -6.5 mm on validation, -0.3 to -1.4
  on the test; fact_RDW - MLP -3.3 to -4.5 against 0.0 to +3.1). Reweighting validation to the difficulty
  distribution of the test leaves it (RD -4.86 -> -4.77 mm, fact_RDW -3.83 -> -3.90).
- **Not fixed by a spanning subset.** Farthest-point sampling of 300 or 1000 of the 3000 validation poses (chordal
  distance over the 21 rotations) picks the edges of the distribution (MLP error 122.6 and 106.0 mm against 88.4) and
  keeps RD - MLP at -4.7 and -4.3 mm; fact_RDW - MLP moves to -0.7 and -2.6, within the noise of 300 poses.
- **The splits barely overlap in pose space.** Among the 20 (50) nearest neighbours of a validation pose in the 3000
  validation and 5000 test poses, 46% (20%) of validation poses have no test pose; weights that match validation to
  the test have an effective size of 18 (12) of 3000 poses. The splits of PoseD-Flow are different datasets of AMASS:
  validation HumanEva, HDM05, SFU and MoSh, test Transitions and SSM (`src/hp/data/amass_cfg.py`). The validation file
  keeps no dataset label, so the gap per dataset is not measured.

![Validation against test by pose difficulty](figures/2026-12-03_valid_vs_test.png)

Conclusions of section 27:

- The MLP 1536 x 6 stays the network: on par with fact_b3_RD in completion on the test, better in FID_val (0.0328
  against 0.0377 with Heun), smaller, and the only one with test numbers in all three tasks.
- Width is the effect that carries to the test (both 1536 networks beat fact_RDW at 1024 x 2 by 1.6-2.4 mm).
  Residual, dropout and LayerNorm help on the validation motions of PoseD-Flow and not on its test motions.
- Validation of PoseD-Flow ranks networks for other motions than the test: differences of 4-5 mm on validation
  shrank to 0.8 mm or reversed (fact_RDW) on the test, and neither a larger draw, a difficulty reweighting nor a
  spanning subset brings validation closer to the test. Choices that differ by less than about 5 mm on validation are
  therefore not decided by it; this applies to the earlier architecture choices of this report (sections 13 and 23)
  as well. The choice by validation stays the protocol; the limit is reported with it.

What it does not show: one seed per cell; one setting (t34) for stage 2 and the 3000 poses; the gap per AMASS dataset
of validation (the labels are missing); whether a validation taken from other data (for example held-out training
sequences of everyday motion) would predict the test, which needs all models retrained without it.

## 28. 2026-12-19: The pairs checked again on V4 and at the current settings (negative)

Sections 20 and 22 closed `local+pairs` on PoseD-Flow's validation poses (87% HDM05), which later turned out to miss or
invert gains that the test shows (`docs/noise_expert_plan.md`, the V4 calibration). The same models at beta 0 went
through the validation we trust now and through every protocol at its current settings.

**Setup.** Models: controls `factorial/rsgm_posedflow_fact_RDW_s1{0,1}` (s10 is the RSGM row of the paper), pairs
`pairs/rsgm_posedflow_fact_RDW_s1{0,1}` (section 20). Completion on V4 (250 poses each of HumanEva, HDM05, SFU and
MoSh, 1000 poses, K = 10): inpainting at t14 and t91r5 (the points of s10's V4 front that rule B uses) and D-Flow at
t53 of `rsgm_dflow_mean_apd_rdw_b0`. Motion denoising: the best trials of `rsgm_rdw_weights_{40,100}mm` unchanged,
200 validation chunks, all four models computed fresh. Mesh recovery: 3DPW validation, 330 images, seeds 0-2, SDS
trial 35 and the tuned D-Flow of s10. Generation was not run again (section 22). Rules, written before the runs (pairs
minus the control of the same seed, both seeds must agree): inpainting S (rule B) lower by more than 0.5 mm at t14 and
not higher by more than 0.25 mm at t91r5; D-Flow mean lower by more than 1.0 mm with the APD not lower by more than
0.2 cm; denoising lower by 0.3 mm MPJPE or 0.5 mm MPVPE at a noise level; mesh recovery lower by 1.0 mm PA-MPJPE in
SDS or D-Flow. workstation1, 2026-12-20.

**Results** (validation; pairs − control of the same seed, 95% bootstrap over poses, chunks or images):

| protocol | rule | s10 | s11 |
|---|---|---|---|
| inpainting t14, ΔS (mm) | < −0.5 | +0.47 | +0.05 |
| inpainting t91r5, ΔS (mm) | ≤ +0.25 | +0.27 | −0.02 |
| D-Flow t53, Δ mean MPVPE (mm) | < −1.0 | −0.48 [−1.00, +0.10] | −0.25 [−0.81, +0.30] |
| D-Flow t53, Δ best of 10 (mm) | | +0.06 [−0.62, +0.72] | −0.77 [−1.40, −0.12] |
| denoising 40 mm, Δ MPJPE / MPVPE (mm) | < −0.3 / −0.5 | +0.01 / −0.07 | +0.00 / −0.11 |
| denoising 100 mm, Δ MPJPE / MPVPE (mm) | < −0.3 / −0.5 | −0.01 / −0.07 | +0.03 / +0.01 |
| mesh recovery SDS, Δ PA-MPJPE (mm) | < −1.0 | +0.13 [−0.13, +0.44] | −0.32 [−0.63, −0.02] |
| mesh recovery D-Flow, Δ PA-MPJPE (mm) | < −1.0 | +0.73 [−1.16, +2.56] | +0.29 [−1.62, +2.17] |

Absolute values (V4 MPVPE mean / best of 10 / APD): inpainting t14 control 85.25 / 50.21 / 5.44 and 85.11 / 49.84 /
5.48, pairs 85.46 / 50.95 / 5.45 and 84.79 / 50.24 / 5.41; D-Flow t53 control 92.35 / 57.27 / 5.09 and 91.95 /
57.72 / 5.03, pairs 91.88 / 57.33 / 5.10 and 91.70 / 56.96 / 5.09 (s10 and s11). The APD does not move (at most
0.08 cm). The whole output: [2026-11-14_score_network_architectures_pairs_v4.txt](2026-11-14_score_network_architectures_pairs_v4.txt).

No protocol passes its rule in either seed. The closest is D-Flow: the mean is lower in both seeds by 0.25-0.48 mm,
half the threshold, with intervals that touch zero. In inpainting the two seeds disagree in sign. With the pairs the
network is about 2.4 times slower in completion (13.6 against 5.6 minutes per occlusion of D-Flow on 1000 poses).

**Conclusion.** The closure of sections 20 and 22 holds on V4 and at the current settings: the pairs are not worth
their input. V4 does not separate effects of about 1 mm (2026-12-16), so a gain of the size of D-Flow's 0.25-0.5 mm is
"not separable", not "absent"; it would not pay for the slower network.

**What it does not show.** Settings tuned for the pairs (all points are those of the models without them); beta 3.3;
generation; the test (not touched).

## Conclusions

1. Residual connections or LayerNorm are what a score network on SO(3) needs for score distillation at small noise:
   they stop the drift of the second phase. The time conditioning is not the reason.
2. The slow first phase, and with it 15-20 mm of the gap to DPoser in the hybrid, is not a matter of the network, its
   capacity, the training budget, the amount of data or the representation of its input (section 9: z-scored tangent
   coordinates as DPoser's do not move it). It is the noise: with a Brownian time per joint proportional to its
   squared spread (section 10) the first phase moves halfway to DPoser, and with LayerNorm the hybrid comes within
   2-8 mm of DPoser on the legs and beats it on the arms. The rest of the first phase (about 1.3 deg) may be the
   isotropy within a joint, score against noise prediction, or the hybrid's schedule, which is DPoser's. The
   isotropy within a joint is a part of it (section 15): per-axis noise takes 0.5 deg of it and brings the hybrid
   below DPoser's on average; about 0.6 deg remain. The reverse test (section 16) shows the noise acts the same way
   in DPoser (1.1 deg for the scale per joint, 0.5 deg for the shape within a joint) and that the remainder is not
   the noise: at equal noise geometry RSGM stays 0.8-0.9 deg behind on the left leg, and in the hybrid only there
   (3.6-5.0 mm), while on the mean of four occlusions it is level or better. What is left is in the model: the
   network, its input, score against noise prediction, or several of the factors that sections 6-9 ruled out one at
   a time. Most of it is the network (section 17): with the per-axis noise, a wide residual network (14.5M) takes
   half of the remaining 0.6 deg (11.57 to 11.21-11.24, two seeds and c10 agree) and is level with DPoser at the
   end of SDS; about 0.3 deg remain against DPoser on c10. The network did not matter with the isotropic noise
   (section 7); with the noise right, it does. Richer inputs do not take the rest (section 18): harmonics of SO(3)
   and their pair products make the score more confident, not more accurate; the relations of the joints as plain
   rotations (l = 1) take 0.24 deg of the first phase and keep the spread (one seed), through the pairs of left and
   right and of siblings, not the chains to the root. A graph network over the same relations (section 19) does not
   do it: worse in completion and generation, although it has the best denoising loss. All of it is in the hybrid;
   in RSGM's own SDS with DPoser's settings the per-joint and per-axis noise are worse than the isotropic noise
   (section 18; tuned, the per-axis noise is better there, and still 6.9 mm behind DPoser on the test, section 26).
3. In D-Flow the network does not matter either (512x4 MLP = dposer_like).
4. Next: completion with the whole reverse process of RSGM (inpainting on SO(3)), where the hidden joints are pulled
   at large noise, which training covers, instead of extrapolating the score at small noise. Per-joint noise was
   tried there and does not help (sections 10, 13).
5. Of the five components of the factorial (section 13), width and residual help both completion and generation,
   per-joint noise helps only score distillation and costs a little in generation (FID_val +0.008 with a fine
   sampler; the large penalty first seen was the coarse sampler), and residual with LayerNorm is worse than either.
   No network is the best for inpainting, the hybrid and generation together. No combination beats `abl_norm` by
   the rule fixed before, but the rule does not separate the five best cells; the open candidates are `fact_RDW`
   (and its width 2048) and `fact_RADW`, to be compared with `fact_N` at equal APD by an inpainting study.
6. The relations of the joints as plain rotations (`local+pairs`) do not help the completion protocol of `fact_RDW` at
   the settings of its fronts (section 20, two seeds, 0 of 3 methods at either beta): the pairs are closed for the
   protocol, their gain of section 18 was in the phase diagnostics of another network.
7. The line of richer inputs (sections 18-20) is closed: the train/validation gap says generalization rather than the
   input is the limit (section 21, with the take-aways of the line). Reopen only with a new reason to expect a
   different result, such as a change of the data or of the noise that closes the gap. The pairs are neutral in
   generation and denoising too (section 22), so this line closes on completion, generation and denoising. Checked
   again on V4 and in mesh recovery (section 28): the closure holds.
8. Depth does not help (section 23): at 5 blocks (11 layers, 2.7-10.7M parameters) the findings of the factorial
   hold (dropout helps, per-joint noise trades the hybrid for inpainting, LayerNorm costs about 2 mm), the gain of
   width in the inpainting mean disappears, and no cell beats `fact_RDW` at 2 blocks. Without residual the deeper
   network does not train in 30k steps. In motion denoising at 40 mm all isotropic networks are within 0.2 mm.
   `fact_RDW` (2 blocks, width 1024, 4.4M) stays the network.
9. Neither the input nor a richer time in every layer helps `fact_RDW` (sections 24, 25). A time embedding must cover
   the range of the samplers (down to t = 2e-4), not only the training range (from t = 0.002): Heun on the EDM grid
   and inpainting evaluate the network below it. Held at the training minimum there, the fitted embedding works and
   is 1.5 mm worse in inpainting (section 25.1): the time conditioning of `fact_RDW` stays t at the input.
10. RSGM's own SDS on SO(3) is the hybrid once its settings follow the noise scale of the model (section 26): the
    chart and the weights are not the problem. With the per-axis noise it is on par with DPoser c10 on validation and
    6.9 mm behind DPoser's front on the test; the per-axis noise gains about 3 mm within own SDS (test) and at most
    0.4 mm in a union with the RSGM fronts that lead (inpainting, D-Flow). Own SDS stays the weakest procedure for RSGM.

## What it does not show

- The time probes (sections 25, 25.1): one seed each. The clamp of section 25.1 holds the network at the level of
  t = 0.002 for the last 8 of 51 Heun steps and for the small-t end of inpainting; part of the +1.5 mm may be the clamp
  rather than the frequencies. For the fitted embedding to have passed, the clamp would have had to cost more than
  2.5 mm, which nothing suggests.
- Own SDS with the per-axis noise (section 26): one training seed of `fact_NA_x`; the test front of DPoser pools the
  c10 and full networks, and only 3 of its points are c10, so RSGM c10 against DPoser c10 on the test is not read;
  the shift of own SDS from validation to test is not explained (selection on a noisy objective or the start from
  noise, neither checked).

- The depth check (section 23): one seed per cell, so effects below about 1 mm in the inpainting mean are not
  resolved; inpainting at the one fixed point of section 13, so cells of different spread are compared at different
  APD (LayerNorm widens the hypotheses); one depth (5 blocks) and one budget (30k x 4096, lr 2e-3); the lr rule was
  narrowed after the first round, and only DW was rerun. Denoising uses the SDS settings of RSGM 512x4 for every
  network, so it compares the networks at one untuned point, and the cells with per-joint noise not at all; the
  failure of RDW at 5 blocks at 100 mm is one run. Validation only; no test.

- The pairs in generation and denoising (section 22): the SDS settings are those of another RSGM, and the same for all
  models; two seeds; validation only; the thresholds were set by the spread of two seeds of one model, so effects of
  0.1 deg in the harness are not resolved. The by-product on beta 3.3 is not a test of the weighting.

- The pairs on `fact_RDW` (section 20): the settings were chosen for models without pairs, so it means that pairs do not
  help at these settings, not that they cannot; a model with pairs may have its optimum elsewhere, and the transfer was
  checked only between beta 0 and 3.3, not for a change of inputs. The control of seed 10 is favoured by the selection
  of the points on the same poses. Two seeds give the direction, not a variance. Eight points per model, two of them
  per method for inpainting and D-Flow; the correction for the APD is post hoc and uses the slope between settings,
  not a curve at fixed settings. One network, isotropic noise, c10, 30k steps; validation only.

- The graph networks (section 19): one seed each, one size (256 channels, 3 layers), one budget, the per-axis noise
  only; no tuning of the time input, of the depth or of the learning rate for a graph; whether the gap is the
  generalization away from the training pairs is not checked.

- The harmonics (section 18): one seed per input; the one-body harmonics on c10 and on the full data disagree, and
  no second seed was trained. Only the network of section 17 and its budget; no graph network with shared weights.
  The quick protocol has 200 poses (about 1.4 mm of paired noise) and DPoser's default settings, which are not tuned
  for RSGM, so it compares the models under one untuned procedure, not their best. The control with l = 1 is one seed
  and met its rule by 0.04 deg. Its split into the chains to the root and the pairs rests on one run of
  `local+global`, 0.03 deg from `local`, within the noise of seeds; which of the 11 pairs matter is not known.

- The wide network (section 17): width, depth, residual and dropout changed together, so which of them does it is not
  known; one budget (30k x 4096), so whether the full data help with a longer training is not known either; one seed
  on c10. Only the phase diagnostics and the hybrid, no completion protocol and no comparison with DPoser at equal
  APD, although its hypotheses are narrower (APD 4.2 against 5.3 cm). The rule's first criterion was met by 0.06 deg
  on the first run; the two later runs are at the same place.

- The reverse test (section 16): one seed per DPoser variant; by the rule written before, `joint` is open (middle
  band) and its second seed was dropped after seeing the result. The noise is made isotropic in DPoser's flat
  axis-angle chart of each joint, not with a heat kernel on SO(3) as RSGM's. The DPoser runs are on the full data
  with the paper's budget, the RSGM cells on c10 with 30k x 4096, so the remainder of 0.8-0.9 deg mixes the model
  with data and budget (which section 7 found not to close the gap on their own). Only the phase diagnostics and the
  hybrid, no completion protocol.

- Per-axis noise (section 15): only the phase diagnostics and the hybrid (DPoser's procedure), no completion protocol
  of RSGM itself (no inpainting with per-axis noise yet; D-Flow and generation would use an approximate sampler); the
  kernel is the wrapped normal, not a heat kernel, and has no likelihood; the axes are those of each joint at its mean,
  not of the current pose; one seed for alpha 0.5 and 1.5; alpha = 0 uses IGSO(3) at small noise, not the wrapped
  normal of the others; the hybrid's DPoser is the full-data one, while the RSGM cells are c10. The diagnostics count
  one evaluation per model with common random numbers, without an interval of the evaluation itself.

- The factorial (section 13): one seed per cell (the noise estimated from the 4- and 5-way interactions; two cells
  have a second seed); inpainting at one fixed point, chosen on `abl_norm`, so the comparison of the mean is not at
  equal APD and favours that cell; the hybrid is DPoser's schedule, matched to per-joint noise; no D-Flow; c10 and
  30k steps only; the sampler check covers two cells.

- One training seed per network; the noise between seeds is estimated only from near-identical runs (1-2 mm) and
  from `res_norm` (up to 9 mm). A 2^4 factorial study with 3 seeds was planned and dropped as polishing a secondary
  question.
- The hybrid is DPoser's optimization; SDS settings were not tuned for the new networks.
- D-Flow on validation: two rows only. Planned and not finished: `dflow_valid.py 1000 arch --ode heun-edm50` (the
  networks of section 6, the seeds of 512x4 and PoseD-Flow), then the test of the best network by the rule fixed
  before it: the lowest validation mean among the networks not worse than 512x4 in best of 10 by more than 1 mm, and
  only if its gain exceeds the spread of the three 512x4 seeds.
- The likelihood weighting with the new networks.
- The z input (section 9): one seed per run, the z input alone (without the matrices) not tried, and the noise of the
  hybrid stays isotropic in the angle, so the network gets the joints' scale only at the input.
- Noise levels of training (section 14): one seed per variant, one network (`abl_residual`), no per-joint noise;
  the SDS settings of denoising and the inpainting point were tuned for other models, not for each variant.
- Per-joint noise (section 10): two seeds for `abl_aniso` only, one for the residual and LayerNorm variants; one scale
  per joint (the noise is isotropic within a joint, IGSO(3) has no anisotropic heat kernel in closed form); only the
  hybrid, not the completion protocols; the mean at equal APD not compared; the noise of the hybrid is matched to the
  model's, so the hybrid of an aniso model also uses DPoser-like noise per joint.

## Where things are

- Own SDS with the per-axis noise (section 26): the gate by
  `explore/evaluation/completion_diagnostics/own_sds_gate.py` (output `~/data/experiments/factorial/own_sds_gate_s10.txt`);
  the study `~/data/experiments/completion/optuna/rsgm_sds_mean_apd_na_x.db`
  (`config/completion_tuning/rsgm_sds_mean_apd_na_x.yaml`); its test points in `config/completion_test_points.yaml`
  (front "NA_x dposer"), test rows `NA_x factorial/rsgm_posedflow_fact_NA_x_s10, rsgm_sds_mean_apd_na_x t<trial>` in
  `~/data/experiments/completion/cache/` (log `test_na_x.log` on workstation1); all tables by
  `explore/evaluation/completion_diagnostics/own_sds_na_x_fronts.py`.

- The depth check (section 23): branch `experimental/factorial-depth`; configs `fact_d5_<cell>` and `fact_d5_DW_lr0001`
  in `scripts/train_rsgm_posedflow.py`; runs `~/data/experiments/factorial_depth/rsgm_posedflow_fact_d5_*_s10` (the
  first 11 on workstation1, the next 7 trained on workstation2; weights of the 6 LayerNorm cells also on workstation1
  and the Mac; on the Mac otherwise only `history.json`); responses `~/data/experiments/factorial_depth/responses.jsonl`
  (first round) and `responses_round2.jsonl` (second), logs `run.log` and `run2.log` there, made by
  `scripts/evaluate_factorial.py`; denoising cache `~/data/experiments/denoising/cache_factorial` (49 networks, logs
  `factorial_ws1.log` and `factorial_ws1b.log` next to it), made by
  `scripts/evaluate_denoising.py --split valid --match "RSGM fact"`; all numbers by
  `explore/evaluation/factorial_depth/results.py`, its output
  [2026-11-14_score_network_architectures_depth.txt](2026-11-14_score_network_architectures_depth.txt).

- Per-axis noise and the alpha family (section 15): runs `~/data/experiments/factorial/rsgm_posedflow_fact_NA_x{,_a05,_a15}_s10`,
  `rsgm_posedflow_fact_NA_x_s11`, `rsgm_posedflow_fact_NA_s11` (on the Mac; seed 10 also on workstation2, the alpha
  runs on workstation1); the joint covariances as `z_cov` in `~/data/experiments/factorial/rsgm_z_statistics.json`
  (`explore/evaluation/joint_covariance_spectrum.py` prints their spectrum); the diagnostic outputs
  `~/data/experiments/factorial/{trajectory,hybrid}_*.txt`, their lines in
  [2026-11-14_score_network_architectures_peraxis.txt](2026-11-14_score_network_architectures_peraxis.txt).

- The reverse test (section 16): runs `~/data/experiments/full/dposer_posedflow_{joint,iso}_s10` (trained on
  workstation2, copied to the Mac), the control `~/data/experiments/full/dposer_posedflow_s10`; the diagnostic outputs
  `~/data/experiments/full/{trajectory,hybrid}_dposer{,_joint,_iso}_s10.txt`, their lines in
  [2026-11-14_score_network_architectures_reverse.txt](2026-11-14_score_network_architectures_reverse.txt); training by
  `scripts/train_dposer_posedflow.py --config joint` / `iso`; `trajectory.py` and `hybrid.py` take the DPoser run
  from `DP_RUN`.

- The wide network (section 17): runs `~/data/experiments/full/rsgm_posedflow_wide_RAD_x_s1{0,1}` (full data) and
  `~/data/experiments/factorial/rsgm_posedflow_wide_RAD_x_s10` (c10), trained on workstation2 and copied to the
  Mac; the z statistics of the full data in `~/data/experiments/full/rsgm_z_statistics.json` on workstation2; the
  diagnostic outputs `~/data/experiments/full/{trajectory,hybrid}_wide_RAD_x_s1{0,1}.txt` and
  `~/data/experiments/factorial/{trajectory,hybrid}_wide_RAD_x_c10_s10.txt`, their lines in
  [2026-11-14_score_network_architectures_wide.txt](2026-11-14_score_network_architectures_wide.txt); training by
  `scripts/train_rsgm_posedflow.py --config wide_RAD_x`.

- The harmonics (section 18): branch `experimental/wigner-inputs`; runs
  `~/data/experiments/full/rsgm_posedflow_wide_RAD_x_{wigner,wigner_pairs,pairs_l1}_s10` and
  `~/data/experiments/factorial/rsgm_posedflow_wide_RAD_x_wigner_s10` (trained on workstation2, copied to the Mac);
  the diagnostic outputs `{trajectory,hybrid}_wide_RAD_x_{wigner,wigner_pairs,pairs_l1}_s10.txt` next to them; the
  quick protocol rows in `~/data/experiments/completion/cache/valid_first200` (`results.jsonl`); all lines in
  [2026-11-14_score_network_architectures_wigner.txt](2026-11-14_score_network_architectures_wigner.txt); training by
  `scripts/train_rsgm_posedflow.py --config wide_RAD_x_wigner` / `wide_RAD_x_wigner_pairs` / `wide_RAD_x_pairs_l1`;
  `local+global` in `~/data/experiments/full_global` (run `rsgm_posedflow_wide_RAD_x_s10`, its outputs
  `{trajectory,hybrid}_wide_RAD_x_global_s10.txt` there), trained by `--config wide_RAD_x` with
  `model.args.inputs=local+global`.

- The pairs on `fact_RDW` (section 20): branch `experimental/pairs-weighting` (commit `ffefbee`); runs
  `~/data/experiments/pairs/rsgm_posedflow_{fact_RDW,rdw_b3.3}_s1{0,1}` (pairs, on the Mac and workstation2),
  `~/data/experiments/pairs_control/rsgm_posedflow_rdw_b3.3_s11` (control, on the Mac and workstation2),
  controls `~/data/experiments/factorial/rsgm_posedflow_fact_RDW_s1{0,1}` (s11 on workstation2) and
  `~/data/experiments/data_weighting/rsgm_posedflow_rdw_b3.3_s10`; plan `~/data/experiments/pairs_gate/PLAN.md`; studies
  `~/data/experiments/pairs_gate/optuna` (21 databases, 51 trials, complete), logs `chain_b0.log` and `chain_b3p3.log`
  next to them; the fronts of the settings `~/data/experiments/completion/optuna/rsgm_{inpaint,sds,dflow}_mean_apd_rdw_{b0,b3p3}.db`;
  configs by `explore/evaluation/pairs_gate/make_configs.py`, all numbers by `explore/evaluation/pairs_gate/compare.py`
  (its output: [2026-11-14_score_network_architectures_pairs_weighting.txt](2026-11-14_score_network_architectures_pairs_weighting.txt));
  each study by
  `scripts/tune_completion.py <yaml> --study-dir ~/data/experiments/pairs_gate/optuna`.

- The pairs in generation and denoising (section 22): `~/data/experiments/pairs_extra/` (`PLAN.md`,
  `harness_{b0,b3p3}.jsonl`, `denoising_{b0,b3p3}/`, `chain.log`; run on workstation2 GPU 0, copied to the Mac); the rule
  by `explore/evaluation/pairs_gate/compare_extra.py`, its output
  [2026-11-14_score_network_architectures_pairs_extra.txt](2026-11-14_score_network_architectures_pairs_extra.txt).

- The pairs on V4 (section 28): branch `experimental/pairs-v4`; completion by
  `explore/evaluation/pairs_v4/pairs_v4.py run` (cache `~/data/experiments/completion/cache/valid/pairs_recheck_*`,
  s10's inpainting rows `s10_V4_t14` and `s10_V4_t91r5` of the noise-expert grid), denoising by
  `explore/evaluation/denoising_weights/pairs.py` on `experimental/riemannian-sds-denoise`
  (`~/data/experiments/denoising/pairs_recheck/`), mesh recovery by `scripts/evaluate_hmr.py` on `feature/hmr`
  (`~/data/experiments/hmr/valid3dpw/v3_pairs_{sds,dflow}_*.json`); log `~/data/experiments/pairs_recheck.log`;
  all tables by `explore/evaluation/pairs_v4/pairs_v4.py summary`, its output
  [2026-11-14_score_network_architectures_pairs_v4.txt](2026-11-14_score_network_architectures_pairs_v4.txt).

- The train/validation gap (section 21): `explore/evaluation/train_valid_gap.py`, its output
  [2026-11-14_score_network_architectures_gap.txt](2026-11-14_score_network_architectures_gap.txt).

- The graph networks (section 19): runs `~/data/experiments/full/rsgm_posedflow_mace{,_g}_x_s10` (trained on
  workstation2, copied to the Mac); the panel rows of all candidates in `~/data/experiments/candidate_panel.jsonl`
  (`explore/evaluation/candidate_panel.py`); the loss by noise level by `explore/evaluation/loss_by_noise_level.py`;
  all lines in [2026-11-14_score_network_architectures_graph.txt](2026-11-14_score_network_architectures_graph.txt);
  training by `scripts/train_rsgm_posedflow.py --config mace_x` / `mace_g_x`.

- The factorial of section 13: runs in `~/data/experiments/factorial/rsgm_posedflow_fact_*_s1[01]` (on the Mac, on
  workstation1 and workstation2), the responses of the second evaluation in
  `~/data/experiments/factorial/responses.jsonl` (152 rows; the first evaluation was overwritten), the effects in
  [2026-11-14_score_network_architectures_factorial.txt](2026-11-14_score_network_architectures_factorial.txt), the
  sampler check by `explore/evaluation/factorial_sampler_check.py`.

- Runs: `~/data/experiments/rsgm_posedflow_{abl_*,deep,deep_nores,res_norm,res_norm_z,timeres,timeres_small}_s10`,
  `~/data/experiments/full/rsgm_posedflow_dposer_like_z_s10`; the GPU-noise runs of section 10 in
  `~/data/experiments/igso_speed/rsgm_posedflow_{abl_aniso_s11,abl_residual_aniso_s10,abl_norm_aniso_s10}` (their z
  statistics in `~/data/experiments/igso_speed/rsgm_z_statistics.json`),
  `~/data/experiments/full/rsgm_posedflow_dposer_like_s10` (on the Mac and on workstation1).
- z statistics of section 9: `~/data/experiments/rsgm_z_statistics.json` on workstation1 (also in `model.json` of
  each z run).
- `dposer_like_aniso` of section 10: `~/data/experiments/full/rsgm_posedflow_dposer_like_aniso_s10` (DataLoader) and
  `~/data/experiments/full_device/rsgm_posedflow_dposer_like_aniso_s10` (data on device); their D-Flow rows in
  `~/data/experiments/completion/dflow_valid_aniso.jsonl`.
- Throughput rows of section 12: `~/data/experiments/throughput_worstation.jsonl` on workstation1
  (`scripts/benchmark_training_throughput.py`); the CPU-path runs of section 11 in `~/data/experiments/cpu_noise/`.
- The output lines behind the tables of sections 6-10: [2026-11-14_score_network_architectures_eval.txt](2026-11-14_score_network_architectures_eval.txt).
- Section 27: runs `~/data/experiments/factorial_wide/rsgm_posedflow_fact_b3_{RD,RW,RDW,RNW,RNDW}_s10` (workstation2
  only), screening `factorial_wide/{responses,responses_mlp1536}.jsonl`, logs `factorial_wide/{run,stage2}.log`; test
  cache `~/data/experiments/completion/cache/fact_b3_RD_s10`, validation of 3000 poses
  `~/data/experiments/completion/valid3000/valid/` (log `completion/valid3000.log`); numbers and figure by
  `explore/evaluation/factorial_wide/results.py`.
- Scripts (from the root of the repository): `explore/evaluation/completion_diagnostics/eval_runs.sh` (valid loss,
  hybrid, trajectory for a list of runs), `hybrid.py`, `trajectory.py`, `loglik_valid.py`, `dflow_valid.py`; training configs in
  `scripts/train_rsgm_posedflow.py`.
- D-Flow rows: `~/data/experiments/completion/dflow_valid_arch_ws2.jsonl` and the log
  `~/data/experiments/dflow_valid_ws2.log` on workstation2.
