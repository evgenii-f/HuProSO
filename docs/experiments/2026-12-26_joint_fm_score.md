# Does learning a score alongside velocity improve flow matching on SO(3)¹⁹?

## Summary

- On c10 validation, endpoint NLL fell from 0.561 nats/axis with the
  Jacobian to −0.236 with a diagonal head and −0.352 with rank four.
  Hybrid and rank-four HMR raised one-fit PA-MPJPE by 2.20 and 5.15 mm
  relative to the Jacobian. Rank four reduced motion MPJPE relative to
  the diagonal head but raised MPVPE by 2.11 and 2.82 mm relative to the
  Jacobian at 40 and 100 mm noise. Keep the Jacobian for both tasks.
- On 30 validation motion chunks, adding the score to the Joint velocity
  endpoint raised MPJPE by 0.096 mm at 40 mm noise and 0.101 mm at 100 mm.
  On 66 3DPW validation images it raised HMR PA-MPJPE by 0.87 mm per fit
  and 1.20 mm for the Karcher mean. Omit this correction in both procedures.
- On 200 validation poses, Joint SMC with λ(t) = 3t² had the lowest mean
  MPVPE among five schedules (99.35 mm at 64 calls vs 104.12 mm at 510
  calls for Joint D-Flow). D-Flow led for best of 10 by 10.99 mm and had
  higher APD (6.75 vs 4.45 cm).
- On 200 validation poses, three score steps after Joint D-Flow reduced mean
  completion MPVPE by 2.18 mm, with 0.49 cm lower APD and 0.42 mm worse
  best of 10. Simple contraction accounted for most of the mean gain.
- At 1536 × 6 and initial LR 0.001, the auxiliary score loss helped early generation.
  At 20 calls Joint ODE led SFM by 0.00478 FID at 10,000 updates. At the final 30,000
  updates Joint ODE had higher FID (0.03379 vs 0.03296) and lower W (14.46° vs 14.65°).
  The final pair missed the predefined FID threshold.
  At 10 calls, final Joint ODE beat paired SFM at both 10 and 20 calls on FID
  and W in all three sampling repeats. This comparison is exploratory.
  Using the score in a forward SDE at 20 calls lowered final FID to 0.03099
  and raised W to 15.63°. The historical RSGM ODE reached 0.03110 and 14.67°.
- At initial LR 0.002 Joint collapsed after a loss spike in updates 14,001–15,000.
  Training from scratch on CUDA at 0.001 finished with both heads responsive.
  Both full runs used training seed 10.
- In the 512 × 3 pilot, adding the score loss improved generation from the velocity alone
  in all three paired runs. At 20 network calls FID fell from 0.54175 to 0.46153 and W fell
  from 25.67° to 24.45° per joint.
  Using the score at inference in a forward SDE further reduced FID to 0.30560. The pilot
  RSGM reverse SDE reached 0.18595 at the same cost in network calls.

## Path and targets

The isotropic RSGM probability flow is −β(t) times the score divided by two. A second
regression target derived by that identity would be redundant. Instead, draw a Haar source
and a training destination and let G(t) be their shortest geodesic with constant body
velocity u. Flow time increases from the source at 0 to the destination at 1.

At an interior time draw E independently per joint from IGSO(3) with Brownian time
s = σ², where σ(t) = 1.2 t (1 − t) peaks at 0.30 rad. Set X = G(t) E. The two targets
per joint in the body frame of X are

- q = σ ∇ log K_s(E), the scaled score of the heat kernel relative to Haar measure
- v = Eᵀu − σ′q, the velocity of the translated heat kernel

The first velocity term transports the moving center into the frame of X. The heat equation
gives the second term because −s′/2 = −σσ′. Regressing both by squared error gives their
conditional expectations given X and t. We use equal weights. A finite-difference test
checks the conditional score and the continuity equation at increasing, peak and decreasing noise.

Stochastic FM (SFM) learns v alone. Joint adds a linear readout for q on the same trunk.
Joint ODE uses only the velocity. Joint SDE uses drift v + q with Brownian variance rate
2σ, so the score correction cancels the added diffusion in the marginal equation for exact
fields. At t = 0 the correction and diffusion are zero. The two outputs take one network call.

## Validation protocol

Use PoseDFlow c10 with 1,861,105 training poses and 8,601 validation poses. Each network
takes 19 flattened rotation matrices and a scalar time. Within each SFM and Joint pair the
initial trunk and velocity head, minibatches, times, endpoints and heat noise match.
The flow times are uniform on [0.002, 0.998]. RSGM uses its own data-to-noise time in
[0.002, 1], linear β from 0.001 to 7.5 and its std-scaled target. No Gaussian residual is used.

The primary comparison uses **Joint ODE minus SFM ODE at 20 calls**. Advance the pilot if
mean validation FID falls by more than 0.0025 with W at most 0.10° worse. The other call
budgets and SDE rows are diagnostic. Use the final weights specified for each phase.

Generation uses uniform time steps and geodesic Euler or Euler–Maruyama updates, one network
call per step. All flows start from the same Haar poses. RSGM runs backwards from 1 to
0.0002. Within a repeat, both SDEs reset the same noise seed. Each row and budget uses
three repeats of 5,000 samples. FID compares the 22 SMPL joint positions to validation
statistics. FID and APD average 30 sets of 500 samples. W averages six optimal assignments
between 2,000 generated and 2,000 validation poses, with mean geodesic cost over 19 joints.
Lower FID and W are better. APD measures spread.

For motion denoising we use the same 20 validation sequences of 60 frames from HDM05, SFU
and MoSh, with 100 mm Gaussian noise per joint coordinate. D-Flow optimizes the initial
rotations through the ODE, using 10 Euler steps, 100 Riemannian Adam updates at 0.25,
temporal weight 0.1 and running weight 1e-5. Initialization mixes the inverse ODE of the
rest pose with Haar noise at guess weight 0.75. MPJPE averages 22 SMPL-X joint errors
over all frames and three repeats. This is a reduced validation protocol. The SDE rows
reuse the same trained weights and have no separate D-Flow measurement.

## 2026-12-26 pilot

Three training seeds (2512–2514), 2,000 updates with replacement at batch 512. The SiLU
MLPs have 3 layers of 512 units, 643,129 parameters for a single head and 672,370 for Joint.
AdamW uses weight decay 1e-5 and cosine decay from 0.002 to 0.0001. The pilot uses final
live weights. Each training seed has one sampling repeat. The PoseRFM control uses the
geodesic without added heat noise.

Generation cells give **FID in m² / APD in cm / W in degrees per joint**. The last column gives
motion denoising MPJPE in mm.

| Model and sampler | 10 calls | 20 calls | 50 calls | 100 calls | MPJPE |
|---|---|---|---|---|---:|
| SFM ODE | 0.66093 / 26.73 / 27.07 | 0.54175 / 25.49 / 25.67 | 0.47460 / 24.75 / 24.88 | 0.45303 / 24.50 / 24.62 | 63.12 |
| Joint ODE | 0.57822 / 25.72 / 25.83 | 0.46153 / 24.41 / 24.45 | 0.39835 / 23.66 / 23.69 | 0.37848 / 23.42 / 23.45 | 61.52 |
| Joint SDE | 0.52512 / 26.28 / 27.53 | 0.30560 / 22.65 / 23.12 | 0.22236 / 20.70 / 21.11 | 0.19982 / 20.20 / 20.60 | — |
| PoseRFM ODE | 0.52755 / 25.41 / 25.82 | 0.42882 / 24.33 / 24.66 | 0.37422 / 23.69 / 24.00 | 0.35687 / 23.48 / 23.78 | 54.72 |
| RSGM ODE | 0.79025 / 28.01 / 28.42 | 0.57415 / 25.70 / 25.64 | 0.46288 / 24.38 / 24.22 | 0.42909 / 23.95 / 23.78 | 53.84 |
| RSGM SDE | 0.69085 / 29.14 / 32.40 | 0.18595 / 20.25 / 21.27 | 0.09629 / 16.41 / 17.56 | 0.08912 / 15.61 / 16.91 | — |

At 20 calls the three Joint ODE minus SFM differences in FID are −0.07003, −0.09646
and −0.07417. W changes by −1.10°, −1.46° and −1.11°. Validation velocity MSE per coordinate
on their shared path drops from 0.92115 to 0.91845. Denoising improves by 1.60 mm on
average. Both geodesic PoseRFM and RSGM give lower MPJPE. At 10 calls Joint SDE has
the lowest mean FID while PoseRFM gives lower W. RSGM SDE leads on both metrics at
20, 50 and 100 calls.

## 2026-12-27 full budget

The paired models use 6 hidden layers of 1,536 units (12,157,497 parameters for SFM and
12,245,106 for Joint). The pair trained for 30,000 updates at seed 10,
shuffling each epoch with batch size 4,096 and short last batches. AdamW uses weight
decay 1e-5, learning rate 0.002 halved after step 21,000, gradient norm clipping at 1
separately per network and EMA decay 0.999 with the repository warmup. We compared the
final EMA with the historical 1536 × 6 RSGM at the same budget. The three repeats vary
sampling or D-Flow initialization only.

The first 5,000 steps ran on Mac MPS. CUDA resumed from step 5,000 with both models,
their EMA and AdamW states and the learning rate schedule. The saved history matches the
Mac prefix and every subsequent log entry. The final EMA matches the copy in the full
checkpoint exactly. We ran generation and motion validation on Mac MPS after copy-back.
The three sampling seeds are 2512–2514. The pilot used CPU for motion, so the random
initializations can differ between phases.

### Training stability

The errors below sum squared errors over 57 coordinates and average over the same
8,601 validation examples at each step, with noise seed 2526.

| Update | SFM velocity | Joint velocity | Joint scaled score |
|---:|---:|---:|---:|
| 5,000 | 46.28019 | 46.16603 | 48.59277 |
| 8,000 | 46.04551 | 45.92555 | 48.49432 |
| 10,000 | 45.97252 | 50.13362 | 49.90493 |
| 14,000 | 45.88471 | 45.85746 | 48.46611 |
| 15,000 | 45.87647 | 47.01258 | 48.68678 |
| 16,000 | 45.85191 | 127.87599 | 56.41651 |
| 20,000 | 45.85491 | 127.73878 | 56.40048 |
| 30,000 | 45.98980 | 127.73891 | 56.40046 |

Joint recovered from a first spike around step 10,000. In updates 14,001–15,000 its
mean training losses reached 5.75 × 10⁸ for velocity and 4.03 × 10⁸ for the scaled
score. SFM saw the same velocity targets and its mean training loss was 43.25.
The EMA still responded to inputs at step 15,000. By 16,000 the errors approached
those of predicting zero (127.73884 and 56.40022). Halving the learning rate after
21,000 did not restore the model.

On the fixed validation batch, the maximum range across inputs of any output coordinate
was zero in float32 for both Joint heads at the 20k, 25k and 30k EMAs and in the final
live weights. In the final EMA the largest input to the last SiLU was −43.13. The largest
absolute activation was 8.02 × 10⁻¹⁸ or less, leaving only the two output biases.
SFM still varied with the input. This identifies the failure mode. The log averages
training losses over 1,000 steps, so it cannot identify the triggering minibatch.

### Final EMA on validation

Each cell gives FID in m² / APD in cm / W in degrees per joint, averaged as in the
pilot. The last column is MPJPE in mm on the 20 validation sequences.

| Model and sampler | 10 calls | 20 calls | 50 calls | 100 calls | MPJPE |
|---|---|---|---|---|---:|
| SFM ODE | 0.03234 / 15.50 / 14.88 | 0.03202 / 15.30 / 14.70 | 0.03215 / 15.36 / 14.76 | 0.03211 / 15.44 / 14.82 | 84.97 |
| Joint ODE | 4.60169 / 37.58 / 118.88 | 4.60169 / 37.58 / 118.88 | 4.60169 / 37.58 / 118.88 | 4.60169 / 37.58 / 118.88 | 32.49 |
| Joint SDE | 4.61271 / 37.57 / 118.92 | 4.58220 / 37.55 / 118.86 | 4.59808 / 37.56 / 118.84 | 4.59793 / 37.64 / 118.89 | — |
| RSGM ODE | 0.03218 / 15.74 / 14.88 | 0.03110 / 15.53 / 14.67 | 0.03115 / 15.59 / 14.75 | 0.03124 / 15.67 / 14.82 | 92.82 |
| RSGM SDE | 0.53881 / 28.49 / 31.73 | 0.08580 / 20.14 / 19.99 | 0.02967 / 15.99 / 15.36 | 0.03382 / 15.10 / 14.61 | — |

Joint ODE leaves the initial Haar samples almost unchanged. Adding diffusion also fails
to produce plausible poses. At 20 calls the SFM and historical RSGM ODEs differ by
0.00092 FID and about 0.03° in W.

The low denoising error of the collapsed model warranted a post-hoc check. With exactly
zero velocity, D-Flow directly optimizes the rotations under the same observation,
temporal and running losses. With the same sequences and initialization seeds this gives
**32.47 mm** against **32.49 mm** for Joint. This short optimization can work
with an identity map, so the Joint MPJPE alone provides no evidence of a useful learned prior.

### Earlier EMAs at 20 calls

Post-hoc diagnostics on validation, in the same units and using the same random draws.
The endpoint for the comparison remains step 30,000.

| Update | SFM ODE | Joint ODE | Joint SDE |
|---:|---|---|---|
| 5,000 | 0.04414 / 17.41 / 16.56 | 0.04378 / 17.44 / 16.51 | 0.03667 / 17.13 / 16.60 |
| 10,000 | 0.03691 / 16.93 / 16.01 | 0.18318 / 21.89 / 22.24 | 0.18168 / 22.21 / 22.59 |
| 15,000 | 0.03344 / 16.54 / 15.66 | 0.04433 / 15.86 / 15.76 | 0.04450 / 15.85 / 16.02 |

At step 5,000 the auxiliary loss reduced mean ODE FID by 0.00036, below the pilot
threshold of 0.0025. Only one of the three sampling repeats improved. Using the score
in the SDE improved FID at that checkpoint at a small cost in W. At steps 10,000 and
15,000 both Joint samplers trailed SFM on FID and W.

## 2026-12-27 paired run at half the initial learning rate

We repeated the 1536 × 6 pair from scratch at seed 10 to assess the auxiliary
score loss after stable training. The starting AdamW rate was 0.001 for both
models and fell to 0.0005 after update 21,000. Batch size, targets, loss weights,
clipping, EMA, validation draws and budget stayed the same. All 30,000 updates
ran on workstation2 on an RTX 6000 Ada in 28.3 minutes. The log reports
`CUDA_VISIBLE_DEVICES=0`. The previous pair began on MPS, so comparing the two
runs cannot isolate the effect of the rate. The paired comparison within each
run uses the same device for both networks.

### Stability

We verified every batch seed and learning rate, checked the trace against the
training history and matched the final EMA to the checkpoint. Both Joint outputs
varied across the 8,601 validation inputs at every saved EMA. In updates
14,001–16,000 the largest single-batch losses were 44.14 for Joint velocity
and 48.77 for its scaled score. The largest Joint gradient norm in this interval
was 71.85 before clipping. Across the run, the median pre-clipping norms were
19.93 for SFM and 25.15 for Joint. Each model exceeded the clip threshold of
1 on 29,996 of 30,000 updates. The previous run lacks per-step gradient traces.

The validation velocity loss of the Joint EMA reached its lowest logged value
of 45.882 at update 21,000. It ended at 46.046, against 46.120 for SFM.
The primary comparison uses generation at the final EMA, as planned.

### Final EMA on validation

The table follows the same protocol with three sampling repeats (2512–2514),
5,000 samples each, and the same 8,601 reference poses. Cells give FID in m² /
APD in cm / W in degrees per joint. MPJPE uses the reduced D-Flow protocol
on 20 validation sequences with 100 mm noise.

| Model and sampler | 10 calls | 20 calls | 50 calls | 100 calls | MPJPE |
|---|---|---|---|---|---:|
| SFM ODE | 0.03378 / 15.59 / 14.86 | 0.03296 / 15.30 / 14.65 | 0.03322 / 15.29 / 14.68 | 0.03311 / 15.35 / 14.74 | 87.76 |
| Joint ODE | 0.03251 / 15.10 / 14.58 | 0.03379 / 14.96 / 14.46 | 0.03430 / 15.03 / 14.53 | 0.03411 / 15.11 / 14.61 | 84.73 |
| Joint SDE | 0.06983 / 19.28 / 18.94 | 0.03099 / 16.10 / 15.63 | 0.03462 / 14.98 / 14.57 | 0.03544 / 14.95 / 14.46 | — |
| RSGM ODE | 0.03218 / 15.74 / 14.88 | 0.03110 / 15.53 / 14.67 | 0.03115 / 15.59 / 14.75 | 0.03124 / 15.67 / 14.82 | 92.82 |
| RSGM SDE | 0.53881 / 28.49 / 31.73 | 0.08580 / 20.14 / 19.99 | 0.02967 / 15.99 / 15.36 | 0.03382 / 15.10 / 14.61 | — |

At 20 calls, Joint ODE minus SFM ODE changed FID by +0.00028, +0.00101 and
+0.00122 m² in the three sampling repeats. Mean W fell by 0.194° per joint and
APD fell by 0.34 cm. Joint SDE improved mean FID by 0.00280 m² relative to Joint
ODE at a cost of 1.17° in W. Relative to SFM, Joint SDE lowered FID by 0.00196 m²
and raised W by 0.98°. The historical RSGM ODE has nearly the same FID as Joint
SDE with lower W.

At 10 calls Joint ODE reduced mean FID by 0.00128 m² and W by 0.28° relative
to SFM with 10 calls. Across all three repeats, Joint ODE at 10 calls also
gave lower FID and W than SFM at 20 calls, with 0.20 cm lower mean APD.
This post-hoc comparison motivates a low-budget replication. Halving the
number of network calls does not establish a twofold runtime improvement.

On reduced denoising, Joint improved mean MPJPE over the paired SFM by
3.02 mm using unrounded results. The earlier SFM at LR 0.002 reached
84.97 mm, close to the new Joint at 84.73 mm. The zero-field control
above is a reason to treat this result cautiously.

### Generation during training at 20 calls

These earlier checkpoints are diagnostic. Each cell uses the same validation
poses, repeats and units as above. The last columns give Joint ODE minus SFM
ODE, computed before rounding.

| Update | SFM ODE | Joint ODE | Joint SDE | ΔFID | ΔW |
|---:|---|---|---|---:|---:|
| 5,000 | 0.05792 / 17.83 / 16.79 | 0.04467 / 17.36 / 16.58 | 0.03549 / 16.77 / 16.42 | -0.01325 | -0.212° |
| 10,000 | 0.03800 / 16.57 / 15.75 | 0.03323 / 16.10 / 15.48 | 0.03307 / 16.53 / 16.07 | -0.00478 | -0.275° |
| 15,000 | 0.03413 / 16.07 / 15.29 | 0.03275 / 15.63 / 15.06 | 0.03235 / 16.35 / 15.87 | -0.00139 | -0.226° |
| 20,000 | 0.03182 / 15.70 / 15.01 | 0.03227 / 15.32 / 14.81 | 0.03202 / 16.18 / 15.76 | +0.00046 | -0.204° |
| 25,000 | 0.03299 / 15.36 / 14.70 | 0.03330 / 15.02 / 14.51 | 0.03150 / 16.07 / 15.65 | +0.00031 | -0.197° |

The ODE pair cleared the pilot threshold at 5,000 and 10,000 updates.
By 15,000 updates the FID gain was below 0.0025 m². SFM caught up by
20,000 updates. Joint ODE kept lower W across all six checkpoints.

## 2026-12-27 pose completion on validation

Does the score head help when we actually use it at inference? We compared the
same ten Joint D-Flow hypotheses before and after three score steps. The
[completion pilot](../../explore/evaluation/joint_fm_completion.py) used the 30,000-update
EMA pair in `ws2_s10_lr001/full_s10/` (1536 × 6, training seed 10). We ran on Mac MPS
with the first 200 poses of the fixed PoseD-Flow validation draw (seed 0).
We hid one body part at a time. Visible rotations are restored exactly and hidden
toes stay at rest. The ground truth retains its original toe rotations.

- D-Flow used 10 Euler steps for the inverse guess and each of 50 Adam iterations
  (LR 0.1, guess weight 0.25, running weight 0.001). SFM and Joint shared the noise
  seed for each mask, with the inverse guess computed by each model separately.
- Score ascent updated only hidden rotations by the group exponential of
  0.001 times the unscaled score at t = 0.95. This approximates conditioning
  under a smoothed pose density. The context control cyclically shifted the
  visible poses only during score queries. Langevin added independent tangent
  noise with variance 0.002 per coordinate per step.
- Joint SMC used 10 particles and a 20-step Joint SDE driven by Gaussian
  innovations, including the normalized Gaussian quaternion start. We tempered
  a matrix Fisher likelihood on visible rotations (angular scale 0.20 rad)
  with powers (i/24)³ for i = 1 to 24. Each stage used systematic resampling
  per pose and one Metropolis move on the innovations with a Gaussian
  prior-preserving pCN proposal (refresh 0.15). This targets soft observations
  before replacing visible joints. It is a separate sampler with its own starts.
- After seeing the APD drop, we added a contraction control. For each mask we
  scaled the tangent offsets from each joint's chordal mean across hypotheses
  by the ratio of mean score APD to mean Joint APD. This uses the generated
  spread on validation and no ground-truth errors. It approximates the observed
  APD change and is only a diagnostic.

Each body-part column is mean hidden-part MPVPE in mm. Mean and best of 10
are MPVPE in mm averaged equally over masks, taking the minimum per pose and
mask for best of 10. APD is mean pairwise distance of hidden joints in cm.
Calls count forward evaluations per hypothesis. D-Flow also backpropagates
through the solver, so equal counts need not mean equal runtime.

| Method | Calls | Left leg | Legs | Arms | Trunk | Mean | Best of 10 | APD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SFM D-Flow | 510 | 109.23 | 123.04 | 138.90 | 49.19 | 105.09 | 59.05 | 6.83 |
| Joint D-Flow | 510 | 108.78 | 123.01 | 136.07 | 48.62 | 104.12 | 59.05 | 6.75 |
| Joint + score | 513 | 105.36 | 120.88 | 134.68 | 46.82 | 101.93 | 59.47 | 6.26 |
| Joint + contraction | 510 | 106.20 | 120.93 | 134.96 | 47.44 | 102.38 | 59.75 | 6.28 |
| Joint + shifted context | 513 | 107.95 | 121.04 | 135.27 | 49.59 | 103.46 | 60.68 | 6.22 |
| Joint + Langevin | 513 | 118.08 | 132.43 | 141.23 | 60.10 | 112.96 | 60.42 | 8.62 |
| Joint SMC | 500 | 159.10 | 168.99 | 166.90 | 68.52 | 140.88 | 95.23 | 7.16 |

Score ascent lowered mean MPVPE on all four masks. Relative to Joint D-Flow
the mean changed by −2.18 mm (95% paired bootstrap interval −2.43 to −1.95 mm),
best of 10 by +0.42 mm (+0.15 to +0.70 mm), and APD by −0.49 cm. Contraction
alone recovered most of the mean gain. Against this control the remaining
difference was −0.45 mm (−0.66 to −0.25 mm) at 0.015 cm lower APD. Correct
visible context beat shifted context by 1.53 mm in the mean at similar APD.

The Joint versus SFM difference without correction was −0.97 mm (−2.14 to
+0.21 mm). Intervals resample 200 poses 10,000 times with seed 2712, keeping
all hypotheses and masks together. They condition on the fitted contraction
ratios, trained weights and sampling seeds. They do not account for correlations
between poses from one sequence. Keep D-Flow as the baseline for best of 10.
The small mean advantage over contraction warrants replication before adoption.
The Langevin and SMC results cover one configuration each.

Raw metrics and settings live in the lower-rate run under
`full_s10/completion_valid200_k10/`. To reproduce in a fresh directory,
run from the checkout root in the amass environment.

```bash
export PYTHONPATH=src
out=~/data/experiments/joint_fm_score/ws2_s10_lr001/full_s10/completion_replay
python -m explore.evaluation.joint_fm_completion --device mps --out "$out"
python -m explore.evaluation.joint_fm_completion --contraction "$out"
python -m explore.evaluation.joint_fm_completion --summarize "$out"
```

## 2026-12-27: Faster completion with pose-space annealing

Can we approach Joint D-Flow accuracy without differentiating through the
solver? The [annealing pilot](../../explore/evaluation/joint_fm_anneal.py) used
the same Joint EMA (1536 × 6, training seed 10, 30,000 updates, LR 0.001),
200 validation poses (seed 0), four masks, K = 10 and Mac MPS as above.
We reused the saved Joint D-Flow measurements. The three new rows share
Haar starts and visible draws at Euler times, with seed 2712 + 10 times the
zero-based mask index. D-Flow uses its own initialization.

At each of 32 Euler steps we redraw visible rotations from the training
interpolant conditional on their observed endpoints. We follow a geodesic
from each observation towards a fresh Haar source for fraction 1 − t, then
add independent heat noise with scale σ(t). We restore the observations
exactly at the end. The velocity row advances by h v with h = 1/32.
The score row adds h q to this tangent step, with q = σ score evaluated at
a predicted midpoint with a fresh visible draw. Its correction is deterministic
given that draw. It uses twice the network calls of velocity alone.

The SMC row uses the same calls as the score row. At each midpoint through
t = 0.75 we predict visible endpoints using the local tangent displacement
(1 − t) v + 1.2 (1 − t)² q. The log weight increment is the negative sum
of squared Frobenius errors on visible rotations divided by 4 times the
per-axis variance estimate (1 − t)² (π²/3 + 2)/3 + σ², averaged over an
eight-step block. We carry weights until systematic resampling within a
pose, triggered by ESS below 5 at t = 0.25 or 0.50 and forced at t = 0.75.
This is heuristic guidance. The earlier latent SMC used likelihood tempering
and Metropolis moves. Neither the local endpoint estimate nor the new weights
establish exact posterior sampling.

Mean and best of 10 are hidden-part MPVPE in mm. APD measures diversity in cm.
Seconds cover generation and restoration across all four masks in one run,
excluding setup and SMPL-X metrics. D-Flow also requires backpropagation.

| Method | Calls per hypothesis | Seconds | Left leg | Legs | Arms | Trunk | Mean | Best of 10 | APD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Joint D-Flow | 510 | 40.40 | 108.78 | 123.01 | 136.07 | 48.62 | 104.12 | 59.05 | 6.75 |
| Annealing with velocity | 32 | 2.40 | 145.91 | 163.40 | 170.59 | 54.32 | 133.56 | 65.21 | 11.40 |
| Annealing with score | 64 | 4.65 | 107.36 | 128.56 | 141.94 | 43.60 | 105.37 | 68.28 | 5.57 |
| Annealing with score and SMC | 64 | 4.78 | 102.78 | 123.95 | 140.13 | 43.22 | 102.52 | 69.18 | 5.15 |

Compared with score alone, SMC reduced mean error on every mask, by
2.85 mm overall (paired 95% interval 1.86 to 4.02 mm), and worsened best of
10 by 0.89 mm (0.32 to 1.54 mm). Only one of 800 pose-mask pairs triggered
early resampling. At the forced draw, mean ESS was 8.77 and an average
of 8.52 of 10 initial lineages survived. Most of the observed loss in APD
occurred when adding the score correction, before adding particle selection.

SMC generation was 8.45 times faster than Joint D-Flow. SMPL-X metrics took
another 1.63 s for SMC. The mean difference of −1.60 mm (−4.21 to +0.75 mm)
leaves the ranking uncertain. Best of 10 worsened by 10.13 mm (+7.69 to
+12.80 mm). Intervals use the same paired pose bootstrap as above. Each
method used one fixed configuration and one sampling seed per mask.
Keep D-Flow for best of 10. A weaker score correction is worth testing
for fast completion where diversity matters.

Settings, timings, resampling traces and per-pose metrics are under
`~/data/experiments/joint_fm_score/ws2_s10_lr001/full_s10/anneal_valid200_k10/`.
To reproduce with the saved D-Flow baseline, use a fresh output path.

```bash
lower=~/data/experiments/joint_fm_score/ws2_s10_lr001/full_s10
PYTHONPATH=src python -m explore.evaluation.joint_fm_anneal --device mps --root "$lower" --baseline "$lower/completion_valid200_k10" --out "$lower/anneal_replay"
```

## 2026-12-27: Halving the score correction

We changed the update to h v + 0.5 h q and kept the SMC potential unchanged.
The two runs used the same Joint EMA (ws2_s10_lr001/full_s10, 30,000 updates,
training seed 10), 200 validation poses, four masks, K = 10, random streams
and 64 calls per hypothesis on Mac MPS. The repeated velocity control matched
exactly for per-pose mean, best of 10 and APD. Its generation time moved from
2.40 to 5.64 s across runs, so we compare cost by network calls. SMC at half
strength took 11.53 s across all masks, excluding setup and metrics.

| Method | Score strength | Mean MPVPE (mm) | Best of 10 (mm) | APD (cm) |
|---|---:|---:|---:|---:|
| Annealing with score | 1.0 | 105.37 | 68.28 | 5.57 |
| Annealing with score | 0.5 | 113.92 | 64.99 | 7.65 |
| Annealing with score and SMC | 1.0 | 102.52 | 69.18 | 5.15 |
| Annealing with score and SMC | 0.5 | 109.71 | 65.90 | 6.98 |

With SMC, half strength improved best of 10 on all four masks, most on arms
(6.69 mm). Overall it improved best of 10 by 3.27 mm (paired 95% interval
2.30 to 4.34 mm), increased APD by 1.83 cm and worsened mean MPVPE by
7.19 mm (6.53 to 7.89 mm). APD returned close to Joint D-Flow's 6.75 cm,
yet best of 10 remained 6.85 mm worse and the mean 5.60 mm worse.
For this seed, keep strength 1.0 for fast mean accuracy and D-Flow for
best of 10. The validation comparison covers two fixed strengths.

Half-strength results are in `anneal_valid200_k10_s05/` alongside the
full-strength run. Replay in a fresh directory with the same baseline.

```bash
lower=~/data/experiments/joint_fm_score/ws2_s10_lr001/full_s10
PYTHONPATH=src python -m explore.evaluation.joint_fm_anneal --device mps --strength 0.5 --baseline "$lower/completion_valid200_k10" --out "$lower/anneal_replay_s05"
```

To reproduce the paired intervals from the original folders, run the following
in Python. Output columns are mean error, best of 10 and APD, in that order.

```python
from pathlib import Path
import json
import numpy as np

root = Path("~/data/experiments/joint_fm_score/ws2_s10_lr001/full_s10").expanduser()
full, half = (root / ("anneal_valid200_k10" + suffix) for suffix in ("", "_s05"))
settings = [json.loads((p / "settings.json").read_text()) for p in (full, half)]
assert all(s.pop("schedule", "constant") == "constant" for s in settings)
assert [s.pop("strength") for s in settings] == [1.0, 0.5] and settings[0] == settings[1]
masks = ("left_leg", "legs", "arms", "trunk")
def read(p, method):
    rows = []
    for mask in masks:
        with np.load(p / f"{mask}_{method}.npz") as m:
            err = m["mpvpe"]
            rows.append(np.stack([err.mean(1), err.min(1), m["apd"]], 1))
    return np.stack(rows)

np.testing.assert_array_equal(read(full, "velocity"), read(half, "velocity"))
idx = np.random.default_rng(2712).integers(200, size=(10000, 200))
for method in ("score", "smc"):
    diff = read(half, method) - read(full, method)
    d = diff.mean(0)
    print(method, diff.mean(1), d.mean(0), np.quantile(d[idx].mean(1), [0.025, 0.975], axis=0))
```

## 2026-12-27: Moving score correction to later steps

We tested whether a weaker early correction followed by stronger refinement
would preserve diverse completions. The linear schedule uses λ(t) = t at the
score query midpoint t = (i + 0.5)/32. Its 32 coefficients average exactly
0.5, matching the constant half-strength control. The actual correction also
depends on the learned q along each trajectory. We left the SMC potential
and resampling rule unchanged.

All rows share the 30,000-update Joint EMA in `ws2_s10_lr001/full_s10/`,
200 validation poses, four masks, K = 10, random streams and 64 network calls
per hypothesis. On Mac MPS the linear SMC row took 7.94 s across all masks
excluding setup and metrics. The velocity control again matched exactly.

| Method | λ(t) | Mean MPVPE (mm) | Best of 10 (mm) | APD (cm) |
|---|---:|---:|---:|---:|
| Score | t | 110.92 | 65.39 | 7.02 |
| Score and SMC | 0.5 | 109.71 | 65.90 | 6.98 |
| Score and SMC | t | 106.59 | 66.40 | 6.32 |
| Score and SMC | 1.0 | 102.52 | 69.18 | 5.15 |

With SMC, the ramp reduced mean error on every mask relative to constant
0.5, by 3.13 mm overall (paired 95% interval 2.80 to 3.47 mm). Best of 10
worsened by 0.49 mm (0.16 to 0.82 mm) and APD fell by 0.66 cm. The mean
number of surviving initial lineages at t = 0.75 was nearly unchanged
(8.42 vs 8.44 of 10). Against constant 1.0, the ramp improved best of 10 by
2.78 mm and worsened the mean by 4.07 mm. It offers an intermediate trade-off.
These results use one training seed and one sampling seed per mask. They
cannot establish how many distinct pose modes the particles explored.

Results are in `anneal_valid200_k10_linear/` under the same run. To replay
in a fresh directory, use the command below.

```bash
lower=~/data/experiments/joint_fm_score/ws2_s10_lr001/full_s10
PYTHONPATH=src python -m explore.evaluation.joint_fm_anneal --device mps --schedule linear --baseline "$lower/completion_valid200_k10" --out "$lower/anneal_replay_linear"
```

Continue the preceding Python block to compare the original runs.

```python
linear = root / "anneal_valid200_k10_linear"
cfg = json.loads((linear / "settings.json").read_text())
assert cfg.pop("schedule") == "linear" and cfg.pop("strength") == 1.0
assert cfg == settings[0]
np.testing.assert_array_equal(read(full, "velocity"), read(linear, "velocity"))
for ref in (half, full):
    for method in ("score", "smc"):
        diff = read(linear, method) - read(ref, method)
        d = diff.mean(0)
        print(ref.name, method, diff.mean(1), d.mean(0), np.quantile(d[idx].mean(1), [0.025, 0.975], axis=0))
```

## 2026-12-27: Linear and quadratic ramps at unit average strength

We compared 2t and 3t² with constant strength 1. Both ramps integrate to 1
over flow time. Their averages on the 32 score midpoints are 1 and 0.99976.
We reused the Joint EMA (ws2_s10_lr001/full_s10, 30,000 updates, seed 10),
the 200 validation poses, four masks, K = 10 and random streams above.
Both velocity controls matched the original per-pose metrics exactly.
SMC generation took 9.95 s for 2t and 8.13 s for 3t² on Mac MPS. Timing
varied between runs even for the identical velocity control.

All error columns are hidden-part MPVPE in mm. For each set of ten saved
hypotheses we averaged the minimum error over all subsets of the indicated
size, weighting subsets equally. This measures the value of additional
hypotheses within each set. Running SMC with fewer particles would change
the sampler. Selecting the best hypothesis here requires ground truth.

| Method | Calls | Mean | Best of 2 | Best of 5 | Best of 10 | APD (cm) |
|---|---:|---:|---:|---:|---:|---:|
| Joint D-Flow | 510 | 104.12 | 84.69 | 68.37 | 59.05 | 6.75 |
| SMC, 0.5 | 64 | 109.71 | 90.07 | 74.46 | 65.90 | 6.98 |
| SMC, t | 64 | 106.59 | 88.48 | 74.33 | 66.40 | 6.32 |
| SMC, 1 | 64 | 102.52 | 87.99 | 76.03 | 69.18 | 5.15 |
| SMC, 2t | 64 | 100.10 | 87.13 | 76.73 | 70.52 | 4.53 |
| SMC, 3t² | 64 | 99.35 | 86.56 | 76.32 | 70.04 | 4.45 |

The quadratic ramp reduced mean error by 4.77 mm relative to Joint D-Flow
(paired 95% interval 2.38 to 7.46 mm). Best of 10 worsened by 10.99 mm
(8.53 to 13.71 mm). Arms had the largest gap at 20.79 mm. Without SMC
selection the same ramp gave 102.37 mm mean, 68.86 mm best of 10 and
4.96 cm APD. Selection accounts for only 1.18 mm of the best-of-10 gap.

Across all five schedules, D-Flow led even for the best of two drawn from
ten. Further tuning of the ramp looks less promising than checking how
well proposed hidden rotations fit the visible pose, especially for arms.
The subset analysis is exploratory. The intervals use the same pose
bootstrap as above and omit training and sampling seed variability as
well as uncertainty from comparing several schedules on the same poses.

The following commands use the original output names under the lower-rate
run. Use fresh output paths for replay. Existing folders are protected.

```bash
export PYTHONPATH=src
lower=~/data/experiments/joint_fm_score/ws2_s10_lr001/full_s10
python -u -m explore.evaluation.joint_fm_anneal --device mps --schedule linear --strength 2 --baseline "$lower/completion_valid200_k10" --out "$lower/anneal_valid200_k10_2t"
python -u -m explore.evaluation.joint_fm_anneal --device mps --schedule power --power 2 --strength 3 --baseline "$lower/completion_valid200_k10" --out "$lower/anneal_valid200_k10_3t2"
```

Continue the preceding Python analysis to reproduce the comparisons and
subset averages from the saved runs.

```python
dflow = read(root / "completion_valid200_k10", "joint")
for suffix, schedule, strength in [("_2t", "linear", 2), ("_3t2", "power", 3)]:
    folder = root / ("anneal_valid200_k10" + suffix)
    cfg = json.loads((folder / "settings.json").read_text())
    assert cfg.pop("schedule") == schedule and cfg.pop("strength") == strength
    if schedule == "power":
        assert cfg.pop("power") == 2
    assert cfg == settings[0]
    np.testing.assert_array_equal(read(folder, "velocity"), read(full, "velocity"))
    smc = read(folder, "smc")
    print(suffix, smc.mean(1), smc.mean((0, 1)))
    for label, ref in [("constant", read(full, "smc")), ("D-Flow", dflow), ("no selection", read(folder, "score"))]:
        d = (smc - ref).mean(0)
        print(label, d.mean(0), np.quantile(d[idx].mean(1), [0.025, 0.975], axis=0))

from math import comb

def coverage(folder, method):
    errors = []
    for mask in masks:
        with np.load(folder / f"{mask}_{method}.npz") as data:
            errors.append(np.sort(data["mpvpe"], axis=1))
    # Probability that rank r (zero based) is the first included among k distinct indices.
    w = [[comb(9-r, k-1) / comb(10, k) for k in (1, 2, 5, 10)] for r in range(10)]
    return np.stack(errors) @ np.array(w)

base = coverage(root / "completion_valid200_k10", "joint")
print("Joint D-Flow", base.mean((0, 1)), base.mean(1))
for suffix in ("", "_s05", "_linear", "_2t", "_3t2"):
    curve = coverage(root / ("anneal_valid200_k10" + suffix), "smc")
    print(suffix, curve.mean((0, 1)), (curve - base).mean(1)[:, -1])
```

## 2026-12-27: Does the score head improve motion denoising?

We compared two ways of estimating the clean pose with the **same** Joint
EMA (`ws2_s10_lr001/full_s10/ema_30000.pt`, 1536 × 6, seed 10, LR 0.001).
Both evaluated v and q in a single forward pass. The velocity row ignored q.
This tests the value of reading q at inference. It cannot isolate the effect
of its training loss, which both rows share.

The first 30 of the 200 validation chunks (27 HDM05, 3 SFU) gave 1,800 frames.
We added independent Gaussian noise of 40 or 100 mm per coordinate to all
22 SMPL-X joints, seeding each chunk by its index. Each batch of five chunks
used its starting index as the solver seed in both Joint runs. We used one
trajectory per chunk, 100 EDM steps with a field Jacobian and three Gauss–Newton
iterations per step, and no post-filter. The first 26 steps drew fresh noise
at temperature 0.5. The remaining steps reused the inferred noise. With one
particle there is no selection among trajectories. As in the reference,
the acceleration penalty uses the inverse per-joint variance estimated from
all 200 clean validation chunks at scale 1. Joint ran on Mac MPS with double
precision solves and SMPL-X evaluation on CPU.

For a = 1 − t, the local displacements before fitting to observations were
uᵥ = a v and u₂ = a v + 1.2 a² q. The coefficient follows from the
flat-space endpoint identity σ + a σ′ = 1.2 a². On SO(3) we approximate the
endpoint by X exp(u). In both rows we pass u/s to the annealer as a proxy
field at Brownian time s. We stop derivatives through q, so the covariance
in both cases uses the same rule, s times the symmetric part of I + ∂uᵥ/∂δ
in local rotation coordinates, with eigenvalues clipped to [0.001, 1] before
multiplication by s. At a common pose the Jacobians agree. The poses visited
by the two runs can differ.

To align clocks, we match the expected relative rotation matrix using
(1 + 2 E[cos(a θ)]) exp(−σ²) / 3 = exp(−s), where θ has Haar angle density
(1 − cos θ) / π. This matches only one moment. The annealer still uses heat
noise and the covariance is approximate for Joint. The last 13 queries have
t above the training limit of 0.998, reaching about 0.9996.

The historical RSGM reference used `factorial/rsgm_posedflow_fact_RDW_s10/run_0001`
(raw weights). We rescored the saved single-particle rotations on the same
chunks and observations. The architecture and initialization history differ
from Joint. The two Joint rows provide the controlled comparison.

### Validation results

Mean error in mm over 30 chunks of 60 frames, K = 1. Lower is better.
MPJPE covers all 22 joints and MPVPE covers the full mesh with toes at rest
in prediction and truth. Input MPJPE was 63.77 and 159.43 mm, respectively.

| Prior and endpoint | 40 mm MPJPE | 40 mm MPVPE | 100 mm MPJPE | 100 mm MPVPE |
|---|---:|---:|---:|---:|
| RSGM, cached | **17.382** | **35.164** | **31.320** | **50.398** |
| Joint velocity | 17.429 | 35.213 | 31.462 | 50.800 |
| Joint velocity + score | 17.524 | 35.369 | 31.564 | 50.920 |

The velocity estimate alone came close to RSGM. Adding the score increased
mean error at both noise levels. The paired changes below subtract velocity
from velocity + score, in mm. The 95% percentile intervals use 10,000
bootstrap samples of whole chunks (seed 0). Wins count chunks with lower
error after adding the score.

| Noise | ΔMPJPE [95% interval] | Wins | ΔMPVPE [95% interval] | Wins |
|---|---:|---:|---:|---:|
| 40 mm | +0.096 [+0.078, +0.112] | 1/30 | +0.156 [+0.068, +0.246] | 8/30 |
| 100 mm | +0.101 [+0.042, +0.166] | 7/30 | +0.121 [−0.054, +0.288] | 13/30 |

The MPJPE penalty is small but consistent. Only the 100 mm MPVPE interval
includes zero among these four contrasts. We would keep the current denoiser
and drop this particular endpoint correction. The intervals quantify variation
across these chunks, which can share subjects or recordings. They do not
cover new training seeds or solver restarts.

### What the correction does on the training path

As an exploratory check, we took one draw per validation frame from the
training corruption process, independently of the motion solver. We used the
same 1,800 clean poses, sampled t uniformly in [0.002, 0.998], and split them
at the time matching √s = 0.5 rad (t ≈ 0.684). The table shows mean angular
error over 19 joints after one endpoint estimate. The norm ratio and cosine
use the concatenated score correction and velocity displacement in each group.

| Time | Frames | Velocity (°) | Velocity + score (°) | Correction / velocity norm | Cosine |
|---|---:|---:|---:|---:|---:|
| Early | 1,254 | 24.68 | 21.66 | 0.147 | 0.642 |
| Late | 546 | 11.27 | 11.06 | 0.117 | 0.936 |

The score improves the early one-step estimate on this path. Late in the
path it points mostly along the velocity displacement. These are synthetic
rotations without a data step. They do not tell us how much of the correction
survives Gauss–Newton fitting on the solver's own trajectories.

### Reproduction

The [motion evaluation](../../explore/evaluation/joint_fm_motion.py)
uses the solver from `experimental/smc-denoise` at the commit below. That
solver lives on a separate branch. Extract it outside the checkout and use
its matching `hp` modules. Run from this repository root in the `amass`
environment with the pinned commit available locally. The reference cache
is `~/data/experiments/denoising/smc_p1_e1/valid_{40,100}mm.pt`. The original
outputs are under `$lower/motion_anneal_valid30/`. Use a new output directory
for a repeat.

```bash
solver=$(mktemp -d)
git archive 249b437310a6b53d873da097d6a304920fb337b7 src/hp explore/evaluation/denoising_smc explore/evaluation/denoising_weights config | tar -xf - -C "$solver"
export PYTHONPATH="$solver/src:$solver:src:." HUPROSO_BODY_MODELS=~/data/body_models PYTORCH_ENABLE_MPS_FALLBACK=1
lower=~/data/experiments/joint_fm_score/ws2_s10_lr001/full_s10
python -u -m explore.evaluation.joint_fm_motion --device mps --chunks 30 --batch 5 --root "$lower" --out "$lower/motion_anneal_valid30_repeat"
```

`settings.json` records chunk IDs, weights, checkpoint and solver settings.
The batch tensors contain Joint rotations. The NPZ files contain per-frame
errors, and `summary.json` contains chunk means and paired differences.

The following reproduces the one-step diagnostic in the same environment.

```python
import torch
from explore.evaluation.joint_fm_motion import DEFAULT_ROOT, STEPS, joint_times, pair
from explore.training.joint_fm_score import flow_examples
from hp.evaluation import denoising as den
from hp.models.poserfm import log_frame
from hp.models.rsgm import RSGM, exp_frame

torch.set_num_threads(2)
nets = pair("cpu").eval().requires_grad_(False)
nets.load_state_dict(torch.load(DEFAULT_ROOT / f"ema_{STEPS}.pt", map_location="cpu", weights_only=True))
gt = den.sequences("valid", n_valid=200)[0][:30].flatten(0, 1)[:, list(den.KEEP)].double()
noise = RSGM(19, hidden=(8,), beta_f=7.5, loss_t_min=0.002)
_, t, _, _, x, _, _ = flow_examples(gt, noise, torch.Generator().manual_seed(2526))
joint = nets["joint"]
v, q = joint(x.float(), t.float())
a = (1 - t)[:, None, None]
u, correction = a * v, 1.2 * a.square() * q
boundary = joint_times(t.new_tensor(0.5**2))
print("boundary", float(boundary))
for mask in (t < boundary, t >= boundary):
    left, right = u[mask].flatten(), correction[mask].flatten()
    print(int(mask.sum()), float(right.norm() / left.norm()), float(left @ right / (left.norm() * right.norm())))
    for delta in (u, u + correction):
        errors = log_frame(exp_frame(x[mask], delta[mask]), gt[mask]).norm(dim=-1)
        print(float(errors.mean().rad2deg()))
```

## 2026-12-28: Does adding the score help recover a body from 2D keypoints?

We used every fifth image in `~/data/hmr_valid/3dpw_valid_330.pt`, the 66-image
3DPW validation subset with OpenPose keypoints and bounding boxes. It covers
11 recordings. EHF and the other 264 images were excluded from evaluation.

Both runs used the Joint EMA and endpoint formulas from the motion comparison
above. We reset the sampler to seed 0 for each run on the Mac CPU. The two
runs share the initialization and random draws. The score can change which
particles survive resampling. The precision rule uses the velocity Jacobian
in both runs, with the same approximate clock mapping and extrapolation as
in motion denoising.

We used the fixed `smc_t050` protocol of the historical fact_RDW s10 EMA
control. Each batch held up to 25 images. The camera stage used 100 Adam
iterations at LR 0.1, then translation stayed fixed. Each image started with
32 particles at temperature 0.5, with 8 retained for refinement below
√s = 0.5 rad. The 100 EDM steps each used three Gauss–Newton iterations.
We kept MidHip, σᵧ = 0.1 and the original shape prior. The solver requests a
log density after fitting. Joint leaves that diagnostic undefined. We used
no likelihood ranking or ground-truth selection.

The primary metric is the expected PA-MPJPE of one fit, estimated by
averaging the eight particle errors per image. We also evaluated the pose
obtained by the Karcher mean of rotations and arithmetic mean of shape, and
the pelvis-relative MPJPE averaged over particles. All metrics use 22 joints,
comparing SMPL-X predictions to SMPL references. The cached RSGM control
uses the same image indices and seed, with a different network and compute
history. This control uses the plain s10 network.

### 3DPW validation results

Errors in mm, 66 images, eight final particles per image. Lower is better.

| Endpoint | PA-MPJPE, one fit | PA-MPJPE, Karcher mean | MPJPE, one fit |
|---|---:|---:|---:|
| RSGM s10, cached | 79.89 | 78.00 | 158.30 |
| Joint velocity | **78.72** | **76.76** | **157.75** |
| Joint velocity + score | 79.60 | 77.96 | 158.12 |

Adding the score raised the primary error by 0.87 mm. Velocity alone was
1.16 mm below the cached RSGM value, but the paired 95% image interval
for that difference spans −4.02 to +1.17 mm. This run gives little evidence
for switching the HMR prior.

The table subtracts velocity from velocity + score. Both paired percentile
intervals use 10,000 draws at seed 0. We resampled individual images, then
whole videos as a sensitivity check, retaining the image-weighted mean.
Wins count images or recordings with lower error after the correction.

| Metric | Change (mm) | 95% by image (mm) | 95% by recording (mm) | Image wins | Recording wins |
|---|---:|---:|---:|---:|---:|
| PA-MPJPE, one fit | +0.87 | [+0.03, +2.11] | [+0.16, +1.69] | 20/66 | 2/11 |
| PA-MPJPE, Karcher mean | +1.20 | [+0.29, +2.52] | [+0.38, +2.10] | 21/66 | 1/11 |
| MPJPE, one fit | +0.37 | [−0.60, +1.57] | [−0.29, +1.06] | 26/66 | 6/11 |

One frame, `courtyard_rangeOfMotions_01_p1_f00949`, accounts for much
of the PA-MPJPE change (+32.70 mm for one fit). The median paired change
was +0.48 mm. Omitting that frame post hoc leaves a mean of +0.38 mm.
We kept all frames for the results above.

We would leave the score out of this HMR endpoint. One training seed and
one inference seed limit generalization. The intervals do not measure
variation due to retraining or resampling with a new seed. This comparison
leaves open whether the auxiliary training loss helps the velocity head or
whether using score derivatives in the covariance would help.

### Reproduction

The [HMR evaluation](../../explore/evaluation/joint_fm_hmr.py) reads the
seed-0 row of `~/data/experiments/hmr/optuna/anneal_kx123_control_s10.json`.
This file holds the plain s10 control. The solver's `anneal_study` module
supplies fixed settings and fitting helpers only. No study runs. The camera
initialization uses `~/data/ehf/dposer_data/smpl_mean_params.npz`.
The original `$lower/hmr_valid66_s0/` contains `settings.json`, the fitted
parameters and errors in six batch files, and `summary.json` with per-image
metrics, means and paired intervals. From the repository root in `amass`,
with the pinned commit available locally, use a fresh output directory.

```bash
solver=$(mktemp -d)
git archive 249b437310a6b53d873da097d6a304920fb337b7 src/hp explore/hmr scripts/evaluate_hmr.py config | tar -xf - -C "$solver"
export PYTHONPATH="$solver/src:$solver:src:." HUPROSO_BODY_MODELS=~/data/body_models
lower=~/data/experiments/joint_fm_score/ws2_s10_lr001/full_s10
python -u -m explore.evaluation.joint_fm_hmr --device cpu --seed 0 --root "$lower" --out "$lower/hmr_valid66_s0_repeat"
```

Reproduce the recording-level bootstrap and win counts from the original run.

```python
import json
from pathlib import Path
import numpy as np

folder = Path("~/data/experiments/joint_fm_score/ws2_s10_lr001/full_s10/hmr_valid66_s0").expanduser()
names = json.loads((folder / "settings.json").read_text())["names"]
rows = json.loads((folder / "summary.json").read_text())["per_image"]
videos, group = np.unique([name.rsplit("_p", 1)[0] for name in names], return_inverse=True)
size = np.bincount(group)
idx = np.random.default_rng(0).integers(len(videos), size=(10000, len(videos)))
for key in ("one", "karcher", "mpjpe"):
    d = np.asarray(rows["both"][key]) - rows["velocity"][key]
    sums = np.bincount(group, weights=d)
    draws = sums[idx].sum(1) / size[idx].sum(1)
    print(key, d.mean(), np.quantile(draws, [0.025, 0.975]), (d < 0).sum(), (sums < 0).sum())
    print(names[d.argmax()], d.max(), np.median(d), np.delete(d, d.argmax()).mean())
```

## 2026-12-29: Can a variance head replace the velocity Jacobian?

We froze the Joint trunk and velocity readout from
`ws2_s10_lr001/full_s10/ema_30000.pt`. The trunk had already learned with
the score loss. A new 1536 × 19 linear readout with bias (29,203 parameters)
predicts one log variance per joint. We ignore q. This experiment tests whether
a cheap readout can supply useful uncertainty given these features. It leaves
the question of joint training with a variance loss open.

For a = 1 − t, the error about the fixed velocity prediction is
r = Log(Xᵀ X₁) − a v(X,t) in body coordinates. We clamp the readout ℓ to
[−12, 6] and minimize ½ (ℓ + exp(−ℓ) ‖r‖² / (3 a²)) averaged over joints
and poses. The resulting 3 × 3 covariance block is a² exp(ℓ) I in rad².
This estimates the residual second moment, including any bias in the mean.
It cannot encode preferred directions or correlations between joints.

The Mac MPS run used the final step of 5,000 updates with AdamW, LR 0.001,
weight decay 0.01, batch 4,096 and seed 10. We drew poses with replacement
from the 1,861,105 c10 training poses and used the same stochastic path and
uniform flow times as in Joint training.

### Endpoint calibration on validation

Every method used the same residuals. The primary comparison used all 8,601
c10 validation poses with one independent path draw per pose (seed 477).
We required lower Gaussian negative log likelihood (NLL, nats per tangent
coordinate, including the normalizing constant) and mean z² closer to 1
to advance to inverse tasks. Here z² = rᵀ Σ⁻¹ r / 57 for the full pose.
Coverage counts individual coordinates within 1.96 marginal standard
deviations of the predicted mean.

The full Jacobian follows the clipped covariance rule in the motion section.
The pooled control averages each joint's three marginal variances and sets
all off-diagonal entries to zero. A second diagnostic assigned 86 shuffled
validation poses to each of the 100 EDM query times (seed 478). At each
time we also reassigned the learned variances cyclically to other poses.
This preserves their joint and time dependence. Both diagnostics use the
training path to synthesize X. They do not sample fitted trajectories.

| Validation draws | Covariance | NLL (nats/axis) ↓ | Mean z² (target 1) | Coverage (target 95%) |
|---|---|---:|---:|---:|
| Uniform, 8,601 | Full Jacobian | 0.561 | 1.787 | 98.22% |
| Uniform, 8,601 | Pooled Jacobian | 0.039 | 0.455 | 98.13% |
| Uniform, 8,601 | Learned | **−0.236** | 1.135 | 93.80% |
| EDM, 8,600 | Full Jacobian | −1.014 | 2.293 | 95.43% |
| EDM, 8,600 | Pooled Jacobian | −1.616 | 0.859 | 95.36% |
| EDM, 8,600 | Learned | **−1.636** | 1.456 | 90.25% |
| EDM, 8,600 | Learned, reassigned | −1.543 | 1.643 | 88.96% |

The learned head passed both primary criteria. On the EDM schedule, pooling
the Jacobian alone accounts for 0.603 of the 0.623 nats/axis gain. Reassigning
variances across poses raised NLL by 0.094 nats/axis. The effect was strongest
for t < 0.5 (+0.317) and small for t ≥ 0.9 (+0.018).

The head underestimates late errors. For the 57 queries at t ≥ 0.9
(4,902 poses), the learned NLL was −2.714 versus −2.872 for pooling.
On the last 13 queries beyond t = 0.998 (1,118 poses), learned z² reached
2.304 with 81.76% coverage, versus 1.128 and 93.80% for the full Jacobian.
We extended the IGSO(3) sampling table for this diagnostic to cover the
smallest path noise. The solver clock stayed fixed.

### Inverse tasks on validation

We used the same velocity mean, observations, seeds, solver settings and
validation subsets as in the motion and HMR sections. The cached velocity
rows use the full Jacobian. The new rows compute velocity and ℓ in one
forward pass and pass the diagonal inverse variance directly to Gauss–Newton.
A scoped adapter replaces both the derivative and eigensolve in the pinned
solver. We used the raw learned variance, without clipping it relative to s
or tuning the data term. All rows use 100 EDM steps. The two new evaluations
ran concurrently, so their elapsed times cannot establish a speedup.

Motion errors in mm on 30 validation chunks, K = 1. Δ is learned minus
full Jacobian. Intervals use 10,000 paired bootstrap draws over chunks
(seed 0). Wins count chunks with lower error for the learned head.

| Noise | Metric | Full Jacobian | Learned | Δ [95% interval] | Wins |
|---|---|---:|---:|---:|---:|
| 40 mm | MPJPE | 17.429 | 17.689 | +0.260 [+0.122, +0.412] | 8/30 |
| 40 mm | MPVPE | 35.213 | 34.399 | −0.814 [−1.808, +0.100] | 17/30 |
| 100 mm | MPJPE | 31.462 | 32.678 | +1.215 [+0.792, +1.703] | 4/30 |
| 100 mm | MPVPE | 50.800 | 53.609 | +2.810 [+1.745, +3.926] | 4/30 |

MPJPE increased at both noise levels. The lower mean vertex error at
40 mm has an interval that includes zero.

HMR on 66 3DPW validation images, seed 0, 32 exploring particles and 8
retained. The intervals use 10,000 paired bootstrap draws at seed 0 over
images or whole recordings. Both estimates weight images equally.

| Error (mm) | Full Jacobian | Learned | Δ [95% by image] | 95% by recording | Wins |
|---|---:|---:|---:|---:|---:|
| PA-MPJPE, one fit | 78.72 | 78.14 | −0.59 [−4.82, +5.94] | [−4.11, +5.71] | 41/66 |
| PA-MPJPE, Karcher mean | 76.76 | 77.45 | +0.69 [−4.11, +8.27] | [−3.31, +7.97] | 39/66 |
| MPJPE, one fit | 157.75 | 157.62 | −0.13 [−4.46, +5.68] | [−4.65, +5.19] | 36/66 |

The median one-fit PA-MPJPE change was −2.27 mm. The head won on 8 of
11 recordings, but one frame (`courtyard_basketball_01_p0_f01369`) went
from 85.03 to 251.62 mm. Seven of eight particles had PA-MPJPE between
270.65 and 276.84 mm and one had 93.60 mm. All eight baseline fits stayed
between 79.20 and 88.85 mm. Dropping this frame post hoc would give a
−3.16 mm mean change. We kept it in every reported comparison.

Keep the full Jacobian for both tasks. The validation evidence favors it
for motion. HMR has a promising median change and a large failure in one
of 66 images at a single seed. We cannot separate the effects of losing
correlations, changing the overall precision and applying the head on
fitted trajectories. The next experiment tests the learned head during HMR
exploration alone.

### Reproduction

The [training script](../../explore/training/joint_fm_uncertainty.py) took
304.7 s for 5,000 updates. The original run is in
`$lower/uncertainty_5000/` with `settings.json`, `train.jsonl`, `head.pt`
and [validation](../../explore/evaluation/joint_fm_uncertainty.py) output
`calibration.json`. Its `motion_anneal_valid30/` and `hmr_valid66_s0/`
subdirectories hold the new fits and paired summaries. The comparison
requires the original velocity caches in the corresponding directories
directly under `$lower`. To regenerate missing caches, run the motion and
HMR commands above without `--out`. Run from the repository root in
`amass` with a fresh output folder.

```bash
lower=~/data/experiments/joint_fm_score/ws2_s10_lr001/full_s10
out="$lower/uncertainty_5000_repeat"
PYTHONPATH=src python -u -m explore.training.joint_fm_uncertainty --device mps --root "$lower" --out "$out"
PYTHONPATH=src python -u -m explore.evaluation.joint_fm_uncertainty --root "$lower" --folder "$out"
solver=$(mktemp -d)
git archive 249b437310a6b53d873da097d6a304920fb337b7 src/hp explore/evaluation/denoising_smc explore/evaluation/denoising_weights explore/hmr scripts/evaluate_hmr.py config | tar -xf - -C "$solver"
export PYTHONPATH="$solver/src:$solver:src:." HUPROSO_BODY_MODELS=~/data/body_models PYTORCH_ENABLE_MPS_FALLBACK=1
python -u -m explore.evaluation.joint_fm_motion --device mps --root "$lower" --uncertainty "$out"
python -u -m explore.evaluation.joint_fm_hmr --device cpu --root "$lower" --uncertainty "$out"
```

For the HMR sensitivity check, reuse the recording bootstrap in the
2026-12-28 section with `folder` set to the new HMR folder and `"both"`
replaced by `"learned"`. Inspect the largest change with this snippet.

```python
import torch
from pathlib import Path

lower = Path("~/data/experiments/joint_fm_score/ws2_s10_lr001/full_s10").expanduser()
for root, row in [(lower, "velocity"), (lower / "uncertainty_5000", "learned")]:
    batch = torch.load(root / "hmr_valid66_s0" / f"{row}_0.pt", map_location="cpu", weights_only=True)
    print(row, batch["images"][3], batch["per_fit"]["pa_mpjpe"][:, 3])
```

## 2026-12-29: Hybrid HMR and a rank-four covariance head

### Does switching to the Jacobian during refinement help HMR?

The hybrid uses the trained diagonal head during the 26 exploration steps
(√s > 0.5 rad) and the original full Jacobian during the 74 refinement
steps. The threshold is the existing SMC boundary. We kept the same
velocity endpoint, initialization, sampler seed 0, 32 exploring particles
and 8 final fits for each of the same 66 validation images. The primary
metric is the mean PA-MPJPE of one fit. All paired differences below use
10,000 bootstrap draws at seed 0, resampling whole images for HMR and
whole chunks for motion. Negative differences favor the new method.

| 3DPW validation, mm | Jacobian | Diagonal | Hybrid | Hybrid − Jacobian [95%] | Hybrid − diagonal [95%] |
|---|---:|---:|---:|---:|---:|
| PA-MPJPE, one fit | 78.72 | 78.14 | 80.92 | +2.20 [−0.42, +6.49] | +2.78 [+0.42, +4.85] |
| PA-MPJPE, Karcher | 76.76 | 77.45 | 78.88 | +2.12 [−0.42, +6.20] | +1.43 [−2.19, +4.09] |
| MPJPE, one fit | 157.75 | 157.62 | 159.46 | +1.71 [−0.68, +5.32] | +1.85 [−0.71, +4.20] |

Hybrid beat the Jacobian on 35/66 images and the diagonal on 20/66.
On the previous basketball failure, one-fit error fell from 251.62 to
205.05 mm. Five particles still exceeded 270 mm. Even excluding this
frame post hoc, hybrid was 0.38 mm above the Jacobian. We kept all
images. The switch did not improve the overall result.

### Does learning correlations help?

We trained a new linear head on the same frozen Joint EMA as before,
using the same seed, batch draws, optimizer, learning rate and 5,000
updates. D is diagonal, with each of the 19 predicted variances repeated
across the joint's three axes in velocity units. Another 228 outputs give
F, a 57 × 4 matrix scaled by 0.1. The full readout has 379,639 parameters.
We chose rank four for one pilot without tuning it.

The predicted displacement covariance is

**Σ = (1 − t)² √D (I + F Fᵀ) √D.**

The velocity endpoint stays fixed. For u = (√D)⁻¹ r / (1 − t) and G = I + FᵀF,
the quadratic term is ‖u‖² − (Fᵀu)ᵀ G⁻¹ (Fᵀu). The log determinant in
velocity units is log det D + log det G. The training objective omits the constant, adds the two
terms and divides by 2 × 57. The solver uses the Woodbury identity to obtain
the precision through a 4 × 4 solve. No derivatives of the velocity are
needed for the learned covariance.

Training took 744.2 s on Mac MPS. We reused the validation draws from
the previous section, including the 100 EDM times. For a diagnostic
we also zeroed all off-diagonal 3 × 3 blocks of each predicted covariance,
keeping its individual joint marginals. This isolates the contribution of
cross-joint correlations for these fixed predictions without retraining.

| c10 validation | Covariance | NLL (nats/axis) ↓ | Mean z² (target 1) | Coverage (target 95%) |
|---|---|---:|---:|---:|
| Uniform, 8,601 | Diagonal | −0.236 | 1.135 | 93.80% |
| Uniform, 8,601 | Rank four, within joint only | −0.291 | 1.115 | 94.01% |
| Uniform, 8,601 | Rank four | **−0.352** | 1.204 | 94.01% |
| EDM, 8,600 | Diagonal | −1.636 | 1.456 | 90.25% |
| EDM, 8,600 | Rank four, within joint only | −1.655 | 1.341 | 91.76% |
| EDM, 8,600 | Rank four | **−1.664** | 1.529 | 91.76% |

Rank four passed both original criteria against the full Jacobian. Relative
to the diagonal head, NLL improved but the mean whitened squared error moved
farther from 1. Cross-joint terms accounted for 0.061 of the 0.116 nats/axis
NLL gain at uniform times, and only 0.009 of 0.028 on the EDM schedule.
At EDM times t < 0.5, keeping cross-joint terms reduced NLL by 0.074 nats/axis.
At t ≥ 0.9, keeping them raised NLL by 0.022 nats/axis. On the 13 extrapolated
steps, rank four still covered only 82.26% of coordinates at nominal 95%.

### Rank four in the inverse tasks

We replaced the covariance for all 100 steps with the learned rank-four
estimate. Both comparisons use the previous protocols and cached controls.
The weights are from the final update. The hybrid schedule above applies
only to the diagonal HMR experiment.

3DPW validation, 66 images, seed 0, 8 final fits. All errors are in mm.
Differences subtract the indicated control from rank four.

| Metric | Jacobian | Diagonal | Rank four | Δ vs Jacobian [95%] | Δ vs diagonal [95%] |
|---|---:|---:|---:|---:|---:|
| PA-MPJPE, one fit | 78.72 | 78.14 | 83.87 | +5.15 [+2.65, +7.87] | +5.73 [−0.61, +10.09] |
| PA-MPJPE, Karcher | 76.76 | 77.45 | 79.52 | +2.76 [−0.28, +6.02] | +2.07 [−5.37, +7.11] |
| MPJPE, one fit | 157.75 | 157.62 | 165.41 | +7.66 [+4.01, +11.85] | +7.79 [+2.03, +13.03] |

Rank four reduced the basketball frame's error to 98.89 mm. Across the
66 images, it beat the Jacobian on 20 and the diagonal on 9 for one-fit
PA-MPJPE. The median increase over the Jacobian was 2.67 mm. The previously
identified failure therefore cannot explain the higher average error.

Motion validation, 30 chunks of 60 frames, K = 1. All errors are in mm.

| Noise | Metric | Jacobian | Diagonal | Rank four | Δ vs Jacobian [95%] | Δ vs diagonal [95%] |
|---|---|---:|---:|---:|---:|---:|
| 40 mm | MPJPE | 17.429 | 17.689 | 17.477 | +0.048 [−0.047, +0.145] | −0.212 [−0.338, −0.094] |
| 40 mm | MPVPE | 35.213 | 34.399 | 37.325 | +2.112 [+1.169, +3.035] | +2.926 [+2.222, +3.610] |
| 100 mm | MPJPE | 31.462 | 32.678 | 32.026 | +0.563 [+0.143, +1.055] | −0.652 [−1.006, −0.311] |
| 100 mm | MPVPE | 50.800 | 53.609 | 53.617 | +2.818 [+1.624, +3.978] | +0.008 [−1.185, +1.204] |

Rank four reduced MPJPE relative to the diagonal head on 23/30 chunks
at 40 mm noise and 22/30 at 100 mm. At 40 mm the gap to the Jacobian was
small and its interval included zero. Vertex errors were higher than
with the Jacobian at both noise levels.

Keep the full Jacobian for HMR and motion. Better NLL on synthetic
corruptions did not yield better fits. The solver visits different poses
during fitting, and only the calibration experiment isolated cross-joint
terms. We cannot attribute the changes in the fits to those terms alone.
These runs cover one training seed, one rank, 66 images and 30 chunks.
The timings do not establish a speedup.

### Reproduction

Use the environment and caches from the previous section. The hybrid saves
its settings, batch fits and summary under `$diag/hmr_valid66_s0_hybrid`.
The [rank-four training](../../explore/training/joint_fm_uncertainty.py)
saves `settings.json`, `train.jsonl` and `head.pt` under `$rank`. The
[calibration script](../../explore/evaluation/joint_fm_uncertainty.py)
writes `calibration.json`. The [HMR](../../explore/evaluation/joint_fm_hmr.py)
and [motion](../../explore/evaluation/joint_fm_motion.py) scripts store
the learned row in `hmr_valid66_s0/` and `motion_anneal_valid30/` under the
head folder. Use fresh paths for repeats, including `--out` for hybrid.

```bash
lower=~/data/experiments/joint_fm_score/ws2_s10_lr001/full_s10
diag="$lower/uncertainty_5000"
rank="$lower/uncertainty_rank4_5000"
solver=$(mktemp -d)
git archive 249b437310a6b53d873da097d6a304920fb337b7 src/hp explore/evaluation/denoising_smc explore/evaluation/denoising_weights explore/hmr scripts/evaluate_hmr.py config | tar -xf - -C "$solver"
export PYTHONPATH="$solver/src:$solver:src:." HUPROSO_BODY_MODELS=~/data/body_models PYTORCH_ENABLE_MPS_FALLBACK=1
python -u -m explore.evaluation.joint_fm_hmr --seed 0 --device cpu --uncertainty "$diag" --hybrid
PYTHONPATH=src python -u -m explore.training.joint_fm_uncertainty --device mps --rank 4 --out "$rank"
PYTHONPATH=src python -u -m explore.evaluation.joint_fm_uncertainty --folder "$rank"
python -u -m explore.evaluation.joint_fm_hmr --seed 0 --device cpu --uncertainty "$rank"
python -u -m explore.evaluation.joint_fm_motion --device mps --chunks 30 --uncertainty "$rank"
```

To compare the two learned heads, run the following from the repository
root with `PYTHONPATH=src`. In the previous section's basketball diagnostic
use `hmr_valid66_s0_hybrid/hybrid_0.pt` under the diagonal folder for hybrid.

```python
import json
from pathlib import Path
import numpy as np
from hp.evaluation.denoising_results import paired

lower = Path("~/data/experiments/joint_fm_score/ws2_s10_lr001/full_s10").expanduser()
diag, rank = lower / "uncertainty_5000", lower / "uncertainty_rank4_5000"
for task in ("hmr_valid66_s0", "motion_anneal_valid30"):
    configs = [json.loads((p / task / "settings.json").read_text()) for p in (diag, rank)]
    for cfg in configs:
        cfg.pop("head")
    assert configs[0] == configs[1]
    reports = [json.loads((p / task / "summary.json").read_text()) for p in (diag, rank)]
    for label in (["hmr"] if task.startswith("hmr") else ["40", "100"]):
        a, b = [r["per_image"] if label == "hmr" else r[label]["per_chunk"] for r in reports]
        assert a["velocity"] == b["velocity"]
        for metric in (["one", "karcher", "mpjpe"] if label == "hmr" else ["mpjpe", "mpvpe"]):
            x = np.array(b["learned"][metric])
            for base in ("velocity", "learned"):
                y = np.array(a[base][metric])
                print(label, metric, base, x.mean(), y.mean(), paired(x, y), (x<y).sum(), np.median(x-y))
            if label == "hmr":
                print("basketball", x[3], configs[0]["names"][3])

```

## Conclusions and limits

Keep SFM as the baseline for full-budget generation. Joint is worth checking
at 10 calls, with a short training budget, or when W is the main objective. An independent
paired training seed would test whether these effects repeat. The three sampling
repeats share weights. They cannot measure training variability.
The two initial rates also differ in device history. One seed, one loss weight
and one path cannot establish the cause of the original collapse. The pilot
differs in batch size, schedule and use of EMA. The reduced denoising protocol
and the 30-chunk single-particle annealer address different questions.
Neither measures multi-particle motion recovery or adaptive temporal weights.
All measurements use validation data. The test split remains unused.

## Where things are

- [Results](2026-12-26_joint_fm_score.json) include the pilot, full history, per-repeat
  metrics, field diagnostics and identity control. Raw data live under
  `~/data/experiments/joint_fm_score/` on the Mac. The pilot files are at its root.
  `full_s10/` holds the 5,000-step handoff. `ws2_s10_5000/` holds the server log,
  SMPL skeleton and historical RSGM control copied from
  `~/data/experiments/rsgm_posedflow_s10/run_0001`. Its `full_s10/` contains the
  final state, EMA checkpoints and validation JSON files.
- The lower-rate rerun is under `ws2_s10_lr001/` with `train.log` and a
  `full_s10/` directory containing all six EMAs, `latest.pt`, `history.json`,
  `steps.jsonl` and the local validation results. Training used
  `python -m explore.training.joint_fm_full --device cuda:0 --seed 10 --lr 0.001 --root "$lower"`
  from the repository root with `PYTHONPATH=src` and the output path below.
- [Pilot training](../../explore/training/joint_fm_score.py) and
  [full training](../../explore/training/joint_fm_full.py) document training.
  [Evaluation](../../explore/evaluation/joint_fm_score.py),
  [diagnostics](../../explore/evaluation/joint_fm_diagnostics.py) and
  [summary](../../explore/evaluation/joint_fm_summary.py) reproduce the measurements.
- To reproduce in a fresh output directory containing the copied checkpoints, use
  the commands below from the repository root. Each output file must be new.

```bash
export PYTHONPATH=src HUPROSO_BODY_MODELS=~/data/body_models PYTORCH_ENABLE_MPS_FALLBACK=1
run=~/data/experiments/joint_fm_score/ws2_s10_5000
python -m explore.evaluation.joint_fm_score --full --root "$run/full_s10" --control "$run/control" --skeleton "$run/smpl_neutral_skeleton.npz" --device mps
python -m explore.evaluation.joint_fm_diagnostics --root "$run/full_s10" --device mps
python -m explore.evaluation.joint_fm_diagnostics --root "$run/full_s10" --device mps --zero-motion
lower=~/data/experiments/joint_fm_score/ws2_s10_lr001/full_s10
python -m explore.evaluation.joint_fm_score --full --root "$lower" --control "$run/control" --skeleton "$run/smpl_neutral_skeleton.npz" --device mps
python -m explore.evaluation.joint_fm_diagnostics --root "$lower" --device mps --early-steps 5000 10000 15000 20000 25000
python -m explore.evaluation.joint_fm_summary --full-root "$run/full_s10" --lower-lr-root "$lower" --out results.json
```
