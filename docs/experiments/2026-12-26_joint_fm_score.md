# Does learning a score alongside velocity improve flow matching on SO(3)¹⁹?

## Summary

- In the 512 × 3 pilot, adding the score loss improved generation from the velocity alone
  in all three paired runs. At 20 network calls FID fell from 0.54175 to 0.46153 and W fell
  from 25.67° to 24.45° per joint.
- Using the score at inference in a forward SDE further reduced FID to 0.30560. The pilot
  RSGM reverse SDE reached 0.18595 at the same cost in network calls.
- The pilot passed the preselected criterion for a full-budget comparison. The primary
  question concerns the auxiliary loss on a fixed path. The best sampler is a separate question.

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
12,245,106 for Joint). The target is 30,000 updates at seed 10,
shuffling each epoch with batch size 4,096 and short last batches. AdamW uses weight
decay 1e-5, learning rate 0.002 halved after step 21,000, gradient norm clipping at 1
separately per network and EMA decay 0.999 with the repository warmup. We will compare the
final EMA with the historical 1536 × 6 RSGM at the same budget. The three repeats vary
sampling or D-Flow initialization only.

The pair stopped on Mac MPS at step 5,000. On the fixed validation draw, mean squared
velocity error summed over the 57 coordinates per pose was 46.28019 for SFM and
46.16603 for Joint. The scaled score error was 48.59277. These are intermediate losses.
The planned continuation on workstation2 GPU 1 starts with update 5,001. It restores
both networks, their EMA weights and update count, AdamW moments and the learning rate
schedule. Epoch and step seeds determine the minibatch order and noise. Switching from
MPS to CUDA can change floating-point results for both networks.

## Conclusions and limits

The auxiliary score loss improved the pilot ODE on all three paired seeds. Whether the
advantage persists at 30,000 updates remains open. The full comparison uses one training
seed. We tried one noise schedule and one loss weight. The reduced denoising experiment
does not establish performance on the full protocol or with SMC. All comparisons use
validation data. The test split remains unused.

## Where things are

- [Pilot results](2026-12-26_joint_fm_score.json) contain per-seed validation means and losses.
  Raw pilot weights, training curves and generation and motion JSON files are under
  `~/data/experiments/joint_fm_score/` on the Mac.
- Under that directory, `full_s10/latest.pt`, `full_s10/ema_5000.pt` and
  `full_s10/history.json` are the Mac handoff. The destination is
  `ws2_s10_5000/full_s10/`, with the server log in `ws2_s10_5000/train.log`.
  The RSGM reference is `~/data/experiments/rsgm_posedflow_s10/run_0001`.
- [Pilot training](../../explore/training/joint_fm_score.py),
  [full training](../../explore/training/joint_fm_full.py),
  [evaluation](../../explore/evaluation/joint_fm_score.py) and
  [summary](../../explore/evaluation/joint_fm_summary.py) have commands in their docstrings.
  For the pilot table run `PYTHONPATH=src python -m explore.evaluation.joint_fm_summary --pilot-only`.
  After copy-back replace `--pilot-only` with
  `--full-root ~/data/experiments/joint_fm_score/ws2_s10_5000/full_s10`.
