# The noise line: how SDS diagnosed it, what was tried, what it gave (2026-11-13 to 2026-11-29)

A synthesis of one line of work spread over several reports: how the completion diagnostics led to the geometry of
the forward noise of RSGM, every step taken on it, and the conclusions. Numbers are taken from the reports linked in
each step (validation unless marked "test"); this file adds no new runs. Slides: the private deck "The noise line of RSGM" (claude.ai artifact 9Fjj2BeHVmxX1M5s3Vd8z1).

## 1. Where it started

Pose completion by the protocol of PoseD-Flow (5000 test poses, four occlusions, K = 10). Each strong baseline has its
own procedure: D-Flow (PoseD-Flow, optimize the start noise of the ODE, backpropagate through it) and score distillation,
SDS (DPoser, optimize the pose itself). Ported to SO(3)^19 (`rsgm_complete`), SDS on RSGM gave **95.92 mm on the test
against DPoser's 81.19** (15 mm behind, collapsed diversity); D-Flow was about 8 mm behind PoseD-Flow. Tuning SDS
(Optuna, 80 trials) reached a plateau at 94.45 mm. That RSGM point (trial 5 of `rsgm_sds_wide`) was tuned on the
mean alone, which rewards hypotheses that agree: APD 3.35 cm against 5.36 for DPoser's defaults, so it lies off any
front. At equal diversity (the test fronts of the studies tuned on mean and APD, from 11-17 on) the gap is 9.8 mm:
band mean 96.69 mm for RSGM dposer_like on full data (`rsgm_sds_mean_apd_full_dposer_like`) against 86.85 for
DPoser. No mean-APD SDS study was run on 512×4 c10. The question: why does SDS lose on RSGM, where a model on the
manifold should not be worse? ([completion report](experiments/2026-11-13_pose_completion_rsgm_vs_dposer.md),
sections 2-4.)

## 2. Why SDS is a probe of the score

One step of SDS noises the current pose at a small level t, denoises it once by Tweedie without gradient and pulls the
pose toward the result, next to the data term on the visible joints:

    x0_hat = x_t exp(s(t) * score(x_t, t)),    L = |x_vis - y|^2 + w d(x, sg[x0_hat])^2,

2 x 100 Adam steps, t from 0.15 to 0.05 in DPoser's scale. So SDS uses the score only in a narrow window of small t,
at implausible points (the hidden joints start as noise), and iterates it 200 times: a systematic error of the score
there accumulates instead of averaging out over all t as in sampling or D-Flow.

## 3. The ladder of diagnostics (completion report, section 5)

1. **The IGSO(3) heat kernel** is exact (against the series): not a numerical error.
2. **One-step denoising** at matched noise: on clean poses plus noise RSGM is as good as DPoser or better; on
   implausible poses its step points less toward the truth (cosine about 0.1 lower).
3. **The hybrid**: DPoser's procedure one to one (variable, losses, schedule, lr) with only the one-step denoiser
   swapped for RSGM's. The control with DPoser's own denoiser reproduces DPoser. The gap control -> hybrid is the
   model (left leg 79.4 -> 123.7 mm), the gap hybrid -> our SDS the procedure.
4. **Trajectories**: the hidden-joint error (deg) along the 200 steps. Two defects: a slow first phase (about 3 deg
   behind at step 100) and a drift at the smallest noise (left leg 13.8 -> 17.0 deg against 10.8 -> 11.5 for DPoser).

From then on every hypothesis was checked on three numbers: the left leg at step 100 (first phase), its drift
100 -> 199, and the mean of the hybrid.

## 4. Hypotheses before the noise

| hypothesis | test | left leg @100 | drift | verdict |
|---|---|---|---|---|
| score poorly trained at small t (2.3 % of training at t <= 0.025) | likelihood weighting (34 %) | unchanged | halved | drift only; SDS 95.92 -> 92.27 (test), D-Flow worse by 4.6-5.8 mm |
| capacity | 1536 x 6 | still 2.3 deg behind | gone | drift only |
| no time conditioning in the layers | TimeResNet, residual + LayerNorm ablation | 13.2-14.3 deg band | smaller | hybrid better, the phase stays |
| input representation | DPoser's z-input log(M_j^T x_j) / sigma_j | 13.2 deg | - | no; the likelihood breaks on a few % of poses |

The key observation: in the hybrid the noise had been matched **by its mean angle**, one angle for every joint. DPoser
noises z-scored coordinates, so in radians its noise of a joint is proportional to the joint's spread and every joint
has the same signal-to-noise ratio. The spine spreads 0.04-0.08 rad, the knees about 0.5 rad: at a t where the knees
are still clear, the isotropic IGSO(3) drowns the spine. The "model gap" of the hybrid mixed the geometry of the noise
with the model.

## 5. Timeline of the noise

| # | date | step | change | result | where |
|---|---|---|---|---|---|
| 1 | 11-16 | per-joint Brownian time (`joint_scale`, A) | s_j(t) = c_j s(t), c_j = sigma_j^2 / min sigma^2 = 1-42.8 | left leg @100 13.2 -> 12.1 deg (halfway to DPoser); hybrid within 2 mm of DPoser on the legs; APD drops; D-Flow mean -1 to -4 mm, best of 10 +1-2 mm; inpainting worse by 2-3 mm (c10) | arch 10 |
| 2 | 11-17 | factorial 2^5 (A among R, N, D, W) | | A helps SDS only and costs generation a little | arch 13 |
| 3 | 11-18 | noise levels of training | log-normal levels, likelihood weighting | no variant passes its rule (negative) | arch 14 |
| 4 | 11-18 | per-joint noise in motion denoising | `abl_residual_aniso`, tuned | 19.47 / 32.68 against 18.63 / 30.83 mm (negative) | denoising report |
| 5 | 11-19 | per-axis noise within a joint (`fact_NA_x`, `joint_cov`) | wrapped normal on the principal axes, one SNR on every axis | left leg @100 -0.50 / -0.51 deg (2 seeds; rule asked 0.6); hybrid 86.2 -> 81.1 mm, below DPoser's 84.2 on average | arch 15 |
| 6 | 11-20 | alpha family | c_j ~ sigma_j^(2 alpha), shape lambda^alpha | alpha = 1 best in the hybrid (81.7 / 53.6); 0.5 worse by 4.3 mm; 1.5 worse best of 10 | arch 15 |
| 7 | 11-20 | reverse test: DPoser with RSGM's noise (`noise_scale`) | DPoser noised per joint or with one scale | left leg @100: control 10.78, joint 11.31, iso 12.40 deg; each step of the noise costs both models the same; at equal noise RSGM stays 0.8-0.9 deg behind | arch 16 |
| 8 | 11-21 | wide residual network + per-axis noise (`wide_RAD_x`, 14.5M) | | half of the remainder (11.57 -> 11.2 deg), level with DPoser at the end of SDS | arch 17 |
| 9 | 11-21...24 | DPoser's noise learned by the ELBO (branch `experimental/aniso-models`) | d_k per coordinate from the ELBO, then DPoser with d frozen | fast logits collapse; +0.40 deg, hybrid 89.7 against 84.2 mm (negative): the rule alpha = 1 beats the learned noise | arch 20 on that branch |
| 10 | 11-28 | anisotropy and calibration (branch `experimental/fisher-energy`) | errors and spread along the principal axes | anisotropy large (knees 7.9x) but not where per-joint noise loses in inpainting; per-joint noise overconfident (rho 1.30 against 1.09) | `2026-11-16_per_joint_noise.md` on that branch |
| 11 | 11-29 | own SDS on `fact_NA_x`, tuned, test | own SDS with the hybrid's settings, Optuna 120 trials | own SDS = the hybrid; on par with DPoser c10 on validation (90.93 against 90.72 mm); **test 93.71 against 86.85** (negative); per-axis noise -3 mm within own SDS | arch 25 |

Note: the synthesis on `experimental/fisher-energy` says that per-axis noise was not trained; `fact_NA_x` (step 5)
is exactly that and is on dev. To be corrected when the branch is merged.

## 6. Conclusions

1. The geometry of the noise is a real lever, but of SDS-type procedures only (optimization from noise to small t):
   about 1.1-1.7 deg of the first phase and about 5 mm in the hybrid, and it acts the same in RSGM and in DPoser.
2. Its price is diversity: per-joint and per-axis noise make narrower and overconfident hypotheses; in inpainting,
   generation and motion denoising it is a trade or a loss.
3. One signal-to-noise ratio on every axis (alpha = 1) is better than the intermediate alphas and than a noise learned
   by the ELBO.
4. After the noise is matched, a remainder of 0.8-0.9 deg is the model (partly the width).
5. SDS sees only small t near the data: the line optimized what the probe shows best. In the protocol the noise does
   not reach the leader: own SDS with all of it is 6.9 mm behind DPoser on the test.
