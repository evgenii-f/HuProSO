# RSGM: where it stands against the leaders and where it can still grow (2026-11-29)

A synthesis of the experiment reports in `docs/experiments/` (2026-10-14 to 2026-11-29), of the lines on the branches
`experimental/fisher-energy` and `experimental/energy-head` (the ACE line, its README and the energy head report),
and of the joint search of the RSGM training
(`docs/experiments/2026-11-27_rsgm_joint_training_search.md`). No new run was
made for it; the one new number is the decomposition of section 3, computed from test points already run. Every
number says whether it is validation or test. The growth points of section 4 are proposals to be discussed, not plans.
Updated the same day with the result of growth point 4.4 (section 25 of the score network report).

## 1. Where RSGM stands

Test numbers. The base is `fact_RDW` beta 0 (timeres 1024 x 2 blocks, residual, dropout 0.1, isotropic IGSO(3)
noise, c10, 30k x 4096), three training seeds, unless a row says otherwise.

| protocol | metric | RSGM | best rival | verdict |
|---|---|---|---|---|
| density (HuProSO3 protocol, AMASS official test) | log-likelihood, nats | 139.09-139.24 (c10 t34, two seeds) | PoseRFM t24 139.38; HuProSO3 flow 135.23 (retrained), 133.04 (authors) | level with PoseRFM, +4 over the flow |
| generation (PoseD-Flow protocol) | Wasserstein / recall / precision, deg | 16.05 / 11.33 / 12.12 (own sampler, 500 steps) | DPoser 16.21 / 11.42 / 12.42 | ahead in all three seeds |
| generation | FID | 0.0121-0.0123 (100 steps) to 0.0132-0.0134 (500) | DPoser 0.0114; real train poses 0.0122 | behind, below the floor of the data |
| motion denoising (HumanEva, 190 chunks) | MPJPE 40 / 100 mm | 17.71-17.74 / 28.55-28.57 | tuned DPoser 17.75 / 28.69 | level; RSGM 1536x6 at DPoser's budget 0.19 mm better |
| pose completion (5000 poses, K = 10) | band mean over APD 4.0-8.5 cm, mm | 89.90-90.03 (inpainting) | DPoser's own optimization 86.85 | **behind by about 3 mm** |
| pose completion | hypervolume of best of 10 | 76.45-76.85 | DPoser's own optimization 82.04 | behind |

Sources: `2026-10-20_rsgm_mirror_augmentation.md`, `2026-10-22_model_comparison_paper_protocol.md`, section 19 of
`2026-11-13_pose_completion_rsgm_vs_dposer.md`, `2026-11-16_motion_denoising_rsgm_vs_dposer.md`.

So RSGM leads or is level everywhere except pose completion against DPoser's own optimization, and, marginally, FID.

## 2. What the series shows as a whole

1. **The procedure matters more than the prior.** Under one procedure the priors are on par: inpainting RSGM 90.05
   against DPoser 91.71 mm, D-Flow RSGM 92.91 against PoseD-Flow 93.28 mm (test band means, section 15 of the
   completion report). Changing the procedure moves 5-10 mm: SDS on RSGM 96.69, inpainting 90.05. The gap is to
   DPoser's optimization, not to DPoser's model.
2. **The levers of the model move it along trade-offs, not the front.** Per-joint noise buys the hybrid and costs
   inpainting and generation; data weighting (beta 3.3) buys D-Flow and best of 10 and costs generation (Wasserstein
   14.52 to 17.31 deg, validation); trial 15 of the joint search buys inpainting at its point and breaks SDS at small
   noise; LayerNorm buys APD and costs mean. At equal APD only the change of procedure (D-Flow to inpainting) and
   beta 3.3 for D-Flow (-3.8 mm, test) moved a front by more than about 1 mm.
3. **One failure mode recurs: the score at small noise away from the data.** r2t12 (the score explodes on rare poses,
   `2026-10-14_rsgm_rare_pose_instability.md`), the z input (breaks the likelihood of a few % of the poses), MACE-lite
   (the best denoising loss of all networks, the worst completion), the energy head (level on the data, 3.4-3.9 mm
   worse in completion, all of it at s < 0.04), trial 15 (denoising at 100 mm with the SDS settings `ours`: 46.62
   against 30.86 mm, validation). At the smallest noise the network removes about 20% of the loss of a zero score on
   training poses and about 5% on validation poses (section 21 of the score network report). The denoising loss does
   not see this.
4. **The proxies do not predict the protocol.** Neither the denoising loss, nor the hybrid, nor the phase diagnostics
   ranked models as the completion protocol does (sections 19-21 of the score network report). Single points move by
   several mm from validation to test (the validation poses are harder, section 14 of the completion report); the
   fronts keep their order.
5. **The amount of data is not the limit.** c10 covers the held-out poses as well as the full split (within 1-13% in
   the median distance, section 17 of the completion report). Hard poses are extrapolation and ambiguity, and in part
   underfitted rare poses (`2026-11-22_data_weighting.md`, section 7).
6. **The base is stable.** The three seeds of `fact_RDW` differ by 0.13 mm in the inpainting band mean, 0.0003 in FID
   and 0.03 mm in denoising MPJPE (test): differences of 1 mm between methods are readable on it.

## 3. Where the 3 mm of completion are

The band mean of a front is the average over APD 4.0-8.5 cm of the staircase f(a), the lowest test mean among its
points with APD >= a, with 115 mm where no point is that diverse (the measure of section 15 of the completion report).
Computed here per sub-band from the test points (mean in mm at APD in cm):

- RSGM `fact_RDW` beta 0, inpainting (`~/data/experiments/data_weighting/test_fast.log`): 84.61 at 6.36, 90.14 at
  6.66, 91.12 at 7.27, 96.15 at 7.48, 99.21 at 8.24, 104.81 at 8.55;
- DPoser's own optimization (section 15 of the completion report): 82.97 at 4.16, 79.59 at 5.63, 84.10 at 5.80, 87.98
  at 7.33, 90.74 at 7.77, 97.74 at 8.29, 94.73 at 8.35.

The totals reproduce the report (90.03 and 86.84 against 90.05 and 86.85).

| APD band (cm) | RSGM inpainting (mm) | DPoser's own optimization (mm) | share of the gap in the band mean (mm) |
|---|---|---|---|
| 4.0-5.63 | 84.6 (no point of its own; the first is at 6.36) | 79.6 | **+1.82** |
| 5.63-6.36 | 84.6 | 87.1 | -0.40 |
| 6.36-8.0 | 94.2 | 89.7 | **+1.63** |
| 8.0-8.5 | 102.1 | 100.8 | +0.15 |
| 4.0-8.5 | 90.03 | 86.84 | +3.19 |

- **More than half of the gap is the empty left end of the inpainting front.** No inpainting point has APD below 6.36
  cm, so the whole band 4-6.36 gets the value of that point. Between 5.63 and 6.36 cm RSGM is already ahead.
- **The other half is 6.4-8 cm, mostly the arms.** On the arms inpainting is at 114-124 mm against 102-107 for
  DPoser's optimization, with a best of 10 at DPoser's level (62.5 against 62.5 mm for `abl_residual` t81, section 11):
  the hypotheses are too spread where the visible joints constrain little.
- **An illustration, not a result.** Trial 15 of the joint search (2048 x 3, another network) at the same sampler point
  t99 gave 79.95 mm at APD 5.81 cm on the test. With that one point added the band mean of the inpainting front would
  be 88.16 mm. It shows that the left end can be reached by inpainting at about 80 mm; it is not a claim about trial 15,
  whose front was not computed.

## 4. Growth points

Ordered by the expected gain toward the lead over the cost. Each has a cheap gate first; every Optuna study is to be
announced before it starts.

### 4.1 Fill the left end of the inpainting front (about 1.8 mm; no training)

Inpainting (`hp.models.inpainting.rsgm_inpaint`) has no knob that narrows the hypotheses:

- **The stochasticity of the reverse process.** The step is now the reverse SDE,
  dx = beta s dt + sqrt(beta dt) z. The family dx = (1 + lambda^2) / 2 · beta s dt + lambda sqrt(beta dt) z keeps the
  marginals of the unguided process for any lambda (lambda = 1 the SDE, lambda = 0 the probability flow ODE); with
  guidance a lower lambda, or a deterministic end below some t*, is expected to give less diverse completions (not
  measured).
- **Resampling above 5.** All 16 inpainting studies searched `resample: [1, 2, 3, 5]`; the fronts sat at r = 5, and
  sections 10.4, 11.3 and 12 of the completion report asked for r up to 10-12 and steps up to 800. Not done.
- **A short SDS refinement of each inpainted hypothesis** (proposed in sections 10.6 and 11.3, not run): DPoser's
  optimization pulls toward the mode, and the residual network has no drift in the second phase.
- **More hypotheses, keep the most likely.** Draw K' > 10, keep the 10 with the highest log p of the network itself.
  The energy head report found that the network's own ODE log-likelihood picks among its 10 hypotheses at 76.67 mm
  against their mean of 85.84 (inpainting t81, 200 validation poses): it is mode-seeking, which is what the left end
  needs. The exact likelihood is expensive; the denoising loss at a few small t (Spearman 0.77 with the error, data
  weighting report section 8) may do as a proxy. Twisted SMC is the principled form of the same idea.

Gate: 3-5 fixed settings of these knobs on the 1000 validation poses with `fact_RDW` s10 (about 1-2 hours). If one
reaches APD < 6 cm at a mean below 84 mm, an Optuna front in the widened space, then the test points by the rule of
section 15.

### 4.2 D-Flow with RiemannianAdam, with data weighting (closest to the lead already)

- D-Flow on the beta 3.3 model is at 87.76 mm band mean against 86.85 for DPoser's optimization, hypervolume of best
  of 10 81.42 against 82.04 (test, data weighting report).
- In completion D-Flow always ran with plain Adam per coordinate: `hp.evaluation.completion.run` calls
  `hp.models.dflow.complete` without `optimizer`, whose default is `"adam"`, and no study sets it. In motion denoising
  PoseD-Flow's RiemannianAdam (one second moment per joint) gave 18.5 against 25.9 mm with Adam (2 validation chunks).
  This concerns the PoseD-Flow row of completion as well: its "their protocol" is not run with their optimizer.
- Gate: the 8 D-Flow test points of `fact_RDW` beta 0 and 3.3 rerun on validation with `optimizer="riemannian"`
  (about 3 hours), the PoseD-Flow points alike.
- Beta 3.3 costs generation. A model conditioned on rarity, so that beta is chosen at sampling time, would keep one
  model; it is being worked on (`experimental/rarity-cond`).

### 4.3 The arms between APD 6.4 and 8 cm (about 1.6 mm)

- Settings per occlusion (PoseD-Flow's own protocol gives the arms 300 optimizer steps instead of 200), or a DPS weight
  per group of joints. Either is a change of the rule and has to be applied to every method alike, DPoser's
  optimization included.

### 4.4 The hybrid as a method of the protocol (done 2026-11-29: negative on the test)

- Proposed because the gains of the per-joint and per-axis noise seemed to exist only in the hybrid (DPoser's
  optimization in its z-scored axis-angle variable, RSGM as the one-step denoiser): `fact_NA_x` 81.7 mm at APD 4.37 cm
  against DPoser's own 84.2 at 5.26 (500 validation poses; section 15 of the score network report). At equal APD
  (≥ 4.0 cm) DPoser c10 has 80.6 mm: the difference was diversity.
- Result (section 25 of the score network report): RSGM's own SDS on SO(3) with the hybrid's settings is the hybrid
  (80.3 mm at APD 3.98 cm, 500 validation poses), so the hybrid is not needed as a separate method. Its front of 120
  trials on `fact_NA_x` is on par with DPoser c10 on validation (band mean 90.93 against 90.72 mm) and 93.71 mm on the
  test against 86.85 for DPoser's front (best of 10 hypervolume 54.39 against 82.04); within own SDS the per-axis noise
  gains 3.0 mm over `fact_RDW` (96.67, test). The line is closed: own SDS stays the weakest procedure for RSGM.
- Open from it: every own-SDS front of RSGM is worse on the test than on validation (+0.9 to +4.6 mm per point), the
  other procedures better or level; and DPoser's test front is mostly its full-data network (4 of 7 points), so RSGM
  c10 against DPoser c10 on the test is not measured (see 4.7).

### 4.5 The root: a score that holds away from the data at small noise (training)

- Not tried: input perturbation in training (Ning et al. 2023, DDPM-IP): the network sees x_t moved by a small extra
  rotation, x_t exp(gamma xi), with the target of the unperturbed x_t. It targets the queries off p_t that SDS, DPS and
  the sampler make. One run of `fact_RDW` is about 10 minutes, then the panel.
- In the process: denoising at 100 mm with the settings `ours` as a standard gate of every search. It is the one
  check that caught trial 15, which the rule of the joint search chose.

### 4.6 FID of generation (cheap)

- With more steps the own sampler narrows the samples (APD 14.9 to 14.4 cm, the real test poses 15.7), Heun widens
  them (16.0); FID and Wasserstein move apart (section 19 of the completion report). The lambda of 4.1, or the churn of
  EDM, chosen on validation by a rule written before, could reach DPoser's FID without losing Wasserstein, and settle
  the number of steps, left open in section 19.

### 4.7 For a fair claim of the lead (small gains, needed for a paper)

- `fact_RDW` on the full data: DPoser is trained on the full data, and DPoser c10 is 3.8 mm worse in its own method
  (84.99 against 81.19, test); RSGM gained 0.5-1 mm from full data before.
- PoseD-Flow in completion with its own optimizer (4.2).
- HPS, the second dataset of PoseD-Flow's denoising table.

## 5. Closed lines

Closed with enough evidence, not to be reopened without a new reason: richer inputs (harmonics of SO(3), pair
products, the pairs as plain rotations, MACE-lite), depth (5 blocks), residual together with LayerNorm, the time
distribution of the loss (likelihood weighting, log-normal), the z input, mirror augmentation, D-optimality and hard
example mining, the energy head as a replacement of the score, the joint search of the network and training at
the budget of 123M training poses (`2026-11-27_rsgm_joint_training_search.md`, negative).

Closed on 2026-11-29: RSGM's own SDS with the per-axis noise as a route to DPoser's front (4.4).

Still running on their own branches and not judged here: the ACE and Fisher energy line, the rarity-conditioned RSGM,
the input in every layer of TimeResNet.

Deferred by decision (2026-11-27): mixtures, ensembles and products with the network, experts per band of noise
included, until the Fisher model is exhausted.

## 6. Gaps in the record

- Completion never ran D-Flow with RiemannianAdam, and no inpainting study searched resampling above 5 (4.1, 4.2).
- The joint search of the training has its report (`2026-11-27_rsgm_joint_training_search.md`, with the 33 complete
  trials of 40 planned and the failed trials 40-51); the first version of this note said it had none.
