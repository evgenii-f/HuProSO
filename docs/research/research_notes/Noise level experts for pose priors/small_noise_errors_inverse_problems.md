# Motivation for small-noise experts: where score networks err along the noise schedule, why it matters for completion / inverse problems, and whether DSM loss predicts it

Convention: "low / small noise" = small t (end of sampling), "high noise" = large t. Markers:
**[paper]** = read in the paper text this session (arXiv HTML / PDF); **[abstract]** = read only in the
arXiv abstract page; **[secondary]** = from a search snippet, model card or docs, not the paper;
**[memory]** = from prior knowledge, NOT re-verified this session. "Inference" = my reasoning, not a source.

Our finding being motivated (SO(3)^J pose score prior): cloning diagnosis puts completion errors mainly at
t < 0.1; a copy fine-tuned only on a low-noise band improves test completion by 3.7-5.7 mm MPVPE; its held-out
DSM gets slightly worse, its training DSM much better; unconditional (FID-like) metrics unchanged; log-likelihood
rises; an all-t control fine-tuned for the same steps gains about a third; validation gain << test gain.

Related notes: `../Resampling restricted to high noise/noise_interval_effects.md` (guidance interval, EDM churn,
P2, critical windows, DPS) and `../Resampling restricted to high noise/pose_motion_completion.md` (DPoser
truncated schedule, other pose priors).

## Summary table

| Work (year) | What it measures | Finding (short) | Relation to our story | Check |
|---|---|---|---|---|
| Karras et al., EDM (2022) | per-sigma loss after training | loss reducible only at intermediate sigma; low sigma "difficult and irrelevant" (for FID) | supports: low-noise error is hard to train away and invisible to FID | [paper] |
| Karras et al., EDM (2022), sampler | Langevin churn at different sigma | denoiser removes slightly too much noise; drift at very low and high sigma; churn restricted to [S_tmin, S_tmax] | supports: low-noise denoiser flaws surface when re-noising (RePaint-like completion) | [paper] |
| Kim et al., Soft Truncation (2022) | NLL vs FID as function of truncation eps | density estimation driven by small t, sample generation by large t | supports: likelihood up, FID unchanged | [abstract] |
| Yang et al., Lipschitz singularities (2023) | Lipschitz const. of net in t near 0 | infinite near t=0; fix by sharing conditioning on small-t intervals | supports: small t is structurally hard for one shared net | [abstract] |
| Ning et al., Elucidating exposure bias (2024) | train/sample input mismatch per step | variance error largest at end of sampling; eps predictions near t=0 very bad | supports: errors accumulate into the low-noise end | [paper] |
| Xu et al., Optimal loss value / DOL (2025) | gap actual vs optimal DSM loss per sigma | gap largest at intermediate log sigma in [-2, 2]; gap near critical sigma anti-correlates with FID, smaller-noise gap correlates positively | mixed: largest reducible error is intermediate, but small-noise fit matters for quality | [paper, partly] |
| Niedoba et al. (2024/25) | net vs empirical-optimal denoiser MSE per t | nets agree at small and large t; large errors around t in [0.3, 10] | contradicts "largest error at small noise" (in images) | [paper] |
| Xu et al., Stable Target Field (2023) | variance of DSM targets | largest at intermediate noise | neutral: small-noise targets are low-variance | [abstract] |
| Bonnaire et al. (2025) | train/test loss at t=0.01, FID, memorization fraction | after tau_mem train loss falls, test loss rises; FID flat | strongly matches our DSM signature (train much better, held-out slightly worse, FID flat) | [paper] |
| Biroli et al., Dynamical regimes (2024) | backward dynamics with empirical score | collapse onto training points at small t | supports: low-noise band is where memorization lives | [abstract/secondary] |
| Shah et al., Ambient creativity (2025) | theory + training on noisy data | memorization only necessary at low noise | supports: low-band fine-tune = more memorization by design | [abstract] |
| Kadkhodaie et al. (2024) | train/test denoising PSNR vs sigma vs N | in the memorization-to-generalization transition, test PSNR improves first at small noise | nuance: small-noise denoising generalizes most easily | [paper, caption] |
| Kaiser & Kollmann (2026) | train/val denoising gap per noise | progressive overfitting gap at intermediate noise | nuance: gap is not only at small noise | [abstract] |
| Gu et al. (2023/TMLR 2025); Yoon et al. (2023) | memorization vs dataset size, training length | memorization rises with more epochs / less data | supports: extra low-band steps memorize more | [secondary] |
| Song et al., ML training (2021) | likelihood weighting | weighting improves NLL | supports likelihood-at-low-noise link | [abstract]; FID effect [memory] |
| Kingma et al., VDM (2021) | continuous VLB | VLB invariant to schedule except endpoint SNRs | background: likelihood = weighting choice | [memory] |
| Kingma & Gao (2023) | weighting functions | diffusion objectives = weighted ELBOs over noise levels | background | [abstract] |
| Choi et al., P2 (2022) | loss weighting by SNR | down-weighting small-noise (imperceptible detail) stages improves FID | supports FID insensitivity to low noise | [secondary] |
| Lu et al., ODE ML (2022) | DSM vs ODE likelihood | first-order DSM does not bound ODE likelihood | explains "held-out DSM worse but log-lik up" | [abstract] |
| Kynkaanniemi et al. (2024) | CFG per noise interval | guidance harmful at high, unnecessary at low noise | tension: for soft guidance low noise does little | [abstract] |
| Lu et al., DPoser (2023/24) | timestep schedule for pose optimization | truncated t in [0.2, 0.05] beats uniform; pose gains come from small t | supports for pose domain (but excludes t < 0.05) | [paper] |
| Burns & Fridovich-Keil (2026) | DPS-style samplers, finite-sample lens | failures from likelihood approx. at intermediate t; sensitive to early stopping | different error source; partly orthogonal | [abstract] |
| Balaji et al., eDiff-I (2022) | experts per noise interval | experts fine-tuned from shared model; low/mid/high experts | precedent for low-noise expert (generation only) | [secondary] |
| Podell et al., SDXL refiner (2023) | separate low-noise model | refiner specialised on first 200 noise scales, SDEdit | precedent (generation only) | [secondary] |
| Wan 2.2 (2025) | MoE by SNR | high-noise and low-noise experts | precedent (generation only) | [secondary] |
| Go et al., Negative transfer (2023) | task affinity across t | affinity falls with noise-level gap; interval clustering helps | explains why all-t control gains less | [abstract] |

No work was found that fine-tunes or trains a separate low-noise model specifically for inverse problems /
posterior sampling / completion (see Q3, Gaps).

## Q1. Where along the schedule is the score / denoiser error largest?

### Takeaway
For images, the *reducible* error (vs. the optimal denoiser) and the train/val gap are largest at
**intermediate** noise; at small noise the x-space error is small but hard to reduce, the network is singular in
t, eps-predictions are bad, and sampling errors accumulate toward the end. So the literature supports
"small-noise error is hard to train away and is invisible to FID", not "small-noise error is the largest". Our
claim should be phrased as "the most consequential for completion", not "the largest".

### Cited findings
- **EDM (Karras, Aittala, Aila, Laine, NeurIPS 2022)** [paper, Sec. 5 and Fig. 5a]. Per-sigma loss after
  training: significant reduction only at intermediate noise; at very low noise it is
  "difficult and irrelevant to discern the vanishingly small noise component"; at high noise targets approach the
  dataset mean. Hence log-normal p_train, which puts little training mass on the lowest sigmas.
  Sampler, Sec. 4: Langevin-like churn causes gradual loss of detail and colour drift "at very low and high
  noise levels"; they attribute it to a slightly non-conservative denoiser that tends to remove slightly too much
  noise, and restrict churn to [S_tmin, S_tmax], with S_noise > 1.
  https://arxiv.org/abs/2206.00364
  - Relation: "irrelevant" is relative to FID. A training distribution tuned for FID leaves the lowest band
    relatively under-trained; a completion task can care about exactly that band. The churn observation matters
    for RePaint-type completion, which re-noises repeatedly.
- **EDM2 (Karras et al., CVPR 2024)** [memory; PDF fetch refused]. Learns a per-sigma uncertainty u(sigma) that
  rebalances the loss across noise levels during training. https://arxiv.org/abs/2312.02696
- **Soft Truncation (Kim, Shin, Song, Kang, Moon, ICML 2022)** [abstract]. Truncation eps sets the NLL/FID
  trade-off; density estimation is dominated by small diffusion time, sample generation by large time; score
  estimation at small t is the hard part ("high precision score estimation"). https://arxiv.org/abs/2106.05527
- **Lipschitz singularities (Yang et al., arXiv 2023, ICLR 2024 [memory for venue])** [abstract]. Networks have
  an (empirically and theoretically) infinite Lipschitz constant in t near 0; E-TSDM shares the time condition
  over small-t sub-intervals and improves FID. https://arxiv.org/abs/2306.11251
  - Relation: one shared network has to bend sharply near t=0; a band-specific copy relieves this (inference).
- **Elucidating the exposure bias (Ning, Li, Su, Salah, Ertugrul, ICLR 2024)** [paper]. Variance error of
  multi-step sampling grows toward the end of sampling (low noise); eps predictions near t=0 have loss orders of
  magnitude larger than elsewhere (they fit epsilon scaling excluding those steps). https://arxiv.org/abs/2308.15321
- **Diagnosing via the optimal loss value (Xu, Luo, Wang, He, Liu, arXiv 2025)** [paper, first part]. Estimate the
  irreducible DSM loss per sigma; CIFAR-10 models leave the largest gap at intermediate log sigma in [-2, 2];
  the gap near the critical sigma correlates *negatively* with FID, positively only at smaller noise; they
  propose a schedule emphasising the positively correlated region. https://arxiv.org/abs/2506.13763
  - Relation: mixed. Largest reducible error is intermediate; but better fit at smaller noise does track better
    sample quality in images, which contrasts with our "FID unchanged". (In our low-dimensional pose space the
    "smaller-noise" region of their plot may already be our t < 0.1; inference.)
- **Mechanistic generalization (Niedoba et al., arXiv 2024)** [paper, Sec. 3, Fig. 2]. Compares four networks to
  the optimal empirical denoiser over t in [0.01, 100]: low error at small and large t, large around t in
  [0.3, 10]. https://arxiv.org/abs/2411.19339
  - Contradicts "largest error at small noise" for images. Note: agreement with the *empirical* denoiser at
    small t means the networks behave like the memorizing optimum there, not that they are correct off-data.
- **Stable Target Field (Xu, Tong, Jaakkola, ICLR 2023)** [abstract]. DSM target variance is largest at
  intermediate noise where several modes compete. https://arxiv.org/abs/2302.00670
- **Structural memorization (Kaiser & Kollmann, arXiv 2026)** [abstract]. Progressive overfitting of the denoising
  objective opens a train/val gap at intermediate noise. https://arxiv.org/abs/2603.13419

### Inferences
- Pose space (about 3J dims on SO(3)^J) is low-dimensional and the data dense; the regime where sigma is below
  the typical spacing of poses, i.e. where the empirical score becomes irregular, sits at larger t than in
  images. So "t < 0.1" in our schedule may correspond to the "smaller-noise" side of image studies, not to the
  "vanishing noise" EDM calls irrelevant.

### Gaps
- No paper reports per-sigma error separately for the conditional (inpainting) vs unconditional task.

## Q2. Memorization at small noise; held-out vs training DSM

### Takeaway
The signature we see (train DSM at low t much better, held-out slightly worse, FID flat) is the textbook onset
of memorization at low noise (Bonnaire et al. 2025). The literature says this is where memorization lives and
that FID does not see it. None of it says memorization at low noise *helps* conditional tasks; that part of our
result is new and needs its own check.

### Cited findings
- **Why diffusion models don't memorize (Bonnaire, Urfin, Biroli, Mezard, NeurIPS 2025 oral)** [paper]. Train and
  test losses tracked at fixed t = 0.01. Beyond a critical training time train loss keeps falling while test loss
  rises; FID reaches its minimum at tau_gen and stays flat; memorization fraction rises after tau_mem
  (tau_mem grows linearly with n). Mechanism: irregularity of the empirical score at low noise.
  https://arxiv.org/abs/2505.17638
  - Strong support for reading our DSM numbers as "extra low-band training moved the net toward the empirical
    score"; also explains FID flat.
- **Dynamical regimes (Biroli, Bonnaire, de Bortoli, Mezard, Nature Comms 2024)** [abstract/secondary]. With the
  exact empirical score, backward trajectories collapse onto training points at a collapse time (small t);
  avoiding it needs data exponential in dimension. https://arxiv.org/abs/2402.18491
- **Does generation require memorization? (Shah, Kalavasis, Klivans, Daras, arXiv 2025)** [abstract]. Memorization
  is only necessary for denoising at low noise scales; training on noisy data at high noise reduces copying
  without quality loss. https://arxiv.org/abs/2502.21278
- **Kadkhodaie, Guth, Simoncelli, Mallat (ICLR 2024)** [paper, Fig. 1 caption, Sec. 2.2]. Train/test PSNR vs noise
  vs N: small N memorizes (test poor at all noise); in the transition, test improves first at small noise;
  at N = 1e5 train and test match at all noise. https://arxiv.org/abs/2310.02557
  - Nuance: small-noise denoising is the easiest to generalize; our held-out DSM getting slightly worse in the
    low band says our fine-tune overshoots into memorization there.
- **Gu et al., On memorization (TMLR 2025)** [secondary]: memorization ratio grows with training epochs and smaller
  data. https://arxiv.org/abs/2310.02664. **Yoon, Choi, Kwon, Ryu (ICML 2023 workshop)** [secondary]: models
  generalize when they fail to memorize. https://mlanthology.org/icmlw/2023/yoon2023icmlw-diffusion
- **Marion & Wu (position, arXiv 2026)** [abstract]: memorization and generalization are incompatible in diffusion
  models; focus on the pre-memorization phase. https://arxiv.org/abs/2605.06077

### Inferences
- AMASS-like training sets are dense with near-duplicate frames; a low-band denoiser that snaps toward training
  poses may give completions that are closer to real poses (lower MPVPE) even though held-out DSM worsens.
  Test: nearest-training-pose distance of completions, and gain vs. test pose's distance to the training set.
- Validation gain << test gain is not explained by any source. Candidates: different overlap of validation and
  test subjects with training poses (memorization helps more where test poses lie near training poses), or
  selection noise. Inference only.

## Q3. Does low-noise behaviour matter for likelihood / conditional sampling but not FID?

### Takeaway
Likelihood: yes, well established (small t dominates density estimation; weighting decides the trade-off).
FID: largely insensitive to the lowest band (EDM, P2, Soft Truncation), with the DOL paper as a partial
counter-example. Conditional sampling: evidence is indirect. For soft guidance (CFG) low noise does little; for
pose optimization (DPoser) the useful band is small t; for DPS the main known failure is at intermediate t.

### Cited findings
- **Song, Durkan, Murray, Ermon, ML training of score-based models (NeurIPS 2021)** [abstract]. Likelihood
  weighting makes DSM an upper bound on NLL and consistently improves NLL. That it slightly worsens FID and needs
  importance sampling in t because the weighted loss is high-variance near t=0: [memory].
  https://arxiv.org/abs/2101.09258
- **VDM (Kingma, Salimans, Poole, Ho, NeurIPS 2021)** [memory]. The continuous-time VLB is invariant to the noise
  schedule except for the SNR at its endpoints. https://arxiv.org/abs/2107.00630
- **Kingma & Gao (NeurIPS 2023 [memory for venue])** [abstract]. Common objectives are weighted integrals of ELBOs
  over noise levels; monotonic weightings = ELBO with Gaussian noise augmentation. https://arxiv.org/abs/2303.00848
- **Nichol & Dhariwal, Improved DDPM (ICML 2021)** [memory]. The first few (lowest-noise) steps carry most of the
  VLB; L_vlb improves NLL, L_simple gives better FID; L_hybrid as compromise. https://arxiv.org/abs/2102.09672
- **Soft Truncation** (see Q1) [abstract]: small t -> NLL, large t -> FID.
- **P2 weighting (Choi et al., CVPR 2022)** [secondary]. Small-noise stages clean up imperceptible details;
  down-weighting them improves FID. https://arxiv.org/abs/2204.00227
- **Lu et al., ML training for score-based diffusion ODEs (ICML 2022)** [abstract]. First-order DSM is not enough to
  maximize ODE likelihood; the ODE NLL is bounded by first-, second- and third-order score errors.
  https://arxiv.org/abs/2206.08265 ; follow-up Zheng et al. 2023 https://arxiv.org/abs/2305.03935 [secondary].
  - Relation: if our log-likelihood is ODE-based, "held-out DSM slightly worse, log-likelihood higher" is not a
    contradiction; DSM is not the ODE likelihood (a smoother / more conservative field can raise it).
- **Guidance in a limited interval (Kynkaanniemi et al., NeurIPS 2024)** [abstract]. CFG harmful at high noise,
  unnecessary at low noise, useful in the middle. https://arxiv.org/abs/2404.07724
  - Tension: for *soft* conditioning the low band contributes little. Completion with hard constraints
    (replacement / RePaint) differs: the free joints must agree with the clamped ones at the final low-noise
    steps, where only the unconditional score acts (inference).
- **DPoser (Lu et al., arXiv 2023, v2 2024)** [paper]. For optimization-based pose tasks, truncated timesteps in
  [0.2, 0.05] beat uniform scheduling; pose data gains its refinement from small t, unlike images. Pose
  completion MPJPE (S=10) min/mean: truncated 35.37/74.01 vs uniform 42.72/75.70. https://arxiv.org/abs/2312.05541
  - Supports the pose-specific claim that small t is where the prior does the work; note DPoser avoids t < 0.05.
- **Finite-sample lens on posterior samplers (Burns & Fridovich-Keil, arXiv 2026)** [abstract]. DPS-style failures
  come from likelihood approximations with wrong posterior spread at intermediate t; sensitivity to the early
  stopping time. https://arxiv.org/abs/2605.30330
  - Different error source (likelihood term, not prior score); our cloning diagnosis isolates the prior.
- **Ambient / EDM / DOL** see Q1-Q2.

### Gaps
- No paper measures how per-band score error transfers into inpainting / completion error. Our cloning
  diagnosis appears to be new as a method.

## Q4. Separate or fine-tuned models for low noise

### Takeaway
Noise-band experts fine-tuned from a shared model are an established idea for **generation** (eDiff-I, SDXL
refiner, Wan 2.2), with multi-task arguments (negative transfer) for why one net is suboptimal. I found **no**
work that adds a low-noise expert to improve inverse problems / posterior sampling / completion. Closest:
timestep-aware restoration (TASR) and test-time adaptation of the whole prior. This is a gap, i.e. novelty for
us, with the caveat that searching may have missed something.

### Cited findings
- **eDiff-I (Balaji et al., arXiv 2022)** [secondary]. Experts initialised from a baseline trained on all noise,
  split recursively; final system: low-noise, intermediate and high-noise experts. Motivation: behaviour (text
  use) changes along sampling. https://arxiv.org/abs/2211.01324
- **SDXL refiner (Podell et al., arXiv 2023 / ICLR 2024 [memory for venue])** [secondary]. Separate model in the
  same latent space, specialised on the first 200 discrete noise scales, applied via SDEdit after the base model;
  preferred in user study. https://arxiv.org/abs/2307.01952
- **Wan 2.2 (Alibaba, 2025)** [secondary, model card/docs; no paper ablation]. High-noise expert (layout) and
  low-noise expert (detail), switch at an SNR threshold. https://huggingface.co/Wan-AI/Wan2.2-T2V-A14B
- **Addressing negative transfer (Go et al., NeurIPS 2023)** [abstract]. Diffusion = multi-task learning over noise
  levels; task affinity falls as the gap in noise level grows; interval clustering + MTL methods help.
  https://arxiv.org/abs/2306.00354
  - Supports: an all-t fine-tune spends its steps on tasks that interfere; a band fine-tune does not (our
    control gains a third).
- **Min-SNR weighting (Hang et al., ICCV 2023)** [memory]: conflicting gradients across timesteps slow training.
  https://arxiv.org/abs/2303.09556
- **E-TSDM** (Q1): shares conditioning on small-t intervals, a light form of specialisation.
- **Inverse problems, closest found:** TASR, timestep-aware super-resolution, trains modules per denoising stage
  [secondary] https://arxiv.org/abs/2412.03355 ; test-time adaptation of priors (patch-based TTA, Deep Diffusion
  Image Prior, STAR) adapt the whole network, not a noise band [secondary].
  Consistent Diffusion Models (Daras et al., 2023) [abstract] train on drifted samples to reduce sampling drift,
  not band-specific. https://arxiv.org/abs/2302.09057

## Q5. Does DSM loss predict sample or downstream quality?

### Takeaway
No reliable link. The held-out DSM can move the opposite way to sample quality (Bonnaire: test loss at t=0.01
rises while FID stays flat), the per-sigma loss gap correlates with FID with a sign that depends on the noise
region (DOL), and likelihood and FID trade off (Soft Truncation, Improved DDPM). Nothing tests DSM against
inverse-problem quality; our result (held-out DSM worse, completion better) adds that case.

### Cited findings
- Bonnaire et al. 2025 [paper]; Xu et al. DOL 2025 [paper]; Soft Truncation [abstract]; EDM per-sigma loss
  [paper]; Lu et al. 2022 [abstract] (see above).
- **Theis, van den Oord, Bethge, "A note on the evaluation of generative models" (ICLR 2016)** [memory]: likelihood
  and sample quality are largely independent. https://arxiv.org/abs/1511.01844
- Optimizer benchmark for diffusion (arXiv 2609.23055) [secondary, snippet only]: loss nearly identical across
  optimizers while FID differed. https://arxiv.org/abs/2609.23055

## Synthesis: how the literature supports or contradicts our story

Supports
1. Low-noise accuracy is hard to obtain with standard training and invisible to FID (EDM, Soft Truncation, P2,
   Lipschitz singularity, exposure bias at the end of sampling).
2. Our DSM pattern (train much better, held-out slightly worse, FID flat) is the known low-noise memorization
   signature (Bonnaire et al. 2025; Biroli et al. 2024; Shah et al. 2025).
3. Likelihood depends on small t (Soft Truncation, Song 2021, VDM); "log-likelihood rises while held-out DSM
   slightly worse" is consistent if likelihood is ODE-based (Lu et al. 2022).
4. Band experts fine-tuned from a shared model work in generation (eDiff-I, SDXL refiner, Wan 2.2), and
   negative transfer (Go et al. 2023) explains why the all-t control gains less.
5. Pose-specific: DPoser finds the useful band for pose optimization at small t.

Contradicts or qualifies
1. In images the largest reducible error and train/val gap are at intermediate noise (Niedoba, DOL, Kaiser &
   Kollmann, Stable Target Field). Phrase as "most consequential for completion", not "largest".
2. DOL finds that better small-noise fit *does* improve FID in images; our FID-like metric not moving may reflect
   metric insensitivity in pose space.
3. For soft guidance the low band contributes little (Kynkaanniemi 2024); DPS failures are mainly at intermediate
   t (Burns & Fridovich-Keil 2026). Our case is hard-constraint completion, a different mechanism.
4. No source says that memorization at low noise helps a conditional task; "memorization helps completion"
   is our hypothesis and needs a nearest-neighbour check.
5. Nothing in the literature explains validation gain << test gain.

Suggested checks (inference): per-t held-out DSM vs an empirical-optimal estimate (DOL-style) for base vs expert;
nearest-training-pose distance of completions and of test vs validation poses; ODE likelihood vs ELBO for both
models.
