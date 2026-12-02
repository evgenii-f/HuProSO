# Where along the noise schedule sampling mechanisms help or hurt (guidance, churn, restart, re-noising, conditioning)

Hypothesis under test: "In conditional generation with several valid answers (inpainting), repeating
forward-noise/backward steps at high noise buys global coherence with the observation, while repeating them at
low noise only contracts samples toward a local mode (less diversity, lower mean error) without adding correct
modes."

Convention: EDM sigma (VE noise std, data std 0.5 for images) unless stated. "Verified" = read in the primary
source (abstract/HTML) in this session; "Inference" = my reasoning, not stated by the source.

## 1. Kynkaanniemi et al. 2024, "Applying guidance in a limited interval improves sample and distribution quality" (NeurIPS 2024)

### Takeaway
Classifier-free guidance (CFG) is harmful at high noise (it drops modes / pulls samples away from the data
distribution) and largely unnecessary at low noise; applying it only on a middle sigma interval improved ImageNet-512
FID from 1.81 to 1.40 (EDM2-XXL). This is direct evidence that a conditioning-strengthening mechanism acting at high
noise is what destroys diversity, which is the *opposite direction* of the hypothesis's "high noise = good" if the
re-noising at high noise is read as "stronger conditioning"; see Inferences.

### Cited Findings
- Abstract: guidance "is clearly harmful toward the beginning of the chain (high noise levels), largely unnecessary
  toward the end (low noise levels), and only beneficial in the middle." Recommend exposing the guidance interval as a
  hyperparameter in all guided diffusion models. — [arXiv 2404.07724](https://arxiv.org/abs/2404.07724)
- Chosen intervals (guidance active for sigma in (sigma_lo, sigma_hi]) and weights w — [HTML v2](https://arxiv.org/html/2404.07724v2):
  - EDM2-S, FID-optimised: (0.28, 2.90], w = 2.1
  - EDM2-S, FD_DINOv2-optimised: (0.60, 5.00], w = 3.2
  - EDM2-XXL, FID-optimised: (0.19, 1.61], w = 2.0
  - EDM2-XXL, FD_DINOv2-optimised: (0.60, 5.00], w = 2.9
  - SD-XL: (0.28, 5.42], w = 16, "chosen by visual inspection" (no FID reported for SD-XL).
  (EDM2 sigma_max = 80, so guidance is off for roughly sigma > 1.6-5, i.e. the whole high-noise part.)
- ImageNet-512 metrics, standard CFG -> limited interval — [HTML v2](https://arxiv.org/html/2404.07724v2):

  | Model | FID | FD_DINOv2 |
  |---|---|---|
  | EDM2-S | 2.23 -> 1.68 | 52.32 -> 46.25 |
  | EDM2-XXL | 1.81 -> 1.40 | 33.09 -> 29.16 |

- 1D toy with ideal denoisers: guidance at all noise levels pushes trajectories away from the data; the mechanism is
  "the unconditional trajectories effectively repelling the guided trajectories," and "the sampler drops one of the
  modes (almost) entirely." Disabling guidance at high noise restores both modes. Disabling it at low noise has "only
  a small effect on the resulting distribution." — [HTML v2](https://arxiv.org/html/2404.07724v2)
- Full-scale models: at low noise guidance is "largely unnecessary"; lowering the low cutoff has "only a modest
  effect"; for SD-XL guidance can be dropped at low noise "with no noticeable impact" while saving compute. —
  [HTML v2](https://arxiv.org/html/2404.07724v2)
- SD-XL: high-weight CFG "leads to reduced diversity and oversaturated colors"; with the limited interval "image
  diversity is preserved to a significant degree" (qualitative; quantitative recall gains are only on ImageNet). —
  [HTML v2](https://arxiv.org/html/2404.07724v2)

### Inferences
- The mode-dropping effect lives at high noise because that is where the mode (class/global layout) is decided
  (consistent with sections 4-5 below). Any mechanism that *sharpens* the conditional at high noise collapses modes;
  a mechanism that *mixes* (adds noise, re-explores) at high noise should increase mode coverage. RePaint-style
  resampling at high noise is the second kind (re-noise then denoise with the true model), not guidance, so the
  paper does not contradict the hypothesis; it constrains it: the high-noise repeats must not over-weight the
  observation (e.g. via a gradient/guidance term), or they will drop modes.
- Low-noise guidance having "small effect" matches the hypothesis's second half only partly: the paper says low-noise
  manipulation changes little, not that it contracts toward a local mode. Contraction toward a mode at low noise is
  not shown there.

### Gaps
- No per-interval precision/recall table was extracted (only FID/FD_DINOv2); the paper's recall figures were not read.
- No inpainting / inverse-problem experiments in this paper.

## 2. Karras et al. 2022 (EDM): S_churn restricted to [S_tmin, S_tmax]

### Takeaway
Stochasticity (add noise, then denoise: a Langevin-like "churn") corrects earlier errors, but too much of it gradually
loses detail, and drifts toward oversaturated colours at *very low and very high* noise levels; hence churn is enabled
only in a sigma window (ImageNet-64: sigma in [0.05, 50]) with S_noise slightly > 1. The benefit shrinks as the
model improves (harmful on the retrained CIFAR-10 model).

### Cited Findings
- Why it helps: the implicit Langevin term is "actively correcting for any errors made in earlier sampling steps";
  its discretisation "introduces error in itself." — [EDM, ar5iv](https://ar5iv.labs.arxiv.org/html/2206.00364)
- Degradation: "excessive Langevin-like addition and removal of noise results in gradual loss of detail in the
  generated images with all datasets and denoiser networks," and "a drift toward oversaturated colors at very low and
  high noise levels." Suspected cause: practical denoisers "induce a slightly non-conservative vector field" and have
  "a tendency to remove slightly too much noise." Analytical (ideal) denoisers did not show the degradation. —
  [EDM, ar5iv](https://ar5iv.labs.arxiv.org/html/2206.00364)
- Remedy: "only enabling stochasticity within a specific range of noise levels" [S_tmin, S_tmax]; loss of detail "can
  be partially counteracted by setting S_noise slightly above 1." Parameters were found "on a case-by-case basis
  using grid search." — [EDM, ar5iv](https://ar5iv.labs.arxiv.org/html/2206.00364)
- Official ImageNet-64 command (retrained EDM, 256 steps, NFE 511): `--S_churn=40 --S_min=0.05 --S_max=50
  --S_noise=1.003`. CIFAR-10, FFHQ, AFHQv2 recommended settings are deterministic. — [NVlabs/edm README](https://github.com/NVlabs/edm)
- Optimal-stochastic FIDs: CIFAR-10 VP 2.27 (NFE 383), VE 2.23 (NFE 767), ImageNet-64 1.55 (NFE 511) (pre-trained
  networks). — [EDM, ar5iv](https://ar5iv.labs.arxiv.org/html/2206.00364)
- "the relevance of stochastic sampling appears to diminish as the model itself improves"; on CIFAR-10 with the new
  training "stochastic sampling is not only unnecessary but harmful"; for retrained ImageNet-64 the optimal churn was
  "much lower" but stochastic was "clearly better than deterministic." — [EDM, ar5iv](https://ar5iv.labs.arxiv.org/html/2206.00364)
- Older diffusers Karras-VE scheduler defaults: S_churn=80, S_min=0.05, S_max=50, S_noise=1.007 (not verified against
  the paper's Table 5). — [diffusers docs](https://huggingface.co/docs/diffusers/v0.12.0/api/schedulers/stochastic_karras_ve)

### Inferences
- EDM's window cuts the *lowest* noise (sigma < 0.05, data std 0.5, i.e. imperceptible noise) and the *very highest*
  (sigma > 50). The reason for cutting low noise is a model-imperfection artefact (detail loss, colour drift), not
  mode contraction. This supports "repeats at low noise do not help" but via a different mechanism than the
  hypothesis (systematic denoiser bias accumulating, not contraction to a local mode).
- Each churn step at low noise is a few Langevin steps on an almost-unimodal local posterior: it cannot switch modes
  (the noise added is too small to cross between modes) so it can only re-sample details. This is the
  inference behind the hypothesis; EDM does not measure diversity directly.

### Gaps
- EDM paper's Table 5 (per-dataset S_churn, S_tmin, S_tmax, S_noise) was not read directly; only the README value for
  ImageNet-64 is verified.
- EDM does not measure diversity/recall as a function of churn interval.

## 3. Restart sampling (Xu et al. 2023, NeurIPS)

### Takeaway
Restart alternates large forward jumps (t_min -> t_max) with ODE backward passes; it is placed *late* (low noise)
because that is "where the accumulated error is larger", with extra intervals earlier for harder tasks. Its best
ImageNet-64 configuration spends the most repeats (K=25) on the *lowest* interval sigma in [0.06, 0.30]. This is
the strongest counter-example to the claim that low-noise repeats are useless — but it is measured by FID on
unconditional/class-conditional generation, not by mode coverage in inpainting.

### Cited Findings
- Mechanism: "ODE-samplers involve smaller discretization errors while stochasticity in SDE contracts accumulated
  errors"; Restart "alternates between adding substantial noise in additional forward steps and strictly following a
  backward ODE." — [arXiv 2306.14878](https://arxiv.org/abs/2306.14878)
- Placement: "we typically position the Restart interval towards the end of the simulation, where the accumulated
  error is larger"; multi-level Restart adds intervals earlier "alongside the interval placed towards the end." —
  [HTML v2](https://arxiv.org/html/2306.14878v2)
- K trade-off: contracted error shrinks with K, additional sampling error grows ~linearly with K, so there is a
  sweet spot; FID vs K is U-shaped, turning earlier for the stronger EDM model. A larger interval helps weaker
  models / harder datasets. — [HTML v2](https://arxiv.org/html/2306.14878v2)
- CIFAR-10 (VP, NFE 75): t_min = 0.06, t_max = 0.30, K = 10 (12th and 14th steps of the 18-step EDM schedule). —
  [HTML v2](https://arxiv.org/html/2306.14878v2)
- Stable Diffusion v1.5, w = 8: [t_min, t_max] = [0.1, 2], K = 2, 10 Heun steps per restart, 30 DDIM main steps, 132
  NFE. Restart "achieves better FID scores in most cases, given the same CLIP/Aesthetic scores" and better
  text-image alignment at equal FID; DDPM is comparable at low CLIP. — [HTML v2](https://arxiv.org/html/2306.14878v2)
- ImageNet-64 (EDM) multi-level configurations, intervals as (N_restart, K, t_min, t_max) — [HTML v2 appendix](https://arxiv.org/html/2306.14878v2):
  - NFE 623, FID 1.36: (10,3,19.35,40.79), (10,3,1.09,1.92), (7,6,0.59,1.09), (7,6,0.30,0.59), (7,25,0.06,0.30)
  - NFE 203, FID 1.46: (4,1,19.35,40.79), (4,1,1.09,1.92), (4,5,0.59,1.09), (4,5,0.30,0.59), (6,6,0.06,0.30)
  - NFE 39, FID 2.38: (3,1,19.35,40.79), (3,1,1.09,1.92), (3,1,0.06,0.30)
  Configurations were tuned manually by the heuristic that "weaker/smaller models or more challenging tasks
  necessitate a stronger Restart strength."
- Sensitivity: varying t_min with t_max = t_min + 0.3 and varying length with t_min = 0.06 both give V-shaped FID;
  too long an interval makes Restart no better than the ODE baseline on EDM. No early-vs-late ablation; "We leave the
  development of principled approaches for optimal time interval selection for future works." — [HTML v2](https://arxiv.org/html/2306.14878v2)
- No diversity metric for Stable Diffusion (FID, CLIP, Aesthetic only). — [HTML v2](https://arxiv.org/html/2306.14878v2)

### Inferences
- Restart's late placement targets *discretisation/score error* (a quality problem), not mode choice. Note that even
  its best ImageNet config keeps one high-noise interval (sigma 19-41) with K=1-3: some high-noise re-noising is
  always kept.
- In a conditional inpainting setting with a fixed observation, low-noise restarts would sharpen/fix details within
  the already-chosen mode; they cannot change the mode because the jump (sigma <= 0.3 with data std 0.5) is below
  the scale at which classes separate (section 5). This is consistent with "no new correct modes" but the "contracts
  toward a local mode" part is not shown by Restart's data.

### Gaps
- No measurement of recall/diversity as a function of restart interval position.

## 4. Noise-level roles: P2 weighting (Choi et al. 2022) and coarse-to-fine

### Takeaway
P2 places coarse features at SNR < 1e-2, perceptually rich content at SNR 1e-2..1, and imperceptible clean-up at SNR >
1; above SNR 1 stochastic reconstructions are "perceptually identical to the inputs".

### Cited Findings
- Three stages: coarse (SNR 0 to 1e-2, e.g. global colour structure), content (SNR 1e-2 to 1e0; model learns "the
  content when SNR is between 10^-2 and 10^0"), clean-up (SNR 1e0 to 1e4; for SNR > 1 "reconstructions are perceptually
  identical to the inputs"). — [P2, ar5iv](https://ar5iv.labs.arxiv.org/html/2204.00227)
- Evidence: LPIPS between noisy versions of same vs different images vs SNR; and stochastic reconstruction: corrupt x0
  to x_t, denoise, compare with x0 (qualitative fig. 2, appendix perceptual distance vs SNR). — [P2, ar5iv](https://ar5iv.labs.arxiv.org/html/2204.00227)
- Weighting: lambda'_t = lambda_t / (k + SNR(t))^gamma, k = 1, gamma = 0.5 (FFHQ, CelebA-HQ) or 1; gamma > 2 gives
  noise artefacts. — [P2, ar5iv](https://ar5iv.labs.arxiv.org/html/2204.00227)

### Inferences
- In EDM sigma with data std 0.5, SNR = 0.25/sigma^2, so SNR = 1 is sigma = 0.5 and SNR = 1e-2 is sigma = 5. So
  "content is decided" for sigma ~ 0.5..5, which coincides closely with the guidance window of Kynkaanniemi et al.
  (sigma ~ 0.2-0.6 to 1.6-5.4). Re-noising to sigma < 0.5 (SNR > 1) in an image model leaves the content fixed by
  construction (P2 stochastic-reconstruction result). For a pose prior these thresholds must be re-derived from the
  data's own scale.

### Gaps
- No spectral-autoregression paper (e.g. Dieleman's blog / Rissanen et al. inverse heat dissipation) was read in
  this session.

## 5. When is the mode decided: critical windows, phase transitions, speciation

### Takeaway
Theory and experiments agree that the class/mode is decided in a fairly narrow window at intermediate-to-high noise
(speciation time t_S = 1/2 log Lambda), after which trajectories stay in their class; low-level features keep changing
smoothly. Re-noising only to below that window cannot change the mode.

### Cited Findings
- Biroli et al. 2024: three regimes; speciation (gross structure decided, symmetry-breaking) then collapse
  (memorisation). t_S = 1/2 log Lambda, Lambda = largest eigenvalue of the data covariance (Gaussian mixtures: 1/2 log
  d). After t_S "the trajectory will remain in the same class until the end of the backward process." Cloning test:
  phi(t) = probability two trajectories cloned at t end in the same class; goes from 1/2 (t >> t_S) to 1 (t << t_S),
  t_S taken where phi ~ 0.775. Measured t_S (OU time, forward x_t = x0 e^-t + noise): MNIST 1.02, CIFAR 1.41,
  ImageNet16 0.56, ImageNet32 1.25, LSUN 2.05; collapse time ~0.60 averaged for ImageNet16/32 and LSUN. —
  [arXiv 2402.18491 HTML](https://arxiv.org/html/2402.18491)
- Sclocchi et al. 2024 (forward-diffuse to t, then denoise): the backward process "acting after a time t is governed
  by a phase transition at some threshold time"; the probability of recovering the class "suddenly drops," while
  low-level features change smoothly "across the whole diffusion process"; past the threshold "the class has changed,
  but the generated sample may still be composed of low-level elements of the initial image." Validated on
  unconditional ImageNet diffusion models. — [arXiv 2402.16991](https://arxiv.org/abs/2402.16991)
- Li & Chen 2024: "critical windows" = "narrow time intervals in sampling during which particular features of the
  final image emerge"; provably bounded for mixtures of strongly log-concave densities via inter-/intra-group
  separation; diffusion models act as hierarchical samplers that "progressively 'decide' output features over a
  discrete sequence of times." Stable Diffusion experiments suggest uses for diagnosing fairness/privacy. — [arXiv 2403.01633](https://arxiv.org/abs/2403.01633)

### Inferences
- Sclocchi's experiment *is* the "re-noise to t then denoise" operation of RePaint/Restart. It shows directly that
  re-noising to below the threshold keeps the class (no mode change, only low-level resampling), and to above it
  changes the class. This is the cleanest literature support for the hypothesis's mechanism: mode switching
  (needed for global coherence with the observation, or to find another valid completion) only happens if the
  jump reaches above the transition.
- For a mixture, t_S ~ 1/2 log Lambda: modes separated by distance D along the top eigen-direction decide at noise
  std of order D. A practical rule for a pose prior: estimate the noise level at which two completions of the same
  observation, cloned at that level, end in the same mode with probability ~0.75 (Biroli's phi test).

### Gaps
- No numerical threshold time from Sclocchi et al. was extracted (abstract only).
- Li & Chen's location of windows (early vs late) was not extracted beyond the abstract.

## 6. Re-noising inside inpainting/inverse problems (RePaint, DAPS, TD-Paint)

### Takeaway
RePaint's resampling repairs semantic incoherence (texture matches but semantics wrong) and is better than simply
using more steps; larger jumps (j=10) beat small ones (j=1), which supports the idea that coherence needs re-noising
over a long noise span. No study found tests restricting resampling to high noise only.

### Cited Findings
- RePaint: T=250, r=10 resamplings, jump j=10. Equal compute on ImageNet wide masks: slowing down (r=1, T=250..1000)
  LPIPS 0.168/0.167/0.179/0.161; resampling at T=250 with r=1..4 LPIPS 0.168/0.148/0.142/0.134; "there is no visible
  improvement at slowing down the diffusion process." — [RePaint, ar5iv](https://ar5iv.labs.arxiv.org/html/2201.09865)
- Jump length (CelebA, wide mask, r=10): LPIPS 0.088 (j=1), 0.073 (j=5), 0.068 (j=10); user votes vs LaMa 42.5%,
  45.6%, 56.3%. "better performance at applying the larger jump j=10." Small jumps give blurrier images. — [RePaint, ar5iv](https://ar5iv.labs.arxiv.org/html/2201.09865)
- Without resampling the inpainted region can match neighbouring texture but be semantically wrong; harmonisation
  saturates at ~10 resamplings; the problem persists without resampling because "it can never fully converge because
  the same issue occurs in the next step." — [RePaint, ar5iv](https://ar5iv.labs.arxiv.org/html/2201.09865)
- RePaint diversity is compared only across methods (e.g. CelebA-HQ narrow masks diversity score 23.79 vs 18.65 ICT),
  not across resampling settings; resampling is applied across the whole reverse process; the paper does not analyse
  which timesteps matter. — [RePaint, ar5iv](https://ar5iv.labs.arxiv.org/html/2201.09865)
- TD-Paint reports that inpainting diffusion models make minimal use of the input condition during the initial
  (high-noise) sampling steps (search snippet; remedy is per-pixel time conditioning). — [TD-Paint](https://arxiv.org/html/2410.09306v2)
- DAPS: standard diffusion-based inverse solvers make small changes per step, so the process "struggles to correct
  errors from earlier sampling steps"; decoupling consecutive steps so they "vary considerably" while the
  time-marginals anneal to the posterior "enables the exploration of a larger solution space, improving the success
  rate for accurate reconstructions." — [arXiv 2407.01521](https://arxiv.org/abs/2407.01521)

### Inferences
- TD-Paint's observation explains *why* high-noise repeats are needed for coherence: replacing x_t on the known region
  carries almost no information about the observation at high noise in a single pass, so the unknown region's global
  layout is chosen nearly unconditionally; repeated re-noise/denoise at high noise lets the observation propagate.
- RePaint's j=1 vs j=10 result: j=1 resampling is a local (low-amplitude) re-noising at every level, closer to
  "low-noise repeats", and gives worse LPIPS and blurrier images. This is weak, indirect support.

### Gaps
- No paper found that ablates RePaint/Restart-style resampling by noise interval in inpainting and measures
  diversity/mode coverage. This is the core missing evidence for the hypothesis.

## 7. Conditioning strength at high noise and diversity (CADS, CFG schedulers)

### Takeaway
Two independent lines show diversity is fixed at high noise: CADS weakens the condition at high noise and raises
recall strongly; monotonically *increasing* guidance schedules (weak early, strong late) consistently help.

### Cited Findings
- CADS: condition corrupted as y_hat = sqrt(gamma(t)) y + s sqrt(1 - gamma(t)) n, gamma(t) = 1 for t <= tau1, linear to
  0 at tau2, 0 above: "high corruption of y at early steps and no corruption for t<=tau1"; early on the model
  "initially only follows the unconditional score," which "ensures more exploration of the space in the early
  stages." Low diversity "predominantly arises during inference, as a significant majority of samples converge toward
  the stronger modes." Ablated tau1 in {0.2, 0.6, 0.9}, s in {0.025, 0.1, 0.25}. — [CADS HTML](https://arxiv.org/html/2310.17347v4)
- CADS vs DDPM at fixed high guidance (Recall up, mean similarity score down, Vendi up) — [CADS HTML](https://arxiv.org/html/2310.17347v4):
  ImageNet-256 (w=5) Recall 0.32 -> 0.62, MSS 0.19 -> 0.08, Vendi 5.07 -> 7.98, FID 20.83 -> 9.47;
  DeepFashion (w=4) Recall 0.02 -> 0.48; Stable Diffusion (w=9) Recall 0.25 -> 0.37. Dynamic CFG on ImageNet only
  reaches FID 18.42 / Recall 0.39. ImageNet-256/512 SOTA FID 1.70 / 2.31 (abstract). — [arXiv 2310.17347](https://arxiv.org/abs/2310.17347)
- Wang et al. 2024 (CFG weight schedulers): "Simple, monotonically increasing weight schedulers consistently lead to
  improved performances"; parametrised schedulers can do better but "do not generalize across different models and
  tasks." — [arXiv 2404.13040](https://arxiv.org/abs/2404.13040)

### Inferences
- If the observation acts strongly at high noise (guidance-like), samples collapse onto the dominant completion. For
  the hypothesis this suggests that high-noise re-noising should propagate the observation *through the model's
  prior* (RePaint-style replacement), not through a strong gradient term, to buy coherence without collapse.

### Gaps
- Default tau2 for CADS not extracted.
- Numeric schedules/diversity from Wang et al. not extracted (abstract only).

## 8. Low-noise conditioning / posterior sampling and diversity (DPS)

### Takeaway
DPS is documented to have very low sample diversity and to behave like a MAP estimator; no paper found localises
the collapse to low-noise steps specifically.

### Cited Findings
- Xu & Chi (ICLR 2025): DPS "generates high-quality samples with significantly lower diversity"; DPS behaves more like
  MAP than conditional score estimation ("As MAP estimators produce deterministic samples, the low sample diversity of
  DPS is also explained"); the mean of DPS's conditional score is ~5.86 vs ~0.40 for the unconditional score (a valid
  score has zero mean). DPS per-pixel std over 50 samples 0.0453 (ImageNet 512 super-resolution) vs much larger for
  StableSR (the extracted StableSR value 0.3939 coincides with another table entry and may be a extraction error). —
  [arXiv 2501.18913](https://arxiv.org/html/2501.18913v2)
- Only timestep finding there: "only when zeta_t=0.05 and t>=500 is the score error of DPS marginally smaller than
  that of the unconditional score" (DPS is closest to a valid score at high noise with tiny step size). — [arXiv 2501.18913](https://arxiv.org/html/2501.18913v2)

### Inferences
- A MAP-like conditional drift applied at all steps produces "lower mean error, less diversity" — the signature the
  hypothesis attributes to low-noise repeats. That the fix (DMAP) is multi-step gradient ascent at each level
  indicates the contraction is a property of strong likelihood steps, regardless of level; whether low-noise steps
  alone cause it is untested.

### Gaps
- No per-noise-level DPS diversity ablation found.

## 9. Predictor-corrector / Langevin correctors at different noise levels

### Takeaway
No source found in this session that measures the effect of Langevin corrector steps on diversity as a function of
noise level.

### Cited Findings
- None verified in this session. (From EDM: Langevin-like churn degrades detail and colours at very low and high
  noise, see section 2 — [EDM, ar5iv](https://ar5iv.labs.arxiv.org/html/2206.00364).)

### Inferences
- A corrector at low noise samples the local, nearly Gaussian posterior around the current mode; with a well-trained
  score it cannot cross to another mode in a few steps (barriers between modes are high at low noise). With a
  biased score it contracts (EDM's "removes slightly too much noise").

### Gaps
- Song et al. 2021 (score SDE) PC-sampler results (snr parameter, FID gains mainly for VE SDE) were not re-read here;
  no noise-level ablation of the corrector is known to me from a verified source.

## 10. Synthesis: what the evidence says about the hypothesis

### Takeaway
The mechanism half (high-noise re-noising is needed to change the mode or enforce global coherence) is well supported.
The low-noise half ("contracts toward a local mode") is plausible but not shown directly anywhere found.

### Inferences
- Supported (verified): mode/class is decided in a window at intermediate-high noise; re-noising to below it keeps the
  class and only resamples low-level features (Sclocchi; Biroli; P2). RePaint needs large jumps for semantic coherence
  (j=10 > j=1). Inpainting models barely use the condition early in one pass (TD-Paint).
- Supported with a caveat: conditioning applied *strongly* at high noise collapses diversity (Kynkaanniemi; CADS;
  increasing CFG schedules). High-noise repeats help only if they do not over-weight the observation.
- Not supported / partly contradicted: low-noise repeats are not useless for quality metrics. Restart puts its
  largest K at sigma 0.06-0.30 and EDM churn runs down to sigma 0.05; these lower FID by correcting accumulated
  discretisation/score error. The documented harms at low noise are detail loss and colour drift (EDM), not measured
  contraction toward a local mode.
- Missing (no source found): an interval ablation of resampling in inpainting that measures diversity/mode coverage
  and mean error separately. The hypothesis's "lower mean error, less diversity at low noise" remains an inference.
