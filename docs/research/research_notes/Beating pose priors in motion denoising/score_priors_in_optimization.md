# Getting the best point estimate from a pretrained score/diffusion prior in test-time optimization (beyond plain SDS)

Scope note. Sources marked **[fetched]** were read in this session (full text or tables). Sources marked **[not re-fetched]** are cited for well-known content of the paper (method definition, abstract-level claims) that was not re-read here; no numbers are quoted from them. Items marked **[unverified]** were only seen as search-result titles or snippets.

Notation used below: $x_t=\alpha_t x+\sigma_t\varepsilon$, $\hat\varepsilon(x_t,t)=-\sigma_t\nabla\log p_t(x_t)$. The SDS / RED-diff prior gradient is $\lambda_t(\hat\varepsilon(x_t,t)-\varepsilon)$, with the network Jacobian dropped.

---

## Q1. Variance reduction for SDS gradients (NFSD, DDS, VSD, CSD, fixed/annealed noise, SDS bridge, antithetic or multi-noise averaging, timestep annealing): what is known about accuracy?

### Takeaway
Almost all SDS-variant work (NFSD, DDS, CSD, VSD, ISM, SDS-bridge, SteinDreamer, CARV) is evaluated on text-to-3D or editing quality (CLIP, FID, user studies), not on reconstruction error. Most of these methods need a *conditional* model (a prompt, CFG or a negative prompt), so they do not carry over directly to an unconditional pose prior. The one large study of pure variance reduction (CARV, 2026) finds that it speeds up convergence but does **not** improve the converged result. For a mode-seeking L2 point estimate, the relevant levers are (a) cheap estimator tricks (multiple or antithetic noises per step, stratified t) to lower the noise floor, and (b) the timestep schedule (descending or truncated t). Distribution-matching variants (VSD) push toward *samples*, which is the wrong target for an L2 metric.

### Cited Findings
- **SDS definition.** DreamFusion's SDS gradient is $\mathbb{E}_{t,\varepsilon}[w(t)(\hat\varepsilon_\phi(z_t;y,t)-\varepsilon)\,\partial x/\partial\theta]$, with the U-Net Jacobian omitted. Timesteps are drawn from $t\sim U(0.02,0.98)$ to avoid extreme noise levels, and a very large classifier-free guidance (CFG) scale is used. — [Poole et al. 2022, DreamFusion, arXiv 2209.14988](https://arxiv.org/abs/2209.14988) [not re-fetched]
- **NFSD.** Interprets SDS as partly distilling an "undesired noise term", which is why large CFG scales are needed. NFSD removes this term with a minimal modification, at no extra cost, and works at nominal CFG. The decomposition relies on the unconditional / negative-prompt predictions of a *conditional* model. — [Katzir et al., NFSD, ICLR 2024, arXiv 2310.17590](https://arxiv.org/abs/2310.17590) [fetched abstract via search]
- **DDS.** Subtracts the SDS gradient of a reference (source image, source prompt) pair computed with the *same* $t$ and $\varepsilon$. The shared noise cancels the noisy component (a common-random-numbers control variate). This is an image-editing method. — [Hertz et al., Delta Denoising Score, ICCV 2023, arXiv 2304.07090](https://arxiv.org/abs/2304.07090) [not re-fetched]
- **CSD.** Uses only the classifier-guidance term $\hat\varepsilon(x_t,y)-\hat\varepsilon(x_t,\varnothing)$ as the gradient. It requires a conditional model. — [Yu et al., Classifier Score Distillation, ICLR 2024, arXiv 2310.19415](https://arxiv.org/abs/2310.19415) [not re-fetched]
- **VSD.** Replaces $\varepsilon$ with the score of a second (LoRA) model fitted to the *distribution of current renders*. SDS is the special case where the variational distribution is a single Dirac particle. VSD's goal is that the particles' distribution matches the prior, i.e. it is a sampler. — [Wang et al., ProlificDreamer, NeurIPS 2023, arXiv 2305.16213](https://arxiv.org/abs/2305.16213) [not re-fetched]
- **SDS as a bridge.** SDS approximates a Schrödinger-bridge step from the current ("source") distribution to the target distribution. Its artefacts come from approximating the source score by the pure noise $\varepsilon$; a better calibrated source score reduces them. — [McAllister et al., "Rethinking Score Distillation as a Bridge Between Image Distributions", ECCV 2024, arXiv 2406.09417](https://arxiv.org/abs/2406.09417) [not re-fetched]
- **Fixed / inverted noise.**
  - SDS behaves like DDIM, except that the noise term is *resampled* every step instead of being inferred. Replacing the random $\varepsilon$ with DDIM-inverted noise reduces over-smoothing. — [Lukoianov et al., "Score Distillation via Reparametrized DDIM", NeurIPS 2024, arXiv 2405.15891](https://arxiv.org/html/2405.15891v3) [seen via search]
  - Diverse Score Distillation ties each sample to a fixed ODE starting point to reduce the variance coming from fresh noise. — [Diverse Score Distillation](https://www.researchgate.net/publication/386977458_Diverse_Score_Distillation) [unverified]
- **Control variates.** SteinDreamer reduces the variance of SDS gradients with Stein-identity control variates and reports faster convergence for text-to-3D. — [Wang et al., SteinDreamer, arXiv 2401.00604](https://arxiv.org/abs/2401.00604) [not re-fetched]
- **CARV (2026), the largest variance-reduction study.** It splits SDS gradient variance into an across-render term and a within-render term from $(t,\varepsilon)$: $\sigma_A^2/R+\sigma_W^2/(RK)$. It re-noises each render $K$ times, importance-samples $t\propto p\cdot w_{SDS}$, and stratifies $t$ by inverse CDF.
  - Effective compute multiplier for SDS at $K=8$: 2.63× (reuse only), 3.29× (importance weighting + stratification).
  - For DMD distillation, gradient variance falls 3.4–16× (parameter-gradient variance about 32×), but "the same techniques cut gradient variance by an order of magnitude but do not improve downstream FID".
  - Gains are faster convergence, not a better converged result.
  - — [Bettencourt et al., "Variance Reduction for Gradients from Diffusion Teachers" (CARV), arXiv 2605.21489](https://arxiv.org/html/2605.21489) [fetched]
- **Timestep schedule, RED-diff (images).** Descending $t$ from $T$ to 1 "clearly beats" random, ascending and mini-batch schedules (no numbers given in the text). Batch size 25 "smears the fine texture details". — [Mardani et al., RED-diff, ICLR 2024, arXiv 2305.04391](https://ar5iv.labs.arxiv.org/html/2305.04391) [fetched]
- **Timestep schedule, DPoser (pose prior, AMASS motion denoising, σ = 40 mm, MPJPE / MPVPE).**
  - Truncated linear descent of $t$ from 0.2 to 0.05: 19.87 / 38.21.
  - Uniform: 20.80 / 39.72.
  - Fixed $t$: 22.54 / 45.69.
  - Random: 23.87 / 43.33.
  - A multi-step (HiFA-style) denoising variant was worse.
  - — [Lu et al., DPoser, arXiv 2312.05541](https://arxiv.org/html/2312.05541) (Table 7, Table S-1) [fetched]
- **Annealed timestep schedule in VSD.** ProlificDreamer narrows the $t$ range toward small $t$ later in optimization. — [ProlificDreamer, arXiv 2305.16213](https://arxiv.org/abs/2305.16213) [not re-fetched; exact schedule not quoted]
- **Multi-view averaging of SDS gradients.** MV-SDI averages gradients over K views and finds the variance reduction "far from the σ²/K ideal". — [MV-SDI, arXiv 2606.29964](https://arxiv.org/html/2606.29964) [unverified, search snippet]

### Inferences
- **Why $-\varepsilon$ matters.** $\mathbb{E}_\varepsilon[\varepsilon]=0$, so in the SDS residual $\hat\varepsilon(x_t,t)-\varepsilon$ the $-\varepsilon$ term adds no bias; it is a *control variate*. At small $t$, $\hat\varepsilon(x_t,t)\approx\varepsilon+O(\sigma_t)$, so the residual variance comes from how much the score changes across the noise ball. This is why a narrow small-$t$ window (our 0.02–0.06) already has low variance. It also suggests our re-tuning of the window gave nothing because the variance at that $t$ is already small relative to Adam's normalized step jitter.
- **Antithetic noise pairs.** Using $(\varepsilon,-\varepsilon)$ makes the $-\varepsilon$ terms cancel exactly, and the first-order (odd in $\varepsilon$) part of $\hat\varepsilon(\alpha x\pm\sigma\varepsilon)$ cancels too. Only even-order terms remain. On SO(3)^J the analogue is $R\exp(\pm\omega)$ with $\omega$ drawn from IGSO(3). This costs 2 network calls (about 2–4 ms per step for us) and is the cheapest plausible variance reduction for our prior. No paper measured it on an inverse problem (see Gaps).
- **K noises per step.** Averaging K noises per step (CARV-style re-noising) lowers the Adam noise floor at K times the network cost, which is affordable at 1–2 ms per call. CARV's evidence says this mostly buys speed, so a gain in final MPJPE would only appear if our runs are noise-floor-limited (test: rerun the final round with K = 4–8 and compare).
- **Not applicable as-is.** NFSD, CSD and DDS need a conditional model or a reference pair. VSD targets sampling (worse for L2, see Q4). None maps directly onto an unconditional per-frame SO(3)^J prior.
- **Fixed noise.** Fixed noise per frame turns the gradient into a deterministic but biased one: the score at the shifted point $\alpha x+\sigma\varepsilon_{\text{fixed}}$. Unless it is averaged over several fixed noises (which is just quasi-Monte-Carlo), it is unlikely to help an L2 metric. RED-diff found that removing the noise injection entirely makes iterates stall (see Q3).

### Gaps
- I found no paper measuring reconstruction error (PSNR/MSE) for antithetic noise, common random numbers or K-noise averaging inside SDS / RED-diff for inverse problems.
- Sahin et al., "Variance Reduction for Non-Log-Concave Sampling with Applications to Inverse Problems" (PMLR v337, 2026) reports that variance reduction improves sample quality at a fixed gradient budget, but this is for samplers. I did not read its numbers. — [PMLR v337](https://proceedings.mlr.press/v337/sahin26a.html) [unverified]
- No accuracy-oriented study of NFSD, CSD or SDS-bridge exists for unconditional priors.

---

## Q2. RED and RED-diff: timestep weighting, comparison with DPS/ΠGDM/DiffPIR on PSNR-type metrics; is RED-diff our SDS loss, and which knobs made it work?

### Takeaway
RED-diff *is* the same estimator as our SDS prior term. It sets the variational $\sigma\to0$ (a point estimate), drops the Jacobian, and uses the gradient $\mathbb{E}_{t,\varepsilon}[\lambda_t(\hat\varepsilon-\varepsilon)]$. What made it work:
- descending $t$;
- weighting $\lambda_t=\lambda\,\sigma_t/\alpha_t$ (i.e. $1/\mathrm{SNR}$; best for PSNR);
- Adam(0.9, 0.99) with a *small* learning rate (better PSNR);
- initialization from the measurement;
- about 1000 steps.

It beats DPS/ΠGDM/DDRM on PSNR, and an independent benchmark (InverseBench) and a 2026 follow-up (OptDiff) confirm it is among the most accurate solvers on PSNR. The ingredients beyond our setup are the schedule over a wide t range, normalization / adaptive weighting, momentum and preconditioning.

### Cited Findings
- **RED (classic).** Regularizer $\rho(x)=\tfrac12x^\top(x-f(x))$, with gradient $x-f(x)$ under local homogeneity and a symmetric denoiser Jacobian. — [Romano, Elad, Milanfar 2017, arXiv 1611.02862](https://arxiv.org/abs/1611.02862) [not re-fetched]
  - Practical denoisers lack symmetric Jacobians, so RED algorithms do not minimize the stated objective. Reehorst & Schniter re-interpret RED via score matching. — [Reehorst & Schniter 2019, arXiv 1806.02296](https://arxiv.org/abs/1806.02296) [not re-fetched]
- **RED-diff objective.** $\min_\mu\|y-f(\mu)\|^2+\mathbb{E}_{t,\varepsilon}[2\omega(t)(\sigma_v/\sigma_t)^2\|\hat\varepsilon(x_t;t)-\varepsilon\|^2]$ with $x_t=\alpha_t\mu+\sigma_t\varepsilon$ — [RED-diff](https://ar5iv.labs.arxiv.org/html/2305.04391) [fetched]
  - The derivation of the regularizer gradient assumes the variational $\sigma=0$, and Algorithm 1 optimizes only $\mu$, so it is a point estimate.
  - The gradient is $\mathbb{E}[\lambda_t(\hat\varepsilon-\varepsilon)]$, and the score "is not differentiated during the optimization".
  - The paper says it "bears resemblance" to the DreamFusion/ProlificDreamer distillation losses.
- **RED-diff weighting and optimizer.** — [RED-diff](https://ar5iv.labs.arxiv.org/html/2305.04391) [fetched]
  - $\lambda_t=\lambda/\mathrm{SNR}_t=\lambda\,\sigma_t/\alpha_t$, with $\lambda=0.25$ on all tasks.
  - Weighting ablation: linear ($1/\mathrm{SNR}$) is best for PSNR; square-root decay ($1/\sqrt{\mathrm{SNR}}$) is best for KID.
  - Adam (0.9, 0.99), initialized from the degraded input.
  - Learning rate: 0.1–0.5 across tables. A smaller lr (about 0.05) "gives better reconstruction" (PSNR); a larger one (0.5) gives better KID.
  - SGD with momentum 0.9 is comparable to Adam; plain SGD is more step-size sensitive.
  - Extra passes over the denoisers bring "negligible improvement".
- **RED-diff step count (inpainting, λ = 0.25, lr = 0.25).** PSNR 18.83 at 10 steps, 23.13 at 100, 23.86 at 1000. — [RED-diff Table 6](https://ar5iv.labs.arxiv.org/html/2305.04391) [fetched]
- **RED-diff vs posterior samplers (ImageNet 256), PSNR / SSIM / LPIPS.** — [RED-diff Tables 1, 3, 5](https://ar5iv.labs.arxiv.org/html/2305.04391) [fetched]

  | Task | RED-diff | DPS | ΠGDM | DDRM |
  |---|---|---|---|---|
  | Inpainting | 23.29 / 0.87 / 0.10 | 21.27 / 0.67 / 0.26 | 20.30 / 0.82 / 0.12 | 20.72 / 0.83 / 0.14 |
  | 4× super-resolution | 25.95 / 0.75 / 0.25 | 24.83 / 0.71 / 0.16 | 25.25 / 0.73 / 0.15 | 25.32 / 0.72 / 0.23 |
  | Noisy inpainting (σ_v = 0.1), PSNR only | 18.92 | 16.98 | 16.15 | — |

  - RED-diff is worse on LPIPS for super-resolution: higher PSNR, lower perceptual quality.
  - Speed: 0.05 s/step vs 0.23 s for DPS, because no Jacobian is needed.
- **RED-diff caveat on its own claims.** The paper says it "is mode-seeking in nature and promotes MAP solutions". It claims insensitivity to initialization and step size, in contrast to DPS. — [RED-diff](https://ar5iv.labs.arxiv.org/html/2305.04391) [fetched]
- **Independent benchmark (InverseBench, linear inverse scattering, 360 receivers), PSNR / SSIM.** — [Zheng et al., InverseBench, ICLR 2025, arXiv 2503.11043](https://arxiv.org/html/2503.11043) [fetched]
  - RED-diff 36.56 / 0.981; DAPS 34.64; DiffPIR 34.24; PnP-DM 33.91; DPS 32.06; FISTA-TV 32.13.
  - At 60 receivers, DPS has the higher PSNR (27.37 vs 27.07) but worse SSIM and data misfit.
  - On compressed-sensing MRI: RED-diff 29.36 vs DPS 26.13 and DiffPIR 28.31 PSNR. A supervised E2E-VarNet reaches 33.40.
- **OptDiff (2026), a RED-diff-based optimizer.** — [Oscanoa et al., "Principled Design of Diffusion-based Optimizers for Inverse Problems", arXiv 2605.11506](https://arxiv.org/html/2605.11506) [fetched]
  - Principled noise-schedule endpoints ($\sigma_{max}$, $\sigma_{min}$ from tolerances), normalized updates and "greedy-optimal" λ weighting.
  - fastMRI R = 8 PSNR: 34.93 vs RED-diff 31.92, DAPS 31.66, DPS 28.94.
  - Ablation at R = 8: greedy λ 34.78; best fixed SNR weighting (linear) 34.39.
  - Momentum / polynomial preconditioning at NFE 20: vanilla 29.9 → momentum 31.7 → preconditioned 32.3. At NFE 100: 33.4 → 34.5.

### Inferences
- **Our loss is RED-diff.** Our "SDS term with $t$ in a narrow small window, fresh noise, Adam" is RED-diff restricted to a small-$t$ window. The differences from RED-diff's recipe are:
  - (i) RED-diff sweeps $t$ *descending over the whole schedule*. Large $t$ supplies global, coarse corrections and small $t$ supplies the final local refinement. In our denoising problem the initialization (noisy joints → IK) is already close, which is probably why the narrow small-$t$ window works.
  - (ii) $\lambda_t\propto\sigma_t/\alpha_t$ is nearly constant across our narrow window, so the weighting choice barely matters there.
  - (iii) RED-diff's finding that a smaller lr gives better PSNR matches the noise-floor picture (Q6).
- **Untried knobs that the literature supports.** A coarse-to-fine *descending* window with the window's upper end higher in the first round (cf. DPoser's 0.2 → 0.05 and Laumont's coarse-to-fine ε in Q3), per-step gradient normalization with adaptive λ (OptDiff), and momentum / preconditioning. Expected gains are probably small, since the noise-window re-tuning was already negative.

### Gaps
- RED-diff reports no numeric ablation for the weighting / schedule in the text (figures only).
- RED-diff has no pure Gaussian-denoising experiment.
- No paper isolates the window width at small $t$ for low-dimensional data.

---

## Q3. Score/denoiser at the clean estimate (t → 0), Tweedie regularizers, PnP-ADMM/HQS with diffusion denoisers, exact log-density priors (probability-flow ODE): when does MAP with an exact prior beat score distillation?

### Takeaway
A deterministic Tweedie regularizer $(x-D_\varepsilon(x))/\varepsilon$ is the zero-variance limit of our SDS term (evaluated at the clean $x$, no noise injection). PnP-SGD shows it works with good initialization and a small fixed noise level, and coarse-to-fine annealing only matters from a bad start. Exact-density MAP via the probability-flow ODE is 2–3 orders of magnitude more expensive per step, and there is no evidence that it improves point-estimate accuracy. The surrogate ELBO (= weighted denoising loss, i.e. SDS-type) gives comparable results. There is also a warning: the *exact* high-density modes of diffusion models are atypical (blank or cartoon-like images), so exact-prior MAP with a strong weight risks over-regularizing toward "average" poses.

### Cited Findings
- **PnP-SGD (MAP with a denoiser prior).** — [Laumont et al., "On MAP estimation with PnP priors and SGD", arXiv 2201.06133](https://ar5iv.labs.arxiv.org/html/2201.06133) [fetched]
  - Update: $X_{k+1}=X_k-\delta_k\nabla F-(\delta_k/\varepsilon)(X_k-D_\varepsilon(X_k))+\delta_kZ_{k+1}$. The prior gradient is Tweedie's $(x-D_\varepsilon(x))/\varepsilon$ with a fixed $\varepsilon=(5/255)^2$.
  - Step: constant burn-in step, then $\delta_k\propto(k-n_{burnin})^{-0.8}$.
  - Denoising σ = 30/255: PnP-SGD 27.65 dB vs PnP-ADMM 27.37.
  - Deblurring: 29.88 vs 29.73.
  - Inpainting from a *random* init: fixed ε 23.43 vs coarse-to-fine ε 26.32.
  - Inpainting from a TV-L2 init: 26.01 vs 26.34. From an oracle init with fixed small ε: 26.67.
  - For denoising, "a TV−L2 initialization is sufficient to reach virtually the same reconstruction quality as the oracle initialization".
- **Approximation error in ε.** The approximate posterior's error vanishes as ε → 0. The bias bound grows with the denoiser error divided by ε, i.e. denoiser imperfections matter more at small ε. — [Laumont et al., arXiv 2201.06133](https://ar5iv.labs.arxiv.org/html/2201.06133) [fetched]
- **RED-diff without noise.** Removing the noise injection, or using only the $t=0$ (or only the $t=500$) denoiser, left iterates "stuck" near the masked input (inpainting). RED-diff attributes its navigation toward the prior to the noise injection. — [RED-diff Appendix D.5](https://ar5iv.labs.arxiv.org/html/2305.04391) [fetched]
- **Exact vs surrogate log-prior (Feng & Bouman).** — [Feng & Bouman, "Variational Bayesian imaging with an efficient surrogate score-based prior", arXiv 2309.01949](https://arxiv.org/html/2309.01949) [fetched]
  - The exact $\log p$ via the probability-flow ODE needs "hundreds to thousands" of ODE steps per evaluation.
  - Time per step, surrogate vs exact: 0.029 vs 19.5 s at 16×16; 0.038 vs 41.9 s at 32×32; 0.090 vs 123 s at 64×64. The exact prior ran out of memory beyond 64×64 on 4×48 GB GPUs.
  - The surrogate is the ELBO = negative denoising score-matching loss, with importance-sampled $t$.
  - Bimodal toy, KL: DPI + exact 0.030; DPI + surrogate 0.037; DPS (oracle weight) 0.064.
  - Denoising / deblurring: the two priors give "comparable image quality".
  - Both are variational inference, not MAP.
  - Exact prior in DPI: [Feng et al., "Score-based diffusion models as principled priors for inverse imaging", ICCV 2023, arXiv 2304.11751](https://arxiv.org/abs/2304.11751) [not re-fetched]
- **High-density regions.** Mode-tracking / high-density sampling of diffusion models gives images of higher likelihood that look "cartoon-like" or blank (blurry at high noise), although no training example looks like that. — [Karczewski, Heinonen, Garg, "Diffusion Models as Cartoonists: The Curious Case of High Density Regions", ICLR 2025, arXiv 2411.01293](https://arxiv.org/abs/2411.01293v4) [search abstract]
- **Convergent PnP.** Gradient-step denoisers ($D=I-\nabla g$) make PnP converge to a stationary point of an explicit MAP objective. — [Hurault et al., ICLR 2022, arXiv 2110.03220](https://arxiv.org/abs/2110.03220) [not re-fetched]
- **DiffPIR (HQS with a diffusion denoiser) on InverseBench.** 34.24 dB on scattering vs RED-diff 36.56, and 28.31 vs 29.36 on CS-MRI. — [InverseBench](https://arxiv.org/html/2503.11043) [fetched]
  - Method paper: [Zhu et al., DiffPIR, arXiv 2305.08995](https://arxiv.org/abs/2305.08995) [not re-fetched]
- **Pre-DreamFusion SDS-type prior.** Graikos et al. used a diffusion model as a plug-and-play prior by optimizing $x$ under the denoising loss $\|\varepsilon-\hat\varepsilon(x_t,t)\|^2$ plus a constraint, with $t$ annealed from large to small. — [Graikos et al., NeurIPS 2022, arXiv 2206.09012](https://arxiv.org/abs/2206.09012) [not re-fetched]

### Inferences
- **Evaluating at the clean estimate.** In expectation, the SDS gradient at level $t$ is (up to scale) the gradient of $\mathbb{E}_\varepsilon\log p_t(\alpha_t x+\sigma_t\varepsilon)$, a doubly smoothed log-prior. The noise-free Tweedie version evaluates $\nabla\log p_t$ at $x$ directly, singly smoothed and with zero variance. It feeds the network an input that is "too clean" for level $t$. In high dimension that input is out of distribution; for ~60-dimensional pose data the noise-norm concentration is much weaker, so the mismatch is milder. Two cheap things to try:
  - (a) $\hat\varepsilon(x,t)$ evaluated at the clean $x$ (deterministic) for the final round;
  - (b) a mix: SDS early, deterministic Tweedie late.

  Both remove the stochastic floor at the price of a bias. Laumont's numbers suggest that with good initialization (our case: noisy joints) a small fixed level is enough.
- **Exact-prior MAP via the ODE likelihood.** On SO(3)^J this needs a divergence estimate (Hutchinson) and adjoint gradients. With a 1–2 ms network and about 100–1000 ODE steps per evaluation, that is about 0.1–2 s per gradient: feasible for small studies but ~100–1000× our current cost. The literature gives no accuracy argument for it. The cartoonist result warns that the global density mode is a bad target; a weak small-$t$ local regularizer avoids it.
- **ADMM/HQS with the diffusion denoiser as the prox.** This is plausible only at a fixed small noise level (the DiffPIR-style annealed version is what was already negative for us). With Gaussian measurements on joints, the data prox is cheap only in joint space, not in rotation space, so ADMM adds little over the gradient method.

### Gaps
- No paper directly compares exact-ODE-likelihood MAP with SDS / RED-diff on a point-estimate metric.
- I did not find PnP-ADMM with a diffusion denoiser at a fixed small σ evaluated against RED-diff on PSNR.
- The pose-specific effect of evaluating the score at clean inputs is untested in the literature.

---

## Q4. MMSE vs MAP under L2 metrics: averaging stochastic runs, Langevin then averaging, Polyak/EMA iterate averaging, ensembles; quantitative evidence

### Takeaway
Under an L2 metric the target is the posterior mean. A single *exact* posterior sample has exactly twice the MMSE ($\sqrt2$, about +41% RMSE). Averaging K samples gives $(1+1/K)\cdot$MMSE. The averaged Langevin chain (PnP-ULA MMSE) beat PnP-SGD MAP by 0.8–2.7 dB on inpainting with the same denoiser prior, and was mixed (−0.6 to +0.7 dB) on deblurring, at a cost of 10⁵–10⁶+ iterations. For our MAP-like SDS optimizer, averaging over seeds or over the trajectory (Polyak/EMA) removes optimizer jitter, not posterior spread. That is cheap and should be tried first. A true MMSE estimate needs a mixing sampler run around the MAP solution, followed by averaging.

### Cited Findings
- **Theory: posterior sampling costs 2× MMSE.**
  - "The MSE achieved by posterior sampling is precisely twice the Minimum MSE (MMSE)". PMRF, which first predicts the posterior mean and then transports it, achieves lower MSE than posterior sampling at perfect perceptual quality. — [Ohayon, Michaeli, Elad, Posterior-Mean Rectified Flow, ICLR 2025, arXiv 2410.00418](https://arxiv.org/html/2410.00418v3) [search snippet]
  - Perception–distortion theory: the MSE penalty for perfect perceptual quality is at most a factor 2 (3 dB). — [Blau & Michaeli, "The Perception-Distortion Tradeoff", CVPR 2018, arXiv 1711.06077](https://arxiv.org/pdf/1711.06077) [search snippet]
- **MMSE by Langevin + ergodic averaging vs MAP, same denoiser prior, PSNR.** — [Laumont et al., PnP-ULA, SIAM J. Imaging Sci. 2022, arXiv 2103.04715](https://ar5iv.labs.arxiv.org/html/2103.04715) [fetched]
  - **Inpainting, PnP-ULA vs PnP-SGD:**

    | Image | PnP-ULA | PnP-SGD |
    |---|---|---|
    | Cameraman | 25.06 | 23.94 |
    | Simpson | 30.62 | 28.90 |
    | Traffic | 26.90 | 24.20 |
    | Alley | 27.74 | 26.45 |
    | Bridge | 26.16 | 24.71 |
    | Goldhill | 26.76 | 25.96 |

  - **Deblurring:** PnP-ULA (α = 1) vs the best PnP-SGD:

    | Image | PnP-ULA | Best PnP-SGD |
    |---|---|---|
    | Cameraman | 30.50 | 30.73 |
    | Simpson | 34.26 | 33.52 |
    | Traffic | 29.90 | 29.42 |
    | Alley | 28.98 | 29.26 |
    | Bridge | 28.28 | 28.04 |
    | Goldhill | 27.72 | 28.27 |

    The authors blame the losses on slow chain convergence.
  - **Cost:** 25×10⁶ iterations in the convergence study. PSNR stabilizes in about 10⁵ iterations for some images and needs over 10⁶ for others. The quality "comes at the cost of a much higher computation time".
  - **Conclusion of the authors:** sampling beats MAP when the chain explores the posterior correctly.
- **Ergodic-average error bound.** The error of Monte Carlo averages from the chain scales as $1/(n\delta)$ plus bias terms. — [PnP-ULA, arXiv 2103.04715](https://ar5iv.labs.arxiv.org/html/2103.04715) [fetched]
- **Averaging diffusion posterior samples in practice.** It improves PSNR/SSIM/LPIPS at the cost of diversity and FID. Papers average 4–30 samples. One paper found its point estimate beats a 30-sample MMSE approximation, plausibly because 30 samples are too few, and notes the cost (30 samples = 9000 iterations). — Search synthesis over [Statistical benchmark for DPS algorithms, arXiv 2509.12821](https://arxiv.org/pdf/2509.12821), [arXiv 2405.17456](https://arxiv.org/html/2405.17456v4), [InvFussion, arXiv 2504.01689](https://arxiv.org/html/2504.01689v1) [unverified individually; snippets only]
- **Sample averaging in deblurring.** Whang et al. report a perception–distortion curve whose low-distortion end is their sample-averaged estimate ("Ours-SA"). The PSNR axis spans roughly 31.6–33.2 dB, but the exact SA gain was not extracted. — [Whang et al., "Deblurring via Stochastic Refinement", CVPR 2022, arXiv 2112.02475](https://arxiv.org/abs/2112.02475v2) [search snippet]
- **Iterate averaging, classical result.** Polyak–Ruppert averaging of SGD iterates attains the optimal asymptotic rate under noisy gradients. — [Polyak & Juditsky 1992, SIAM J. Control Optim.](https://doi.org/10.1137/0330046) [not re-fetched]
  - Constant-learning-rate SGD has a stationary distribution around the optimum whose covariance scales with the learning rate and the gradient-noise covariance. — [Mandt, Hoffman, Blei 2017, arXiv 1704.04289](https://arxiv.org/abs/1704.04289) [not re-fetched]

### Inferences
- **Formula.** For K i.i.d. exact posterior samples, the error of their average is $\mathbb{E}\|\bar x_K-x\|^2=\mathrm{MMSE}\,(1+1/K)$. In RMSE terms (MPJPE behaves roughly like RMSE): +41% for K = 1, +12% for K = 4, +6% for K = 8. A single sample from a perfect sampler should therefore lose clearly to a good point estimate. This alone can explain our negative reverse-process (DPS/DiffPIR) results, before any guidance approximation error.
- **MAP vs MMSE for our posterior.**
  - σ = 40 mm: the per-frame posterior over poses given 22 joints is probably near-unimodal and close to Gaussian, so MAP ≈ MMSE and averaging can mostly remove optimizer noise.
  - σ = 100 mm: the posterior is wider, possibly skewed or multimodal (twist ambiguities about bone axes are unobserved by joint positions). MMSE could beat MAP there, as PnP-ULA beat PnP-SGD on inpainting, the most ambiguous task.
- **Cheap experiments, in order of cost.**
  1. EMA / Polyak averaging of the poses over the last ~30–50% of the last round. Average in a tangent space (or by quaternion averaging), not raw axis-angle. Zero network cost.
  2. Average the outputs of K independent SDS runs (different noise seeds): K× cost, reduces optimizer noise.
  3. Short Langevin (ULA) around the final MAP iterate with the same loss (add $\sqrt{2\delta}\,\xi$ noise, data term at the true σ), averaging the chain. This is a real MMSE estimate. With 60 frames batched and a 1–2 ms network, 10³–10⁴ steps cost seconds.

  For (3) the data-term temperature must be correct: weight $1/(2\sigma^2)$ in joint space. The tuned loss weights of our current method are not a calibrated likelihood.
- **Ensembles.** Ensembles of score models average out network error (an epistemic, not posterior, effect). I found no quantitative evidence for inverse problems.

### Gaps
- I found no clean published PSNR-vs-K curve for averaging diffusion posterior samples. Snippets point to a "Posterior-DDIM" paper with such a plot (arXiv 2607.19333, unverified).
- No quantitative study of Polyak/EMA averaging in SDS / RED-diff optimization was found.
- No evidence was found on ensembles of score networks for inverse-problem accuracy.

---

## Q5. Is there evidence that a diffusion prior used as a weak regularizer at small noise beats full posterior sampling on point-estimate metrics, and why?

### Takeaway
Yes, consistently:
- RED-diff (a mode-seeking variational point estimate) beats DPS/ΠGDM/DDRM on PSNR by about 0.6–2 dB;
- RED-diff-type optimizers top PSNR in InverseBench and OptDiff (2026);
- in pose completion, DPoser's SDS-style optimization beats DPS/MCG/ScoreSDE inpainting by 5–15 mm mean MPJPE;
- making DPS *more* MAP-like (explicit gradient ascent) improves PSNR by 1–2 dB.

The reasons are (i) the 2× MSE penalty of sampling, (ii) prior-dominated trajectories in guided samplers when the likelihood step is mis-scaled, and (iii) Tweedie approximation errors at large t. Our negative reverse-process result fits this picture.

### Cited Findings
- **RED-diff vs samplers.** RED-diff PSNR is higher than DPS / ΠGDM / DDRM on inpainting (23.29 vs 21.27 / 20.30 / 20.72), super-resolution (25.95 vs 24.83 / 25.25 / 25.32) and noisy inpainting (18.92 vs 16.98 / 16.15). — [RED-diff](https://ar5iv.labs.arxiv.org/html/2305.04391) [fetched]
- **DPS behaves like MAP.** — [Xu et al., "Rethinking Diffusion Posterior Sampling: From Conditional Score Estimator to Maximizing a Posterior", ICLR 2025, arXiv 2501.18913](https://arxiv.org/html/2501.18913v2) [fetched]
  - Evidence: its "score" deviates from a true conditional score more than the unconditional score does, and has a mean of 5.86 vs about 0.40 for a valid score. Its per-pixel std over 50 samples is 0.045 vs 0.39 for a conditional model.
  - Explicit MAP (multi-step gradient ascent + projection, "DMAP") raises PSNR over DPS: SR×8 22.33 → 23.52; Gaussian deblurring 23.05 → 24.86; non-linear deblurring 23.34 → 24.99.
  - LPIPS and FID improve too.
- **Pose completion (AMASS, S = 10 hypotheses, MPJPE min / mean, mm).** — [DPoser Table S-6](https://arxiv.org/html/2312.05541) [fetched]

  | Occlusion | DPoser | DPS | MCG | ScoreSDE |
  |---|---|---|---|---|
  | Left leg | 35.37 / 74.01 | 40.51 / 104.32 | 49.04 / 106.37 | 48.73 / 106.32 |
  | Arms | 51.27 / 81.76 | 60.63 / 119.85 | 66.17 / 127.72 | 66.89 / 127.86 |

  - The authors argue that iterative multi-step denoising inside each optimization step "may cause error accumulations".
- **Guided samplers are fragile.** For DAPS on full-waveform inversion, "minor adjustments in step size" yield either unconditional samples or complete failure. Methods with more gradient queries (DAPS, PnP-DM) are more accurate on closed-form forward models but "perform poorly" with PDE forward models. — [InverseBench](https://arxiv.org/html/2503.11043) [fetched]
- **RED-diff on InverseBench.** RED-diff 36.56 vs DAPS 34.64 vs PnP-DM 33.91 vs DPS 32.06 (scattering, 360 receivers). — [InverseBench](https://arxiv.org/html/2503.11043) [fetched]
- **OptDiff.** OptDiff (RED-diff-based) 34.93 vs DAPS 31.66 vs DPS 28.94 PSNR (fastMRI R = 8). — [OptDiff, arXiv 2605.11506](https://arxiv.org/html/2605.11506) [fetched]
- **DMPlug.** Optimizing the initial noise through the whole (few-step) deterministic reverse process, i.e. MAP in seed space, beats the state of the art by about 1 dB PSNR (linear) and about 3.5 dB (nonlinear), with early stopping against noise overfitting. These are the authors' own claims. — [Wang et al., DMPlug, NeurIPS 2024, arXiv 2405.16749](https://arxiv.org/html/2405.16749v2) [search snippet]
- **Counterpoint.** A *well-mixed* MMSE sampler with ergodic averaging can beat MAP (PnP-ULA inpainting, Q4). — [PnP-ULA](https://ar5iv.labs.arxiv.org/html/2103.04715) [fetched]

### Inferences
- **Why SDS wins.** The comparison that matters is "single (approximate) posterior sample" vs "point estimate". A single exact sample loses $\sqrt2$ in RMSE; approximate guided samplers lose more because their errors at large t push toward the prior's typical set (our observed "pull towards typical poses"). A small-t SDS regularizer only corrects locally around the data-driven initialization. It never moves the estimate through the high-noise, prior-dominated regime, which keeps it MAP/MMSE-like.
- **What would beat SDS.** Not a better sampler but (a) a better point estimate of the same posterior: averaging (Q4), or MAP with lower optimizer noise (Q6). Option (b) is seed-space MAP (DMPlug-style) with a few-step ODE: per frame, 3–5 network calls plus backprop per step is cheap for us. It constrains the solution to the model's range, but the risk of "typical-pose" bias remains (untested on poses).

### Gaps
- No pose- or motion-denoising paper compares averaged posterior samples with SDS optimization.
- DMPlug's numbers are not independently reproduced in the sources found.

---

## Q6. Optimizer issues: Adam vs natural-gradient / Gauss–Newton for SDS-regularized objectives; learning-rate and step schedules; the stochastic-gradient noise floor

### Takeaway
Direct evidence is thin.
- RED-diff: SGD with momentum ≈ Adam, and a smaller lr gives better PSNR.
- OptDiff: momentum (+1.8 dB) and polynomial preconditioning (+2.4 dB at 20 NFE; +1.1 dB at 100 NFE) help, together with normalized gradients and adaptive λ.
- PnP-SGD: Robbins–Monro decay $\delta_k\propto k^{-0.8}$ after burn-in to converge to MAP.

I found no paper on natural-gradient or Gauss–Newton for SDS. The noise floor of constant-lr stochastic optimization is a known effect, removed by step decay or iterate averaging.

### Cited Findings
- **RED-diff optimizer findings.** SGD with momentum 0.9 is comparable to Adam; plain SGD is more step-size sensitive. A smaller lr (about 0.05) gives better PSNR; a larger lr (0.5) gives better KID. Adam (0.9, 0.99), 1000 steps. — [RED-diff](https://ar5iv.labs.arxiv.org/html/2305.04391) [fetched]
- **OptDiff.** — [OptDiff, arXiv 2605.11506](https://arxiv.org/html/2605.11506) [fetched]
  - Update normalization ("unit-gradient normalization") makes the updates invariant to monotone reparameterizations of the data and prior terms.
  - A "common descent" condition picks λ from the cosine between the data and prior gradients.
  - Momentum: 29.9 → 31.7 PSNR at NFE 20. Polynomial preconditioning: 32.3 at NFE 20; 33.4 → 34.5 at NFE 100.
- **PnP-SGD step schedule.** Constant burn-in step $\delta_0=\delta_{stable}/6$, then $\delta_k=\delta_0(k-n_{burnin})^{-0.8}$. The burn-in stops when the PSNR change falls below a threshold; 5,000–25,000 iterations. — [Laumont et al., arXiv 2201.06133](https://ar5iv.labs.arxiv.org/html/2201.06133) [fetched]
- **Variance reduction mainly accelerates.** Reducing gradient variance by an order of magnitude did not improve converged FID in DMD. — [CARV, arXiv 2605.21489](https://arxiv.org/html/2605.21489) [fetched]
- **Constant-step SGD as a sampler.** Constant-step SGD behaves like a sampler whose stationary spread scales with the step size times the gradient-noise covariance. Averaging or decay is needed for a point estimate. — [Mandt et al. 2017, arXiv 1704.04289](https://arxiv.org/abs/1704.04289); [Polyak & Juditsky 1992](https://doi.org/10.1137/0330046) [not re-fetched]

### Inferences
- **Adam and the noise floor.** With a noise-dominated SDS gradient, Adam's per-coordinate normalization keeps the step at about lr even when the expected gradient is about zero. The final iterate then jitters by ~lr per coordinate (in axis-angle radians) around the optimum. Our final Gaussian temporal smoothing partly averages this jitter out. Explicit remedies, all cheap:
  - (a) cosine or linear lr decay to about 0 in the last round;
  - (b) Polyak/EMA averaging (Q4);
  - (c) K noises per step or antithetic pairs (Q1) in the last round;
  - (d) switching the last round to a deterministic Tweedie prior (Q3).

  Diagnostic: run the final round twice with different seeds. If the two outputs differ in MPJPE-space by more than about 1–2 mm, the noise floor is a real term in our ~15 mm error.
- **Gauss–Newton / Levenberg–Marquardt.** Our data term is a least-squares in joint positions, so GN/LM on the data term plus the (Jacobian-free) prior gradient as an extra force is natural; no literature tests it. GN preconditioning would mostly fix the conditioning of the axis-angle → joint map (kinematic-chain scaling), which Adam handles crudely per coordinate. OptDiff's preconditioning gains suggest conditioning matters.
- **Natural gradient on SO(3)^J.** Riemannian / Lie-algebra updates (left-multiplied $\exp$ steps) avoid axis-angle singularities near π. That matters more for σ = 100 mm, where large corrections occur.

### Gaps
- No paper studies Adam vs natural-gradient or Gauss–Newton for SDS / RED-diff objectives.
- No measurement of the SDS noise floor's contribution to final error was found.
- OptDiff's preconditioner details beyond "polynomial" were not extracted.

---

## Q7. Overall assessment: which techniques are plausible for our setting (low-dimensional SO(3)^J data, Gaussian joint noise, L2 metric, 1–2 ms network)?

### Takeaway
Ranked by expected value per unit of effort (all inferences, grounded in the findings above):
1. Remove the optimizer noise floor: lr decay plus Polyak/EMA averaging plus a few antithetic or K-noise samples in the last round.
2. A true MMSE estimate via short Langevin around the SDS solution plus chain averaging, which matters most at σ = 100 mm.
3. A coarse-to-fine *descending* t-window per round (RED-diff / DPoser style) and normalized-gradient / adaptive-λ weighting (OptDiff).
4. A deterministic Tweedie (noise-free) prior in the final round.
5. Seed-space MAP (DMPlug) or Gauss–Newton data steps, as exploratory options.

Not recommended: NFSD, CSD and DDS (need conditioning), VSD (a sampler), exact ODE-likelihood MAP (100–1000× cost; high-density modes are atypical), and more reverse-process samplers (2× MSE penalty).

### Cited Findings
- 2× MSE of posterior sampling: [Ohayon et al., ICLR 2025](https://arxiv.org/html/2410.00418v3); [Blau & Michaeli 2018](https://arxiv.org/pdf/1711.06077)
- Averaged Langevin MMSE vs MAP (+0.8 to +2.7 dB on inpainting): [PnP-ULA](https://ar5iv.labs.arxiv.org/html/2103.04715)
- Descending / truncated t schedules (DPoser motion denoising MPJPE 19.87 truncated vs 20.80 uniform vs 22.54 fixed): [DPoser](https://arxiv.org/html/2312.05541); [RED-diff](https://ar5iv.labs.arxiv.org/html/2305.04391)
- Smaller lr gives better PSNR in RED-diff: [RED-diff](https://ar5iv.labs.arxiv.org/html/2305.04391)
- Momentum, preconditioning and adaptive λ gains (up to +2.4 dB at low NFE): [OptDiff](https://arxiv.org/html/2605.11506)
- Variance reduction helps speed more than the converged result: [CARV](https://arxiv.org/html/2605.21489)
- Exact-prior cost of 19.5–123 s/step vs 0.03–0.09 s for the surrogate: [Feng & Bouman](https://arxiv.org/html/2309.01949)
- High-density modes are cartoon-like: [Karczewski et al., ICLR 2025](https://arxiv.org/abs/2411.01293v4)
- Fixed small ε with good init is enough for PnP-SGD MAP: [Laumont et al.](https://ar5iv.labs.arxiv.org/html/2201.06133)

### Inferences
- **Context.** DPoser's published AMASS motion-denoising numbers (40 mm: 19.87 MPJPE; 100 mm: 33.18) are above our current ~15 / ~26 mm. Our pipeline is therefore already past the published SDS baseline, and the remaining gains are likely to come from estimator quality (noise floor, MAP → MMSE), not from a different prior-usage paradigm. — [DPoser Table 5, S-2](https://arxiv.org/html/2312.05541)
- **Where the gains should show.** At σ = 40 mm the posterior is narrow, so averaging mainly removes optimizer jitter; expected gain is small (sub-mm to ~1 mm). At σ = 100 mm the posterior spread is larger and the MAP–MMSE gap could be several mm. This is where Langevin-plus-averaging is most worth testing, using a calibrated data temperature.
- **Protocol.** Per the project rules, any of these should be chosen on validation motions and tested once.

### Gaps
- No pose- or motion-specific literature evaluates MMSE-by-averaging, antithetic SDS or a deterministic Tweedie prior.
- All gain estimates above are reasoned, not measured.
- Coverage of 2026 work relies on a few arXiv items (CARV, OptDiff, MV-SDI, Sahin et al.). Other late-2026 work on score-distillation point estimation may exist that searches did not surface.
