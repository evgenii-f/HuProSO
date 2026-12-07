# Noise-level experts in diffusion / score / flow models: prior art

Notes compiled 2026-12-07. Scope: general ML (images, video, robotics, time series), not pose priors.

**Our setup, for comparison.** One score network on SO(3)^J trained on all t in [0, 1]. A diagnosis put its
errors at small noise (t < 0.1). Copies of the trained network are fine-tuned only on narrow, log-spaced low-noise
bands (E1 for the smallest t, E2, E3 for t in 0.02-0.06). At sampling exactly one network acts at each t (hard
cascade; a soft blend at band edges gave nothing extra). A control fine-tuned for the same number of steps on all t
gains only about a third as much. Gains appear in conditional sampling (completion with guidance / RePaint), not in
unconditional sample quality; log-likelihood rises. Expert fits training poses better and validation poses slightly
worse in DSM loss.

**Verification legend.** "Verified" = read from the arXiv abstract or the paper's HTML (ar5iv / arxiv.org/html) in
this session, through a fetch tool that summarises pages (so numbers are as reported by that read, not re-checked
against PDFs line by line). "Unverified" = from search snippets, secondary pages or memory; treat as a lead only.

Columns used in each section: **Split** (how the noise range is divided), **Experts** (how obtained),
**Motivation**, **Measured / found**, **Closeness to ours**.

---

## 1. eDiff-I (Balaji et al., NVIDIA, 2022)

- Paper: "eDiff-I: Text-to-Image Diffusion Models with an Ensemble of Expert Denoisers",
  https://arxiv.org/abs/2211.01324 (v1 Nov 2022). Project: https://research.nvidia.com/labs/dir/eDiff-I
- **Split.** EDM-style noise sigma with a log-normal training density p(sigma). Binary tree: level-l node E^l_i is
  trained on the i-th of 2^l intervals of **equal probability mass** under p(sigma); index 0 = lowest noise. They grow
  the tree mainly from the left-most (lowest-noise) and right-most (highest-noise) nodes, because intermediate
  intervals "do not contribute much". Final 64x64 base model, Config-D: 3 experts = E^9_511 (top 1/512 of the
  training mass, highest noise), E^3_0 (bottom 1/8 of the mass, lowest noise), and one expert for everything in
  between. Config-C: 2 experts (E^9_511 + complement). SR256: 2 experts E^1_0, E^1_1 (halves by mass). Verified.
- **Experts.** One model trained on all noise levels, then children initialised from the parent and fine-tuned on
  their interval (ablation: split at 500K iterations, children 50K, grandchildren another 50K, total 600K). Same
  architecture for all experts. Verified.
- **Motivation.** Behaviour changes along sampling: text cross-attention is strong at high noise (where the image
  layout forms) and almost ignored at low noise (switching the prompt in the last 7% of denoising has no visible
  effect). Right-most (high-noise) expert is needed for text alignment; left-most (low-noise) expert "to get sharp
  results". Capacity grows while sampling cost stays that of one network. Verified.
- **Measured / found.** 2-expert ensemble at 600K iterations beats the single-model baseline trained to 800K over the
  whole FID-CLIP trade-off curve (COCO, Visual Genome): a step-matched-or-better control showing that the split, not
  extra steps, helps. COCO zero-shot FID: Config-A 7.35, B 7.26, C 7.11, D 6.95 (the text says 7.04 for D; internal
  inconsistency). Conditional = text-to-image; no inverse problems. Switching between experts is by interval; no
  blending is described (I could not find an explicit statement on hard vs soft switching). Verified.
- **Closeness: high.** Same recipe (shared base, fine-tuned copies on noise intervals, one network per step) and an
  explicit low-noise expert motivated by sharpness. Differences: intervals by equal training mass, not by a
  diagnosis of errors; gains claimed mainly from the high-noise side (text alignment); evaluation is unconditional /
  text-conditional FID-CLIP, not inverse problems.

## 2. ERNIE-ViLG 2.0 mixture of denoising experts (Feng et al., Baidu, 2022; CVPR 2023)

- Paper: https://arxiv.org/abs/2210.15257
- **Split.** 1000 timesteps split **uniformly into 10 blocks** of 100 consecutive steps; expert index = floor(t/100).
  Verified.
- **Experts.** Stage 1: one U-Net + text encoder trained 350K steps. Stage 2: 10 U-Net experts (2.2B each)
  initialised from the stage-1 U-Net and trained 90K steps; text encoder shared. About 24B parameters total, one
  expert active per step. Verified.
- **Motivation.** Denoising differs by stage (layout near T, details near 0); one set of parameters for both may be
  suboptimal; scale parameters without raising inference cost. Verified.
- **Measured / found.** MS-COCO zero-shot FID-30k: 1 expert (3.5B) 8.07 vs 10 experts (24B) 7.23; with reranking
  7.62 vs 6.75. Fig. 5b: more experts better (no numbers in text). App. D.2: 1 expert trained on 400M samples is about
  equal to 2 experts at 200M each early on and falls behind later (a sample-matched control). Text-to-image only.
  Verified.
- **Closeness: medium.** Same "fine-tuned copies of a shared base, one active per step" pattern; but uniform split,
  no diagnosis, no low-noise focus, comparison not parameter-matched.

## 3. MEME: Multi-Architecture Multi-Expert diffusion (Lee et al., 2023; AAAI 2024)

- Paper: https://arxiv.org/abs/2306.04990
- **Split.** N = 4 uniform, disjoint timestep intervals. Verified.
- **Experts.** Separate, **smaller** networks of **different architectures** (convolution vs self-attention ratio
  varies across experts), trained from scratch (sequentially, 135K iterations each). "Soft interval assignment": expert
  n trains on its interval with probability p_n and on the whole range otherwise, p = [0.8, 0.4, 0.2, 0.1] (low-t
  expert most specialised). Verified.
- **Motivation.** Frequency analysis: features at different t have different Fourier content; convs suit high
  frequencies, attention low frequencies; also speed. Verified.
- **Measured / found.** FFHQ FID 8.52 vs 9.14 (LDM-L baseline) at about 3.3x lower compute; CelebA-HQ 5.55 vs 5.92.
  Same-architecture multi-expert baseline: FFHQ 9.58 (soft) / 10.42 (hard assignment), CelebA-HQ 7.00, i.e. worse
  than the single LDM-L there; soft assignment helped the multi-expert setups. Unconditional only. Verified.
- **Closeness: low-medium.** Interval experts, but from scratch, uniform split, aimed at efficiency. Note their
  finding that **hard-assignment same-architecture experts trained from scratch did worse than one model**; our
  experts avoid that by being fine-tuned from a full-range base.

## 4. SDXL refiner (Podell et al., Stability AI, 2023)

- Paper: https://arxiv.org/abs/2307.01952
- **Split.** Refiner is "specialized on the first 200 (discrete) noise scales" of 1000, i.e. the lowest-noise 20%.
  Verified.
- **Experts.** A separate LDM in the same latent space, trained on high-quality, high-resolution data; whether it was
  initialised from the base is not stated in the paper. Verified (absence).
- **Use.** SDEdit-style: base latents are re-noised and denoised by the refiner with the same prompt; optional.
  Verified. The diffusers "ensemble of expert denoisers" mode (base stops at a fraction such as 0.8 of the schedule,
  refiner finishes) is from the library docs, not the paper. Unverified in this session.
- **Measured / found.** User study win rates: SDXL + refiner 48.44%, SDXL base 36.93%, SD 1.5 7.91%, SD 2.1 6.71%.
  No FID/CLIP for the refiner alone; the paper notes SDXL's FID is worse than older SD despite better preference.
  Verified.
- **Closeness: medium.** A dedicated low-noise model that improves fine detail; also a case where the gain is
  invisible to (or contradicted by) the standard aggregate metric (FID), loosely like our "gain in completion, not in
  unconditional quality". But different data, separate model, no diagnosis, no conditional / inverse-problem tests.

## 5. Addressing Negative Transfer in Diffusion Models, ANT (Go et al., 2023; NeurIPS 2023)

- Paper: https://arxiv.org/abs/2306.00354
- **Split.** Interval clustering of timesteps into k contiguous clusters by dynamic programming, with objectives
  based on timestep, SNR, or gradient task affinity. k = 5 main; ablation k = 2, 5, 8 (2 -> 5 helps, beyond 5 no
  clear gain). Verified.
- **Experts.** None: one shared network; MTL methods (PCGrad, NashMTL, Uncertainty Weighting) applied with clusters
  as tasks. The paper mentions multi-expert denoisers as a possible remedy but does not test separate networks.
  Verified.
- **Motivation.** Diffusion training as multi-task learning; (O1) task affinity (cosine of loss gradients) decays as
  the noise gap grows; (O2) negative transfer exists. Verified.
- **Measured / found.** Negative transfer found in 3 of 5 intervals, worst at **high-noise** intervals ([601,800],
  [801,1000] for ADM; [401,600], [601,800] for LDM; up to +7.56 FID). Most PCGrad conflicts between the lowest- and
  highest-t clusters. FID: ADM-FFHQ 24.95 -> 20.19 (UW, SNR clustering); ADM-CelebA-HQ 22.27 -> 17.74; LDM-FFHQ
  10.56 -> 9.19 (PCGrad). Verified.
- **Closeness: low-medium (motivation only).** Supports "task conflict between noise levels", but they locate the
  harm at high noise, opposite to our low-noise diagnosis, and stay with one network.

## 6. Denoising Task Routing, DTR (Park et al., 2023; ICLR 2024)

- Paper: https://arxiv.org/abs/2310.07138
- **Split.** No hard intervals: each timestep activates a channel subset; the active window **slides** with t so
  adjacent timesteps share channels; high-t tasks get more task-specific channels. Verified.
- **Experts.** Routing inside one network (fixed masks), no extra parameters; trained from scratch. Verified.
- **Motivation.** Diffusion as MTL; strong affinity of adjacent timesteps; early (high-noise) stages handle global
  structure, late stages simple noise removal. Verified.
- **Measured / found.** Better FID and faster convergence across protocols; DiT-L with DTR matches DiT-XL with 2M vs
  7M iterations. Image generation only. Verified. (Switch-DiT later reports DTR-XL worse than DiT-XL, see 7.)
- **Closeness: low.** Same intuition (time-local specialisation), different mechanism; emphasis on high-noise.

## 7. Switch-DiT (Park et al., 2024; ECCV 2024 per my knowledge, venue not verified) and DiT-MoE (Fei et al., 2024)

- Switch-DiT: https://arxiv.org/abs/2403.09176. **Split / routing**: gate computed from the **timestep embedding
  only** (per-timestep, not per-token routing), M = 3 experts per block, top-2; one path ends up shared across all t.
  A "diffusion prior loss" (JS divergence to DTR-style masks) makes similar timesteps share paths. Trained from
  scratch. FID-50K ImageNet: DiT-S 44.28 / DTR 37.43 / Switch-DiT 33.99; XL: 9.40 / 10.85 / 8.76; FFHQ-B 12.93 / 8.82 /
  8.53. Verified.
- DiT-MoE ("Scaling Diffusion Transformers to 16 Billion Parameters"): https://arxiv.org/abs/2407.11633. Token-level
  sparse MoE with shared experts and balance loss; analysis: expert selection depends on spatial position and
  timestep, not on class; specialisation is concentrated at early (high-noise) steps and becomes uniform after about
  the middle of sampling. FID-50K 1.80 at 512x512 with a 16.5B model. Verified (abstract).
- Later sparse-MoE DiTs: DiffMoE (Shi et al., 2025, https://arxiv.org/abs/2503.14487; batch-level token pool and a
  capacity predictor that allocates compute by noise level and sample complexity; verified abstract); Race-DiT
  (https://arxiv.org/abs/2503.16057; not read).
- **Closeness: low.** Experts are sub-modules inside one net trained from scratch for scaling; no low-noise focus.

## 8. RAPHAEL (Xue et al., 2023; NeurIPS 2023)

- Paper: https://arxiv.org/abs/2305.18295
- Space-MoE + **time-MoE** layers; the time gate routes features to one of n_t experts by timestep. Verified only at
  abstract level plus a search snippet saying the supplement reports the first time expert handling noisy inputs and
  the others low-noise inputs (unverified). Number of time experts not confirmed. COCO zero-shot FID 6.61 (3B model).
- **Closeness: low.** Timestep routing inside one network, trained from scratch.

## 9. Wan 2.1 / Wan 2.2 MoE (Alibaba, 2025)

- Wan 2.2 README: https://github.com/Wan-Video/Wan2.2 (July 2025). Wan 2.1 report: https://arxiv.org/abs/2503.20314
  (Wan 2.1 is a dense DiT, no noise experts; from my knowledge of the report, not re-read here).
- **Split.** Two experts (A14B models): high-noise expert for early steps (layout), low-noise expert for later steps
  (detail). Switch step t_moe chosen where SNR reaches **half of SNR_min**; one expert per step, hard switch.
  Implementations use a fixed boundary ratio (0.875 of training timesteps for T2V, 0.900 for I2V per NeMo/ComfyUI
  docs). Verified (README); boundary ratios unverified (third-party docs).
- **Experts.** About 14B each, 27B total, 14B active. The README does not say how the experts were initialised or
  whether the low-noise expert is fine-tuned from the high-noise one or from Wan 2.1; ablations mix Wan 2.1 and Wan 2.2
  experts. Verified (absence).
- **Measured / found.** Validation-loss curves: final Wan 2.2 MoE lowest vs Wan 2.1 and mixed variants (no numbers).
  No inverse-problem evaluation. Verified.
- Follow-ups: Phased DMD (Fan et al., 2025, https://arxiv.org/abs/2510.27684) distils Wan 2.2-28B and Qwen-Image with
  phase-wise distribution matching over SNR subintervals, framed as bridging phase-wise distillation and MoE; number
  of phases not verified.
- **Closeness: medium.** Production evidence that a two-way noise split with hard switching works at fixed active
  cost; split is coarse (2 experts, boundary by an SNR rule), not a narrow low-noise band.

## 10. Decouple-Then-Merge, DeMe (Ma et al., 2024; CVPR 2025)

- Paper: https://arxiv.org/abs/2410.06664 (older title "Towards Better Training for Diffusion Models"). Code:
  https://github.com/MqLeet/DeMe
- **Split.** N = 4 equal-width timestep ranges [(i-1)T/N, iT/N). Verified.
- **Experts.** **Fine-tuned copies of a pretrained model**, one per range, 20K iterations each, with (a) a consistency
  loss to the pretrained model, (b) probabilistic sampling (mostly own range, other ranges with p = 0.3-0.4), (c) a
  channel-wise projection. Then **merged** back into one network: theta + sum_i w_i (theta_i - theta), weights by grid
  search on FID-5K. Verified.
- **Motivation.** Gradient conflicts between timesteps (MTL view); keep inference cost of one model. Verified.
- **Measured / found.** FID baseline -> ensemble (switch by t) -> merged: CIFAR10 4.42 -> 3.79 -> 3.51; LSUN-Church
  10.69 -> 9.57 -> 7.27; LSUN-Bedroom 6.46 -> 5.87 -> 5.84; SD MS-COCO 13.42 -> 12.78 -> 13.06. **All-t fine-tuning
  control** (N = 1, CIFAR10; NOT verified verbatim on 2026-12-07, only in a model summary of the ablation): FID 4.40 (vs 4.42 pretrained), 4.34 with their techniques, i.e. essentially no gain;
  loss-reweighting baselines (Min-SNR, P2, ANT) trained 80K gave little. Task-vector analysis suggests the largest
  changes in t in [500, 1000) (high noise); no per-range FID. Unconditional and text-to-image only. Verified.
- **Closeness: high (procedure).** Fine-tuned copies of a shared base on noise ranges, with an all-t control that
  gains almost nothing, matches our finding. Differences: uniform 4-way split of the whole range, final model merged
  (single net), gains attributed to high noise, no conditional / inverse-problem evaluation.

## 11. TimeStep Master, TSM (Zhuang et al., 2025; ICML 2025)

- Paper: https://arxiv.org/abs/2503.07416 ; https://proceedings.mlr.press/v267/zhuang25a.html
- **Split.** Uniform n intervals; one LoRA per interval (n = 8 chosen; n = 4 and 8 similar, both better than 16;
  n = 1 = vanilla LoRA). Multi-scale: fine "core" experts (n1 = 8) plus coarser "context" experts (n2 = 1 for SD /
  PixArt / SD3; apparently 4 for VideoCrafter2). Verified.
- **Experts.** **LoRA adapters** on a frozen pretrained model (rank 4 typical, 16 video, 64 distillation). Assembling
  stage: the core expert of the current fine interval is applied ungated; context experts are mixed by a router on
  (z_t, t) that is trained with experts frozen; asymmetric beats symmetric mixing. Verified.
- **Motivation.** A single LoRA shared over all timesteps limits fine-tuning; timestep-specific adaptation. Verified.
- **Measured / found.** T2I-CompBench colour SD1.5 51.70 (LoRA) -> 57.12; COCO FID PixArt-alpha 23.15 -> 16.78
  (post-pretraining); DMD2 distillation FID 14.58 -> 9.90. Text-to-image/video; no inverse problems or guidance
  studies. Verified.
- **Closeness: medium-high.** Fine-tuning of a pretrained base per noise interval with one active fine-grained expert
  per t; but adapters, uniform split, used for domain adaptation / distillation, no low-noise diagnosis.

## 12. Remix-DiT (Fang, Ma, Wang, 2024; NeurIPS 2024)

- Paper: https://arxiv.org/abs/2412.05628 ; code https://github.com/VainF/Remix-DiT
- **Split.** N = 20 uniform intervals. Verified.
- **Experts.** K = 4 basis DiTs, all initialised from a pretrained DiT and fine-tuned 100K steps; each of the N experts
  is a learned linear mix of basis weights (precomputed, so inference = one DiT). Verified.
- **Measured / found.** ImageNet-256 FID (cfg 1.5): DiT-B/2 base 10.11, continued training 100K 9.31, 8 independent
  experts (eDiff-I-style) 9.28, Remix 9.02; DiT-L/2 3.73 / 3.57 / 3.41 / 3.22; DiT-S/2 26.51 / 26.05 / 25.00 / 22.84.
  Learned coefficients: near t = 0 more one-hot (specialised) mixes, near T more blended mixes; the paper's wording
  is not fully consistent. No error bars. Verified.
- **Closeness: medium.** Includes the continued-training control (gains roughly half or less of the expert gains),
  fine-tuning from a shared base; uniform split; class-conditional FID only.

## 13. Multi-stage framework with tailored multi-decoder (Zhang et al., 2023; CVPR 2024)

- Paper: https://arxiv.org/abs/2312.09181 (later title "Improving Efficiency of Diffusion Models via Multi-Stage
  Framework and Tailored Multi-Decoder Architectures")
- **Split.** 3 stages (ablation 1-5); boundaries by clustering timesteps whose **optimal (closed-form) denoisers**
  give similar outputs (CIFAR-10: t1 ~ 0.442, t2 ~ 0.631); better than timestep / SNR / gradient clustering.
  Verified.
- **Experts.** Shared encoder + stage-specific decoders, trained from scratch; **larger decoders for low-noise
  stages**, small ones for high noise (widths 192/128/16). Verified.
- **Motivation.** Low-noise timesteps need more parameters, high-noise fewer; gradients differ across noise levels.
  Verified.
- **Measured / found.** Similar FID at lower training cost (e.g. CelebA EDM 1.44 vs 1.55 at 82% PFLOPs; LDM at ~30%
  PFLOPs). Unconditional. Verified.
- **Closeness: medium (motivation).** Independent evidence that low-noise denoising needs extra capacity.

## 14. Step-dependent model schedules for speed: OMS-DPM, DDSM, T-Stitch

- OMS-DPM (Liu et al., ICML 2023, https://arxiv.org/abs/2306.08860): predictor-based search over which pretrained
  model (of a zoo) to run at each step under a time budget; ~2x faster SD sampling. Verified (abstract).
- DDSM, Denoising Diffusion Step-aware Models (Yang et al., ICLR 2024, https://arxiv.org/abs/2310.03337): pruned
  sub-networks of one supernet, width per step by evolutionary search; 49-76% compute savings. Verified (abstract via
  search).
- T-Stitch (Pan et al., 2024, https://arxiv.org/abs/2402.14167): small DiT-S for the first ~40% (high-noise) steps,
  DiT-XL after, no training, no loss on ImageNet. Verified (abstract). Venue (ICLR 2025) unverified.
- **Closeness: low.** Motivation is speed; their common finding is that high-noise steps tolerate weak models, while
  low-noise steps need the strong one, consistent with our diagnosis.

## 15. Noise-range experts for guidance: PPAP (Go et al., CVPR 2023)

- Paper: https://arxiv.org/abs/2212.05973 ; code https://github.com/riiid/PPAP
- **Split.** Multiple guidance models (classifier, depth, segmentation), each for one noise range; expert counts
  1, 2, 5, 8, 10 compared; README lists 5 uniform ranges [0,200], ..., [800,1000]. Verified at abstract level; counts and
  ranges from search snippets (unverified).
- **Experts.** Fine-tuned from off-the-shelf networks with parameter-efficient fine-tuning and data-free knowledge
  transfer from the clean model. Verified (abstract).
- **Measured / found.** A single noise-aware guidance model handles widely varying noise poorly; 5 experts beat a
  single noise-aware model (FID ~19.5 vs ~30 guiding ADM, ResNet-50, per snippet; unverified); 5 ResNet-18 experts beat
  one ResNet-152 (unverified). Guides GLIDE with classifiers, depth, segmentation. Verified (abstract).
- **Closeness: medium for the conditional side.** The only work found where noise-range experts serve
  **conditional / guided generation**, but the experts are the guidance networks, not the prior's score.

## 16. Other noise-level experts (2024-2026)

- **ExpertDiff, time-series forecasting** (Expert Systems with Applications, 2025?,
  https://www.sciencedirect.com/science/article/abs/pii/S0957417425038849): base denoiser trained, process partitioned
  into noise stages, **three experts initialised from the pretrained denoiser and fine-tuned** per stage. From a search
  snippet of the abstract only (page 403); title, authors, split rule unverified. Procedurally very close to ours.
- **Merging pretrained experts for likelihood vs quality** (Esfandiari, Bauer, Stich, Dittadi, 2025,
  https://arxiv.org/abs/2511.19434, ICLR 2025 DeLTa workshop per listing): hard switch at a log-SNR threshold eta between
  EDM (quality expert, high noise) and VDM (likelihood expert, low noise); no fine-tuning; eta swept empirically.
  CIFAR-10: EDM 3.21 bpd / FID 2.02, VDM 2.64 / 9.37, merged (eta 0.3) 2.63 / 2.01. ImageNet32: merged 3.72 bpd / FID
  6.58. Claim: likelihood is driven by denoising at low noise, perceptual quality by high noise. Verified.
  **Closeness: medium; directly supports "a better low-noise expert raises log-likelihood without changing
  sample quality".**
- **MoDE, Mixture-of-Denoising-Experts policy** (Reuss et al., 2024, https://arxiv.org/abs/2412.12953): robotics
  diffusion policy with noise-conditioned routing and expert caching (90% fewer FLOPs). Verified (abstract); a search
  snippet says experts split into high-noise and low-noise regimes (unverified).
- **LaTtE-Flow** (Shen et al., 2025, https://arxiv.org/abs/2506.06952): layer groups of a flow transformer each
  handle a timestep interval (only some layers active per step); efficiency. Verified (abstract); group count not read.
- **Heterogeneous Decentralized Diffusion Models** (Jiang et al., CVPR 2026, https://arxiv.org/abs/2603.06741):
  isolated experts with DDPM or flow-matching objectives combined at inference; a search snippet of the supplement
  mentions a deterministic router at t = 0.5 (FM experts high noise, DDPM experts low noise). Router detail unverified.

---

## 17. Errors at small noise, and why a low-noise specialist could matter

- **Soft Truncation** (Kim et al., ICML 2022, https://arxiv.org/abs/2106.05527): density estimation is "significantly
  contributed by small diffusion time", sample quality by large t; loss scale is highly imbalanced across t, making
  precise small-t score estimation hard. Remedy: random truncation time. Verified (abstract). Fits our observation that
  the low-noise expert raises log-likelihood but not unconditional sample quality.
- **Lipschitz singularities** (Yang et al., 2023, https://arxiv.org/abs/2306.11251; ICLR 2024 per my knowledge, not
  verified): the network is not Lipschitz in t near t = 0. E-TSDM shares the timestep condition inside n = 5 uniform
  sub-intervals of [0, t~) with t~ = 100 of T = 1000 (i.e. the smallest 10% of t), in training and sampling, one network.
  Gains in FID, >33% lower FID for DDIM / DPM-Solver; conditional super-resolution PSNR 24.64 -> 25.61. Verified.
  Same region as our diagnosis (t < 0.1), but fixes conditioning, not capacity.
- **Exposure bias** (Ning et al., ICLR 2024, https://arxiv.org/abs/2308.15321): train/sampling input mismatch from
  per-step prediction errors; training-free epsilon scaling. Verified (abstract); I did not verify a claim that the
  error is largest at the end of sampling.
- **Difficulty by timestep** (Kim, Go et al., 2024, https://arxiv.org/abs/2403.10348): lower timesteps converge slower
  and are "harder"; easy-to-hard curriculum over timestep clusters. Verified (abstract). Note the literature
  disagrees on which end is harder (ANT, DeMe, DiT-MoE point to high noise; this, multi-stage, Remix-DiT, Soft
  Truncation to low noise).
- **Min-SNR** (Hang et al., 2023, https://arxiv.org/abs/2303.09556): conflicting optimisation directions between
  timesteps; clamped-SNR weighting, 3.4x faster convergence. Verified (abstract).
- **Memorisation at small noise** (Biroli, Bonnaire, de Bortoli, Mezard, 2024, https://arxiv.org/abs/2402.18491):
  with the exact empirical score, backward trajectories "collapse" onto training points late in sampling (glass-like
  condensation); collapse time depends on dimension and dataset size. Verified (abstract). Relevant to our loss
  paradox: a low-noise expert that fits training DSM better and validation DSM slightly worse is moving toward the
  empirical (memorising) score in exactly the regime where memorisation lives; that downstream completion still
  improves is not explained by any paper found.

---

## Synthesis: what prior art does not cover, relative to our setup

1. **Diagnosis-driven, narrow, log-spaced low-noise bands.** Prior splits are uniform in t (ERNIE 10, MEME 4, DeMe 4,
   TSM 8, Remix 20, PPAP 5), equal training mass (eDiff-I), an SNR rule (Wan 2.2: 2 experts), or clustering (ANT,
   multi-stage). The closest are eDiff-I's lowest-mass leaf E^3_0 (bottom 1/8 of p(sigma)) and the SDXL refiner
   (lowest 200/1000 steps); neither picks bands from a measured error profile nor uses several log-spaced bands
   inside t < 0.1. E-TSDM works in the same t < 0.1 region but changes conditioning, not experts.
2. **Inverse problems / conditional sampling with an unconditional prior.** No noise-level-expert paper found
   evaluates completion, inpainting, guidance-based posterior sampling or RePaint with expert priors. Conditional
   evidence is text-to-image (eDiff-I, ERNIE, TSM) or noise-range experts in the *guidance* network (PPAP). The finding
   "gain in conditional completion, none in unconditional quality" is not reported anywhere found.
3. **Non-Euclidean data.** No work on manifolds / Lie groups (SO(3)^J) or on pose priors; all are images, video,
   robotics actions or time series.
4. **Loss paradox.** No paper reports experts fitting training DSM better and validation DSM worse while downstream
   metrics improve. Related theory: memorisation in the small-noise "collapse" regime (Biroli et al. 2024).
5. **Likelihood.** Consistent with prior art rather than new: small-t accuracy drives likelihood (Soft Truncation
   2022; Esfandiari et al. 2025 raise NLL by swapping only the low-noise model).
6. **Step-matched control.** Not new: eDiff-I (2 experts at 600K beat baseline at 800K), ERNIE App. D.2,
   DeMe (all-t fine-tune ~0 gain), Remix-DiT (continued training gains less). Our "all-t control gets a third" is in
   line with these.
7. **Hard switch vs blend.** Prior art mostly hard-switches at sampling (eDiff-I, ERNIE, Wan 2.2, SDXL ensemble mode);
   softness appears in training (MEME soft assignment, DeMe probabilistic sampling), in learned gating (TSM), or in
   weight merging (DeMe, Remix). An explicit negative result for blending experts at band edges at sampling time was
   not found.
8. **Which end matters.** Several papers locate the benefit or the conflict at high noise (ANT, DeMe, eDiff-I's text
   alignment, DiT-MoE specialisation); others say low noise needs more capacity (multi-stage, Kim et al. 2024,
   Remix-DiT coefficients, T-Stitch/OMS-DPM). Our result sides with the second group, and in our setting the small-noise
   end is where the measurable gain lies.
