# Completion with diffusion / score / flow priors for human pose and motion: sampling under the constraint, time-restricted guidance, accuracy vs. diversity

Scope note: researched 2026-11-30 with web search + reading arXiv HTML/abstract pages (no code run). 16 tool calls.
"Verified" = read in the primary source in this session (cited). Items marked "background knowledge,
not verified" come from prior knowledge of the literature and were NOT re-checked; they are kept out of
the Cited Findings sections.

## DPoser / DPoser-X: completion method, truncated time schedule, metrics

### Takeaway
DPoser does pose completion by optimization ("variational diffusion sampling", a score-distillation-like
regularizer) on z-normalized SMPL axis-angle, with a truncated time schedule that sweeps t linearly from
about 0.2 down to 0.05 (low noise only); it reports MPJPE on the occluded joints as min / mean / std over
S=10 hypotheses and no APD. It does not use RePaint, replacement or DPS.

### Cited Findings
- Completion is posed as an inverse problem solved by optimization with DPoser as regularizer: task loss
  ||M x0 - y||^2 on visible joints (M = mask) plus the DPoser term; unseen parts initialized with random
  noise. Not RePaint-style replacement and not DPS-style guided generation — [DPoser, arXiv 2312.05541](https://arxiv.org/html/2312.05541)
- Representation: SMPL joint rotations in axis-angle, z-score normalized; a 6D variant was worse in the
  ablation (Table S-5) — [DPoser](https://arxiv.org/html/2312.05541)
- Truncated timestep schedule: t decreases linearly from t_max to t_min over the optimization iterations;
  practical range stated as "[0.2,0.05]"; Sec. 3.4 says "By focusing on the last timesteps, particularly
  between 0.2 and 0.0, we target the interval rich in pose-specific information", motivated by refinement
  happening "when t≤0.3". (The two stated ranges are slightly inconsistent.) — [DPoser](https://arxiv.org/html/2312.05541)
- Schedule ablation for completion (MPJPE min/mean/std, mm): Truncated 35.37/74.01/26.47; Uniform
  42.72/75.70/21.84; Random 86.23/121.57/23.16; a Fixed-t variant had a lower mean (71.68), so truncated is
  best on min but not on mean — [DPoser](https://arxiv.org/html/2312.05541)
- Setting: AMASS, left-leg occlusion, S=10 hypotheses (also S=1, S=5 in Table 4); metric MPJPE on the
  occluded joints only; reported as min / mean / std across hypotheses; no APD or other diversity number
  for completion (diversity only shown qualitatively, Fig. 7); no MPVPE for completion — [DPoser](https://arxiv.org/html/2312.05541)
- DPoser-X (ICCV 2025 oral, arXiv 2508.00599): whole-body (body, hands, face) diffusion pose prior;
  "unifies various pose-centric tasks as inverse problems, solving them through variational diffusion
  sampling"; keeps "a novel truncated timestep scheduling method specifically designed for pose data
  characteristics"; adds masked training to mix whole-body and part datasets — [DPoser-X abstract](https://arxiv.org/abs/2508.00599)
- Search summary of DPoser-X: completion initializes occluded parts with noise and recovers full pose from
  partial observations — [search result pointing to DPoser-X PDF](https://arxiv.org/pdf/2508.00599)

### Inferences
- DPoser's time restriction is the opposite of "high-noise only": it restricts the prior's score/denoising
  signal to LOW noise levels (t in ~[0.05, 0.2]). Diversity across hypotheses then comes only from the
  random initialization of the occluded parts, which explains the large std (26 mm) and the large gap
  between min (35 mm) and mean (74 mm).
- DPoser's min/mean/std table is the closest thing in the pose-prior literature to an accuracy–diversity
  report, but it is not a front (no APD vs. error trade-off curve).

### Gaps
- DPoser-X's exact completion metrics, number of hypotheses and whether the schedule range changed were not
  read (only the abstract was fetched).
- Whether DPoser's completion code ever used DPS/replacement as baselines was not checked in the repo.

## Other single-pose priors: PADS, ScoreHMR, HuProSO3, GFPose, Pose-NDF/NRDF, ZeDO, BUDDI, DiffPose, PoseRFM/PoseD-Flow

### Takeaway
Among pose priors, verified completion procedures are: DPS on 3D joint positions at every step (PADS),
DPS-style guidance restricted to low noise after DDIM inversion to τ=50/1000 (ScoreHMR, fitting not
completion), training-time masked conditioning of an SO(3)^J normalizing flow (HuProSO3), and optimization
(DPoser, Pose-NDF, VPoser). None uses RePaint resampling. HuProSO3 is the only one found that reports a
diversity number for the occluded joints next to accuracy, and it uses min-of-N for some comparisons.

### Cited Findings
- PADS (arXiv 2401.08930): unconditional pose prior on pelvis-relative 3D joint positions (R^{J×3}, no
  rotations); completion via DPS with a joint-wise masking operator plus Gaussian noise; likelihood term at
  every reverse step (no schedule restriction), ρ=0.003, DDIM chain truncated at T=450; initializing from
  measurements beats random noise. Completion reported only as single-hypothesis MPJPE on Human3.6M
  (e.g. right leg 17.1, left leg 18.8, two legs 63.3, two arms 72.8); no min-of-K, no diversity; no
  completion baselines (DPoser/Pose-NDF/VPoser compared only on generation APD) — [PADS](https://arxiv.org/html/2401.08930v2)
- ScoreHMR (arXiv 2403.09623): diffusion over SMPL pose in 6D (24×6=144-dim), no shape. Regression estimate
  is DDIM-inverted to τ=50 of T=1000 (multi-view: τ=100), then DPS-style guidance through x̂0(x_t) with
  DDIM steps Δt=2 from τ down to 0; outer invert–guide loop up to 10 times. Guidance thus only covers the
  low-noise part of the schedule; ablation: τ=50 gives 51.1 PA-MPJPE vs 54.5 at τ=300 on 3DPW. Tasks: fitting
  to 2D keypoints, multi-view refinement, motion refinement (not completion) — [ScoreHMR](https://arxiv.org/html/2403.09623)
- HuProSO3 (Dünkel, Salzmann, Pfaff, CVPR 2024): normalizing flow on the product of SO(3) manifolds with
  autoregressive conditioning along the kinematic tree — [arXiv 2404.05675](https://arxiv.org/abs/2404.05675v1); [CVPR paper](https://openaccess.thecvf.com/content/CVPR2024/papers/Dunkel_Normalizing_Flows_on_the_Product_Space_of_SO3_Manifolds_for_CVPR_2024_paper.pdf)
- HuProSO3 completion/IK: conditional flow on (masked) 3D keypoints, joints masked with p_m ∈ [0,1] in
  training; no optimization at test time. Baselines (Pose-NDF, VPoser, GAN-S) optimize with a masked
  objective. Occlusion table uses N=10 samples (MPJPE || MGEO): left leg Pose-NDF 28.3||0.341,
  GAN-S 16.8||0.240, HuManiFlow 101.3||0.289, HuProSO3 13.9||0.165. Diversity reported on 10k test samples:
  11 mm on visible and 109 mm on occluded joints (HuManiFlow 39/98 mm). Min-of-N comparison vs. a retrained
  GFPose-rot (left leg, minMGEO/minMPJPE): GFPose-rot N=1 0.104/7.9, N=20 0.103/7.8; HuProSO3 N=1
  0.217/20.8, N=20 0.070/5.7; authors say GFPose-rot "collapses to the mean pose" — [HuProSO3](https://arxiv.org/html/2404.05675v1)
- GFPose (arXiv 2212.08641): score network on per-joint 3D pose, one model for denoising, completion and
  generation; claims diverse and realistic completion samples and 20% gain over SOTA as a multi-hypothesis
  estimator on Human3.6M. The abstract does not state the conditioning mechanism or completion metrics — [GFPose abstract](https://arxiv.org/abs/2212.08641)

### Inferences
- HuProSO3's pair "low spread on visible joints, high spread (109 mm) on occluded joints" is an
  accuracy/diversity characterization, but a single operating point, not a front.
- The GFPose-rot vs HuProSO3 comparison is a clean illustration that min-of-N rewards diversity: GFPose-rot
  wins at N=1 but does not improve with N (collapse), HuProSO3 loses at N=1 and wins at N=20.
- ScoreHMR shows a second instance (after DPoser) of restricting the prior to low noise for
  refinement-type tasks; for completion of large missing parts this is unlikely to be sufficient because the
  missing content is not present in the inverted latent.

### Gaps
- Background knowledge, not verified: Pose-NDF (Tiwari et al., ECCV 2022) and NRDF (He et al., CVPR 2024,
  Neural Riemannian Distance Fields on SO(3)^K / quaternions) do completion/IK by gradient-based projection
  onto the zero level set with a masked data term; NRDF's sampling uses an adaptive-step Riemannian
  projection. Neither is a diffusion sampler; diversity comes from random initialization.
- Background knowledge, not verified: GFPose (CVPR 2023) does completion by training with random condition
  masking (classifier-free-style) on 3D joint positions and reports min-of-K MPJPE.
- Background knowledge, not verified: ZeDO (Jiang et al., 2023/2024) does zero-shot 2D-to-3D lifting by
  starting the diffusion chain from an intermediate noise level and alternating denoising with an
  optimization step (i.e. guidance only over a truncated, low-noise part of the schedule).
- Background knowledge, not verified: BUDDI (Müller et al., CVPR 2024) uses a two-person diffusion prior
  and fits with optimization guided by the diffusion model (score-distillation-like) — completion procedure
  not checked.
- DiffPose (Gong et al. CVPR 2023, Holmquist & Wandt ICCV 2023): not checked.
- "PoseRFM" and "PoseD-Flow" (D-Flow, Ben-Hamu et al. 2024, applied to poses): I found no published paper
  under these names; they may be internal to the user's project. Not verified.

## Motion diffusion editing / inpainting (MDM, PriorMDM, OmniControl, GMD, CondMDI, DNO, MotionLCM): RePaint? time-restricted guidance?

### Takeaway
None of the verified motion papers uses RePaint resampling. MDM uses replacement of x̂0 at every step;
CondMDI uses replacement-trained conditioning and studies where replacement stops; GMD stops imputation and
guidance at t=20/1000 and uses an extra trajectory imputation only for t ≥ τ (early/high-noise steps);
OmniControl guides at every step but with a piecewise iteration count switching at T_s=10. Metrics are
FID/R-precision/Diversity/foot skating/keyframe errors, i.e. distribution-level diversity, not per-condition
APD vs. error.

### Cited Findings
- MDM (Tevet et al., arXiv 2209.14916): editing only at sampling, "at each iteration we overwrite x̂0 with
  the input part of the motion"; temporal in-betweening fixes first and last 25% of frames; body-part
  editing is "inpainting in the joints space"; no resampling; no quantitative editing metrics
  (qualitative Fig. 3) — [MDM](https://arxiv.org/html/2209.14916)
- OmniControl (arXiv 2310.08580): spatial guidance μ_t ← μ_t − τ∇G(μ_t,c) on global joint positions,
  iterated K times per step with K_e=10 for T_s ≤ t ≤ T and K_l=500 for t ≤ T_s, T_s=10; guidance at every
  step (no subrange cut); prose and Eq. 4 disagree about which end gets more iterations; plus learned
  "realism guidance" (ControlNet-like copy). Says MDM/PriorMDM inpainting handles sparse global constraints
  poorly because of the relative representation. Metrics: FID, R-precision, Diversity, foot skating,
  trajectory err (50 cm), location err (50 cm), avg err — [OmniControl](https://arxiv.org/html/2310.08580)
- GMD (arXiv 2305.12577): two-stage (trajectory DPM then motion DPM); imputation of keyframes/trajectory
  plus classifier guidance backpropagated through the denoiser ("turning a sparse signal into a dense one"),
  guidance masked to the non-imputed region; emphasis projection (pelvis/ground entries scaled by c=10);
  "Imputation and classifier guidance are stopped at t = 20" of T=1000; a point-to-point trajectory used as
  early-phase imputation for t ≥ τ; no resampling; s=100. Metrics: FID, R-precision, Diversity, foot skating,
  trajectory diversity (RMS from per-step mean across samples), trajectory/location/average error — [GMD](https://arxiv.org/html/2305.12577)
- CondMDI (arXiv 2405.11126): trains with random keyframe masks, replacing observed entries in the noisy
  sample and concatenating the mask; cites RePaint but does not use resampling. Studies inference-time
  imputation stopping at denoising step C: IMP with C=0 (replace at every step) FID 8.62 / keyframe err
  0.0034; IMP (stop at step 1) FID 0.36 / err 0.515; IMP+reconstruction guidance FID 1.71 / err 0.0034;
  CondMDI FID 0.173 / err 0.179 / Diversity 9.31 (real 9.50) (HumanML3D, K=5 keyframes). More keyframes
  lower error but worsen FID — [CondMDI](https://arxiv.org/html/2405.11126)
- Search found no motion-diffusion paper using RePaint's jump/resample schedule (RePaint defaults: T=250,
  j=10, r=10) — [RePaint](https://arxiv.org/pdf/2201.09865); [RePaint supplementary](https://openaccess.thecvf.com/content/CVPR2022/supplemental/Lugmayr_RePaint_Inpainting_Using_CVPR_2022_supplemental.pdf)

### Inferences
- The CondMDI table is effectively an accuracy–realism trade-off controlled by where replacement stops:
  replacing through the end gives exact keyframes but incoherent motion (FID 8.6); stopping early gives
  realistic motion that ignores keyframes. This is the motion analogue of "constraint only at part of the
  schedule".
- GMD is the one verified example of a constraint applied only at high noise (trajectory imputation for
  t ≥ τ) combined with switching off all constraints at the lowest noise (t < 20).
- "Diversity" in these motion papers is a dataset-level statistic (closer to real is better), not APD
  among K completions of the same input; none reports an error-vs-APD front.

### Gaps
- Background knowledge, not verified: PriorMDM (Shafir et al., ICLR 2024) does in-betweening/joint control
  with replacement plus fine-tuned "DiffusionBlending"; DNO (Karunratanakul et al., CVPR 2024) optimizes
  the initial DDIM noise with a differentiable ODE for editing/in-filling; MotionLCM (Dai et al., ECCV 2024)
  uses a latent consistency model + ControlNet with control-loss optimization in few steps. None was
  re-checked here for resampling or schedule restrictions.
- No paper found applying RePaint resampling (r, j) to motion in-betweening; absence not proven.

## Riemannian / SO(3)/SE(3) diffusion with conditional completion (protein motif scaffolding)

### Takeaway
On SE(3)^N, the Twisted Diffusion Sampler (SMC with twisting) applied to FrameDiff is the verified
conditional-completion method for motif scaffolding; it twists at every step (no noise-level restriction)
and is evaluated by success rate under self-consistency. FrameFlow compares amortized (trained) motif
conditioning against training-free motif guidance and counts "designable and unique" scaffolds, which is a
success-rate x diversity metric.

### Cited Findings
- TDS (Wu et al., NeurIPS 2023, arXiv 2306.17775): SMC with weighted particles targeting the conditional of
  a diffusion model; extended to Riemannian diffusion for motif scaffolding — [TDS abstract](https://arxiv.org/abs/2306.17775)
- TDS on FrameDiff (SE(3)^N): likelihood is a delta on motif frames; translation handled by removing the
  center of mass; rotation by averaging over "# Motif Rots." rotations; motif location by enumerating up to
  "# Motif Locs." masks; twisting applied at every step (Algorithm 1); success rate rises monotonically with
  particles; benchmark K=8, twist scale 2, 100 rotations, 1000 locations: each of TDS and RFdiffusion wins
  11/24 problems; TDS wins short scaffolds, RFdiffusion long ones. Replacement method and SMCDiff are
  discussed in related work only — [TDS full text](https://arxiv.org/html/2306.17775v2)
- FrameFlow motif scaffolding (Yim et al., TMLR 2024, arXiv 2401.04082): compares "motif amortization"
  (trained with motif as input) and "motif guidance" (conditional score estimate, no extra training) on 24
  motifs; reports "2.5 times more designable and unique motif-scaffolds" than prior SOTA — [FrameFlow motif](https://arxiv.org/abs/2401.04082)

### Inferences
- The "designable AND unique" count in protein work is the closest established analogue of an
  accuracy–diversity metric for completion: it rewards only distinct samples that also satisfy the
  constraint, similar in spirit to reporting error together with APD.

### Gaps
- Background knowledge, not verified: SMCDiff (Trippe et al., ICLR 2023) introduced the "replacement
  method" baseline and SMC for motif scaffolding on a Euclidean backbone diffusion; RFdiffusion (Watson et
  al., Nature 2023) conditions by fine-tuning with fixed motif (not inference-time inpainting); Genie 2
  (Lin et al., 2024) trains motif conditioning. Whether any of them restricts conditioning to a noise range
  was not checked.
- RSGM (De Bortoli et al. 2022), Leach et al. (SO(3) DDPM, 2022), Jagvaral et al. (SO(3) diffusion for
  orientations): no evidence found of RePaint or DPS completion experiments; not verified.
- No Riemannian (SO(3)^J) diffusion prior for human pose with RePaint/DPS completion was found. HuProSO3 is a
  flow (not diffusion) on SO(3)^J; NRDF is a distance field; DPoser and ScoreHMR are Euclidean diffusion on
  axis-angle / 6D.

## Which works report an accuracy–diversity front for completion

### Takeaway
None found. The closest are: DPoser (min/mean/std of MPJPE over S hypotheses), HuProSO3 (MPJPE with N=10
plus per-region diversity, and min-of-N vs N), CondMDI (FID vs keyframe error over stopping step), and
protein "designable and unique" counts. No paper found plots error against APD across sampler settings.

### Cited Findings
- DPoser reports min/mean/std MPJPE over 10 hypotheses, no APD — [DPoser](https://arxiv.org/html/2312.05541)
- HuProSO3 reports N=10 MPJPE/MGEO, diversity 11 mm visible / 109 mm occluded, and min-of-N at N=1 vs 20 — [HuProSO3](https://arxiv.org/html/2404.05675v1)
- PADS: single-hypothesis MPJPE only for completion; APD only for unconditional generation — [PADS](https://arxiv.org/html/2401.08930v2)
- CondMDI: FID / Diversity / keyframe error for several imputation stop points and keyframe counts — [CondMDI](https://arxiv.org/html/2405.11126)
- OmniControl / GMD: Diversity is a dataset-level statistic, alongside constraint errors — [OmniControl](https://arxiv.org/html/2310.08580); [GMD](https://arxiv.org/html/2305.12577)

### Inferences
- An error-vs-APD front for SO(3)^J pose completion, sweeping a sampler knob (e.g. the time range in which
  RePaint resampling or guidance is applied), appears to be unreported in the literature checked here and
  would be a novel presentation.
- Pattern across verified works: restriction of the prior/guidance to LOW noise (DPoser, ScoreHMR) is used
  for refinement and gives accuracy with little diversity; constraints at HIGH noise only (GMD trajectory
  imputation for t ≥ τ; CondMDI stopping replacement early) trade constraint accuracy for realism. No work
  found restricts RePaint resampling specifically to high noise.

### Gaps
- Not checked: DPoser-X full text, PriorMDM, DNO, MotionLCM, NRDF, ZeDO, BUDDI tables — any of these could
  contain a sweep resembling a front.
