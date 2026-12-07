# Noise-level experts in human pose / motion / body priors and in Lie-group diffusion

Scope note: researched 2026-12-07 with web search and reading arXiv abstract/HTML pages and project pages
(no downloaded code run). The PoseD-Flow entry also uses this repository's port of their network
(`src/hp/models/posedflow.py`). Earlier notes in
`docs/research/research_notes/Resampling restricted to high noise/pose_motion_completion.md` were reused for
facts that were already checked there; they are marked "(earlier note)".

Question: does any human pose / motion / body prior, or any diffusion / flow model on SO(3), SE(3) or Lie
groups, use several networks for different noise levels (noise-level experts, a low-noise refiner,
timestep-specialized fine-tuning, a cascade over noise bands), or explicitly analyze where along the noise
schedule the prior is inaccurate?

Our method, for comparison: a Riemannian score-based prior on SO(3)^J (AMASS) trained on all t; diagnosis
that completion error comes mostly from small noise (t < 0.1: +4.15 mm, above: -0.13 mm); copies of the
network fine-tuned only on narrow log-spaced low-noise bands; at sampling exactly one network acts per t
(a cascade); used for completion with RePaint + DPS against DPoser and PoseD-Flow.

Labels used below:
- **Verified**: read in the primary source (abstract, HTML or project page) in this or the earlier session.
- **Not verified**: background knowledge, or only a secondary summary; not re-read for this question.
- **Split by**: what a multi-network or multi-stage design divides: NOISE LEVEL, or something else
  (body part, trajectory vs pose, representation, resolution, quantization layer, sequence time, people,
  pipeline stage).

---

## A. Single-pose priors (the direct competitors)

### DPoser (Lu et al., 2023/2024) — https://arxiv.org/abs/2312.05541
- Model / domain: score-based diffusion (VP SDE) on SMPL body pose, axis-angle, z-normalized; AMASS. Used as a
  regularizer by "variational diffusion sampling" (optimization), not RePaint or DPS (earlier note).
- Networks: one fully connected denoiser for all t (Verified through DPoser-X, which reuses it as the body part
  model; Sec. 2.1/3.1 of https://arxiv.org/html/2508.00599).
- Noise-schedule analysis: yes, the most explicit in the pose-prior literature, but about *which t to query
  during optimization*, not about where the prior is inaccurate. "Truncated timestep scheduling": t decreases
  linearly from t_max to t_min; refinement "occurs at smaller t, specifically when t≤0.3"; ablation of random /
  fixed / uniform / truncated schedules (Verified, earlier note and DPoser-X HTML). A search summary also says
  DPoser's loss uses a log-type weight that up-weights low-noise samples (Not verified in the paper text).
- Two-stage / refiner: no.
- Closeness to ours: medium on the diagnosis side (they find low t is where pose detail lives), none on the
  architecture side (one network).

### DPoser-X (Lu et al., ICCV 2025 oral) — https://arxiv.org/abs/2508.00599
- Model / domain: whole-body (body + hands + face) diffusion pose prior; AMASS, MANO, FLAME data.
- Networks: one noise predictor ε_φ(x_t, t) per part (Verified, Sec. 2.1, 2.3). Three part models (body, hand,
  face) trained separately; "DPoser-X-fused" adds a fused module on top of the frozen part networks, trained on
  whole-body data (Verified, Sec. 2.5, Fig. 4). Masked / mixed training treats part-only data as incomplete
  whole-body data (Verified).
- Split by: BODY PART, not noise level.
- Noise-schedule analysis: task-specific truncated intervals, e.g. [0.2, 0.05] motion denoising, [0.15, 0.05]
  completion and IK, [0.12, 0.08] mesh recovery (Appendix E); Fig. S-1: larger t corrects implausible poses but
  alters good ones, smaller t preserves the input but corrects less; as t→0 the loss goes to zero; states the
  schedule does not transfer to images (Verified). No map of prior error vs t.
- Closeness: medium (diagnosis of t ranges for usage), architecture split by body part.

### PoseD-Flow / PoseRFM (Nadar, Foti, Birdal, CVPR 2026) — https://circle-group.github.io/research/PoseD-Flow ; https://cvpr.thecvf.com/virtual/2026/poster/39570
- Model / domain: Riemannian flow matching (manifm, Chen & Lipman) on SO(3)^21 SMPL body joints; guidance by
  "Riemannian D-Flow" (optimizing through the flow); tasks: generation, completion, motion denoising, HMR, IK
  (Verified, project page).
- Networks: one time-conditioned MLP (tMLP, 4×512, ConcatLinear with a bias linear in t, time-dependent Swish)
  for all t (Verified from the weights loaded by this repository's port, `src/hp/models/posedflow.py`). The
  project page mentions no refiner, no multiple networks and no analysis along t (Verified, page only; the
  PDF was too large to fetch).
- Closeness: same manifold as ours, single network, no per-t analysis found.

### GFPose (Ci et al., CVPR 2023) — https://arxiv.org/abs/2212.08641
- Score-based gradient field on 3D joint positions; one network for denoising, completion, generation via task
  masks (Verified abstract, earlier note). Single network; no noise-level split (Not verified in full text).

### Pose-NDF (Tiwari et al., ECCV 2022) — https://arxiv.org/abs/2207.13807
- Neural distance field on SO(3)^K (quaternions); projection by gradient descent. Training samples are
  Gaussian-perturbed poses (θ+ε)/‖θ+ε‖, whose distances are roughly χ-distributed (as described by NRDF,
  Verified there). One network. Not a diffusion model; "noise level" appears only as the distance
  distribution of training samples (Not verified in Pose-NDF itself).

### NRDF (He, Tiwari, Birdal, Lenssen, Pons-Moll, CVPR 2024) — https://arxiv.org/abs/2403.03122
- Neural Riemannian distance field on the product of quaternion manifolds; RDFGrad projection.
- Networks: one network f_φ for all distances (Verified).
- Relevant design: training distances h are drawn from a chosen distribution (half-Gaussian, exponential) and
  poses are generated as Exp_θ(h·v) so that there are "more samples near the surface with a gradual decrease for
  faraway regions" (Verified, Alg. 1). This is the distance-field analogue of putting training weight at small
  noise; no accuracy-vs-distance breakdown is reported (Verified).
- Closeness: low-medium; same motivation (precision near the manifold), done by a single network with
  reweighted data, not by experts.

### ScoreHMR (Stathopoulos et al., CVPR 2024) — https://arxiv.org/abs/2403.09623
- Diffusion over SMPL pose (6D) conditioned on image features; regression estimate DDIM-inverted to τ=50 of
  T=1000 then DPS-style guided back to 0; τ=50 beats τ=300 (51.1 vs 54.5 PA-MPJPE on 3DPW) (Verified, earlier
  note). One denoiser. Uses only the low-noise end of the schedule; no experts.

### BUDDI (Müller et al., CVPR 2024) — https://arxiv.org/abs/2306.09337
- Two-person interaction prior: transformer encoder (6 layers, 8 heads) over tokenized SMPL-X parameters of two
  people, noise level as a token; one network for all t (Verified). Fitting uses an SDS-inspired loss with "a
  single diffuse-denoise step, with a noise level at t=10"; tried 10–100, chose 10 because it "does not disturb
  the inputs too much" (Verified, qualitative only). Two optimization stages split by LOSS TERMS
  (interpenetration on in stage 2), not noise level.

### PADS (2024) — https://arxiv.org/abs/2401.08930
- Unconditional pose prior on 3D joint positions; DPS completion; one network (earlier note). No noise-level
  experts.

### ZeDO (Jiang et al., WACV 2024) — "Back to Optimization: Diffusion-based Zero-Shot 3D Human Pose Estimation"
- Starts the chain at an intermediate noise level and alternates denoising with optimization; one network
  (Not verified).

### Probabilistic (non-diffusion) pose priors / estimators
- "ProbPose" (Purkrabek & Matas, CVPR 2025, https://arxiv.org/abs/2412.02254) is a 2D pose *estimator* with
  calibrated keypoint presence, not a pose prior (Verified from abstract via search). No noise schedule.
- HuProSO3 (Dünkel et al., CVPR 2024, https://arxiv.org/abs/2404.05675): normalizing flow on SO(3)^J, one model,
  no noise schedule (earlier note).
- ProHMR (Kolotouros et al., ICCV 2021), HuManiFlow (Sengupta et al., CVPR 2023), VPoser (2019): flows / VAEs,
  single model, no diffusion time (Not verified in this session).
- MOPED, "Multi-modal Pose Diffuser" (2024, https://arxiv.org/abs/2410.14540): diffusion pose prior that
  refines HMR2.0 estimates by DDIM inversion, compared to ScoreHMR (search summary; single network Not
  verified).

---

## B. 3D pose lifting / pose refinement with diffusion

### DiffPose (Gong et al., CVPR 2023) — https://arxiv.org/abs/2211.16940
- 2D→3D lifting as diffusion from a GMM-initialized pose distribution with a GCN denoiser; one denoiser (Not
  verified in this session).

### DiffPose (Holmquist & Wandt, ICCV 2023) — https://arxiv.org/abs/2211.16487
- Conditional diffusion for multi-hypothesis 3D pose from 2D heatmaps; one denoiser (Not verified).

### D3DP (Shan et al., ICCV 2023) — https://arxiv.org/abs/2303.11579
- "learns a denoiser conditioned on 2D keypoints"; JPMA aggregates hypotheses joint by joint by reprojection
  error (Verified abstract). Multi-hypothesis aggregation is split by JOINT, not noise level; one denoiser.

### DiffHPE (Rommel et al., ICCVW 2023) — https://arxiv.org/abs/2309.01575
- Diffusion added on top of a deterministic lifter (MixSTE) to refine/complete under occlusion; one diffusion
  network (Not verified). The "refiner" here is a PIPELINE STAGE (regressor then diffusion), not a noise band.

### D3PRefiner (Yan et al., 2024) — https://arxiv.org/abs/2401.03914
- Diffusion-based refiner of the output of any 3D pose estimator, conditioned on 2D and noisy 3D poses (Verified
  abstract). Refiner = PIPELINE STAGE; no noise-level-specific design mentioned.

### Hand pose
- Cascaded Diffusion Framework for Probabilistic Coarse-to-Fine Hand Pose Estimation (2025,
  https://arxiv.org/abs/2510.00527): joint diffusion (noise → 3D keypoints) then a mesh latent diffusion model
  (keypoints → mesh). Cascade split by REPRESENTATION (joints then mesh) (search summary of the paper).
- Affordance-Guided Diffusion Prior for 3D Hand Reconstruction (Suzuki et al., 2025, ECCV 2026,
  https://arxiv.org/abs/2510.00506): diffusion prior refines occluded hand regions of WiLoR estimates;
  mechanism (partial noising, t used) not stated in the abstract (Not verified).
- HandDiff (CVPR 2024): single-stage diffusion on image–point cloud; its coarse-to-fine part is an attention
  network, not a second diffusion stage (search summary, Not verified).

### Body mesh recovery
- DiffMesh (WACV 2025): motion-aware diffusion for video HMR; optional HybrIK refinement step = PIPELINE STAGE
  (search summary).
- EgoWholeBody, "Egocentric whole-body motion capture with FisheyeViT and diffusion-based motion refinement"
  (Wang et al., 2023, https://arxiv.org/abs/2311.16495): a whole-body diffusion motion prior refines estimated
  motion using joint uncertainties (Verified abstract); split details not stated.

---

## C. Human motion generation / reconstruction

### MDM (Tevet et al., ICLR 2023) — https://arxiv.org/abs/2209.14916
- Transformer predicting x0; one network for all t; editing by overwriting x̂0 at every step (earlier note).

### PriorMDM (Shafir et al., ICLR 2024) — https://arxiv.org/abs/2303.01418
- DoubleTake splits SEQUENCE TIME (intervals and transitions); ComMDM splits PEOPLE (two frozen priors + slim
  communication block); DiffusionBlending splits JOINTS (priors fine-tuned per controlled joint, blended).
  Nothing split by noise level (Verified abstract).

### MotionDiffuse (Zhang et al., 2022; TPAMI 2024) — https://arxiv.org/abs/2208.15001
- Body-part instructions and time-varied prompts: split by BODY PART and SEQUENCE TIME (Verified abstract).
  Single denoiser (Not verified explicitly).

### ReMoDiffuse (Zhang et al., ICCV 2023) — https://arxiv.org/abs/2304.01116
- Retrieval-augmented single denoiser; condition mixture at sampling (Not verified).

### PhysDiff (Yuan et al., ICCV 2023) — https://arxiv.org/abs/2212.02500
- Physics projection (simulated character imitation) inserted into the sampling of a pretrained MDM /
  MotionDiffuse; one denoiser.
- Explicit schedule analysis (Verified, Sec. 4.3, Table 4): "it is better to schedule the physics-based
  projection steps consecutively toward the end"; End-4-Space-1 best (FID 0.433, Phys-Err 4.111) vs Uniform-4
  (0.473 / 4.921) and Start-heavy schedules; reason given: early-step motions are near the dataset mean.
- Closeness: low (placement of a corrector along t, not of networks), but a clear "the end of the schedule is
  where it matters" finding in human motion.

### OmniControl (Xie et al., ICLR 2024) — https://arxiv.org/abs/2310.08580
- Spatial guidance with a piecewise number of iterations (switch at T_s=10) + learned realism guidance
  (ControlNet-like copy); one base denoiser (earlier note). The ControlNet copy is split by CONDITION, not noise.

### GMD (Karunratanakul et al., ICCV 2023) — https://arxiv.org/abs/2305.12577
- Two diffusion models: trajectory model then full motion model = split by REPRESENTATION / PIPELINE STAGE.
  Imputation and guidance stopped at t=20/1000; extra trajectory imputation only for t ≥ τ (earlier note).

### CondMDI (2024) — https://arxiv.org/abs/2405.11126 ; DNO (CVPR 2024) — https://arxiv.org/abs/2312.11994
- Single denoisers; CondMDI studies where imputation stops along t (accuracy vs realism) (earlier note).

### EMDM (Zhou et al., ECCV 2024) — https://arxiv.org/abs/2312.02256
- Conditional denoising diffusion GAN for few large steps (Verified abstract); one generator conditioned on t
  (Not verified explicitly).

### MotionLCM (Dai et al., ECCV 2024) — https://arxiv.org/abs/2404.19759
- Latent consistency model distilled from a latent motion diffusion model + ControlNet; one network
  (Not verified).

### MoMask (Guo et al., CVPR 2024) — https://arxiv.org/abs/2312.00063
- Residual VQ; masked transformer for the base layer, residual transformer for higher layers (Verified
  abstract). Coarse-to-fine split by QUANTIZATION LAYER; not diffusion.

### HuMoR (Rempe et al., ICCV 2021) — https://arxiv.org/abs/2105.04668
- Conditional VAE transition model + test-time optimization; no diffusion time (Not verified in this session).

### RoHM (Zhang et al., CVPR 2024 oral) — https://arxiv.org/abs/2401.08570
- TrajNet (global trajectory), PoseNet (local pose), TrajControl (trainable copy of TrajNet's encoder);
  iterative inference K=2 (Verified). Split by TRAJECTORY vs POSE. Each denoiser covers all t; training uses a
  curriculum over *input* noise and occlusion, not diffusion-time experts; score guidance "enabled for the last
  100 denoising steps for PoseNet" (Verified).

### InterGen (Liang et al., IJCV 2024) — https://arxiv.org/abs/2304.05684
- Two cooperating (weight-shared) denoisers for two people: split by PERSON (search summary).

### OMG (Liang et al., CVPR 2024) — https://arxiv.org/abs/2312.08985
- 1B unconditional pretraining, then a trainable copy with Mixture-of-Controllers; experts are TEXT-TOKEN
  specific (Verified via search summary of the paper).

### Part-based MoE for text-to-motion (Seon et al., 2025)
- Experts specialize in BODY PARTS with a gating network (search summary of abstract; timestep routing Not
  verified).

### MotionMix (Hoang et al., AAAI 2024) — https://arxiv.org/abs/2401.11115  (noise-level split of DATA)
- One network, but training data is split by NOISE LEVEL: noisy annotated motions are used for t ∈ [T*+1, T]
  and clean unannotated motions for t ∈ [1, T*]; at sampling: conditional rough motion in the first T−T*
  steps, then unconditional refinement in the last T* steps; T* chosen empirically, ablated in Table 4
  (Verified, abstract + method excerpts).
- Closeness: medium-high in idea (the low-noise end is treated as a separate regime with its own data and
  condition), but a single network and no fine-tuned copies.

### B2A-HDM (Xie et al., arXiv 2023; AAAI 2024 per secondary sources, venue not on the arXiv page) — https://arxiv.org/abs/2312.10960  (closest in human motion)
- Text-to-motion; a Basic Diffusion Model in a low-dimensional latent space, then an Advanced Diffusion Model in
  a high-dimensional latent space whose denoising is split into sub-processes, "each denoiser is assigned a
  specific timestep interval during training" (Verified).
- Split by NOISE LEVEL inside the advanced model: 2 denoisers, ε^h1 for t > T^h/2 and ε^h2 for t ≤ T^h/2
  (Algorithm 1); trained "in a single training procedure", independently on their intervals; no fine-tuning
  from a shared full-range model described. Also split by LATENT DIMENSION (basic → advanced). Ablation of the
  number of advanced denoisers: 1 → FID 0.315, 2 → 0.084, 3 → 0.130, 4 → 0.139; the split point (midpoint) is
  not ablated; no per-t error diagnosis (Verified).
- Closeness to ours: the only human-motion work found with timestep-interval experts. Differences: generation
  (not a prior for completion), Euclidean latent space (not SO(3)^J), equal halves (not narrow log-spaced
  low-noise bands), trained jointly in one procedure, each on its interval (not fine-tuned copies of a
  full-range model; whether from scratch is not stated), no
  diagnosis that the low-noise end is where the error comes from.

### Step-aware fine-tuning / alignment of motion diffusion (2025–2026)
- EasyTune (2026, https://arxiv.org/abs/2602.07967): step-aware fine-tuning of motion diffusion, updating at
  each denoising step (search summary; single network; Not verified).
- ReAlign (2025, https://arxiv.org/abs/2511.19217): step-aware reward model + reward-guided sampling; no extra
  denoisers (search summary).
- Neither trains noise-band experts as far as the summaries show.

### Adjacent: human video animation
- AlignHuman (2025, https://arxiv.org/abs/2506.11144): "two specialized LoRAs as expert alignment modules", one
  per timestep segment, only one active per step; early steps "primarily control motion dynamics", later steps
  manage "fidelity and human structure" (Verified abstract). Split by NOISE LEVEL, by fine-tuning (LoRA) on top
  of a shared base — structurally the closest to our "fine-tuned copies per band", but video pixels, preference
  optimization, two coarse segments.

---

## D. Diffusion / flow models on SO(3), SE(3), Lie groups, Riemannian manifolds

### Riemannian score-based generative models (De Bortoli et al., NeurIPS 2022) — https://arxiv.org/abs/2202.02763
- One score network for all t (Not verified in this session). No noise-level experts known.

### Riemannian diffusion models (Huang et al., NeurIPS 2022) — https://arxiv.org/abs/2208.07949
- Variational framework, one network (Not verified).

### Leach et al., "Denoising diffusion probabilistic models on SO(3) for rotational alignment" (ICLR 2022 GTRL workshop) — https://mlanthology.org/iclrw/2022/leach2022iclrw-denoising
- DDPM on SO(3) with the IGSO(3) distribution; synthetic and alignment tasks (Verified via search summary).
  Single network (Not verified).

### Jagvaral et al., unified SO(3) diffusion (2023) — https://arxiv.org/abs/2312.11707
- SGM and DDPM on SO(3) (computer vision, astrophysics) (search summary); single network (Not verified).

### FrameDiff (Yim et al., ICML 2023) — https://arxiv.org/abs/2302.02277
- SE(3)^N diffusion (IGSO(3) on rotations) for protein backbones; one network (FramePred) for all t
  (Verified).
- Low-noise-specific training: "We apply auxiliary losses only when t is sampled near 0 (t < T_F/4)", because
  that is when "the fine-grained characteristics emerge"; sampling "commonly destabilized in the final steps",
  so it stops at ε > 0 (Verified). This is the clearest Lie-group example of treating the low-noise regime
  differently, but with extra loss terms on one network, not experts.

### FrameFlow (Yim et al., 2023) — https://arxiv.org/abs/2310.05297
- SE(3) flow matching; trains rotations with a linear schedule but samples with an exponential one
  κ(t)=e^{−ct} (c=10) so rotations reach the data faster than translations; the linear schedule "perform[s]
  poorly for SO(3)" (Verified). One network. A schedule-along-t finding specific to SO(3), not experts.

### RFdiffusion (Watson et al., Nature 2023) — https://www.nature.com/articles/s41586-023-06415-8
- One network fine-tuned from RoseTTAFold for all t; "partial diffusion" noises to an intermediate t and
  denoises (Not verified in this session). Fine-tuning is per TASK / conditioning, not per noise band.

### FoldFlow (Bose et al., ICLR 2024) — https://arxiv.org/abs/2310.02391
- SE(3) (stochastic / OT) flow matching for proteins; one network; auxiliary losses only at small t per a
  secondary summary (Not verified in the paper).

### Riemannian flow matching (Chen & Lipman, ICLR 2024) — https://arxiv.org/abs/2302.03660
- One time-conditioned field; basis of PoseRFM (Not re-verified).

### Flow matching on Lie groups (Sherry & Smets, GSI 2025) — https://arxiv.org/abs/2504.00494
- Exponential curves instead of geodesics on matrix Lie groups (Verified via search summary). No noise-level
  experts reported.

### Diffusion generative modeling on Lie group representations (Bertolini et al., NeurIPS 2025) — https://arxiv.org/abs/2502.02513
- Generalized score matching on Lie groups; SO(3) conformers, SE(3) docking (Verified abstract); network
  structure along t not stated.

### Theory: "Diffusion Model for Manifold Data: Score Decomposition, Curvature, and Statistical Complexity" (Zhang, Huang, Zhao, Wang, Chen; arXiv 2026) — https://arxiv.org/abs/2603.20645
- Data on a d-dimensional submanifold embedded in R^D. The score approximator is *constructed* from
  "sub-networks for small noise and large noise respectively" joined by "a time switching network" with a
  linearly interpolated "grace period"; result: "when combining the large and small noise regimes, the small
  noise error is dominating" (Verified, first 100k characters; theory only, no experiments seen).
- Closeness: the strongest *theoretical* support found for our diagnosis and our time-switched experts on
  manifold data, but it is an approximation-theory construction, not a trained method, and not intrinsic
  SO(3).

---

## E. Cross-domain context (images; not in scope, for orientation only)
- eDiff-I (Balaji et al., 2022, https://arxiv.org/abs/2211.01324) and ERNIE-ViLG 2.0 (2022,
  https://arxiv.org/abs/2210.15257): ensembles of expert denoisers by timestep interval, one expert per step;
  eDiff-I specializes experts by fine-tuning from a shared model (Not verified in this session; ERNIE-ViLG 2.0
  per search summary). Remix-DiT (2024, https://arxiv.org/abs/2412.05628) notes the optimal number of experts
  and partition is unknown (search summary). These are the general prior art for noise-level experts; another
  note should cover them.

---

## Works checked that use a single network for all noise levels (backing the absence claim)

| Work | Year | Domain | Networks along t | Other split (if any) | Status |
|---|---|---|---|---|---|
| DPoser | 2023/24 | SMPL body pose prior | 1 | - | Verified |
| DPoser-X | 2025 | whole-body pose prior | 1 per part | body part (+ fused module) | Verified |
| PoseD-Flow / PoseRFM | 2026 | SO(3)^21 pose prior | 1 (tMLP) | - | Verified (port + page) |
| GFPose | 2023 | 3D joint pose prior | 1 | task masks | abstract only |
| Pose-NDF | 2022 | SO(3)^K distance field | 1 (no t) | - | Not verified |
| NRDF | 2024 | SO(3)^K distance field | 1 (no t) | - | Verified |
| ScoreHMR | 2024 | SMPL pose, HMR | 1 | - | Verified (earlier note) |
| BUDDI | 2024 | two-person SMPL-X | 1 | optimization stages by loss | Verified |
| PADS | 2024 | 3D joint pose prior | 1 | - | earlier note |
| DiffPose (Gong) / DiffPose (Holmquist) | 2023 | 3D lifting | 1 | - | Not verified |
| D3DP | 2023 | 3D lifting | 1 | hypothesis aggregation by joint | abstract |
| DiffHPE / D3PRefiner | 2023/24 | 3D lifting refinement | 1 | pipeline stage | partly abstract |
| MDM | 2023 | motion | 1 | - | earlier note |
| PriorMDM | 2024 | motion | 1 base | sequence time / people / joints | abstract |
| MotionDiffuse | 2022 | motion | 1 | body part / sequence time | abstract |
| ReMoDiffuse | 2023 | motion | 1 | - | Not verified |
| PhysDiff | 2023 | motion | 1 (pretrained) | projection placed late in t | Verified |
| OmniControl | 2024 | motion | 1 + control copy | condition | earlier note |
| GMD | 2023 | motion | 1 per stage | trajectory vs motion | earlier note |
| EMDM | 2024 | motion | 1 generator | - | abstract |
| MotionLCM | 2024 | motion | 1 | - | Not verified |
| MoMask | 2024 | motion (not diffusion) | - | quantization layer | abstract |
| HuMoR | 2021 | motion (CVAE) | - | - | Not verified |
| RoHM | 2024 | motion reconstruction | 1 per model | trajectory vs pose | Verified |
| MotionMix | 2024 | motion | 1 | training DATA split by t | Verified |
| FrameDiff | 2023 | SE(3)^N proteins | 1 | aux. losses only t < T/4 | Verified |
| FrameFlow | 2023 | SE(3)^N proteins | 1 | rotation schedule at inference | Verified |
| RFdiffusion | 2023 | SE(3)^N proteins | 1 | task fine-tuning | Not verified |
| FoldFlow | 2024 | SE(3)^N proteins | 1 | - | Not verified |
| RSGM (De Bortoli) / RDM (Huang) | 2022 | Riemannian manifolds | 1 | - | Not verified |
| Leach SO(3) DDPM / Jagvaral SO(3) | 2022/23 | SO(3) | 1 | - | Not verified |
| Riemannian FM / Lie-group FM / Lie-rep diffusion | 2024/25 | manifolds, Lie groups | 1 | - | Not verified |

Works with several networks along t that were found: **B2A-HDM** (human motion, 2 timestep-interval
denoisers, Verified), **AlignHuman** (human video, 2 timestep-segment LoRAs, Verified abstract), and the image
models in Section E. Theory: Zhang et al. 2026 (time-switched sub-networks on manifold data).

---

## Synthesis: closest prior art in this field and how far it is from ours

1. **No human pose / body prior uses noise-level experts.** Every pose prior checked (DPoser, DPoser-X,
   PoseD-Flow/PoseRFM, GFPose, ScoreHMR, BUDDI, PADS, NRDF, Pose-NDF, HuProSO3) uses one network for all
   noise levels. Where they have several networks, the split is by body part (DPoser-X), person (BUDDI's joint
   model, InterGen), or pipeline stage (refiners on top of regressors). This absence is based on the works
   listed above and on several targeted searches; it is not a proof that no such paper exists.

2. **The pose-prior literature already agrees that low noise is where pose detail lives**, but only uses it to
   choose *where to query* a single network: DPoser/DPoser-X truncated schedules ([0.05, 0.2]), ScoreHMR τ=50/1000,
   BUDDI t=10, RoHM guidance in the last 100 steps, PhysDiff projection at the end. None measures the
   *prior's error* as a function of t, and none concludes that the network itself is least accurate there.
   Our per-t diagnosis (t < 0.1 carries +4.15 mm of completion error, the rest −0.13 mm) appears to be new for
   pose priors.

3. **Closest in human motion: B2A-HDM (AAAI 2024).** It does split the denoising range among separate
   denoisers by timestep interval (two halves of the advanced model), and shows 2 experts beat 1 (FID 0.084 vs
   0.315). Distance from ours: text-to-motion generation in a Euclidean latent space, not a prior on SO(3)^J
   used for completion; equal halves rather than narrow log-spaced low-noise bands; experts trained from scratch
   jointly, each on its interval, rather than fine-tuned copies of a full-range model; split point not ablated; no
   diagnosis of which band causes error.

4. **Closest in idea of a separate low-noise regime: MotionMix (AAAI 2024)**, which feeds different data and
   drops the condition below a pivot T*, with one network. **AlignHuman (2025)** is structurally closest to
   "fine-tuned copies per band" (timestep-segment LoRAs on a shared base) but in audio-driven video.

5. **Lie groups / SO(3) / SE(3): no noise-level experts found.** FrameDiff (auxiliary losses only for
   t < T/4, where "fine-grained characteristics emerge"; instability in the final steps) and FrameFlow (separate
   inference schedule for rotations) show that the low-noise end of SO(3)-type diffusion needs special
   treatment, but both keep one network. The only manifold work with time-switched small-/large-noise
   sub-networks is the 2026 theory paper of Zhang et al., which also finds that small-noise error dominates; it
   is a proof construction without experiments.

6. **Net position of our method:** (a) noise-band experts for a pose prior on SO(3)^J, (b) fine-tuned from a
   full-range network on narrow log-spaced low-noise bands, (c) chosen from a per-t error diagnosis of
   completion, (d) used inside RePaint + DPS completion — no work found combines any two of (a)–(d) in the pose,
   motion or Lie-group literature. Closest single ingredients: B2A-HDM for (a) in motion, AlignHuman / eDiff-I
   for (b) outside the field, Zhang et al. 2026 for the theory behind (c), DPoser for "low t matters" in pose
   priors.

## Gaps / not verified
- PoseD-Flow full PDF (too large to fetch); single network inferred from the released weights loaded by our
  port, not from the paper text.
- Not re-read in this session: GFPose full text, Pose-NDF, both DiffPose papers, DiffHPE, ReMoDiffuse,
  MotionLCM, HuMoR, RFdiffusion, FoldFlow, RSGM, RDM, Leach, Jagvaral, Riemannian FM. Their single-network
  status is background knowledge.
- Seon et al. 2025 part-based MoE and EasyTune 2026: only search summaries; timestep routing not checked.
- B2A-HDM: whether BDM covers the high-noise steps and ADM the rest is inconsistent in the paper itself
  (text vs Algorithm 1).
- Search for 2024–2026 low-noise "refiner" diffusion models for motion / hands / HMR found only pipeline-stage
  refiners (D3PRefiner, DiffMesh, EgoWholeBody, cascaded hand diffusion) — absence of noise-band refiners there
  is search-based, not exhaustive.
- URLs written from memory and not opened in this session (IDs believed correct, check before citing):
  DiffPose Gong 2211.16940, DiffPose Holmquist 2211.16487, DiffHPE 2309.01575, Pose-NDF 2207.13807,
  ReMoDiffuse 2304.01116, MotionLCM 2404.19759, HuMoR 2105.04668, RSGM 2202.02763, RDM 2208.07949,
  Riemannian FM 2302.03660, eDiff-I 2211.01324, RFdiffusion (Nature s41586-023-06415-8).


## Check of 2026-12-07 (abstract and HTML pages, web-fetch)

- B2A-HDM: two denoisers, each on its own timestep interval, verified; "we train all of them in a single
  training procedure" (not separately); 0.084 verified in Table 1(a), the one-denoiser 0.315 only from a summary
  of Table 7c; works in a latent space. The arXiv page shows no venue.
