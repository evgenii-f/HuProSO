# Temporal handling when denoising human motion with a per-frame pose prior

Scope: temporal regularizers, smoothing filters, rotation vs. position smoothing, smoothing inside vs. after the
optimization, boundary effects in chunked sequences, bandwidth vs. noise level. Notes compiled 2026-12-08.
Sources were read through web fetches; where only an abstract or search snippet was available this is said.
Calculations marked "(own calculation)" are mine and are not from a source.

## 1. What temporal terms do published pose-prior and video-fitting methods use, and are they ablated?

### Takeaway
Almost every per-frame-prior motion-denoising paper uses one first-order term: the squared L2 of frame-to-frame
differences of SMPL joints (DPoser, HuMoR's VPoser-t, SLAHMR) or vertices (Pose-NDF). None of them uses
acceleration or jerk, none applies post-hoc filtering, and none ablates the temporal term on the noisy-joint
benchmark. Our unsquared L2 vertex-velocity term plus a Gaussian post-filter is therefore already outside the
published protocol. The size of our filter gain (25.2 → 15.5 mm at σ = 40 mm) is larger than the gap between any
two priors in the published tables (DPoser 19.87 vs. no prior 24.19 mm).

### Cited Findings
**DPoser (body-only, the protocol source)**
- Motion denoising uses "60-frame sequences from AMASS, following the HuMoR setup". Gaussian noise with σ = 40 mm is
  added to the 3D joint positions (also 20 and 100 mm in Tables 6/S-2). The frame rate is not stated, HumanEva is
  not named, and no post-hoc filtering is mentioned. Initialization is the SMPL mean pose with small noise, and the
  shape is fixed at the mean — [DPoser](https://arxiv.org/html/2312.05541)
- Objective: data term $L_{obs}=\sum_{t=0}^{N-1}\lVert M_J(\theta^t,\beta_0)-J^t_{obs}\rVert_2^2$ and temporal term
  $L_{temp}=\sum_{t=1}^{N-1}\lVert M_J(\theta^{t-1},\beta_0)-M_J(\theta^{t},\beta_0)\rVert_2^2$. The temporal term is
  a squared first difference on SMPL joints, not on vertices or rotations, with no acceleration term. Weights,
  iterations and optimizer are not reported — [DPoser](https://arxiv.org/html/2312.05541)
- MPJPE (mm) at 40 mm on AMASS / HPS: no prior 24.19 / 23.67; VPoser 23.42 / 22.78; Pose-NDF 22.13 / 21.60;
  MVAE 26.80 / –; HuMoR 22.69 / –; DPoser 19.87 / 20.54. At 20 mm: no prior 15.33, VPoser 15.20, Pose-NDF 13.84,
  DPoser 13.64. At 100 mm: no prior 51.48, VPoser 49.10, Pose-NDF 46.10, DPoser 33.18 (AMASS). Input ("before")
  errors are 31.93 / 63.81 / 159.78 mm at σ = 20 / 40 / 100 — [DPoser](https://arxiv.org/html/2312.05541)
- The temporal term is not ablated. The ablations cover timestep scheduling, normalization and rotation
  representation only — [DPoser](https://arxiv.org/html/2312.05541)

**DPoser-X (ICCV 2025)**
- Repeats the body-only DPoser motion-denoising table (DPoser 19.87 mm at 40 mm). DPoser-X itself is not reported
  on motion denoising, and the paper describes no temporal term for this task. The objective is stated as
  $L_{IK}+L_{DPoser}$ — [DPoser-X](https://arxiv.org/html/2508.00599v2)
- Timestep-range sensitivity (MPJPE). At 40 mm: [0.15, 0.05] → 19.83; [0.2, 0.05] → 19.87; [0.2, 0.1] → 21.68.
  At 100 mm: [0.15, 0.05] → 36.13; [0.2, 0.05] → 34.15; [0.2, 0.1] → 33.18; [0.25, 0.1] → 33.83. More denoising
  steps hurt: MPJPE 19.87 (1 step) vs. 21.34 (10 steps) — [DPoser-X](https://arxiv.org/html/2508.00599v2)

**PoseD-Flow (CVPR 2026; Nadar, Foti, Birdal)**
- The project page and CVPR listing claim state-of-the-art motion denoising and say the model "is not explicitly
  trained for motion tasks" — [project page](https://circle-group.github.io/research/PoseD-Flow);
  [CVPR poster](https://cvpr.thecvf.com/virtual/2026/poster/39570)
- **Not verified:** the paper PDF exceeded the fetch size limit and the CVF supplement returned 403. Its dataset
  (HumanEva?), frame rate, temporal term and numbers could not be read.

**Pose-NDF (ECCV 2022)**
- Motion denoising objective: $\lambda_v L_v+\lambda_\theta L_\theta+\lambda_t L_t$, with the temporal term on SMPL
  **vertices**, squared: $L_t=\lVert M(\beta_0,\hat\theta^t)-M(\beta_0,\theta^{t-1})\rVert_2^2$. For the VPoser
  baseline it uses an **unsquared** L2 on latent differences, $\lVert z^{t-1}-\hat z^t\rVert_2$. Weights are not
  given — [Pose-NDF](https://ar5iv.labs.arxiv.org/html/2207.13807)
- The Pose-NDF noise model is different from ours: Gaussian noise on joint rotations, about 9.3 cm on average.
  Per-vertex error (cm) on noisy AMASS for 60 / 120 / 240 frames: VPoser 8.96 / 9.13 / 9.15; HuMoR
  11.04 / 17.14 / 30.31; Pose-NDF 7.96 / 8.31 / 8.46 — [Pose-NDF](https://ar5iv.labs.arxiv.org/html/2207.13807)

**NRDF (CVPR 2024)**
- No motion or temporal experiment and no temporal term anywhere; all tasks are per pose — [NRDF](https://ar5iv.labs.arxiv.org/html/2403.03122)

**HuMoR (ICCV 2021)**
- Noisy-joint experiment: 3 s AMASS clips; AMASS is subsampled to 30 Hz, so a clip is about 90 frames (the rate for
  this exact experiment is implied, not stated); noise is Gaussian with σ = 4 cm on 3D joints. Joint error (cm):
  VPoser-t 3.67, MVAE 2.68, HuMoR 2.27. Vertex error: 4.98 / 4.42 / 3.55. Accel (m/s²): VPoser-t 4.61, MVAE 6.5,
  HuMoR 5.23 — [HuMoR](https://ar5iv.labs.arxiv.org/html/2105.04668)
- VPoser-t is the initialization stage alone: a squared joint data term, the VPoser latent prior, and
  $E_{smooth}=\sum_t\sum_j\lVert p_t^j-p_{t-1}^j\rVert^2$, a squared first difference on joints. The main HuMoR
  stage drops $E_{smooth}$. It keeps a bone-length consistency term and a contact-weighted joint-displacement term,
  and is solved with L-BFGS — [HuMoR](https://ar5iv.labs.arxiv.org/html/2105.04668)
- The VPoser number differs between tables: 36.7 mm in HuMoR's own table vs. 23.42 mm in DPoser's
  ([DPoser](https://arxiv.org/html/2312.05541)). The two runs use the same kind of method with different
  implementations and weights.

**RoHM (CVPR 2024)**
- No acceleration or jerk loss, and no test-time smoothness optimization. Training uses squared joint-position and
  joint-velocity losses ($\lambda_{3D}=100$, $\lambda_{vel}=1000$) and a foot-skate velocity loss. Smoothness at
  test time comes from the diffusion model and an iterative TrajNet/PoseNet scheme. The authors say guidance
  "slightly impacts motion smoothness". AMASS is at 30 fps, training clips are 144 frames, and the noise is added
  to SMPL parameters, not joints — [RoHM](https://arxiv.org/html/2401.08570v2)

**SLAHMR (CVPR 2023)**
- Stage 2: $E_{smooth}=\sum_i\sum_t\lVert J^i_t-J^i_{t+1}\rVert^2$ (squared, world joints) with
  $\lambda_{smooth}=5$, VPoser latent $\lambda_{pose}=0.04$, 60 iterations. Stage 3 replaces it with the HuMoR
  prior and an unsquared, contact-weighted foot-skate term ($\lambda_{skate}=100$). The horizon grows in 10-frame
  steps, and evaluation uses 100-frame sequences. No ablation isolates $E_{smooth}$ — [SLAHMR](https://ar5iv.labs.arxiv.org/html/2302.12827)

**SMPLify-style video fitting with a DCT prior: MuVS (Huang et al., 3DV 2017)**
- A temporal prior on 3D SMPL joint trajectories: each joint coordinate trajectory is fit by the first 10 DCT
  components, with a robust Geman-McClure residual between trajectory and reconstruction. Windows are 30 frames.
  Gain on HumanEva (2D-keypoint input, mm): 2 views 68.78 → 67.49, 3 views 63.37 → 62.23, monocular 69.7 → 67.2.
  The authors say the gain shrinks with more views — [MuVS](https://ar5iv.arxiv.org/html/1707.07548)

**PhysCap, VIBE, WHAM, GLAMR, TCMR**
- PhysCap's kinematic stage has a temporal-stability term $E_{smooth}$ penalizing (root) acceleration, plus
  temporally filtered 2D/3D keypoints. The exact formula was not read (search snippet only) — [PhysCap](https://arxiv.org/abs/2008.08880)
- The VIBE README lists "06/10/2020: Support OneEuroFilter smoothing" as a post-process in the demo. The parameters
  were not verified — [VIBE README](https://cdn.jsdelivr.net/gh/mkocabas/vibe@master/README.md)
- TCMR's output is already smooth: Accel 6.8 on 3DPW before SmoothNet and 6.0 after, with MPJPE unchanged at
  86.5 — [SmoothNet](https://arxiv.org/html/2112.13715v2)

### Inferences
- The published protocol fixes one first-order squared joint-difference term, so the benchmark compares priors with
  a fixed, weak temporal model. Because DPoser's own prior gain at 40 mm is only 4.3 mm (24.19 → 19.87) while our
  post-filter gains 9.7 mm, the temporal model is the larger lever. This supports the hypothesis in the brief.
- Our term $\sum_t\lVert V_t-V_{t-1}\rVert_2$ (unsquared) is a group total-variation penalty, which differs from all
  published choices (squared). See Section 2 on staircasing.
- The noise convention can be checked from DPoser's "before" errors. A 3D Gaussian with per-coordinate σ has a mean
  norm of $2\sqrt{2/\pi}\,\sigma\approx1.596\sigma$, giving 63.8 / 159.6 mm at σ = 40 / 100, against the reported
  63.81 / 159.78. So "σ = 40 mm" is per coordinate (own calculation).
- Since no paper ablates the temporal term, adding one (velocity vs. acceleration, squared vs. not, joints vs.
  vertices, with and without the post-filter) for all priors would be a contribution in itself.

### Gaps
- PoseD-Flow's motion-denoising protocol and temporal term (HumanEva subset? 60 fps?) could not be read.
- WHAM and GLAMR temporal terms were not checked. Both are mainly regression or infilling models, and I found no
  fetched source.
- HuMoR/DPoser weights for the temporal term are not published in the text that was read.
- No paper found that ablates velocity vs. acceleration, or squared vs. unsquared, on the AMASS noisy-joint
  benchmark.

## 2. Classical optimal smoothing for i.i.d. Gaussian noise vs. learned motion denoisers

### Takeaway
For i.i.d. noise on smooth trajectories, linear smoothers of the right bandwidth are hard to beat by much:
- In SmoothNet's comparison the Gaussian filter is the best classical filter on AIST++; Gaussian and SG are about
  tied on Human3.6M. A learned temporal network (SmoothNet) adds about 1 to 6 mm on top of the best filter in
  MPJPE (5.9 on AIST++, 1.9 on MuPoTS, 0.8 on H36M FCN).
- Holden (2018) found that learned temporal CNN/LSTM priors were "not significantly stronger" than a Savitzky–Golay
  post-filter on a per-pose network.
- One-Euro is the wrong tool for offline denoising; it is worse than the unfiltered input in MPJPE.
- Penalized smoothers (splines, Whittaker, Kalman/RTS with Matérn priors) are the principled family and handle
  boundaries better than a truncated FIR kernel.

### Cited Findings
**SmoothNet (ECCV 2022): learned temporal-only refinement**
- Architecture and use: a temporal-only FC network per joint trajectory with window T = 32 and stride 1. The
  overlapping windows are averaged. Input is 3D positions by default, or 6D rotations for SMPL. It is trained on
  estimator outputs against ground truth — [SmoothNet](https://arxiv.org/html/2112.13715v2)
- AIST++ / VIBE (Accel / MPJPE / PA-MPJPE): input 31.64 / 106.90 / 72.84.
  - Best-MPJPE settings: Gaussian1d 4.95 / 103.42 / 71.11; Savitzky–Golay 5.84 / 105.80 / 72.15; One-Euro
    10.82 / 108.55 / 74.67.
  - At matched Accel: Gaussian 105.71, SG 118.25, One-Euro 135.71 MPJPE.
  - SmoothNet 4.15 / 97.47 / 69.67. TCN(243) 99.76 and a Transformer 99.30 MPJPE, both worse than SmoothNet.

  — [SmoothNet](https://arxiv.org/html/2112.13715v2)
- Human3.6M FCN (3D): input 54.55 MPJPE; SG (matched Accel) 53.48; Gaussian1d 53.67; SmoothNet 52.72 — [SmoothNet](https://arxiv.org/html/2112.13715v2)
- MuPoTS-3D, TPoseNet (Accel / MPJPE): input 12.70 / 103.33; best filter (Gaussian1d) 8.61 / 102.70; SmoothNet
  7.23 / 100.78 — [SmoothNet](https://arxiv.org/html/2112.13715v2)
- Synthetic Gaussian noise on Human3.6M 3D positions. Noise is applied to a frame with probability p; σ is called
  "noise variance" in mm, which is ambiguous. SmoothNet is trained on the same noise. MPJPE in → out:
  - p = 0.5: σ 10 → 9.68 → 3.54; σ 50 → 48.42 → 7.00; σ 100 → 96.84 → 20.38.
  - p = 0.9, σ 50: 74.46 → 16.85.
  - p = 0.1, σ 50: 11.46 → 2.46.

  No filter baseline is given for this setting — [SmoothNet](https://arxiv.org/html/2112.13715v2)
- Limitations:
  - SmoothNet sometimes raises MPJPE: TCMR on H36M 73.6 → 73.9; cross-dataset FCN AIST++ → H36M 54.55 → 61.79.
  - Gaussian filters over-smooth when the kernel size exceeds 65.
  - The authors claim SmoothNet keeps high-frequency motion ("Posing") better than low-pass filters.

  — [SmoothNet](https://arxiv.org/html/2112.13715v2)

**Holden 2018, "Robust solving of optical motion capture data by denoising"**
- A per-pose ResNet denoiser followed by a Savitzky–Golay filter of polynomial degree 3 and a window of "roughly
  one eighth of a second" at 120 fps. The filter is applied to each component of the joint transformation
  matrices, which are then orthogonalized with SVD and passed to IK. The cubic polynomial is justified as "locally
  the data has a jerk of zero" (citing Flash & Hogan 1985) — [Holden 2018](https://theorangeduck.com/media/uploads/other_stuff/neural_solver.pdf)
- Temporal networks did not help. Positional error (mm): ResNet (per-pose) 13.27, GRU 19.22, LSTM 27.59,
  CNN 30.58, joint-space CNN 19.70, joint-space LSTM 48.96. The author "did not find the temporal prior learned by
  these methods to be significantly stronger than the Savitzky-Golay filtering" and saw over-smoothing on hard
  impacts — [Holden 2018](https://theorangeduck.com/media/uploads/other_stuff/neural_solver.pdf)

**One-Euro filter**
- An adaptive low-pass for real-time use. The recommended starting point is beta = 0 and min cutoff about 1 Hz,
  lowered to cut jitter at the cost of lag — [One Euro](https://cristal.univ-lille.fr/~casiez/1euro)

**Biomechanics comparisons of automatic smoothers**
- Giakas & Baltzopoulos (1997) compared six automatic methods on 1440 walking signals with known noise. No single
  technique was best. Power-spectrum estimation, least-squares cubic splines and GCV splines were the most
  acceptable (abstract only) — [Giakas 1997](https://www1.udel.edu/biology/rosewc/kaap686/reserve/giakas_filterfreqchoice_jbiomech1997.pdf)
- A related abstract by the same authors found GCV quintic splines and power-spectrum methods superior. GCV gave
  "unacceptable results" when boundary and SNR assumptions were violated, and the authors advise checking boundary
  conditions before automatic smoothing — [Giakas & Baltzopoulos abstract](https://ojs.ub.uni-konstanz.de/cpa/article/view/3021)

**Kalman/RTS and Gaussian processes**
- Temporal GP regression is equivalent to a linear-Gaussian state-space model, so RTS smoothing solves it exactly in
  $O(T)$. Matérn kernels with half-integer ν have exact state-space forms; the squared exponential only
  approximate ones — [Hartikainen & Särkkä 2010](https://typeset.io/pdf/kalman-filtering-and-smoothing-solutions-to-temporal-34o65lg5k6.pdf);
  [state-space GP review](https://arxiv.org/pdf/2102.09964v2)

**Savitzky–Golay vs. alternatives**
- SG filters have poor frequency response (weak stopband suppression), and their artifacts are strong at the data
  boundaries. Recommended replacements:
  - SG with fitting weights, or a modified-sinc convolution kernel.
  - For the boundaries: linear extrapolation followed by the kernel, or the Whittaker–Henderson smoother.

  (Abstract and snippet; the full text did not load) — [Schmid, Rath & Diebold 2022](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9026279/)

**L1 (unsquared) first-difference penalties**
- Total-variation-type penalties cause staircasing: piecewise-constant plateaus that are stable under small
  perturbations. Nikolova links this to non-differentiability at zero — [Louchet & Moisan / staircasing remarks](https://arxiv.org/pdf/1402.0091)
- Exponents between 1.5 and 2 behave like quadratic (Tikhonov) smoothing, and staircasing largely disappears — [variable-exponent TV](https://arxiv.org/pdf/1702.08807)
- Huber-smoothed TV and second-order terms (e.g. TGV) reduce or remove staircasing — [higher-order TV review](https://arxiv.org/pdf/1912.01587)

### Inferences
- **Our temporal term may cause the staircasing the post-filter then removes.**
  - $\sum_t\lVert V_t-V_{t-1}\rVert_2$ is a group-TV penalty on the vertex trajectory. Its MAP solutions tend to
    hold the pose constant over runs of frames and jump between them.
  - This may be why the post-hoc Gaussian is so effective (25.2 → 15.5 mm): it may be undoing the plateaus rather
    than only removing noise.
  - Test: plot per-frame vertex speed before filtering. Many near-zero speeds with occasional spikes would indicate
    staircasing.
  - Candidate replacements: a squared second difference (acceleration, like a cubic smoothing spline or Whittaker
    with d = 2), a squared first difference, or a Huber version.
- The best classical choice for i.i.d. noise and offline data is a symmetric linear smoother (Gaussian, local
  polynomial, spline/Whittaker, or an RTS smoother under an integrated-Wiener or Matérn-5/2 prior) with a
  bandwidth chosen on validation data.
  - SmoothNet's tables suggest a learned temporal model adds about 1–6 mm over the best filter on real estimator
    jitter.
  - On synthetic noise, a temporal-only net reaches about 17 mm at σ = 50 mm with 90 % of frames noisy, using no
    pose prior at all.
  - That figure is of the same order as DPoser's 19.87 mm at 40 mm. It is not directly comparable: different
    dataset, a probability p < 1, the ambiguous σ definition, and an unknown frame rate.
- Holden's per-pose network plus SG design is structurally the same as our pipeline (per-frame prior plus post-hoc
  polynomial or Gaussian filter). His negative result for temporal networks suggests a well-tuned linear smoother
  gets most of the temporal gain.
- Standard results not verified here: the cubic smoothing spline is the posterior mean under an integrated
  Wiener-process prior, and the Whittaker smoother with d = 2 is the discrete analogue (Hodrick–Prescott).

### Gaps
- No paper found that benchmarks Kalman/RTS, GP or spline smoothers against learned denoisers on AMASS with i.i.d.
  Gaussian joint noise.
- SmoothNet's synthetic-noise setup is under-specified (σ as "variance", frame rate, window), and no filter
  baseline is given there.
- Holden 2018 has no "no filter" ablation, so the SG gain itself is not quantified.

## 3. Filtering rotations vs. positions

### Takeaway
Euclidean filtering of axis-angle is a filter in a nonlinear chart. It is fine for small, slowly varying rotations
away from π, and it is biased or broken near the π wrap. The principled options are:
- tangent-space (exp/log) filtering around a reference rotation (Lee & Shin 2002);
- filtering rotation matrices (or 6D) and projecting back to SO(3) with SVD (Holden 2018);
- filtering joint positions and re-solving IK, which targets MPJPE directly.

### Cited Findings
- Lee & Shin (TVCG 2002) build time-domain filters for orientation data: map to a vector space with exp/log,
  apply the mask there, and map back. The resulting filters are coordinate-invariant, time-invariant and symmetric,
  and the paper demonstrates smoothing and sharpening of motion (abstract and course summaries) — [Lee & Shin 2002](https://scilit.com/publications/3752620af5e39493bde7995d7a70e7e1);
  [course summary](https://research.cs.wisc.edu/graphics/Courses/777-s2006/TextWeb/Summaries/Week03/eldawy-orientationdata.txt)
- Holden filters each component of the joint transformation matrices with SG, then orthogonalizes the rotational
  parts with SVD (or Gram–Schmidt) before IK — [Holden 2018](https://theorangeduck.com/media/uploads/other_stuff/neural_solver.pdf)
- Every 3D rotation representation in ≤ 4 Euclidean dimensions is discontinuous. Axis-angle was tested
  empirically and did worse than the continuous 5D and 6D representations — [Zhou et al. 2019](https://arxiv.org/abs/1812.07035v2)
- Mao et al. 2019 kept only 15 or 30 DCT coefficients for 3D-position trajectories. For joint-angle trajectories
  they used 20 or 35 (the full frequency range), because "angle trajectories have large discontinuities" and
  truncating them is lossy. Ten coefficients already reconstruct a 35-frame 3D trajectory with very low error — [Mao et al. 2019](https://ar5iv.labs.arxiv.org/html/1908.05436)
- SmoothNet filters SMPL output in 6D rotation representation. With ground-truth 6D rotations, AIST++ fits showed
  a "bulging back" problem, while joint positions were more precise — [SmoothNet](https://arxiv.org/html/2112.13715v2)

### Inferences
- Within a 1–2 s chunk, most SMPL joint rotations are well below π and change slowly. Euclidean axis-angle smoothing
  is then close to tangent-space smoothing (log map around the identity), and the error from the chart is second
  order.
- The pitfalls are:
  - joints whose angle approaches π, where the axis flips and the vector jumps;
  - the global root orientation, which can turn through large angles;
  - the nonlinearity of forward kinematics: smoothed rotations do not give smoothed positions, and end-effector
    (hand and foot) errors accumulate along the chain.
- Cheap checks: the per-joint maximum $\lVert\theta\rVert$ in the benchmark chunks, and comparing (a) axis-angle
  Gaussian, (b) a Lee–Shin tangent filter around each joint's chunk mean, and (c) a matrix filter with SVD
  projection. All three are prior-agnostic.
- Since the metric is MPJPE/MPVPE, filtering joint or vertex positions and refitting the poses (a short IK or
  data-term-only optimization with the filtered positions as targets) puts the smoothing in the metric's space.
  This is what Holden's pipeline does (filter, then IK).

### Gaps
- No source found that measures axis-angle vs. quaternion vs. position-then-IK smoothing on SMPL motion
  denoising.

## 4. Smoothing inside the optimization (constraints or reparameterization) vs. post-hoc filtering

### Takeaway
Low-dimensional temporal bases (DCT, B-splines) inside the fit are well established: MuVS uses 10 DCT components on
joint trajectories, and Mao 2019 uses 15–30 coefficients. Published gains from adding them to a fit are modest
(1–2.5 mm in MuVS, from 2D input). SmoothNet is a prior-agnostic plug-in, but it must be retrained on our noise
model and it outputs positions, not SMPL poses.

### Cited Findings
- MuVS: the DCT temporal prior (first 10 components, robust residual, 30-frame units) improves HumanEva by
  1.1–2.5 mm. It needs no training data and is "a general temporal smoothness model" for any video — [MuVS](https://ar5iv.arxiv.org/html/1707.07548)
- Mao et al.:
  - "Trajectory space" (DCT) encoding avoids hand-setting a temporal filter size.
  - Discarding high-frequency coefficients avoids jittery motion.
  - Padding the input by repeating the last frame before the DCT "has proven much more effective than other
    strategies".

  — [Mao et al. 2019](https://ar5iv.labs.arxiv.org/html/1908.05436)
- SmoothNet works as a plug-in across 11 backbones and 5 datasets: 3DPW SPIN Accel 30.8 → 5.5 and MPJPE
  87.6 → 86.7; MPI-INF-3DHP SPIN MPJPE 100.2 → 92.9. Its MPJPE gains are small (≤ 1.5 mm on 3DPW) when the input
  error is dominated by bias rather than jitter — [SmoothNet](https://arxiv.org/html/2112.13715v2)
- HuMoR's design is the opposite extreme, a fully learned transition prior. It improves over VPoser-t
  (squared-velocity smoothing) from 3.67 to 2.27 cm at 4 cm noise, but its error grows with sequence length on
  rotation-noise AMASS (11.0 → 30.3 cm for 60 → 240 frames, per Pose-NDF) — [HuMoR](https://ar5iv.labs.arxiv.org/html/2105.04668);
  [Pose-NDF](https://ar5iv.labs.arxiv.org/html/2207.13807)

### Inferences
- Post-hoc filtering after a fit leaves a mismatch: the fit balances data, prior and temporal term for unfiltered
  poses, then the filter moves the poses away from that balance (and away from the prior's manifold). Three options
  that keep the filter but put it inside the loop, all prior-agnostic:
  1. **Filtered reparameterization:** optimize latent poses φ and evaluate data, prior and temporal terms on
     $\theta = G * \phi$, a fixed Gaussian or B-spline synthesis. The optimizer then sees exactly what is reported.
  2. **Low-rank DCT basis:** $\theta_{1:T}=B_K c$ with K chosen on validation. For 60 frames at 60 fps, coefficient
     k sits at $k\,f_s/(2N)=k/2$ Hz, so K ≈ 12–16 keeps content up to 6–8 Hz (own calculation).
  3. **Alternation:** fit, filter, refit for a few iterations with the filtered poses as initialization (a cheap
     approximation of 1).
- A plug-in like SmoothNet, trained once on AMASS with the benchmark's synthetic Gaussian noise (σ = 40 and 100 mm,
  p = 1), fits the fairness constraint: it is applied identically after any prior. It is closer to a fair
  "learned temporal model" baseline than a motion prior such as HuMoR.
- Risk with learned temporal models: domain shift. SmoothNet's cross-dataset MPJPE rose 54.55 → 61.79. Train and
  validate on the same AMASS splits as the priors.

### Gaps
- No published experiment compares post-hoc filtering with a filtered reparameterization inside a prior-regularized
  SMPL fit.
- Mao's table could not attribute a "no DCT" number reliably; the coefficient ablation exists only as plots.

## 5. Boundary handling in chunked sequences

### Takeaway
A symmetric filter of fixed bandwidth has fewer effective samples at a chunk edge. A first-difference temporal term
gives the end frames only one neighbour. Both raise endpoint error. Our own calculation for a ±3-frame Gaussian with
σ = 2 under scipy's default 'reflect' padding predicts an endpoint/middle noise-std ratio of 1.39, against the
observed 25.6 / 18.5 = 1.38. Remedies are edge-aware smoothers (local polynomial or SG 'interp' at the edges, linear
extrapolation plus kernel, Whittaker/spline/RTS), not more padding.

### Cited Findings
- scipy `gaussian_filter1d` defaults to `mode='reflect'` (half-sample symmetric). The other modes are 'mirror'
  (whole-sample symmetric), 'nearest', 'constant' and 'wrap'. The default `truncate` is 4.0 σ, and `radius`
  overrides it — [scipy docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.gaussian_filter1d.html)
- SG filters show strong artifacts near the data boundaries. Linear extrapolation then a modified-sinc kernel, or a
  Whittaker–Henderson smoother, is recommended instead — [Schmid et al. 2022](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9026279/)
- GCV spline smoothing gave unacceptable results when boundary conditions were violated — [Giakas & Baltzopoulos](https://ojs.ub.uni-konstanz.de/cpa/article/view/3021)
- SmoothNet uses stride-1 sliding windows with averaging of overlapping outputs "to avoid frame drops and reduce
  spikes". No padding scheme is described — [SmoothNet](https://arxiv.org/html/2112.13715v2)
- Mao et al. pad by repeating the last observed frame, which worked best among their strategies — [Mao et al. 2019](https://ar5iv.labs.arxiv.org/html/1908.05436)
- MuVS uses 30-frame units without describing overlap or boundaries — [MuVS](https://ar5iv.arxiv.org/html/1707.07548)

### Inferences (own calculation)
- **Kernel.** Weights $w_k\propto e^{-k^2/8}$ for k = −3..3, i.e. σ = 2 truncated at ±3 = 1.5σ. For white input
  noise, the interior output std is $\sqrt{\sum w_k^2}/\sum w_k = 0.40$.
- **Endpoint under 'reflect'.** Frame 0 gets folded weights [1.88, 1.49, 0.93, 0.32] on frames 0–3, giving an std
  factor of 0.56. The ratio to the interior is 1.39, which matches the observed 1.38.
- **Other padding modes.** 'mirror' gives 0.53 (ratio 1.31). Padding cannot reach the interior variance because
  there are only half as many independent samples. Mirror padding also biases the edge, by imposing zero slope
  ('reflect') or a reflected trajectory.
- **Options within one chunk.** The benchmark gives each 60-frame chunk alone, so no outside context is available:
  - local-linear or local-quadratic fits at the edges (SG with `mode='interp'`), which remove the zero-slope bias
    at some cost in variance;
  - bandwidth that grows at the edges;
  - penalized smoothers (squared-acceleration Whittaker or spline, RTS), which have natural boundary conditions;
  - for the optimization term, weighting the end-frame differences, or adding a second-order term so the end frames
    are coupled to two neighbours.
- **The rest of the gap.** The whole observed excess (25.6 − 18.5 = 7.1 mm) is consistent with filter variance
  alone. The one-sided coupling of the velocity term acts in the same direction, so the close agreement may be
  partly coincidental.
- **Effect on the mean.** Under the same model the std ratios for frames 0, 1 and 2 are 1.39, 1.22 and 1.06, i.e.
  an excess of about 7.1, 4.1 and 1.0 mm at an 18.5 mm interior. Over both ends that is about 24 mm·frames per
  60-frame chunk, so removing it entirely would lower the chunk mean by only about 0.4 mm at 40 mm. The gain is
  in the per-frame profile more than in the mean.
- **Long sequences.** If chunk overlap is allowed (it is not, under the published per-chunk protocol), overlapping
  windows with averaging (as in SmoothNet) remove the edge effect almost completely.

### Gaps
- No published quantitative study of boundary error in chunked human-motion denoising was found. The 1.39 vs. 1.38
  agreement is my calculation and assumes white residual noise before filtering.

## 6. Bandwidth vs. noise level and the spectrum of human motion

### Takeaway
Classical marker filtering puts cutoffs at about 6 Hz (Winter's dual-pass Butterworth, set up on 60 fps data), with
2–15 Hz depending on segment and task. Our σ = 2-frame Gaussian is about a 5.6 Hz half-amplitude cutoff at 60 fps,
but only 2.8 Hz at 30 fps, so the true frame rate of the benchmark matters. Kernel-smoothing theory says the optimal
bandwidth grows as $\sigma^{2/5}$. The bandwidth should therefore be about 1.4× wider at σ = 100 than at σ = 40 mm,
and tuned per noise level on validation.

### Cited Findings
- Winter's 6 Hz zero-lag second-order Butterworth was established on TV-camera recordings digitised at 96 × 96
  pixels and 60 fps. A technical note finds small harmonics above 6 Hz and information loss with this cutoff, and
  argues for reconsidering it — [Gait & Posture technical note](https://www.bohrium.com/paper-details/marker-displacement-data-filtering-in-gait-analysis-a-technical-note/812004737929969664-4008)
- For normal cadences "the majority of the power occurs below 10 Hz" in gait — [PMC4745116](https://pmc.ncbi.nlm.nih.gov/articles/PMC4745116)
- Practitioners' ranges (BIOMCH-L FAQ; personal experience, not validated rules):
  - Cutoffs of 2–9 Hz at a 100 Hz sampling rate, varying by landmark.
  - Trunk about 1–3 Hz and feet about 8–15 Hz.
  - Residual-analysis picks of 5.7–7.7 Hz depending on the regression range.
  - Bing Yu's regression $F_c=(1.4845+0.1523\sqrt{F_s})^2$.
  - The Butterworth "behaves strangely" above $0.25F_s$.

  — [CGA FAQ](https://clinicalgaitanalysis.com/faq/cutoff.html)
- Residual analysis assumes white noise, is known to over-smooth, and underestimates the optimal cutoff,
  especially at high sampling rates. One worked example gives 5.6 Hz (search snippets) — [Duarte notebook](https://nbviewer.jupyter.org/github/BMClab/BMC/blob/master/notebooks/ResidualAnalysis.ipynb);
  [CGA FAQ](https://clinicalgaitanalysis.com/faq/cutoff.html)
- Kernel smoothing: the optimal bandwidth $h\propto n^{-1/5}$. In regression the local optimal half-width scales as
  $(\sigma^2/|g''|^2)^{1/5}$ and the squared error at the optimum as $(\sigma^2)^{4/5}$. In practice the bandwidth
  is chosen by cross-validation or plug-in rules — [Hansen kernel notes](https://users.ssc.wisc.edu/~bhansen/709/kernel.pdf);
  [adaptive kernel bandwidth](https://arxiv.org/pdf/1803.03999)
- Mao et al.: 10 DCT coefficients reconstruct a 35-frame 3D joint trajectory with very low error — [Mao et al. 2019](https://ar5iv.labs.arxiv.org/html/1908.05436)
- HuMoR and RoHM subsample AMASS to 30 Hz — [HuMoR](https://ar5iv.labs.arxiv.org/html/2105.04668); [RoHM](https://arxiv.org/html/2401.08570v2).
  DPoser does not state its rate — [DPoser](https://arxiv.org/html/2312.05541)

### Inferences (own calculations)
- **Cutoff of our filter.** A Gaussian of std $\sigma_t$ seconds has amplitude response
  $H(f)=\exp(-2\pi^2\sigma_t^2f^2)$, which falls to 0.5 at $f\approx0.187/\sigma_t$.
  - At 60 fps, σ = 2 frames is a 5.6 Hz half-amplitude cutoff, close to Winter's 6 Hz dual-pass Butterworth (also
    amplitude 0.5 at its cutoff).
  - At 30 fps the same σ = 2 frames is 2.8 Hz, which would clip foot and hand motion.
  - Check the benchmark's frame rate: HumanEva mocap is natively higher than 30 Hz, and DPoser follows HuMoR (30 Hz).
  - The truncation at ±1.5σ also adds sidelobes to the frequency response. A longer support (scipy's default
    radius = 4σ = 8 frames) is cleaner in the interior, but makes the boundary problem of Section 5 wider.
- **Noise floor and frame rate.** An ideal low-pass at $f_c$ keeps a fraction $2f_c/f_s$ of the white-noise
  variance. At 60 fps and 6 Hz that is 0.2 (std × 0.45); at 30 fps it is 0.4 (std × 0.63). The same per-frame σ
  therefore costs √2 more error at 30 fps after optimal filtering, so results at different frame rates are not
  comparable.
- **Bandwidth vs. σ.** With $h\propto\sigma^{2/5}$, going from 40 to 100 mm should widen the kernel by
  $2.5^{0.4}\approx1.44$ (σ = 2 → ≈ 2.9 frames) and raise the error by $2.5^{0.8}\approx2.08$ in the purely
  filter-limited regime.
  - Our observed ratio 27.7 / 15.5 = 1.79 is below that, consistent with a noise-independent error floor (prior,
    shape, model mismatch).
  - If the same σ = 2 is used at both levels, the 100 mm setting is probably under-smoothed. A per-level
    validation sweep of the filter σ (prior-agnostic, cheap, no re-optimization) is the first experiment to run.
- **Faster joints.** The wrists and feet carry more high-frequency content (8–15 Hz ranges in biomechanics) than
  the trunk (1–3 Hz). A per-joint or per-chain bandwidth, or smoothing positions instead of rotations, could
  reduce end-effector over-smoothing.

### Gaps
- Original Winter spectrum figures (e.g. the share of heel-marker power below 6 Hz) could not be verified. The
  frequently quoted "99.7 % below 6 Hz" was not found in any fetched source.
- No AMASS-specific spectrum of SMPL joint trajectories was found.

## 7. Synthesis: concrete, prior-agnostic changes ranked by expected value

### Takeaway
The strongest evidence-backed levers are temporal, not prior-specific. In rough order of cost to benefit:
1. tune the post-filter bandwidth per noise level on validation;
2. fix the end-frame excess;
3. replace the unsquared velocity term with a squared acceleration (or Huber) term;
4. move the filter inside the optimization;
5. a trained temporal-only denoiser (SmoothNet-style) as a shared plug-in.

All apply identically to DPoser, PoseD-Flow, VPoser and Pose-NDF.

### Cited Findings
- On real jitter, a Gaussian filter beats One-Euro and mostly beats SG, and a learned temporal-only network beats
  the best filter by about 1–6 mm MPJPE — [SmoothNet](https://arxiv.org/html/2112.13715v2)
- A per-pose network with an SG post-filter outperformed learned temporal networks in production mocap solving — [Holden 2018](https://theorangeduck.com/media/uploads/other_stuff/neural_solver.pdf)
- The published benchmark uses only a squared joint-velocity term; the best prior's gain over no prior is 4.3 mm
  at 40 mm and 18.3 mm at 100 mm — [DPoser](https://arxiv.org/html/2312.05541)
- A DCT temporal prior in an SMPL fit gave 1.1–2.5 mm on HumanEva — [MuVS](https://ar5iv.arxiv.org/html/1707.07548)
- Staircasing under L1 first-difference penalties is removed by quadratic, Huber or second-order penalties — [higher-order TV review](https://arxiv.org/pdf/1912.01587);
  [variable-exponent TV](https://arxiv.org/pdf/1702.08807)

### Inferences
- **(a) Validation sweep of the post-filter**, all prior-agnostic and post-hoc:
  - filter σ in {1.5, 2, 2.5, 3, 4} frames at each noise level;
  - truncation ±3 vs. ±4σ;
  - Gaussian vs. local cubic (SG) vs. a Whittaker/spline smoother with GCV.

  Expect the best σ at 100 mm to be about 1.4× the one at 40 mm.
- **(b) Boundary-aware smoothing:** local-linear edges, or a penalized smoother instead of reflect padding.
  Expected gain about 0.4 mm on the chunk mean, plus a much flatter per-frame error profile.
- **(c) Temporal term ablation:** unsquared vertex velocity (ours) vs. squared joint velocity (DPoser protocol)
  vs. squared acceleration vs. Huber, each with and without the post-filter.
  - Report all priors under both "protocol" and "best temporal" settings, so prior gains and temporal gains are
    separated. This also addresses fairness.
- **(d) Filtered reparameterization** $\theta=G*\phi$ or DCT coefficients: removes the fit-then-filter mismatch.
  Gains are unknown, with no published evidence in this exact setting.
- **(e) Smoothing space:** compare axis-angle vs. tangent-space vs. matrix-SVD vs. positions-then-IK smoothing.
  Most valuable for root orientation and large-range joints.
- **(f) Learned temporal-only denoiser on 3D joints:** trained on AMASS train with synthetic i.i.d. noise matching
  the benchmark, applied before or after the prior fit as a shared module.
  - SmoothNet's synthetic-noise numbers suggest this alone could reach the high-teens in mm at σ ≈ 50 mm.
  - It would also change the comparison: if a temporal denoiser without any prior is competitive, the benchmark
    mostly measures temporal modelling.
- **Protocol hygiene** per the project's validation rule: choose the filter σ, the temporal weights and the
  smoother type on validation chunks, write the rule down, and report test once.

### Gaps
- No source quantifies (c)–(e) in the per-frame-prior SMPL setting; all expected gains there are inferences.
- PoseD-Flow's own temporal handling, which would define the strongest competitor's protocol, could not be verified.
