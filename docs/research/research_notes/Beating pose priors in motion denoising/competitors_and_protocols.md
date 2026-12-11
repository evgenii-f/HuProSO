# Motion denoising with human pose priors: competitors, protocols, test-time recipes (state through Dec 2026)

Scope: noisy 3D joints (or noisy markers or noisy rotations) to clean SMPL/SMPL-X poses, with per-frame pose priors or motion priors.
"Verified" means read from the paper's HTML/text or the official code on the web during this session (2026-12-08). Code was read on the web, not downloaded or run.

## 1. Who reports motion denoising, on which protocol, with which numbers

### Takeaway
At least four distinct "motion denoising" protocols coexist, and their numbers cannot be compared across protocols:
- (a) The DPoser protocol: the HumanEva subset of AMASS, non-overlapping 60-frame chunks, noise added to 22 joint positions, local pose only. It is used by DPoser, DPoser-X and PoseD-Flow.
- (b) The HuMoR protocol: AMASS test set, 3 s clips at 30 Hz, 4 cm joint noise, global trajectory estimated. It is used by HuMoR, NRMF and, for its HuMoR/MVAE rows, DPoser's table.
- (c) The Pose-NDF protocol: noise on joint rotations (about 9 cm average), vertex or marker observations, PVE in cm. It is used by Pose-NDF and MoManifold.
- (d) The RoHM protocol: noise on root and joint rotations plus occlusion, 144-frame clips, GMPJPE.

On protocol (a), the best published MPJPE at 40 mm is PoseD-Flow's 18.88 (unverified, see Gaps), and the best at 100 mm is DPoser's 33.18. No 2025–2026 paper I found reports a better number on protocol (a).

### Protocol summary table

| Protocol | Data | Clip | Noise | Observations / target | Metric | Papers |
|---|---|---|---|---|---|---|
| (a) DPoser | HumanEva subset of AMASS, raw .npz from AMASS, "no other pre-processing like cropping or sub-sampling"; HPS as a second set | non-overlapping 60-frame chunks | isotropic Gaussian on 22 joint positions, σ = 20, 40 or 100 mm | local body pose only (`pose_body`), zero betas, no global orientation or translation | MPJPE (mm, 22 joints), MPVPE (SMPL-X vertices), no alignment | DPoser, DPoser-X, PoseD-Flow |
| (b) HuMoR | AMASS test sequences, 30 Hz | 3 s (~90 frames) | Gaussian σ = 4 cm on 3D joint positions | global motion incl. root translation and orientation, shape, floor | global positional error (cm) on joints, legs, vertices; accel; contact | HuMoR, NRMF; HuMoR/MVAE rows copied into DPoser Tab. 5 |
| (c) Pose-NDF | AMASS test ("Noisy AMASS"), HPS | 60 / 120 / 240 frames | noise added to joint **rotations**, average 9.3 cm (Pose-NDF) or 9.0 cm (MoManifold) | SMPL vertices / mocap markers | per-vertex error (cm) | Pose-NDF, MoManifold |
| (d) RoHM | AMASS test subsets TCD_handMocap, TotalCapture, SFU, 30 fps | 144 frames | Gaussian (k°, k°, k cm) on global orientation, pose and translation, k = 3/5/7, plus occlusion | global motion | GMPJPE (mm), accel, skating | RoHM |
| (e) DNO | HumanML3D test, 300 random sequences | full sequences | Gaussian 5 cm on all joints | joint positions | MPJPE (cm), FID, skating, jitter | DNO |
| (f) GFPose | H3.6M test | single frame | Gaussian / uniform on 3D joints | joint positions, no SMPL | PA-MPJPE (mm) | GFPose |

### Cited findings: protocol (a), the DPoser protocol (the one in PoseD-Flow Tab. 3)
- DPoser (Lu et al., arXiv 2312.05541; v1 Dec 2023, v2 Mar 2024; the arXiv page lists no venue) evaluates motion denoising on "60-frame sequences from the AMASS". The text claims to follow both HuMoR ("Adhering to the setup outlined in HuMoR", Sec. 4.5) and Pose-NDF ("Adhering to Pose-NDF settings", App. C.2) — [DPoser v2 HTML](https://arxiv.org/html/2312.05541v2)
- The "AMASS" column is in fact the HumanEva part of AMASS. The README's evaluation recipe is `python lib/data/body_process/HumanEva.py --input-dir path_to_HumanEva --output-dir ./data/HumanEva_60frame --seq-len 60`, then `motion_denoising --data-dir ./data/HumanEva_60frame --noise-std 0.04` — [DPoser README](https://github.com/moonbow721/DPoser)
- The maintainer confirmed on 2025-10-19 (issue opened by jebastin-nadar, the PoseD-Flow first author): "We use the raw HumanEva dataset, which is the folder containing .npz files downloaded directly from the AMASS website" and "There is no other pre-processing like cropping or sub-sampling". Chunks are non-overlapping 60-frame chunks. The HPS set is a random subset of "~350 sequences": `random.seed(42)`, 10 chunks from every HPS directory with at least 10 chunks — [DPoser-X issue #17](https://github.com/moonbow721/DPoser-X/issues/17)
- DPoser Table 5 (MPJPE, mm, σ = 40 mm), AMASS (HumanEva) / HPS: w/o prior 24.19 / 23.67; VPoser 23.42 / 22.78; Pose-NDF 22.13 / 21.60; MVAE 26.80 / N/A; HuMoR 22.69 / N/A; DPoser 19.87 / 20.54 — [DPoser v2 HTML](https://arxiv.org/html/2312.05541v2)
- DPoser Table S-2 (MPJPE), AMASS 20 mm / AMASS 100 mm / HPS 20 mm / HPS 100 mm: w/o prior 15.33 / 51.48 / 16.26 / 50.87; VPoser 15.20 / 49.10 / 17.24 / 46.69; Pose-NDF 13.84 / 46.10 / 15.62 / 47.50; DPoser 13.64 / 33.18 / 13.45 / 35.32 — [DPoser v2 HTML](https://arxiv.org/html/2312.05541v2)
- DPoser Table 6 (MPJPE before / after DPoser), AMASS: 20 mm 31.93 / 13.64; 40 mm 63.81 / 19.87; 100 mm 159.78 / 33.18. HPS: 31.93 / 13.45; 63.81 / 20.54; 159.78 / 35.32 — [DPoser v2 HTML](https://arxiv.org/html/2312.05541v2)
- DPoser reports only MPJPE for full-body denoising; no MPVPE column appears in Tab. 5, 6 or S-2. The released code computes MPVPE as well — [DPoser v2 HTML](https://arxiv.org/html/2312.05541v2), [motion_denoising.py](https://raw.githubusercontent.com/moonbow721/DPoser/main/run/tester/body/motion_denoising.py)
- DPoser-X (Lu et al., ICCV 2025, arXiv 2508.00599) re-reports the same body motion-denoising table (its Tab. 3, 40 mm). The numbers are identical: w/o prior 24.19/23.67, VPoser 23.42/22.78, Pose-NDF 22.13/21.60, MVAE 26.80, HuMoR 22.69, DPoser 19.87/20.54. Its Table S-6 repeats the 20/100 mm numbers of DPoser Tab. S-2 — [DPoser-X v2 HTML](https://arxiv.org/html/2508.00599v2), [ICCV 2025 page](https://openaccess.thecvf.com/content/ICCV2025/html/Lu_DPoser-X_Diffusion_Model_as_Robust_3D_Whole-body_Human_Pose_Prior_ICCV_2025_paper.html)
- DPoser-X partial-input motion denoising (Table S-7, AMASS, cm):

  | Occlusion | Method | MPJPE Vis | MPJPE Occ | MPJPE All | MPVPE All |
  |---|---|---|---|---|---|
  | legs | w/o prior | 0.26 | 14.72 | 5.52 | 5.45 |
  | legs | VPoser | 1.75 | 14.29 | 6.31 | 7.38 |
  | legs | Pose-NDF | 0.25 | 15.71 | 5.87 | 5.64 |
  | legs | DPoser | 0.28 | 12.24 | 4.63 | 3.65 |
  | left arm | w/o prior | 0.26 | 24.87 | 4.74 | 9.91 |
  | left arm | VPoser | 1.21 | 13.23 | 3.40 | 7.68 |
  | left arm | Pose-NDF | 0.25 | 17.70 | 3.42 | 7.86 |
  | left arm | DPoser | 0.27 | 7.80 | 1.64 | 3.81 |

  Source: [DPoser-X v2 HTML](https://arxiv.org/html/2508.00599v2)
- PoseD-Flow (Nadar, Foti, Birdal, CVPR 2026, pp. 21165–21175) builds the pose prior PoseRFM by Riemannian flow matching on the product manifold of joint rotations. Riemannian D-Flow, a training-free guidance method, conditions the flow at inference by differentiating through the ODE sampling. The project page says the method "is still able to recover plausible motion from noisy 3D observations" although it is not trained for motion — [project page](https://circle-group.github.io/research/PoseD-Flow), [CVPR 2026 poster page](https://cvpr.thecvf.com/virtual/2026/poster/39570), [GitHub README](https://github.com/circle-group/PoseDFlow)
- The PoseD-Flow repo uses the same data: "HumanEva split of AMASS and HPS dataset", chunked with `experiment/create_chunks.py --seq-len 60` into `data/HumanEva_60frame`. Its denoising script loads `data/HumanEva_60frame/*/*.npz` under the label `--dataset AMASS` — [PoseDFlow README](https://github.com/circle-group/PoseDFlow), [PoseDFlow motion_denoising.py](https://raw.githubusercontent.com/circle-group/PoseDFlow/main/motion_denoising.py)
- PoseD-Flow Tab. 3 values (MPJPE 40/100 mm: w/o prior 24.19/51.48, VPoser 23.42/49.10, Pose-NDF 22.13/46.10, DPoser 19.87/33.18, PoseRFM/PoseD-Flow 18.88/34.68) are as given in the assignment brief. I could not open the paper PDF (the project-page PDF is over 10 MB; the CVF paper and supplement return HTTP 403). These are **unverified** here. All baseline rows equal DPoser's published numbers exactly, which suggests they were copied, not rerun — [DPoser v2 HTML](https://arxiv.org/html/2312.05541v2) for the baseline values

### Cited findings: protocol (b), HuMoR-style (AMASS, 3 s, 4 cm, global)
- HuMoR Sec. 5.4 "Noisy Joints": Gaussian noise of 4 cm std on 3D joint observations of AMASS sequences, 3 s clips (AMASS resampled to 30 Hz). Root translation and orientation are estimated, and errors are global. Table 2 (cm), All / Legs / Vtx / Accel (m/s²): VPoser-t 3.67 / 4.47 / 4.98 / 4.61; MVAE 2.68 / 3.21 / 4.42 / 6.5; HuMoR 2.27 / 2.61 / 3.55 / 5.23 — [HuMoR (ar5iv)](https://ar5iv.labs.arxiv.org/html/2105.04668)
- NRMF ("Geometric Neural Distance Fields for Learning Human Motion Priors", Yu, Foti, Zhang, Zhao, Keskin, Zafeiriou, Birdal; arXiv 2509.09667, CVPR 2026) uses this protocol: AMASS at 30 Hz (NRDF/Pose-NDF/VPoser split), 4 cm Gaussian noise, 90-frame (3 s) clips following HuMoR, 22 SMPL body joints including the root — [NRMF HTML](https://arxiv.org/html/2509.09667v1), [CVPR 2026 page](https://openaccess.thecvf.com/content/CVPR2026/html/Yu_Geometric_Neural_Distance_Fields_for_Learning_Human_Motion_Priors_CVPR_2026_paper.html)
- NRMF Table 1 (positional error, mm). Accel error units are not stated in the table; the metrics section says mm/s².

  | Method | All | Legs | Vtx | Acc Err |
  |---|---|---|---|---|
  | MVAE | 26.1 | 32.3 | 44.6 | 6.74 |
  | HuMoR | 22.7 | 26.1 | 35.5 | 4.67 |
  | PhaseMP | 26.6 | 28.7 | 39.1 | 6.47 |
  | RoHM | 20.9 | 24.1 | 32.4 | 2.61 |
  | MDM | 25.4 | 26.7 | 40.1 | 6.24 |
  | VPoser-t | 36.5 | 44.2 | 52.4 | 7.21 |
  | PoseNDF-t | 24.6 | 27.5 | 32.7 | 6.97 |
  | DPoser-t | 25.1 | 27.9 | 32.4 | 7.13 |
  | NRDF-t | 22.8 | 22.4 | 28.1 | 6.89 |
  | DPoser + T-PoseNDF | 19.1 | 21.1 | 25.9 | 3.29 |
  | DPoser + T-NRDF | 17.3 | 17.9 | 23.3 | 3.13 |
  | VPoser + T-PoseNDF | 21.4 | 23.5 | 31.6 | 3.47 |
  | VPoser + T-NRDF | 19.0 | 20.8 | 27.5 | 3.18 |
  | PoseNDF + T-PoseNDF | 18.6 | 19.2 | 26.5 | 3.24 |
  | PoseNDF + T-NRDF | 17.0 | 18.2 | 25.2 | 3.08 |
  | NRDF + T-PoseNDF | 18.8 | 20.5 | 25.4 | 3.19 |
  | NRDF + T-NRDF | 16.7 | 17.5 | 22.6 | 2.97 |
  | Motion-NDF | 18.1 | 19.8 | 23.5 | 2.64 |
  | NRMF | 16.4 | 17.1 | 19.9 | 2.25 |

  Source: [NRMF HTML](https://arxiv.org/html/2509.09667v1). "-t" means a per-frame pose prior with temporal smoothing. "X + T-Y" means pose prior X plus a learned transition (velocity) distance field Y. All methods were trained and tested on the same split.
- NRMF Fig. 4 shows MPVPE under increasing noise, with NRMF "more stable"; there are no numbers in the text. Euclidean PoseNDF projections "fail under larger noise" — [NRMF HTML](https://arxiv.org/html/2509.09667v1)
- The two tables differ slightly. HuMoR's own numbers are VPoser-t 36.7 mm and MVAE 26.8 mm (HuMoR Tab. 2), while NRMF lists 36.5 and 26.1. HuMoR's own 22.7 matches in both. DPoser's MVAE 26.80 and HuMoR 22.69 equal HuMoR's 2.68 / 2.27 cm, so DPoser copied them from HuMoR's protocol (b) — [HuMoR (ar5iv)](https://ar5iv.labs.arxiv.org/html/2105.04668), [NRMF HTML](https://arxiv.org/html/2509.09667v1), [DPoser v2 HTML](https://arxiv.org/html/2312.05541v2)

### Cited findings: protocol (c), Pose-NDF-style (noisy rotations, vertex observations)
- Pose-NDF (Tiwari et al., ECCV 2022) follows HuMoR's setup but drops contact and root translation. "Noisy AMASS" adds Gaussian noise to AMASS test sequences, "average noise introduced ... is 9.3 cm". "Instead of adding noise to joint locations, we add noise directly to the rotation of each joint." The observations are a list of SMPL vertices (mocap markers), the shape is fixed — [Pose-NDF PDF](https://arxiv.org/pdf/2207.13807)
- Pose-NDF Table 1 (per-vertex error, cm), Noisy AMASS 60 / 120 / 240 frames: VPoser 8.96 / 9.13 / 9.15; HuMoR 11.04 / 17.14 / 30.31; Pose-NDF 7.96 / 8.31 / 8.46. On clean AMASS (60 frames) the errors are VPoser 1.52, HuMoR 3.21, Pose-NDF 0.59 — [Pose-NDF PDF](https://arxiv.org/pdf/2207.13807)
- MoManifold (Dang et al., BMVC 2024, arXiv 2409.00736) uses Pose-NDF's protocol: Gaussian noise per frame "following Pose-NDF". Average noise is 8.7 cm on Noisy HPS and 9.0 cm on Noisy AMASS; AMASS is downsampled to 25/24 Hz; sequences are 60/120/240 frames (100/100/71 AMASS sequences, 150 HPS sequences each). Table 2 (PVE, cm), Noisy AMASS 60 / 120 / 240: VPoser-t 5.83 / 6.55 / 7.86; HuMoR 10.28 / 12.63 / – (all 240-frame runs "crashed"); Pose-NDF 5.03 / 5.39 / 5.49; MoManifold 1.45 / 1.47 / 1.60. Noisy HPS 60: VPoser-t 3.05, HuMoR 6.08, Pose-NDF 1.17, MoManifold 0.90 — [MoManifold HTML](https://arxiv.org/html/2409.00736v1)
- Pose-NDF's own Noisy-AMASS 60-frame result (7.96 cm) and MoManifold's Pose-NDF row (5.03 cm) differ a lot. The noise sets differ (9.3 vs 9.0 cm average) — [Pose-NDF PDF](https://arxiv.org/pdf/2207.13807), [MoManifold HTML](https://arxiv.org/html/2409.00736v1)

### Cited findings: protocol (d), RoHM, and other neighbouring protocols
- RoHM (Zhang et al., CVPR 2024, arXiv 2401.08570): AMASS at 30 fps; test sets TCD_handMocap, TotalCapture, SFU; noise level k = Gaussian (k°, k°, k cm) on global orientation, body pose and translation, accumulating along the kinematic tree; occlusion of the lower body (Occ-L.) or of 10% of frames. Table 1, GMPJPE all (mm), Occ-L. at noise 3: VPoser-t 109.2, HuMoR 88.0, MDM++ 49.2, RoHM 34.8. Noise 5: 115.7 / 88.9 / 53.4 / 44.0. Noise 7: 125.1 / 112.7 / 77.5 / 61.3. Occ-10% at noise 3: VPoser-t 66.4, HuMoR 55.7, RoHM 29.2. There is no Pose-NDF or DPoser row — [RoHM HTML](https://arxiv.org/html/2401.08570)
- DNO ("Optimizing Diffusion Noise Can Serve As Universal Motion Priors", Karunratanakul et al., CVPR 2024): 300 random HumanML3D test sequences, Gaussian 5 cm on all joints. MPJPE (cm), all joints: noisy input 11.1; HuMoR* 7.2 (failed sequences excluded); GMD 25.7; DNO-MDM 9.1; DNO-MLD 10.41; DNO-GMD 7.0 — [DNO HTML](https://arxiv.org/html/2312.11994)
- GFPose (Ci et al., CVPR 2023) does single-frame denoising of 3D joint positions on H3.6M, with no SMPL and no temporal model. Table 7, PA-MPJPE before → after: GT 0 → 14.7; N(0,25) 33.1 → 25.0; N(0,100) 65.5 → 42.8; N(0,400) 126.0 → 64.6; U(25) 49.1 → 32.8; U(50) 96.2 → 50.9; U(100) 178.2 → 89.4. GFPose calls Pose-NDF "not directly comparable" because Pose-NDF works in SMPL space and uses temporal information — [GFPose (ar5iv)](https://ar5iv.labs.arxiv.org/html/2212.08641)
- NRDF (He, Tiwari, Birdal, Lenssen, Pons-Moll, CVPR 2024) evaluates pose generation, image-based pose estimation and IK. Its abstract and experiment list do not include motion denoising; NRDF's denoising numbers appear only as baselines in NRMF ("NRDF-t", "T-NRDF") — [NRDF abs](https://arxiv.org/abs/2403.03122), [NRMF HTML](https://arxiv.org/html/2509.09667v1)
- ScoreHMR (Stathopoulos, Han, Metaxas, CVPR 2024) evaluates single-frame fitting, multi-view fitting and video, all from images. It reports no denoising of noisy 3D joints — [ScoreHMR abs](https://arxiv.org/abs/2403.09623)
- Motion-DVAE (Fiche et al., arXiv 2306.05846, no venue listed) is an unsupervised motion-denoising method ("competitive performance with state-of-the-art methods", much faster); its protocol and numbers were not read — [Motion-DVAE abs](https://arxiv.org/abs/2306.05846)

### Inferences
- Within protocol (a), the published ranking is: DPoser best at 100 mm (33.18). PoseD-Flow is best at 40 mm (18.88 vs 19.87, about 1 mm) but worse than DPoser at 100 mm (34.68 vs 33.18), per the brief's numbers. Our reruns (RSGM 15.34/26.09, DPoser 15.32/26.79) sit well below all published numbers, which the brief already attributes to our own SMPL-X fits and tuned loss weights.
- On protocol (b), DPoser used as a per-frame prior with temporal smoothing ("DPoser-t") is not competitive: 25.1 mm, behind NRDF-t 22.8 and HuMoR 22.7. This is the reverse of DPoser's own claim that it beats HuMoR, and that claim rests on numbers taken from protocol (b) placed next to protocol (a) numbers. NRMF is from the NRDF group, so its reimplementation of DPoser-t may not be tuned like DPoser's own code.
- MoManifold's gap over Pose-NDF on protocol (c) (1.45 vs 5.03 cm) is far larger than any per-frame-prior gap on protocol (a). Its observations are dense (vertices/markers) and its noise is on rotations, so this does not transfer to the 22-joint protocol.

### Gaps
- PoseD-Flow Tab. 3 (MPJPE and MPVPE at 40/100 mm), its caption, and how its baselines were obtained could not be verified: the PDFs were too large or returned 403. MPVPE values for all rows are therefore unverified.
- The number of HumanEva chunks (the brief says 190) is confirmed by no paper or README. Issue #17 confirms only "non-overlapping 60-frame chunks" of the raw AMASS HumanEva .npz files.
- HuProSO3 (Dünkel et al., CVPR 2024), VPoser/SMPLify-X (original paper), EgoPoser-type and IMU priors were not checked for denoising experiments. I found no 2025–2026 paper other than DPoser-X, PoseD-Flow and NRMF that reports motion denoising with a pose or motion prior on these protocols; two extended searches for 2026 papers returned only off-topic work.
- Motion-DVAE's protocol and numbers were not read.

## 2. What the strong methods do at test time

### Takeaway
DPoser's published recipe has three main parts: Adam (lr 0.03) on axis-angle body poses for 3 outer iterations × 60 or 80 steps, weights that change across those iterations (data weight goes down, prior and temporal weights go up), and a linearly decreasing truncated diffusion time. It uses a single-step denoiser, non-squared distance losses and no post-smoothing by default. PoseD-Flow does something else: it optimizes the flow's initial noise through 100 Euler steps with Riemannian Adam, with a geodesic temporal term on rotations and no smoothing. The motion priors that win on protocol (b) add learned velocity/acceleration fields or are trained on whole motions.

### Cited findings: DPoser (official code, current main branch)
- Optimized variable: only `body_pose` (axis-angle, 63-D). It is initialized from the SMPL mean pose plus Gaussian noise of std 0.01, with betas = 0 (not optimized) and no global orientation or translation — [DPoser motion_denoising.py](https://raw.githubusercontent.com/moonbow721/DPoser/main/run/tester/body/motion_denoising.py). The maintainer states the code "only considers local poses using joints3d" — [issue #6](https://github.com/moonbow721/DPoser-X/issues/6)
- Optimizer: `torch.optim.Adam([smpl_init.body_pose], 0.03, betas=(0.9, 0.999))`, with no scheduler. All frames of a chunk form one batch — [DPoser motion_denoising.py](https://raw.githubusercontent.com/moonbow721/DPoser/main/run/tester/body/motion_denoising.py)
- Schedules by noise level (iterations × steps per iteration, t_max, t_min):

  | σ (m) | Iterations × steps | Total steps | t_max | t_min |
  |---|---|---|---|---|
  | 0.02 | 3 × 40 | 120 | 0.2 | 0.05 |
  | 0.04 | 3 × 60 | 180 | 0.25 | 0.05 |
  | 0.1 | 3 × 80 | 240 | 0.25 | 0.1 |

  The default time strategy decreases t linearly from about t_max to t_min over the total steps — [DPoser motion_denoising.py](https://raw.githubusercontent.com/moonbow721/DPoser/main/run/tester/body/motion_denoising.py)
- Loss weights depend on the outer iteration `it` = 0, 1, 2:
  - data (mean per-joint **Euclidean distance**, not squared, over 22 joints): $100/(1+it^2)$
  - temporal (mean Euclidean norm of frame-to-frame differences of SMPL-X **vertices**): $10\,(1+it)$
  - DPoser prior (one-step denoising MSE on z-score-normalized poses at time t): $0.1\,(1+it)\cdot \text{sds\_weight}$, where sds_weight is 1.0, or 0.5 for HPS or the random-t strategy

  Source: [DPoser motion_denoising.py](https://raw.githubusercontent.com/moonbow721/DPoser/main/run/tester/body/motion_denoising.py)
- Post-smoothing: `--post-smooth` defaults to False. When enabled, it applies Gaussian smoothing to the body pose with window 3 and sigma 2, keeping the first and last frames. Note that `type=bool` parsing makes any non-empty string True — [DPoser motion_denoising.py](https://raw.githubusercontent.com/moonbow721/DPoser/main/run/tester/body/motion_denoising.py)
- The paper's equations differ from the code. App. C.2 writes squared L2 losses on joints for both data and temporal terms ($\sum_t \|M_J(\theta^{t-1})-M_J(\theta^t)\|_2^2$); the code uses non-squared norms and vertices for the temporal term — [DPoser v2 HTML](https://arxiv.org/html/2312.05541v2), [DPoser-X v2 HTML App. G.2](https://arxiv.org/html/2508.00599v2), [code](https://raw.githubusercontent.com/moonbow721/DPoser/main/run/tester/body/motion_denoising.py)
- Ablation of the timestep strategy (MPJPE at 40 mm, DPoser Tab. 7 / DPoser-X Tab. 9): random 23.87; fixed 22.54; uniform 20.80; truncated 19.87 — [DPoser v2 HTML](https://arxiv.org/html/2312.05541v2), [DPoser-X v2 HTML](https://arxiv.org/html/2508.00599v2)
- Ablation of denoiser steps inside the prior (Tab. S-1): 1 step 19.87; 5 steps 21.21; 10 steps 21.34 — [DPoser v2 HTML](https://arxiv.org/html/2312.05541v2)
- Ablation of the t-range (DPoser-X Tab. S-3, MPJPE, AMASS/HumanEva), for [0.15,0.05] / [0.2,0.05] / [0.2,0.1] / [0.25,0.1]: 40 mm 19.83 / 19.87 / 21.68 / 22.14; 100 mm 36.13 / 34.15 / 33.18 / 33.83 — [DPoser-X v2 HTML](https://arxiv.org/html/2508.00599v2)
- Ablations of normalization and representation (DPoser-X Tab. S-15/S-16, MPJPE at 40 mm): w/o norm 24.04, min-max 21.29, z-score 20.24; axis-angle 19.87 vs 6D 20.12 — [DPoser-X v2 HTML](https://arxiv.org/html/2508.00599v2)

### Cited findings: PoseD-Flow (official code)
- The method is D-Flow, not SDS. The optimized variable is the initial point x0 on the manifold (`ManifoldParameter`). x0 is initialized by integrating the field from a T-pose and blending: `x0 = x0_*sqrt(0.75) + init_noise*sqrt(0.25)`, then projected. The forward pass is 100 uniform Euler steps on [0, 1] with gradients through the whole trajectory — [PoseDFlow motion_denoising.py](https://raw.githubusercontent.com/circle-group/PoseDFlow/main/motion_denoising.py)
- The loss is `data_loss + temp_weight * temp_loss + 1e-5 * running_cost`:
  - data: MSE on 22 SMPL-X joints, zero betas
  - temporal: geodesic distance between consecutive frames' 21 joint rotations, default weight 1e-2
  - running cost: $(3-\mathrm{tr})$ summed over the trajectory

  The optimizer is `RiemannianAdam([x0], lr=0.25, weight_decay=1e-4)` with 300 steps by default. There is no post-smoothing — [PoseDFlow motion_denoising.py](https://raw.githubusercontent.com/circle-group/PoseDFlow/main/motion_denoising.py)
- The README commands for the noisy runs use `--num_steps 400` and, at σ = 0.1, `--temp_weight 1e-1` — [PoseDFlow README](https://github.com/circle-group/PoseDFlow)

### Cited findings: other priors
- Pose-NDF is optimized per frame: $\lambda_v\mathcal{L}_v + \lambda_\theta\mathcal{L}_\theta + \lambda_t\mathcal{L}_t$, where $\mathcal{L}_\theta = f_{udf}(\theta)$ and the distance value sets the step size. The temporal term is on SMPL vertices of consecutive frames. VPoser-t optimizes in the latent space with a latent temporal term, $\|z^{t-1}-\hat z^t\|_2$ — [Pose-NDF PDF](https://arxiv.org/pdf/2207.13807)
- HuMoR optimizes the initial state, a latent transition sequence, the ground plane and shape with L-BFGS. The objective is the CVAE motion prior plus data and regularizers. Initialization is a VPoser plus temporal-joint-smoothing fit, encoded into latents. Fitting a 3 s RGB clip takes about 5.5 min — [HuMoR (ar5iv)](https://ar5iv.labs.arxiv.org/html/2105.04668)
- NRMF projects onto zero-level sets of three distance fields (pose, transition/velocity, acceleration) with an "adaptive-step hybrid gradient descent" and a geometric integrator (exp maps plus re-projection). The stages are: Stage I, a HuMoR-style objective with the pose prior and bone-length/smoothness terms; Stage II, adding the transition and acceleration priors and foot-floor contact. Initialization comes from the pose prior — [NRMF HTML](https://arxiv.org/html/2509.09667v1)
- MoManifold uses Adam over the whole sequence. The objective combines a data term, Pose-NDF's pose prior and a "fusion" term: the acceleration-manifold distance, averaged over stride-1 sliding windows, plus per-joint frame differences. It replaces Pose-NDF's temporal term; there is no extra smoothing — [MoManifold HTML](https://arxiv.org/html/2409.00736v1)
- RoHM has no test-time optimization. It samples two diffusion nets (TrajNet with 100 steps, PoseNet with 1000) for K = 2 iterations, with score guidance for foot skating and reprojection — [RoHM HTML](https://arxiv.org/html/2401.08570)
- DNO optimizes the diffusion noise through 10-step DDIM with Adam (lr 0.05, warm-up plus cosine decay, unit-normalized gradient) for 500 steps, with a decorrelation loss on the latent. MPJPE improves with more DDIM steps: 5/10/20 steps give 9.8/8.7/7.9 cm — [DNO HTML](https://arxiv.org/html/2312.11994)
- GFPose denoises by starting the reverse SDE at the noisy pose with a small start time (T = 0.05 or 0.1, smaller for less noise), an SDEdit-like scheme — [GFPose (ar5iv)](https://ar5iv.labs.arxiv.org/html/2212.08641)

### Inferences
- DPoser's published 19.87/33.18 rely on details our method may or may not share:
  - weights that change across three outer rounds, with data weight going down and prior and temporal weights going up
  - non-squared (robust, L1-like per joint) data and temporal norms
  - the temporal term on vertices, not joints
  - a per-σ t-range: [0.2, 0.1] is best at 100 mm in Tab. S-3, while the current code default of [0.25, 0.1] gives 33.83
  - z-score normalization of the input to the prior
  - no smoothing

  It is worth checking each of these against our loss before attributing gaps to the prior itself.
- D-Flow (PoseD-Flow) and DNO both show that optimizing the generator's noise (a "hard" manifold constraint) is competitive at moderate noise. Neither shows a gain at high noise on protocol (a): PoseD-Flow is worse than DPoser at 100 mm per the brief.
- In NRMF's Table 1, adding a learned transition prior on top of a per-frame prior gives the largest single improvement in that whole table. For DPoser it goes from 25.1 to 17.3 mm with T-NRDF (about 31%), and Vtx from 32.4 to 23.3 mm. Acceleration error roughly halves (7.13 → 3.13). This points to a learned velocity prior, rather than a hand-made vertex-velocity penalty, as the most likely missing ingredient. That evidence comes from protocol (b), not (a).

### Gaps
- DPoser's paper does not state loss weights, lr or step counts for motion denoising; these come only from the code, and the code changed over time (see question 5).
- No paper ablates the temporal term or post-smoothing on protocol (a).
- NRMF's loss weights and step sizes are in its supplement, which I did not read.

## 3. Motion priors versus per-frame pose priors: who reports on the same protocol, and is it fair?

### Takeaway
On protocol (a), no motion prior has been run. DPoser's HuMoR and MVAE rows are copied from HuMoR's own, different protocol. The only head-to-head on one protocol is NRMF Table 1 (protocol (b)). There, learned motion/transition priors (NRMF 16.4 mm, NRDF + T-NRDF 16.7 mm) beat per-frame priors with hand-made smoothing (NRDF-t 22.8, DPoser-t 25.1) by 6–9 mm, and RoHM (20.9) sits between them. Papers mix both kinds in one table, but they label them: "-t" suffixes, and VPoser-t as HuMoR's initialization.

### Cited findings
- DPoser claims it "sets a new standard in motion denoising, outperforming even specialized motion priors like HuMoR" (Sec. 4.5). The HuMoR row (22.69) equals HuMoR's own number on HuMoR's protocol, not a rerun on HumanEva chunks — [DPoser v2 HTML](https://arxiv.org/html/2312.05541v2), [HuMoR (ar5iv)](https://ar5iv.labs.arxiv.org/html/2105.04668)
- Pose-NDF ran HuMoR's TestOpt on its own protocol. HuMoR's error grows with clip length (Noisy AMASS 11.04 / 17.14 / 30.31 cm for 60/120/240 frames) because "the correction in input pose accumulates over time"; the authors attribute this to HuMoR being a motion-based prior — [Pose-NDF PDF](https://arxiv.org/pdf/2207.13807)
- MoManifold also finds that HuMoR fails on long clips: all 240-frame runs "crashed ... due to error accumulation" — [MoManifold HTML](https://arxiv.org/html/2409.00736v1)
- NRMF trains and tests all methods on one split; MDM is "augmented with infilling" for denoising. The authors note that per-frame pose priors without higher-order terms oversmooth or drift, and that the diffusion approach RoHM can oversmooth — [NRMF HTML](https://arxiv.org/html/2509.09667v1)
- RoHM compares only with VPoser-t (a per-frame prior plus 3D joint smoothing, which is also HuMoR's initialization), HuMoR and MDM++. MDM++ is its own retrained MDM, because "original MDM/PriorMDM cannot handle noisy inputs" — [RoHM HTML](https://arxiv.org/html/2401.08570)
- DNO (a motion diffusion prior) roughly matches HuMoR on HumanML3D at 5 cm noise (7.0 vs 7.2 cm MPJPE), with HuMoR failures excluded — [DNO HTML](https://arxiv.org/html/2312.11994)
- PoseD-Flow presents itself as a pose prior "not explicitly trained for motion tasks". Its repo compares only with per-frame priors, with baselines as in DPoser — [PoseD-Flow project page](https://circle-group.github.io/research/PoseD-Flow), [PoseDFlow README](https://github.com/circle-group/PoseDFlow)

### Inferences
- Within the per-frame-prior literature (DPoser, DPoser-X, PoseD-Flow), comparing against motion priors is treated as allowed and even as a selling point. The only motion-prior numbers they cite come from another protocol, so there is no clean evidence of how a motion prior would do on the 60-frame HumanEva chunks.
- If a motion prior were run on protocol (a), NRMF's Table 1 suggests a gap of the order of 25–35% in MPJPE relative to per-frame priors with temporal smoothing. Two caveats: 60-frame chunks give less temporal context than 90-frame clips, and HumanEva frames in AMASS may be at the native mocap rate (see question 5). With dense frames and little motion per chunk, simple smoothing captures more of the temporal benefit.
- A fair framing for our paper: report per-frame priors against per-frame priors on protocol (a). Cite NRMF Table 1 for the motion-prior gap, and present a learned velocity prior as an optional add-on, as NRMF's "X + T-Y" rows do.

### Gaps
- No paper reports HuMoR, RoHM, NRMF or MoManifold on protocol (a). Whether NRMF-style transition priors keep their lead on 60-frame HumanEva chunks is unknown.

## 4. Did DPoser-X or a later paper improve on the DPoser motion-denoising numbers?

### Takeaway
No. DPoser-X (ICCV 2025) reprints DPoser's body motion-denoising numbers unchanged (19.87/20.54 at 40 mm; 33.18 at 100 mm). Its additions are ablations (t-range, normalization, 6D vs axis-angle) and partial-input results. The only later paper on protocol (a) is PoseD-Flow (CVPR 2026): better at 40 mm (18.88), worse at 100 mm (34.68), per the brief's numbers (unverified).

### Cited findings
- DPoser-X Tab. 3 equals DPoser Tab. 5 row by row, and Tab. S-6 equals Tab. S-2 — [DPoser-X v2 HTML](https://arxiv.org/html/2508.00599v2), [DPoser v2 HTML](https://arxiv.org/html/2312.05541v2)
- The DPoser-X changes relevant to the prior (masked whole-body training, the truncated schedule kept, one-step denoiser) report gains on whole-body, hand and face tasks, "up to 61% improvement across 8 benchmarks". None of them reports a new body motion-denoising number — [DPoser-X v2 HTML](https://arxiv.org/html/2508.00599v2)
- DPoser-X's ablations reach 19.83 at 40 mm with t-range [0.15, 0.05], slightly better than the published 19.87. The headline number was not updated — [DPoser-X v2 HTML](https://arxiv.org/html/2508.00599v2)
- PoseD-Flow: see question 1 (unverified Tab. 3). Method: D-Flow on PoseRFM, as in question 2 — [PoseDFlow motion_denoising.py](https://raw.githubusercontent.com/circle-group/PoseDFlow/main/motion_denoising.py)

### Inferences
- On protocol (a), the published state of the art has moved by about 1 mm at 40 mm since December 2023 and not at all at 100 mm. Our reruns (RSGM 15.34/26.09) are well below every published number, but they come from our own fits and tuned weights, so a fair claim needs all baselines rerun in our pipeline (as the brief already does).

### Gaps
- I could not check whether PoseD-Flow's Tab. 3 includes rows beyond those in the brief (e.g. HuMoR, MVAE, NRDF), or whether its MPVPE numbers are new runs for all rows.

## 5. Known issues with the protocol

### Takeaway
Protocol (a) has several quirks that make cross-paper comparison fragile:
- the paper calls the data "AMASS", but it is the HumanEva subset
- the noise is in absolute joint positions, while only local pose is optimized
- the root joint cannot move
- loss weights and t-ranges in the code changed over time
- the HuMoR/MVAE rows come from a different protocol
- HPS subsets differ between codebases
- MPVPE is not in DPoser's paper and depends on the body model (SMPL-X, zero betas) used to regenerate ground truth

### Cited findings
- Dataset naming: DPoser's tables say "AMASS", but the README and the maintainer confirm the HumanEva subset of AMASS, raw .npz files, non-overlapping 60-frame chunks, no cropping or subsampling — [DPoser README](https://github.com/moonbow721/DPoser), [issue #17](https://github.com/moonbow721/DPoser-X/issues/17)
- The PoseD-Flow first author had to ask how to reproduce this preprocessing (issue #17, Oct 2025). The paper's "350 sequences" for HPS is a sampled subset (10 chunks per directory, seed 42) — [issue #17](https://github.com/moonbow721/DPoser-X/issues/17)
- PoseD-Flow's HPS loader samples 50 chunks per directory with an unseeded `random.sample`, which differs from DPoser's 10 per directory with seed 42 — [PoseDFlow motion_denoising.py](https://raw.githubusercontent.com/circle-group/PoseDFlow/main/motion_denoising.py), [issue #17](https://github.com/moonbow721/DPoser-X/issues/17)
- Noise and ground truth: ground truth is regenerated from `pose_body` with zero betas, with no global orientation or translation. Noise is added to all 22 joints, the pelvis included, and only body pose is optimized. Metrics use no alignment — [DPoser motion_denoising.py](https://raw.githubusercontent.com/moonbow721/DPoser/main/run/tester/body/motion_denoising.py), [PoseDFlow motion_denoising.py](https://raw.githubusercontent.com/circle-group/PoseDFlow/main/motion_denoising.py)
- "Before" error: DPoser Tab. 6 gives 31.93 / 63.81 / 159.78 mm for σ = 20 / 40 / 100 mm. These are noisy-input errors; "w/o prior" in Tab. S-2 (15.33 / 51.48) is optimization without the prior term — [DPoser v2 HTML](https://arxiv.org/html/2312.05541v2)
- Code drift: in June 2024 (issue #6) the 0.1-noise schedule was t_max 0.15, t_min 0.05; the current code has 0.25 / 0.1. The paper's best 100 mm range is [0.2, 0.1], which gives 33.18 vs 33.83 for [0.25, 0.1] — [issue #6](https://github.com/moonbow721/DPoser-X/issues/6), [DPoser motion_denoising.py](https://raw.githubusercontent.com/moonbow721/DPoser/main/run/tester/body/motion_denoising.py), [DPoser-X v2 HTML](https://arxiv.org/html/2508.00599v2)
- Code bugs or oddities: `MotionDenoise.__init__` reads `args.data_path`, but no `--data-path` flag exists; `--post-smooth` uses `type=bool`; `--mode repaint` is never used — [DPoser motion_denoising.py](https://raw.githubusercontent.com/moonbow721/DPoser/main/run/tester/body/motion_denoising.py)
- Aggregation: DPoser concatenates per-frame errors over all chunks; PoseD-Flow averages per sequence and then takes `np.nanmean`. Seeds differ: DPoser uses a global seed 42, PoseD-Flow a per-sequence seed — [DPoser motion_denoising.py](https://raw.githubusercontent.com/moonbow721/DPoser/main/run/tester/body/motion_denoising.py), [PoseDFlow motion_denoising.py](https://raw.githubusercontent.com/circle-group/PoseDFlow/main/motion_denoising.py)
- Mixed provenance in DPoser Tab. 5: the HuMoR (22.69) and MVAE (26.80) rows equal HuMoR's protocol (b) numbers (2.27 / 2.68 cm, global, 3 s clips, AMASS test set) — [HuMoR (ar5iv)](https://ar5iv.labs.arxiv.org/html/2105.04668), [DPoser v2 HTML](https://arxiv.org/html/2312.05541v2)
- The noise model in the Pose-NDF lineage differs: noise goes on rotations, explicitly "to ensure a fair comparison", so "following Pose-NDF" in DPoser App. C.2 does not mean the same noise model — [Pose-NDF PDF](https://arxiv.org/pdf/2207.13807)

### Inferences
- The "before" values match the expected norm of isotropic 3D Gaussian noise: $\mathbb{E}\|n\| = \sigma\, 2\sqrt{2/\pi} \approx 1.596\,\sigma$, which gives 31.9 / 63.8 / 159.6 mm for σ = 20 / 40 / 100 mm. The "before" numbers are therefore raw noise, not a "no prior" fit.
- The pelvis is the root of a SMPL-X model with zero betas, no translation and no global orientation, so its position does not depend on `body_pose`. Its error is then identically zero for every method, and its noisy observation only adds a constant to the data term. MPJPE over 22 joints is 21/22 of the error over the 21 movable joints. This is inferred from the code description, not stated anywhere.
- Ground truth and prediction both use zero betas and an identity root, so MPVPE measures articulation error on a neutral body. MPVPE values depend on whether SMPL (6890 vertices) or SMPL-X (10475) is used. Both official codes use SMPL-X neutral, so a paper using SMPL would not be comparable.
- 60 frames at the native AMASS rate of HumanEva may be a fraction of a second of motion. This favours simple vertex-velocity smoothing and limits what a motion prior could add. The frame rate is not verified (see Gaps).
- Our 0.3–4 mm lower reruns of published rows plausibly come from a mix of these factors: own SMPL-X fits, weight tuning, code version and t-range drift, and different noise draws.

### Gaps
- The mocap frame rate of the AMASS HumanEva .npz files and the exact chunk count (190 per the brief) were not verified from a primary source.
- No paper discusses whether HumanEva chunks overlap between the training data of the priors and the test set. DPoser trains on AMASS; whether HumanEva is held out was not checked here (HuMoR does hold out HumanEva and Transitions, Sec. 5.3 — [HuMoR (ar5iv)](https://ar5iv.labs.arxiv.org/html/2105.04668)).
- Unverified recollection, to check: in the VPoser-style AMASS split used by Pose-NDF, NRDF and DPoser, HumanEva may belong to the validation subsets (with MPI_HDM05, SFU, MPI_mosh), while the test subsets are Transitions and SSM. If so, protocol (a) tests on the prior's validation split. That matters for any model or setting chosen on "validation" HumanEva data.
- No source reports per-chunk variance or confidence intervals on protocol (a). Differences of about 1 mm (PoseD-Flow vs DPoser at 40 mm) have no reported significance.
