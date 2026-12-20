# Settings of the inference procedures: chosen, authors', typical

A pose prior does not solve a task by itself: a procedure (inpainting, score distillation, D-Flow) turns it into
hypotheses or a fit, and every procedure has its own settings. This page puts side by side, for completion, denoising
and mesh recovery, the settings our studies chose, those of the authors of DPoser and PoseD-Flow, and those of the
papers the procedures come from. State of 2026-12-16; nothing was run for it.

## Summary

- **The procedure mostly matters more than its settings.** For the same RSGM network, changing the procedure moves the
  result by 1 to 8 mm. Tuning from the authors' settings moves the test mean by 0 to 1.8 mm, in either direction. Two
  exceptions: the weights and the filter of denoising (1.9 to 2.5 mm better, for both priors alike), and a mesh
  recovery study on synthetic keypoints (6 mm worse).
- **No procedure is best everywhere for RSGM**: inpainting for completion, score distillation (SDS) for denoising. In
  mesh recovery D-Flow is 8 mm better than SDS on 3DPW (validation) and 1 to 2 mm worse on EHF (test).
- **The authors' settings are good ones.** In each of the four completion studies that start from them, at most one
  trial beats them in both the mean and the APD. PoseD-Flow's settings also suit our network: 4th of 40 in mesh
  recovery.
- **A gain on validation often does not transfer.** DPoser's tuned completion point is 1.6 mm better on the AMASS
  test and 11.4 mm worse on 3DPW than its authors' settings.
- **Cost.** RSGM's accurate inpainting points take 2650 to 6000 network calls per hypothesis, DPoser's optimization
  200 to 600, D-Flow 10 000 to 20 000.
- **The comparison has gaps**: several studies end at the edge of their range, and the models were not searched
  equally (section 6).

## 1. How to read the numbers

- Settings were chosen on validation; each test row was run once. The split is named with every number.
- Completion: mean and best of 10 MPVPE in mm, APD in cm, K = 10; validation 1000 poses, test 5000 poses.
  *Band mean*: the front averaged over APD 4.0 to 8.5 cm (mm, lower is better).
- Denoising: MPJPE in mm, 190 HumanEva chunks on the test. Mesh recovery: PA-MPJPE in mm; validation 330 images of
  3DPW, test 100 images of EHF.
- **Noise times and prior weights are not comparable between models.** RSGM's t is the time of IGSO(3) noise, DPoser's
  that of its sub-VP SDE on z-scored axis-angle vectors, and the two scores have different scales. A "lower window" or
  a "larger weight" of RSGM against DPoser is not a finding; only the move away from a start on the same scale is.

## 2. Procedures on the same network

| task | split | inpainting | SDS | D-Flow | best competitor row |
|---|---|---|---|---|---|
| completion, `fact_RDW` s10, band mean | test | **88.40** | 96.67 | 91.53 | DPoser's own optimization 86.85 |
| denoising 40 mm, RSGM 512x4 c10 | test | – | **17.68** | 19.94 | DPoser tuned 17.75 |
| denoising 100 mm, RSGM 512x4 c10 | test | – | **28.59** | 32.29 | DPoser tuned 28.69 |
| mesh recovery, `fact_RDW` s10, seed 0 | 3DPW validation | – | 83.87 | **76.11** | PoseD-Flow 78.82 |
| mesh recovery, `fact_RDW` s10, one start | EHF test | – | **56.80 ± 1.02** | 58.00 ± 0.83 | PoseD-Flow 54.66 ± 1.18 |

The denoising rows are before the weights and the filter were tuned. SDS and D-Flow run with the authors' settings in
mesh recovery; SDS on EHF has 3 seeds, the D-Flow rows 9.

## 3. Chosen settings

### Completion

| procedure, model | setting | chosen (validation) | start or authors' value |
|---|---|---|---|
| inpainting, RSGM `fact_RDW` | steps, schedule | 400, EDM | RePaint: 250 steps |
| | repeats r | 15 (t14, t10), 10 (t13, t34, t33), 1 to 2 (t111, t105, t56) | RePaint: 10 |
| | jump length | 1 (fixed, not searched) | RePaint: 10 |
| | repeats only above t_c | 0 at t14 and t13; 0.005 (t34), 0.02 (t33), 0.2 (t10) | RePaint: over the whole schedule |
| | guidance ζ | 0.054 to 0.060 at t14, t13, t34; 0.026 to 0.121 over all points | DPS: ζ′ = 1 (image space) |
| | visible joints replaced | no | RePaint: at every step |
| inpainting, DPoser | steps, r, ζ | 100 to 200, 5 to 1, 0.20 to 0.98 | – |
| | visible joints replaced | yes at all six test points | RePaint: at every step |
| own optimization, DPoser | iterations × steps | 3 × 200 (t3), 3 × 100 (others) | 2 × 100 |
| | lr; t_max → t_min | 0.076 to 0.177; 0.13–0.27 → 0.02–0.06 | 0.1; 0.15 → 0.05 |
| SDS, RSGM `fact_RDW` | t_max → t_min | 0.016–0.029 → 0.004–0.008 | none on RSGM's scale |
| | lr; prior weight | 0.10 to 0.20; 0.008 to 0.58 | 0.1; 0.1 (DPoser) |
| D-Flow, RSGM `fact_RDW` | lr; running weight | 0.017 to 0.088; 1.2e-5 to 2.4e-3 | 0.1; 1e-3 (PoseD-Flow) |
| | Adam steps; ODE | 200 to 300; Heun EDM, 50 calls (fixed) | 200 (arms 300); Euler, 100 calls |
| D-Flow, PoseD-Flow | lr; running weight | 0.05 to 0.138; 2e-5 to 1.3e-3 | 0.1; 1e-3 |
| | start mix w; Adam steps | 0 to 0.47; 50 to 200 | 0.25; 200 (arms 300) |

A range covers the test points of the procedure in `config/completion_test_points.yaml`, from low to high APD.

- t_c is 0 at the two points with the lowest mean. A higher t_c buys APD for error: a knob of diversity, worth 0.5 mm
  of band mean on the test (88.90 to 88.40), below the 1 mm that our rule counts as a difference.
- The mean stops falling at r 15 to 20 (validation: r 20 81.74, r 30 82.04 mm).
- RSGM and DPoser differ in the replacement of the visible joints. Why is not tested.

### Denoising (SDS, window first, then weights and filter)

| setting | RSGM 40 mm | RSGM 100 mm | DPoser 40 mm | DPoser 100 mm | DPoser's authors (40 / 100 mm) |
|---|---|---|---|---|---|
| t_max → t_min | 0.060 → 0.023 | 0.051 → 0.045 | 0.224 → 0.079 | 0.375 → 0.182 | 0.25 → 0.05 / 0.10 |
| lr | 0.041 | 0.042 | 0.041 | 0.022 | 0.03 |
| steps | 3 × 67 | 3 × 133 | 3 × 133 | 3 × 267 | 3 × 60 / 3 × 80 |
| prior weight, first study | 7.75 | 4.38 | 0.76 | 0.15 | 1 |
| prior weight, with the filter | 16.05 | 14.84 | 1.17 | 0.26 | 1 |
| temporal weight | 0.41 | 2.04 | 0.43 | 0.42 | 1 |
| decay of the data weight | 0.24 | 0.09 | 0.83 | 0.83 | 1 |
| Gaussian filter σ (frames) | 2 | 2 | 1.5 | 1.5 | none |

- Tuned together with the filter, both priors take a larger prior weight than in the first study.
- DPoser's tuning takes about twice its authors' steps at 40 mm and three times at 100 mm. RSGM reaches the same
  error with half of DPoser's tuned steps.
- D-Flow was not tuned: PoseD-Flow's settings (lr 0.25, 300 / 400 steps, w 0.75, temporal weight 1e-2 / 1e-1,
  running weight 1e-5).

### Mesh recovery (`fact_RDW` s10)

| procedure | setting | chosen on 3DPW | authors' value |
|---|---|---|---|
| SDS (trial 35) | t_hi → t_lo | 0.039 → 0.012 | 0.019 → 0.009 (DPoser's 0.12 → 0.08 on RSGM's scale) |
| | prior scale; lr | 1.81; 0.0079 | 1; 0.01 |
| D-Flow (trial 31) | lr; running weight | 0.22; 84 | 0.1; 50 (PoseD-Flow) |
| | start mix w; ODE | 0.97; Euler, 100 uniform steps | 0.75; Euler, 100 steps |

In D-Flow only the running weight matters (fANOVA importance 0.90), and its good range, 40 to 90, contains
PoseD-Flow's 50. DPoser-X and PoseD-Flow were run with their authors' settings only.

## 4. What tuning gained

From the authors' settings (or our first guess) to the chosen ones:

| study | validation | test |
|---|---|---|
| completion, DPoser full (t3), mean / APD | 84.23 / 5.25 → 83.69 / 5.66 | 81.19 / 5.36 → **79.59 / 5.63**; 3DPW: 139.12 → 150.56 |
| completion, DPoser c10 (t3), mean / APD | 86.15 / 5.50 → 86.17 / 6.02 | 84.99 / 5.38 → 84.10 / 5.80 |
| completion, PoseD-Flow (t17), mean / APD | 87.31 / 4.80 → 86.34 / 5.10 | 79.65 / 4.61 → 81.40 / 5.10 |
| denoising, DPoser, window (40 / 100 mm) | 19.19 / 32.23 → 18.72 / 31.60 | 17.89 / 29.10 → 17.75 / 28.69 |
| denoising, RSGM 1536x6, window, from our guess | 19.00 / 35.72 → 18.57–18.73 / 30.79–30.92 | 17.69 / 33.00 → 17.73 / 28.59 |
| denoising, RSGM, weights and filter | 18.86 / 31.10 → 15.49 / 27.67 | 17.71 / 28.57 → **15.34 / 26.09** |
| denoising, DPoser, weights and filter | 18.93 / 31.84 → 15.72 / 28.83 | 17.75 / 28.69 → **15.32 / 26.79** |
| mesh recovery, SDS, on 3DPW | 83.87 → 80.74 | 56.80 ± 1.02 → 56.31 ± 0.84 |
| mesh recovery, SDS, on synthetic keypoints | 56.48 → 42.68 | 56.80 ± 1.02 → 62.82 ± 2.19 |
| mesh recovery, D-Flow, one start | 76.08 → 75.48 (seeds 1 and 2) | 58.00 ± 0.83 → 58.01 ± 1.33 |
| mesh recovery, D-Flow, best of 3 | – | 55.70 ± 0.75 → 53.50 ± 0.07 (−2.20 [−5.69, +0.91]) |

- **Completion**: DPoser's t3 changes only the amount of work, 3 × 200 steps for 2 × 100. A tuned point also has
  another APD, so a change of the mean alone is not a gain. For PoseD-Flow the sign turned between the splits.
- **Denoising**: the gain needs the filter, which is post-processing and not part of the prior. Without it the tuned
  weights are worse than the old settings (validation). A comparison of tuned RSGM with untuned DPoser would have
  shown a lead of 2.4 to 2.6 mm that does not exist.
- **Mesh recovery**: what a validation set rewards matters more than the search. Synthetic keypoints that are too
  clean chose settings 6 mm worse than untuned.
- **Near the optimum the studies are flat.** The ten best trials span 0.1 to 1.5 mm in denoising (2.0 mm for DPoser's
  weights at 100 mm) and 0.6 to 2.5 mm in mesh recovery on 3DPW. One D-Flow setting differs by 1.8 mm between two
  seeds (76.96 and 75.20 mm), so differences of about 1 mm between methods need several seeds.

## 5. Cost in network calls

| procedure, completion | calls per hypothesis | backpropagation through the network |
|---|---|---|
| RSGM inpainting | 6000 (t14), 4000 (t13), 3181 (t34), 2650 (t33); 200 to 2080 at high APD | yes (guidance) |
| DPoser's own optimization | 200 (authors), 300 to 600 (tuned) | no |
| RSGM SDS | 200 to 400 | no |
| RSGM D-Flow | 10 000 to 15 000 (200 to 300 steps × 50) | yes, through the whole ODE |
| PoseD-Flow D-Flow | 20 000 (200 steps × 100; arms 30 000 in the paper); 5000 to 20 000 tuned | yes, through the whole ODE |

- D-Flow solves the ODE once per optimization step, so its cost is steps × calls per ODE. The completion report
  quotes the calls of one ODE (50 for RSGM; 200 for PoseD-Flow, which the code and the paper's Tab. D.1 put at 100).
- In mesh recovery a D-Flow fit takes 400 × 100 = 40 000 calls, an SDS fit 500 in its body stages.
- Calls are counted from the settings; they are not times. The logs of the test runs come from different machines and
  loads: 31 to 47 minutes per occlusion for t13 and t14, 10 to 15 for RSGM D-Flow, 0.4 to 3.7 for the inpainting
  points with r ≤ 5. A fair table of times needs one machine.

## 6. Weak points of the comparison

**Ranges that ended at an edge.** Trials on the front (completion) or among the ten best, at the edge of the range:

| study | at the edge | followed up |
|---|---|---|
| DPoser's own optimization | 3 iterations, the maximum: 78 of 80 (full), 93 of 96 (c10) | no |
| DPoser inpainting | r = 5, the maximum, at its two lowest-APD points (t56, t90) | no; RSGM went up to r = 40 |
| RSGM SDS | lr 29 of 52, t_max 14 of 52, prior weight 13 of 52 | no |
| RSGM D-Flow | 300 steps, the maximum: 18 of 30 | no |
| RSGM inpainting | 400 steps, the maximum, at the low-APD points | one probe with 800 steps at r 5: no better |
| RSGM denoising weights | σ = 2 in 10 of 10 (40 mm); prior weight 5 of 10 (100 mm) | yes, wider: at most 0.04 mm (validation) |

**Unequal search.** Completion: RSGM inpainting had three studies and a widened range, DPoser 120 trials for each of
two procedures, PoseD-Flow 22 and 20 trials. Mesh recovery: RSGM had 200 trials over four studies, the competitors
none. This favours RSGM. The authors' settings being close to the best ones limits the damage for PoseD-Flow; for
DPoser the missing iterations and repeats are open.

**One domain.** The completion settings were chosen on AMASS. On 3DPW, which chose nothing, the tuned DPoser point
loses to its authors' settings, and RSGM's t14 holds (138.54 mm against 139.12 for DPoser's authors' settings).

**One training seed** for most rows, one test run per point.

## 7. Values from the papers

| paper | value | where | checked |
|---|---|---|---|
| RePaint ([2201.09865](https://arxiv.org/abs/2201.09865)) | 250 steps, r = 10, jump 10; known region replaced at every step, repeats over the whole schedule | Sec. 5.1, Alg. 1 | read |
| DPS ([2209.14687](https://arxiv.org/abs/2209.14687)) | step ζ′ / ‖y − A(x̂0)‖ | Sec. 3.2 | read |
| DPS | 1000 steps; ζ′ = 1 for inpainting, 0.3 to 1 for the other linear tasks | App. D.1 | from a summary, check before citing |
| D-Flow ([2402.14017](https://arxiv.org/abs/2402.14017)) | L-BFGS with line search; midpoint ODE, 6 calls; no explicit regularizer by default; start mix √α y + √(1−α) z | Sec. 3.2 to 3.4 | read |
| D-Flow | α = 0.1 to 0.25; number of iterations | App. B | from a summary, check before citing |
| PoseD-Flow | lr 0.1 / 0.25 / 0.1, Euler, 100 calls, 200–300 / 300–400 / 400 steps, α 0.25 / 0.75 / 0.75 (completion / denoising / mesh recovery) | Tab. D.1, App. D | read |
| DPoser ([2312.05541](https://arxiv.org/abs/2312.05541), v2) | truncated window [0.2, 0.05] | Sec. 3.4 | read |

DPoser's code uses another window for every task: 0.15 → 0.05 (completion), 0.25 → 0.05 or 0.10 (denoising),
0.12 → 0.08 (mesh recovery). ρ = 7 of the EDM schedule (Karras et al. 2022) is what our code uses; it was not checked
in the paper.

PoseD-Flow's optimizer is Riemannian Adam; ours is Adam on the tangent coordinates at the start
([dflow.py](../src/hp/models/dflow.py)).

## 8. Where things are

- Search spaces, chosen trials, edges and spread of every study:
  `python explore/evaluation/procedure_settings/studies.py`
  ([studies.py](../explore/evaluation/procedure_settings/studies.py)). It reads the databases in
  `~/data/experiments/{completion,denoising,hmr}/optuna/`.
- Completion: [report](experiments/2026-11-13_pose_completion_rsgm_vs_dposer.md), sections 15, 18, 20, 21 and 22; test
  points in [completion_test_points.yaml](../config/completion_test_points.yaml).
- Denoising: [report](experiments/2026-11-16_motion_denoising_rsgm_vs_dposer.md); the weights and the filter are in
  its version on the branch `experimental/denoise-weights`.
- Mesh recovery: `docs/experiments/2026-12-08_hmr_ehf.md` on the branch `feature/hmr`.
- 3DPW completion: `docs/experiments/2026-12-02_small_noise_expert.md` on the branch `experimental/noise-expert`.
- What the models and protocols are: [comparison_protocols.md](comparison_protocols.md).
