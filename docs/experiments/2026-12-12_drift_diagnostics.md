# Where the procedures of our prior lose against the truth: drift diagnostics on held-out AMASS

The question: in which band of noise and at which joints do the procedures of the RSGM prior fact_RDW lose against
the true pose, in all four tests (generation, completion, motion denoising, mesh recovery), on AMASS poses the model
did not see in training. The goal behind it: one procedure for our prior that leads in all four tests. The
diagnostics follow those of the completion study (section 2 of
[Score networks and a DPoser-like network](2026-11-14_score_network_architectures.md)), which led to the noise
experts. All numbers are validation; no test was run.

## Summary

- **The score generalizes worst at small and middle noise.** On held-out poses its one-step denoising is 22-26%
  worse than on training poses at $\sqrt{s}$ = 0.05-0.2, and the same at $\sqrt{s}$ = 1 (ratio 1.02). At
  $\sqrt{s}$ = 0.02 it removes 5% of the noise of a held-out pose (1.83° to 1.73°), against 15% of a training pose.
  log p: 138.0 nats held out, 170.3 nats in training (medians).
- **At small noise, only the annealed posterior keeps the truth.** Started at the truth noised to $\sqrt{s}$ = 0.1, it
  ends 5.9° from the truth (the mean of its 8 particles 4.1°) and does not drift. Started at the truth, SDS ends 14.0°
  from it (PA-MPJPE 41.5 mm, synthetic HMR), D-Flow 9.2° (31.1 mm).
- **The anneal loses to D-Flow above $\sqrt{s}$ = 0.5, in its search.** Started at the truth noised to 0.5, the
  Karcher mean of its particles ends 10.8° from the truth, better than D-Flow from the usual start (12.9°). From
  noise it ends at 13.8°.
- **The mean of the hypotheses is 3-4° better than one hypothesis**: in HMR 13.8° against 17.2° (anneal), in
  completion 13.6° against 16.6°.
- **Completion and denoising do not drift at small noise.** In completion the error falls to the end of the pass, and
  RePaint's repeats forget a start at the truth (85.97 mm from $\sqrt{s}$ = 0.5, 88.67 from noise). Denoising does
  not depend on its start (18.35 mm from the truth, 18.67 from the mean pose). There, SDS puts the joints that the
  22 joints of the data do not determine (wrists, head) at the training mean. Putting the constant mean there
  changes MPVPE by 0.08 mm: negative.
- **Decision**: next, the search phase of the anneal above $\sqrt{s}$ = 0.5 (SMC, particles chosen by the data at
  high noise) for HMR. The gap of the score on held-out poses at $\sqrt{s}$ = 0.05-0.2 goes to the noise-expert line.

## Setup

- **Model**: fact_RDW seed 10, `~/data/experiments/factorial/rsgm_posedflow_fact_RDW_s10/run_0001`, EMA weights, 19
  joints (no toes).
- **Held-out poses**: PoseD-Flow's validation split of AMASS, which the model's training split excludes. Its 10601
  poses come from HDM05 (7446), HumanEva (586), SFU (567) and MoSh (2), according to
  `~/data/AMASS_rotations_posedflow_c10/valid_labels.json`. (An earlier note of this line called these datasets "not
  held out". That was wrong.)
- **Error**: the geodesic angle (deg) between the estimated and the true local rotation of each joint. It is given
  by group of the 19 joints: hips, knees, ankles, spine (3 joints), neck and head, collars, shoulders, elbows,
  wrists, and all. In completion it covers the hidden joints only. "Mean of K" is the Karcher mean on SO(3), per
  joint, of the K hypotheses or particles.
- **Starts**: "usual" is the start of the test. "Truth" starts at the true pose:
  - completion and the anneal: the true pose noised to the grid time of the given $\sqrt{s}$, and the pass from
    there;
  - SDS and denoising: the true pose itself;
  - D-Flow: the latent of the true pose, by the inverted ODE (start mix 1), which is 1.3° from the truth.

  A posterior sample is not the truth, so the starts should be compared with each other, not with zero.

| test | procedure and setting | poses | recorded |
|---|---|---|---|
| generation (the prior) | log p; one-step Tweedie denoising $\hat x_0 = x_t \exp(s\,\mathrm{score})$ of truth + IGSO(3) noise; the reverse SDE (400-step EDM grid) from the noised truth | 1000 held out (the completion validation draw), 1000 training (seed 0), 330 3DPW | per band of $\sqrt{s}$ |
| completion | inpainting, reference `rsgm_inpaint_mean_apd_rdw_b0` t91 (`config/references/posedflow.yaml`): 400 EDM steps, guidance 0.0333, 5 repeats, no replacement | the first 250 of the 1000 validation poses x 4 occlusions x K = 10 | $\hat x_0$ every 20 grid steps |
| motion denoising | DPoser's optimization with the settings of "ours" (`config/denoising_test_points.yaml`), or no prior; 40 and 100 mm | the 100 validation chunks (HDM05, SFU, MoSh) | the pose every 10 steps |
| mesh recovery | SDS (setting of the row `valid_rsgm_rdw_s10`); D-Flow (lr 0.1, 400 steps, start mix 0.75); anneal (Tweedie data step, K = 8, 100 steps). No flip test | the synthetic set `~/data/hmr_valid/synthetic_200.pt` (200 held-out poses, an EHF-like camera, 5 px keypoint noise, 5% outliers) | SDS, D-Flow: the pose every 10 steps; anneal: $\tilde x_0$ of every step |

- **Machine**: workstation2 GPU 1 ran the 16 runs one after another in 21 minutes (`explore/drift/run_all.sh`), from
  0.2 to 2.6 minutes each. The prior checks ran on the Mac.

## Results

### The usual starts reproduce the rows of the tests

| run | here | stored validation row |
|---|---|---|
| completion, inpaint t91: mean / best of 10 (mm) / APD (cm) | 88.67 / 48.73 / 6.52 (250 poses) | 88.77 / 48.85 / 6.47 (1000 poses) |
| denoising, SDS "ours": MPJPE 40 / 100 mm | 18.67 / 30.86 | 18.66 / 30.84 |
| denoising, no prior: MPJPE 40 / 100 mm | 23.43 / 50.54 | 23.43 / 50.54 |
| HMR synthetic, SDS: PA-MPJPE (mm) | 56.41 | 56.50 |

The recorders do not change the procedures, so the trajectories below are those of the tests.

### The prior at held-out poses (generation)

One-step denoising, the error of $\hat x_0$ against the truth (deg, all 19 joints, 4 draws), the input noise in the
first column:

| $\sqrt{s}$ (input) | held out | training | held out / training | 3DPW |
|---|---|---|---|---|
| 0.02 (1.83°) | 1.73 | 1.55 | 1.12 | 2.12 |
| 0.05 (4.57°) | 3.77 | 3.10 | 1.22 | 5.01 |
| 0.10 (9.16°) | 6.27 | 4.97 | 1.26 | 8.17 |
| 0.20 (18.2°) | 9.47 | 7.78 | 1.22 | 11.68 |
| 0.30 (27.3°) | 11.59 | 9.89 | 1.17 | 13.66 |
| 0.50 (45.2°) | 14.28 | 13.13 | 1.09 | 16.23 |
| 1.00 (87.1°) | 25.59 | 24.98 | 1.02 | 26.62 |

The gap between seen and unseen poses lies at $\sqrt{s}$ = 0.05-0.2 and closes at large noise.
- The largest relative gap is at the spine: 4.65° against 3.21° at $\sqrt{s}$ = 0.1.
- The largest absolute gaps are at the wrists, elbows and collars.
- On 3DPW, at $\sqrt{s} \le 0.05$, the denoiser makes the truth worse than the noisy input (2.12° against 1.83°).

log p (nats, median [quartiles]): held out 138.0 [124.4, 150.0], training 170.3 [151.6, 187.2], 3DPW 94.1 [81.8,
103.5]. The reverse SDE from the noised truth ends farther from held-out poses than from training ones at every band:
8.46° against 6.95° from $\sqrt{s}$ = 0.1, and 23.1° against 22.4° from $\sqrt{s}$ = 1.

### Completion

The hidden joints along the pass from the usual start (deg; one hypothesis, and the mean of the 10):

| step ($\sqrt{s}$) | 0 (1.94) | 40 (1.18) | 80 (0.69) | 120 (0.39) | 160 (0.21) | 200 (0.10) | 260 (0.03) | end |
|---|---|---|---|---|---|---|---|---|
| one hypothesis | 106.4 | 42.1 | 22.2 | 20.7 | 19.3 | 18.2 | 16.9 | 16.6 |
| mean of K | 86.6 | 25.5 | 18.8 | 17.4 | 15.9 | 14.6 | 13.7 | 13.6 |

| start | mean (mm) | best of 10 (mm) | APD (cm) | one hypothesis (deg) | mean of K (deg) | spread (deg) |
|---|---|---|---|---|---|---|
| usual (noise at t = 1) | 88.67 | 48.73 | 6.52 | 16.61 | 13.60 | 14.07 |
| truth noised to $\sqrt{s}$ = 0.5 | 85.97 | 46.68 | 6.38 | 15.89 | 12.77 | 13.92 |
| truth noised to $\sqrt{s}$ = 0.1 | 68.15 | 38.06 | 5.27 | 11.64 | 8.94 | 10.81 |

- The error falls until the end of the pass: there is no drift at small noise.
- A start at the truth noised to 0.5 ends only 0.7° (2.7 mm) better than noise. Between $\sqrt{s}$ = 0.5 and 0.37
  the error rises from 14.5° to 18.3°: the repeats of RePaint forget the start, as they are meant to.
- By group (usual start, one hypothesis): elbows 35.6° and wrists 27.5° are the largest. Both are fixed by
  $\sqrt{s} \approx 0.5$ (37.5° and 27.1° there).

### Motion denoising

| run | MPJPE (mm) | MPVPE (mm) | all joints (deg) | wrists (deg) | neck, head (deg) |
|---|---|---|---|---|---|
| 40 mm, SDS, usual start | 18.67 | 37.83 | 10.98 | 28.3 | 12.8 |
| 40 mm, SDS, from the truth | 18.35 | 37.20 | 10.48 | 27.0 | 12.3 |
| 40 mm, no prior | 23.43 | 49.29 | 22.13 | 54.8 | 22.5 |
| 100 mm, SDS, usual start | 30.86 | 51.35 | 12.90 | 28.3 | 13.7 |
| 100 mm, SDS, from the truth | 30.67 | 50.93 | 12.65 | 27.7 | 13.5 |
| 100 mm, no prior | 50.54 | 72.63 | 36.24 | 88.1 | 31.5 |

- The result does not depend on the start: from the truth it is 0.3 mm better.
- From the truth, the first of DPoser's three iterations (data weight 100) moves the pose 15° from the truth (it fits
  the noise of the joints). The third (data weight 20, prior weight three times the first's) brings it back to
  10.5°. At 100 mm the same goes to 32.9° and back to 12.65°.
- The prior halves the angle error (22.1° to 11.0° at 40 mm).
- The wrists and the head do not move any of the 22 joints of the data, so SDS sets them at the training mean.
  Replacing them by the Karcher mean of 5000 training poses (`explore/drift/unobserved.py`) gives MPVPE 37.85
  against 37.83 mm at 40 mm, and 51.32 against 51.35 at 100 mm (wrists 26.5° / 30.2° to 27.8° / 29.7°). There is
  nothing to gain there: the gap to PoseD-Flow in MPVPE at 40 mm (37.81 against 37.19 mm,
  `~/data/experiments/seeds_rdw/valid/fact_RDW_s10_valid.md`) has another cause.

### Mesh recovery (synthetic set)

| procedure | start | PA-MPJPE (mm) | one hypothesis (deg) | mean of K (deg) |
|---|---|---|---|---|
| SDS | usual (mean pose, 19.3° from the truth) | 56.41 | 17.97 | - |
| SDS | truth | 41.53 | 14.03 | - |
| D-Flow | usual | 43.56 | 12.90 | - |
| D-Flow | truth (latent of the truth) | 31.09 | 9.19 | - |
| anneal, K = 8 | usual (noise at t = 1) | 55.76 (mean of the particles) | 17.18 | 13.77 |
| anneal, K = 8 | truth noised to $\sqrt{s}$ = 0.5 | 42.13 | 13.87 | 10.77 |
| anneal, K = 8 | truth noised to $\sqrt{s}$ = 0.1 | 22.83 | 5.87 | 4.12 |

For reference, the stored rows on the same images (PA-MPJPE, mm): no prior 69.82, DPoser 53.18, SDS tuned on this set
42.68, PoseD-Flow 41.31.

- **SDS.**
  - From the usual start it ends 1.3° better than its start, and the hips and knees end worse than they started
    (18.6° to 20.4°, 25.4° to 27.0°).
  - From the truth it moves 14° away, most of it in the first 100 steps, where the prior weight is $50^2$ (knees
    27°, elbows 29° at step 100).
  - With nearly clean keypoints, the balance of data and SDS at $\sqrt{s}$ = 0.02-0.04 lies far from the truth.
- **D-Flow.** From its latent of the truth it drifts slowly, to 9.2°.
- **Anneal.**
  - From $\sqrt{s}$ = 0.1 at the truth it does not drift: the particles stay between 5.5° and 5.9°.
  - From noise the error of a particle is lowest at $\sqrt{s}$ = 0.39 (15.1°; mean of K 13.1°). By the end it grows
    by 2.0° for a particle and 0.7° for the mean, because the particles spread apart (spread 15.3°).
  - From the truth at 0.5 the mean of K ends at 10.8°, from noise at 13.8°: the 3° are lost in the search above 0.5.

### 3DPW

The same check of the prior at the 330 3DPW ground-truth poses (`explore/hmr/gt_3dpw.py`). As a check of the
extraction, the PA-MPJPE of these poses in SMPL-X against 3DPW's SMPL joints has a median of 26.6 mm and a maximum
of 33.8 mm: a systematic difference of the skeletons, with no wrong rotations.

- log p of the 3DPW poses is 94.1 nats, against 135.9 for 2000 held-out AMASS poses.
- The fits on the 66 images of the annealed fitting are more plausible than the truth: SDS 125.2, D-Flow 182.9, the
  chosen anneal particle 134.4 nats. They are above the truth on 92%, 100% and 100% of the images.
- The cosine between the expected denoising step at the fits and the direction to the truth is highest at
  $\sqrt{s}$ = 0.2-0.5: 0.46-0.48 at the SDS fits and 0.53-0.55 at the anneal's. At 0.02 it is 0.24 and 0.33. At
  the D-Flow fits it is low (0.03 at 0.02, 0.26-0.28 at 0.2-0.5).

These poses are also unlike AMASS. Fixes found on 3DPW would mix the score's weakness with this shift, so the
diagnostics moved to held-out AMASS.

## Conclusions

- The common weakness of the four tests is on the model side. The score is least reliable on unseen poses at
  $\sqrt{s}$ = 0.05-0.2, and SDS, the procedure of DPoser that we use in denoising and HMR, works in and below this
  band with a large weight. In HMR, with clean keypoints, it pulls the truth 14° away.
- A posterior sampler behaves well at small noise: inpainting in completion, the anneal in HMR. For the tests with
  one answer (HMR, denoising), its answer should be the Karcher mean of the particles, not one particle.
- The anneal's remaining loss to D-Flow in HMR is in its search above $\sqrt{s}$ = 0.5. Given a start near the truth
  there, it beats D-Flow (10.8° against 12.9°). Next: SMC in that phase (more particles at high noise, resampled by
  the likelihood of the keypoints). The aim is to reach the 10.8° of the start at the truth without the truth. This
  is to be discussed before it is run.
- Denoising has no visible lever in the start or in the unobserved joints. The only sign is the first iteration
  fitting the noise, which the third undoes.
- Completion shows no drift. Its error is set by the band $\sqrt{s} \gtrsim 0.2$, where the hidden joints are chosen,
  and by the trade between the mean and APD.
- For the model: the held-out gap at $\sqrt{s}$ = 0.05-0.2 is where a noise expert, or a regularization of the score,
  should aim. It goes to the noise-expert line.

## What it does not show

- One model (fact_RDW seed 10) and one seed per run. One setting per procedure, not tuned here: the HMR SDS is the
  untuned row; its tuned setting gives 42.68 mm.
- The synthetic HMR keypoints are nearly clean (5 px), so the drift of SDS against the data is measured with clean
  data. On 3DPW and EHF the balance differs.
- The errors are angles of local rotations, not the metrics of the tests (those are given beside them). A group
  averages its joints.
- Completion uses 250 of the 1000 validation poses. The mean of K is no answer of the completion test, which scores
  every hypothesis and their APD.
- D-Flow was not run in completion or denoising, and DPoser and PoseD-Flow were not diagnosed at all. So it is not
  shown where their leads come from: in completion, DPoser's own optimization (test band mean 86.85 mm against 88.40
  for `fact_RDW` inpainting, sections 15 and 21 of the completion report); in MPVPE at 40 mm, PoseD-Flow.
- "From the truth" starts are not the same for all procedures: the anneal and inpainting start at the noised truth,
  SDS and denoising at the truth itself, D-Flow at the inverted latent.

## Where things are

- **Runs**: `~/data/experiments/drift/*.pt`, 16 files (on the Mac and on workstation2), with the log
  `run_all.log`.
  - Each file holds the recorded estimates `poses` [T, M, 19, 3] (axis-angle), `final`, `truth`, `mask`, the noise
    levels and the metrics. The format is in `explore/drift/common.py`.
- **Tables**, in `~/data/experiments/drift/`:
  - `summary.txt` (`python explore/drift/common.py ~/data/experiments/drift --rows 11`);
  - `prior.txt` (`explore/drift/prior.py`);
  - `unobserved.txt` (`explore/drift/unobserved.py`);
  - `prior3dpw.txt` (`explore/drift/hmr.py prior3dpw`).
- **Scripts**: `explore/drift/`
  - `prior.py`, `completion.py`, `denoising.py`, `hmr.py`, `unobserved.py`;
  - `common.py`: the summary;
  - `run_all.sh`: the 16 runs.

  The 3DPW ground truth comes from `explore/hmr/gt_3dpw.py` and is in `~/data/hmr_valid/3dpw_valid_330_gt.pt`.
  From the root: `PYTHONPATH=src python explore/drift/<script>.py`.
