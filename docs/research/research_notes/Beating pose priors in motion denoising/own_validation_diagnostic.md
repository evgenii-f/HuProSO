# Own diagnostic: where the error of tuned RSGM denoising comes from (validation only)

Measured on 2026-12-08 on the Mac, from the cached unfiltered predictions of the best trials of the Optuna studies
`rsgm_rdw_weights_40mm` and `rsgm_rdw_weights_100mm` (model fact_RDW s10, DPoser-style SDS optimization, tuned loss
weights; `~/data/experiments/denoising/smooth_edge/rsgm_rdw_weights_{40,100}mm.pt`). VALIDATION chunks only: 200
60-frame chunks at 30 fps from HDM05 (172), SFU (17) and MoSh (11), `sequences("valid", n_valid=200)`. Noise σ is per
coordinate on the 22 joints. Nothing in this file used the test set. Scripts (worktree
`../HuProSO-denoise`, branch experimental/denoise-weights, not committed yet):
`explore/evaluation/denoising_weights/error_sources.py` (output `~/data/experiments/denoising/error_sources/`),
`explore/evaluation/denoising_weights/seed_spread.py` (output `~/data/experiments/denoising/seed_spread/`).
Test numbers for orientation (190 HumanEva chunks): RSGM tuned 15.34 / 26.09 mm MPJPE and 27.41 / 38.61 mm MPVPE at
40 / 100 mm; DPoser tuned 15.32 / 26.79 MPJPE.

Facts of the setup that matter below: the pelvis, hips and spine1 positions are fixed by the skeleton (no global
rotation or translation is estimated), so they have zero error for every method. The rotations of the head and both
wrists move none of the 22 observed joints (they are leaves of the 22-joint skeleton); the toes are set to rest in the
MPVPE metric. The optimization starts from the SMPL mean pose plus small noise.

## 1. Base numbers (validation, 200 chunks)

| row | 40 mm MPJPE | 40 mm MPVPE | 100 mm MPJPE | 100 mm MPVPE |
|---|---|---|---|---|
| input (noisy joints) | 60.90 | - | 152.25 | - |
| optimization output, no filter | 25.20 | 37.19 | 35.62 | 52.03 |
| + Gaussian filter σ 2 frames, ±3 (the tuned pipeline) | 15.49 | 31.19 | 27.67 | 48.17 |
| the same filter applied to the ground truth (its bias alone) | 5.00 | 5.95 | 5.00 | 5.95 |
| noisy joints alone, best Gaussian filter (no body model, no prior; pelvis known) | 24.94 | - | 49.23 | - |
| noisy joints alone, best Whittaker smoother of order 1 / 2 / 3 | 26.07 / 24.81 / 25.29 | - | 49.64 / 50.68 / 52.45 | - |

- The filter does most of the temporal denoising: 25.2 → 15.5 mm and 35.6 → 27.7 mm.
- The body model + pose prior + optimization is worth about 9.5 mm (40) and 21.5 mm (100) beyond a pure linear
  temporal filter of the joints (a filter on joints alone does not know bone lengths or fixed joints, so part of
  this is the skeleton, not the prior).
- On the joints alone, classical smoothers (Gaussian, Whittaker of orders 1–3, i.e. velocity/acceleration/jerk
  penalties) all end within about 1 mm of each other: a better *linear* smoother is not a lever by itself.
- Earlier finding (smooth_edge.py): at 100 mm the filter σ of 2.5–3 is slightly better than 2 (27.54 vs 27.67),
  outside the studies' grid; at 40 mm σ 2 is the optimum.

## 2. No staircasing; the temporal term inside the optimization is weak

Mean joint speed per frame step (mm/frame), first 100 chunks, quantiles 5/25/50/75/95 %:

| | 5 % | 25 % | 50 % | 75 % | 95 % |
|---|---|---|---|---|---|
| ground truth | 1.5 | 5.4 | 9.5 | 14.8 | 27.6 |
| prediction 40 mm, unfiltered | 22.5 | 28.1 | 32.5 | 37.5 | 47.3 |
| prediction 40 mm, filtered | 4.2 | 6.3 | 9.2 | 13.5 | 23.5 |
| prediction 100 mm, unfiltered | 16.2 | 22.8 | 28.7 | 35.6 | 48.4 |

No frame of the unfiltered prediction is still (< 0.5 mm/frame: 0.0 % against 0.7 % in the ground truth): the
unsquared velocity term does not cause staircasing here; the tuned temporal weight is simply low (0.41 at 40 mm, 2.04 at
100 mm) and the optimization output follows the per-frame noise. The tuned pipeline is in effect "per-frame
projection onto the prior-regularized pose set, then a linear filter on axis-angle".

## 3. MPVPE is dominated by head and hand vertices, whose rotations are unobserved

Vertices grouped by the body joint with the largest skinning weight (finger joints counted as the wrist, jaw and eyes
as the head). Share = the group's summed vertex error / all vertices' summed error. Filtered predictions.

| part | vertices | 40 mm MPVPE | 40 mm share | 100 mm MPVPE | 100 mm share |
|---|---|---|---|---|---|
| head + neck (incl. face) | 4906 | 35.10 | 52.7 % | 52.83 | 51.4 % |
| hands (wrists + fingers) | 1558 | 57.61 | 27.5 % | 86.19 | 26.6 % |
| forearms | 458 | 24.45 | 3.4 % | 44.79 | 4.1 % |
| upper arms | 554 | 18.28 | 3.1 % | 31.20 | 3.4 % |
| collars | 234 | 16.10 | 1.2 % | 26.26 | 1.2 % |
| torso (pelvis, spine) | 1387 | 8.77 | 3.7 % | 13.38 | 3.7 % |
| thighs | 471 | 10.40 | 1.5 % | 17.69 | 1.7 % |
| shins | 399 | 19.86 | 2.4 % | 35.57 | 2.8 % |
| feet | 508 | 29.01 | 4.5 % | 51.28 | 5.2 % |

80 % of the vertex error sits on head and hand vertices (6464 of 10475 vertices in SMPL-X).

Oracles on the filtered prediction (MPJPE does not change when only head/wrist rotations are replaced):

| leaf rotations (head, both wrists) set to | 40 mm MPVPE | 100 mm MPVPE |
|---|---|---|
| prediction (as is) | 31.19 | 48.17 |
| the starting mean pose | 32.93 | 48.60 |
| identity | 33.52 | 49.12 |
| ground truth, constant per chunk (chordal mean over the 60 frames; oracle) | 27.52 | 45.40 |
| ground truth per frame (oracle) | 25.24 | 43.87 |
| head only from the ground truth | 27.97 | 45.80 |
| wrists only from the ground truth | 28.46 | 46.24 |

Mean geodesic angle to the ground truth (40 mm): head 13.8° (start 16.9°), left wrist 24.4° (28.5°), right wrist
27.2° (29.7°); the prediction moved 7–13° away from the start. So the SDS prior moves the unobserved rotations only a
little from the mean-pose start: it gains 1.7 mm MPVPE (40 mm) and 0.4 mm (100 mm) over leaving them at the start.
A per-chunk-constant correct estimate would already save 3.7 / 2.8 mm; the full oracle 6.0 / 4.3 mm.

Twist oracle (for every joint with one child among the 22, keep the predicted swing and take the ground truth's twist
about the rest-pose bone): MPVPE 30.40 / 45.99 but MPJPE gets WORSE (17.48 / 28.30), because twist of a joint moves
its grandchildren and mixing it with the predicted child rotations breaks the fit; not a clean measure.

## 4. Per-joint MPJPE and chunk ends

Per joint MPJPE, 40 mm (100 mm): knees 18.0 (32.2), ankles 24 (44), feet 28 (50), spine2/3 9 (12–13), neck 11.8
(20.2), collars 10 (16), head 20.5 (38.1), shoulders 15.7 (25.8), elbows 22 (40), wrists 28 (55). End effectors of
the chains dominate MPJPE.

Per frame position (MPJPE / MPVPE): 40 mm first 23.4 / 41.5, second 18.5 / 35.9, third 15.8 / 32.5, middle (10–49)
15.1 / 30.6, third-last 15.5 / 31.8, second-last 18.0 / 34.9, last 23.1 / 40.6. 100 mm: first 37.9, middle 27.1,
last 37.6. If the first and last three frames were as good as the middle, the chunk MPJPE would drop by 0.39 mm
(40) and 0.59 mm (100): an upper bound of the gain from edge handling.

## 5. Randomness of the optimization (seed spread)

Same settings, different seeds of run() (the SDS noise and the start), 40 mm, first 10 validation chunks, MPS:
seed 0 16.45 / 31.81, seed 1000 16.38 / 31.83 (MPJPE / MPVPE); the two seeds' filtered joints differ by 2.65 mm on
average; the average of the two runs (per-joint projection of the mean rotation matrix, then the filter) gives
16.35 / 31.68, i.e. −0.1 mm. In squared terms a seed-to-seed spread of this size can explain at most ~0.1–0.2 mm of
the 40 mm error, so averaging seeds or iterates is a small lever at 40 mm.

100 mm, first 20 validation chunks, three seeds: 29.44 / 49.23, 29.51 / 49.31, 29.48 / 49.19; the seeds' filtered
joints differ by 3.97 mm on average; the average of 2 seeds 29.41 / 49.17, of 3 seeds 29.38 / 49.11 (−0.06 mm
MPJPE). Conclusion: the optimization's randomness is not a meaningful share of the error at either noise level;
averaging K runs (a posterior-mean step over the SDS noise) or iterate averaging gains ≤ 0.1 mm.

## 6. Validation and test differ

Validation MPVPE (31.2 at 40 mm) is higher than test MPVPE (27.4) at similar MPJPE (15.5 vs 15.3): the head and hand
share may be different on HumanEva. The PoseD-Flow paper's Tab. 3 (and DPoser's) report MPJPE only, so MPVPE gains
do not move the published comparison; they matter for our own MPVPE column.
