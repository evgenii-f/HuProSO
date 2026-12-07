# A second network for small noise: one expert, then a cascade of three, and a validation that disagrees with the test

## Summary

- **One expert below t 0.03** (fine-tuned from `fact_RDW` s10, used only at small noise) improves inpainting on
  validation by 1.51 mm at t91r5 and 0.63 mm at t14. On validation this is a move along s10's own front: at equal APD
  it is 0.66 mm worse than s10 with other settings. By the rule written before the test the line stopped there. The
  test, run once for the report, showed −3.65 mm (t91r5) and −4.68 mm (t14) against s10.
- **The band causes the gain, not the extra fine-tuning.** A control fine-tuned the same way on all t gains −0.47 mm
  on validation (one third of the expert's gain) and −1.03 mm on the test (against −3.65).
- **A cascade of three experts** on half-decade bands below t 0.06 (E1, E2, E3) failed its validation rule: +0.93 mm
  against one expert. On the user's decision it was run on the test outside the rule. There it is 2.0 mm (t91r5) and
  2.6 mm (t14) better than one expert. At t14 it reaches 74.41 / 41.89 / 5.46 (mean / best of 10 / APD), 7.3 mm
  below s10 and 5.2 mm below the best mean of the main table (PoseD-Flow, 79.65 at APD 4.61).
- **Validation and test disagree in sign at t14.** Validation at t14, run after the test: the cascade is 1.84 mm
  *worse* than s10 and 2.47 mm worse than one expert. The cascade is a test finding seen after the fact, not a chosen
  model, and it does not enter the main table.
- **A front-gap metric S** (the gain beyond s10's own validation front at the same APD) ranks the seven t91r5 rows
  like the test (Kendall τ 0.71 with the test best of 10, against 0.14 for the raw mean), but it does not agree with
  the test at t14.
- **Generation and denoising do not change.** Test generation of the cascade: FID .0121, W 16.33°, recall 11.51°,
  precision 12.49° (s10: .0121, 16.34, 11.57, 12.47). The test log-likelihood of real poses rises by 2.2 nats.
  Denoising at 40 mm with one expert: equal.

## Setup

- **Base.** `fact_RDW` β 0, seed 10 (`factorial/rsgm_posedflow_fact_RDW_s10/run_0001`), TimeResNet 1024×2, 4.4M
  parameters, trained on c10 (every 10th frame).
- **Composite.** One network per diffusion time t, never mixed: an expert below its edge, the base above. The noise
  process is the base's, so every sampler, the likelihood and every protocol run unchanged. Code:
  `src/hp/models/band.py` (`rsgm_band` for one expert, `rsgm_multiband` for several, with an optional blend in log t);
  a composite folder is made by `scripts/make_band_model.py`.
- **Experts.** Fine-tuned from s10: 10k steps, lr 5e-4, seed 10, the same network and recipe, t drawn only in the
  expert's range (`loss_t_min`, `loss_t_max`; configs in `scripts/train_rsgm_posedflow.py`). About 1 minute each.

  | expert | trained on t | used on t |
  |---|---|---|
  | one expert (`expert_ft`) | [0.002, 0.15] | below 0.03 |
  | control (`ft_full`) | [0.002, 1] | below 0.03 |
  | E1 | [0.002, 0.009] | below 0.006 |
  | E2 | [0.004, 0.03] | [0.006, 0.02) |
  | E3 | [0.013, 0.09] | [0.02, 0.06) |
  | E4 | [0.04, 0.3] | [0.06, 0.2) |
  | P (dropout 0.3) | [0.002, 0.15] | below 0.03 |

  Composites: 1 = E1, E2; 2 = E1, E2, E3 (the cascade, `kx123`); 3 = as 2 with a blend over [e/1.5, e·1.5] at each
  edge; 4 = E1 to E4; 5 = P.
- **Completion.** Inpainting with s10's settings, not re-tuned: t91r5 (400 EDM steps, resample 5, guidance 0.0333)
  and t14 (resample 15, guidance 0.0599). K = 10 hypotheses, four occlusions (left leg, legs, arms, trunk), MPVPE in
  mm averaged over the occlusions, APD in cm. Validation: the first 1000 validation poses (HumanEva, HDM05, SFU, MoSh).
  Test: 5000 poses (Transitions, SSM). Command: `scripts/evaluate.py completion --like "RDW b0
  factorial/rsgm_posedflow_fact_RDW_s10, rsgm_inpaint_mean_apd_rdw_b0_wide t14" --together --batch 250`, with
  `--set resample=5 guidance=0.0333…` for t91r5. Every
  comparison is paired: the same poses and the same noise draws for every row. Intervals are 95% bootstrap over poses.
- **Rules.** Each phase had its rule written before its runs ([plan](../noise_expert_plan.md)). Which test runs
  were inside a rule and which outside is said at each table.
- **Machines.** workstation1 and workstation2 (one GPU each), generation on validation on the Mac.

## Results

### 1. One expert (2026-12-02 to 12-03)

Stage 1 on validation (500 poses, t91) compared three ways to train the expert; all 9 composites (3 experts × t_s
0.03, 0.05, 0.1) beat s10, the fine-tuned one at t_s 0.03 most. A base-quality network swapped in below t_s (seed
11) gives +0.22 mm, so the gain is not an artefact of swapping. Details in the [plan](../noise_expert_plan.md).

Validation (1000 poses) and test (5000 poses), paired against s10:

| point | split | s10 | one expert | Δ mean | Δ best of 10 |
|---|---|---|---|---|---|
| t91r5 | validation | 88.33 / 48.57 / 6.43 | 86.82 / 47.83 / 6.26 | −1.51 [−1.78, −1.23] | −0.75 |
| t14 | validation | 82.39 / 48.61 / 5.37 | 81.76 / 48.60 / 5.31 | −0.63 [−1.12, −0.14] | −0.01 |
| t91r5 | test | 87.76 / 47.60 / 6.54 | 84.10 / 45.67 / 6.27 | −3.65 [−3.76, −3.54] | −1.93 |
| t14 | test | 81.70 / 47.89 / 5.50 | 77.01 / 45.04 / 5.24 | −4.68 [−4.87, −4.50] | −2.85 |

The rule passed on validation, but the gain was read as a move along s10's front (s10 trial 9 reaches 86.16 / 47.64
/ 6.25), so the line stopped and the test was run once for the report. The test gain is 2.4-7.4 times the
validation gain.

### 2. Step 0: the band or the steps, and a proxy for the test (2026-12-06)

- **Control `ft_full`** (the same fine-tuning on all t, used below 0.03): validation t91r5 87.86 / 48.25 /
  6.40, −0.47 mm against s10 (one expert −1.51); t14 −0.16 (−0.63). Test t91r5 86.73 / 47.02 / 6.47, −1.03 mm (one
  expert −3.65). The band, not the steps, causes most of the gain.
- **Distance to the training poses is not a proxy.** On the test the gain grows little with the distance of the
  hidden part to its nearest c10 pose: the farthest quarter gains 1.2 times the average. By the rule the proxy was
  dropped (`explore/noise_expert/gain_vs_distance.py`).
- **The loss on a log grid of t** (`explore/noise_expert/loss_by_log_t.py`): s10's gap between validation and
  training poses peaks at t 0.016-0.04. The expert fits the training poses more closely than s10 and the validation
  poses slightly worse, so the gain is not regularization.

### 3. k experts on log-spaced bands (2026-12-06 to 12-07)

Validation (1000 poses, t91r5), the rule's metric is the mean on the far quarter of the validation (by distance of
the hidden part); a composite had to beat one expert there by more than 1 mm. Test (5000 poses, t91r5), run on the
user's decision outside the rule, as an investigation of the valid/test disagreement:

| row | validation | val. − one expert | test | test − one expert |
|---|---|---|---|---|
| s10 | 88.33 / 48.57 / 6.43 | +1.51 [+1.23, +1.78] | 87.76 / 47.60 / 6.54 | +3.65 [+3.54, +3.76] |
| one expert | 86.82 / 47.83 / 6.26 | 0 | 84.10 / 45.67 / 6.27 | 0 |
| control `ft_full` | 87.86 / 48.25 / 6.40 | +1.04 | 86.73 / 47.02 / 6.47 | +2.63 [+2.54, +2.71] |
| 1. E1, E2 | 87.82 / 48.05 / 6.39 | +1.00 [+0.73, +1.28] | 83.11 / 44.10 / 6.37 | −1.00 [−1.13, −0.88] |
| **2. E1, E2, E3** | 87.75 / 48.11 / 6.40 | +0.93 [+0.61, +1.25] | **82.06 / 43.63 / 6.33** | **−2.04 [−2.18, −1.91]** |
| 3. as 2, blended | 87.67 / 48.07 / 6.40 | +0.85 [+0.54, +1.16] | 82.09 / 43.66 / 6.33 | −2.01 [−2.15, −1.88] |
| 4. E1 to E4 | 87.94 / 48.09 / 6.44 | +1.12 [+0.78, +1.44] | 82.15 / 43.59 / 6.38 | −1.95 [−2.10, −1.82] |
| 5. P (dropout 0.3) | 88.60 / 48.63 / 6.47 | +1.78 [+1.49, +2.08] | 87.16 / 47.18 / 6.51 | +3.06 [+2.95, +3.16] |

None passed the validation rule (far quarter: composites 2-4 within 0.6 mm of one expert), so the k experts were
closed as negative on validation. On the test the order is reversed: every cascade with E3 beats one expert by
about 2 mm in mean and best of 10, at a higher APD. E3 (t 0.02-0.06) adds 1.0 mm over E1 + E2; E4 and the blend add
nothing; dropout removes most of the gain.

The cascade at t14 (test run on the user's decision; validation run afterwards to fill the cell):

| split | s10 | one expert | cascade | cascade − s10 | cascade − one expert |
|---|---|---|---|---|---|
| validation (1000) | 82.39 / 48.61 / 5.37 | 81.76 / 48.60 / 5.31 | 84.23 / 49.17 / 5.72 | +1.84 [+1.05, +2.65] | +2.47 [+1.89, +3.06] |
| test (5000) | 81.70 / 47.89 / 5.50 | 77.01 / 45.04 / 5.24 | **74.41 / 41.89 / 5.46** | −7.28 [−7.61, −6.96] | −2.60 [−2.85, −2.36] |

Per occlusion at t14, mean MPVPE in mm:

| split | row | left leg | legs | arms | trunk |
|---|---|---|---|---|---|
| validation | s10 | 80.53 | 100.95 | 104.00 | 44.08 |
| validation | cascade | 83.85 | 103.29 | 105.37 | 44.42 |
| test | s10 | 80.09 | 100.50 | 103.90 | 42.29 |
| test | one expert | 73.48 | 93.62 | 101.62 | 39.33 |
| test | cascade | 68.98 | 89.06 | 101.42 | 38.20 |

The test gain sits on the legs (−11.1 and −11.4 mm); on validation the legs lose most (+3.3 and +2.3 mm). On
validation the cascade also raises APD by 0.35 cm; on the test its APD stays at s10's.

Against the main table on the test (5000 poses, K = 10; rows fixed on validation before this line):

| method | mean | best of 10 | APD |
|---|---|---|---|
| cascade, t14 | 74.41 | 41.89 | 5.46 |
| one expert, t14 | 77.01 | 45.04 | 5.24 |
| PoseD-Flow, their checkpoint (D-Flow) | 79.65 | 50.26 | 4.61 |
| RSGM 1536×6 (t2) | 80.86 | 44.41 | 6.30 |
| DPoser, retrained | 81.19 | 47.22 | 5.36 |
| RSGM `fact_RDW` s10 (t34) | 82.48 | 45.84 | 6.07 |

### 4. A validation metric beyond the front (2026-12-07)

S compares a row with s10's own validation front (all trials of the inpainting studies on the same 1000 poses) at
the row's APD, for the mean and for best of 10, and averages the two gaps. Written before it was computed;
`explore/noise_expert/front_gap.py`. Over the seven t91r5 rows, Kendall τ with the test: S 0.52 (mean) and 0.71
(best of 10), the raw validation mean 0.33 and 0.14. S puts the cascades (−0.31 to −0.51 mm) below one expert
(+0.30), as the test does. It stays small (at most 0.5 mm against 3-4 mm on test) and misorders P and one expert. At
t14 it does not agree with the test: the cascade has S +0.63 [−0.14, +1.33]. Details in the plan.

### 5. Generation and denoising

Generation: validation Heun 25 steps, 8601 samples (`--quick`); test the protocol of the main table, 54200 samples,
the own sampler 100 steps, log-likelihood over 15000 test poses. W, recall, precision in deg per joint.

| split | row | FID | FID own | APD | dNN | W | recall | precision | log-lik. |
|---|---|---|---|---|---|---|---|---|---|
| validation | s10 | 0.0327 | 0.0097 | 16.04 | 0.0822 | 15.24 | 11.98 | 12.99 | – |
| validation | one expert | 0.0326 | 0.0089 | 15.76 | 0.0810 | 15.22 | 11.94 | 12.73 | – |
| validation | cascade | 0.0326 | 0.0089 | 15.76 | 0.0803 | 15.21 | 11.91 | 12.73 | – |
| test | s10 | 0.0121 | 0.0086 | 14.92 | 0.0734 | 16.34 | 11.57 | 12.47 | 144.53 |
| test | cascade | 0.0121 | 0.0087 | 14.94 | 0.0720 | 16.33 | 11.51 | 12.49 | 146.75 |

The samples stay the base's. On validation both composites move slightly towards the training poses (FID own −8%,
APD −1.7%); on the test they do not. The test log-likelihood rises by 2.2 nats (one run, no interval).

Denoising on the test at 40 mm (SDS, the "ours" settings, t 0.0595 to 0.0230): one expert 17.72 / 31.16 against s10
17.72 / 31.23. At 100 mm the SDS never reaches t < 0.03, so the composite equals s10 by construction.

## Conclusions

- A second network for small noise changes completion a lot on the test and little on validation. Fine-tuning
  the base on narrower bands of small t helps more on the test (cascade of three below 0.06), and the band, not the
  extra training, is the cause.
- Validation does not see this, and at t14 it says the opposite. Validation and test are different pose sets
  (different datasets that barely overlap in pose space); the same sampler setting behaves differently on them. The raw
  validation mean would not have chosen the cascade at either point.
- **Decision.** The cascade does not enter the main table as a chosen model; it is reported as a test finding. The
  generation and denoising rows do not change.
- **Next, if the line continues:** a validation that ranks this line like the test (S is a partial answer, right at
  t91r5, wrong at t14), and seeds s11 and s12 of the cascade.

## Related work

A literature review of noise-level experts is on `dev` (`docs/research/reports/Noise level experts for pose
priors.md`, not committed yet). In short: experts per band of noise are known in image and video diffusion (eDiff-I,
Decouple-Then-Merge, the SDXL refiner, Wan 2.2); no published pose prior uses them (the closest, B2A-HDM, splits the
range of a text-to-motion model in equal halves); no work evaluates such experts on an inverse problem such as
completion.

## What it does not show

- **Seen after the fact.** All cascade test rows were run outside a rule, with the test order known for the one-expert
  row. Seven rows and a known test order make the Kendall check of S mild data snooping.
- **One seed** of the base and of every expert.
- **Settings of s10.** The inpainting points t91r5 and t14 were tuned for s10 and not re-tuned for any composite; the
  cascade changes APD differently on the two splits, so a point comparison mixes gain and diversity.
- **No mechanism.** Why the test gains and validation does not is not explained: not distance to the training poses
  (step 0a), not regularization (the expert fits the training poses more closely).
- **One expert on the test generation** was not run (its composite was not on workstation1).
- **Memorization is not ruled out.** The expert fits the training poses more closely and the validation poses
  slightly worse (section 2). The review above notes that this is the known signature of memorization at low noise
  (Bonnaire et al., NeurIPS 2025). Whether completions copy training poses was not checked.

## Where things are

- Plan with every rule and the full numbers: [docs/noise_expert_plan.md](../noise_expert_plan.md).
- Experts and composites: `~/data/experiments/noise_expert/` (runs of the experts, composites in `band/`, e.g.
  `band/expert_ft_t0.03`, `band/kx123`); logs there (`control_ft_full.log`, `kx_stage.log`, `kx_test_*.log`,
  `kx_valid_t14.log`, `generation_{valid,test}_kx.log`, `denoising_test.log`).
- Completion caches: `~/data/experiments/completion/cache/<row>_T_<point>` (test) and `cache/valid/<row>_S1_<point>`
  (validation), rows `s10`, `ft_t0.03`, `ftfull_t0.03` (test only on the Mac), `kx12`, `kx123`, `kx123b`, `kx1234`,
  `kxp`.
- Scripts: `explore/noise_expert/{gain_vs_distance,loss_by_log_t,band_loss,front_gap}.py`.
- Slides: `docs/slides/noise_cascade_slides.py` and `noise_cascade_figs.py` in the main checkout on `dev` (three
  slides: completion, fronts and per occlusion, generation).
