# EDM2's training for RSGM: a lower loss, no gain in the cascade, worse experts at small noise

## Summary

- **Question.** Does EDM2's recipe help RSGM? The recipe (Karras et al. 2024) has three parts:
  - a magnitude-preserving network: every row of weights on a sphere, no biases;
  - Adam (0.9, 0.99) with an inverse square root decay of the lr;
  - post-hoc EMA.

  Since 2026-12-20 the model to beat is the expert cascade kx123, not s10. VALIDATION only; no test row was run.
- **Phase 1, one network.** The full recipe at lr 3e-2 with post-hoc EMA σ_rel 0.05 ("E") has a validation denoising
  loss of 5.8321, against 5.8459 for fact_RDW with post-hoc EMA. That is 0.24% lower.
- **Phase 2, E above t 0.06 (Ebase).** E replaces s10 as the base of the cascade and keeps the cascade's experts. It
  changes nothing: S is −0.03 to −0.07 mm in both seeds and both settings, and every interval contains 0.
- **Phase 2, experts fine-tuned from E (Ecasc).** Three experts fine-tuned from E at half of E's final lr. The result
  is worse than the control by S +1.26 to +1.43 mm in both seeds and both settings. Mean and best of 10 are both
  worse, with intervals above 0.
- **Phase 3, the same experts at a tenth of that lr (Ecasc_lo).** The experts no longer get worse on their own bands
  during fine-tuning, but completion gets worse:
  - S +1.30 / +1.42 mm at t14;
  - S +2.49 / +2.53 mm at t91r5, in all four occlusions.

  The closer the experts stay to E, the worse the cascade.
- **Denoising** at s10's tuned settings is level, within ±0.07 mm. Those settings use only the third expert.
- **Decision.** The rule is met by no variant. E is not used, and kx123 stays the cascade. The line is closed by the
  user's choice after these results.

## Setup

- **Data.** PoseD-Flow's c10 split (1,861,105 training poses), 30k steps × batch 4096.
- **Validation.**
  - The denoising loss is computed on PoseD-Flow's validation poses with common random numbers
    (`scripts/reconstruct_phema.py --valid`).
  - Completion is measured on V4: 1000 poses, K = 10, inpainting at the settings t14 and t91r5. Units: MPVPE in mm,
    APD in cm.
  - Denoising uses 200 validation chunks at 40 and 100 mm noise, with the tuned settings of s10
    (`rsgm_rdw_weights_{40,100}mm`) and filter σ 2.
- **Network.** fact_RDW (timeres 1024 × 2, dropout 0.1, 4.43M parameters) with `net_mp=true`.
  - Optimizer: Adam (0.9, 0.99), no weight decay, no clipping.
  - Schedule: isqrt, ref 2000 steps, warmup 150.
  - Post-hoc EMA snapshots every 1000 steps (`scripts/train_rsgm_posedflow.py`, configs `edm2_RDW_lr*`).
- **Choice of E, written before the runs.** The lr is the run whose best reconstructed EMA has the lowest validation
  loss, and σ_rel is the best one in that run.
- **Controls of phase 2 and 3.** Each candidate is compared with the control of its pair:
  - seed 10: kx123 (s10 above t 0.06; experts on the bands (0.002, 0.009), (0.004, 0.03), (0.013, 0.09); edges
    0.006 / 0.02 / 0.06);
  - seed 11: g3_1024x2_d01_s11, the same recipe with experts of seed 11 on `log_bands(3)` (edges 0.0062 / 0.019 /
    0.06).
- **Candidates.**
  - **Ebase.** The control with its base replaced by E (`make_band_model.make_with_base`).
  - **Ecasc.** E with three experts fine-tuned from E, on the control's bands and edges (configs `edm2_E3e-2_*`).
    - 10k steps with EDM2's optimizer and schedule.
    - The lr starts at half of E's final lr, 3.87e-3. kx123's experts started at half of fact_RDW's final lr.
  - **Ecasc_lo.** The same at a tenth of that lr, 3.87e-4 (configs `edm2_E3e-2lo_*`).
- **S.** The change beyond s10's V4 front at the same APD: the mean of its mean and best-of-10 parts, new minus
  control. Lower is better.
- **Rule, written before the runs (the milder one, the user's choice).**
  - A candidate is adopted if, in both pairs, S is lower by more than 0.5 mm at t14 and not higher by more than
    0.25 mm at t91r5.
  - Ecasc is also adopted if denoising is better by more than 0.3 mm MPJPE or 0.5 mm MPVPE at one noise level in both
    pairs.
  - The user decides after looking at every protocol, since V4 resolves cascades only to about 1 mm.
- **Machines.** Phase 1 ran on workstation2 (about 14 min per run). Phase 2 ran on workstation1, phase 3 on
  workstation2.

## Results

### Phase 1: training and choice (validation denoising loss, seed 10)

| run | raw weights | own EMA | best post-hoc EMA | its σ_rel |
|---|---|---|---|---|
| fact_RDW_phema | 5.9424 | 5.8475 | 5.8459 | 0.060 |
| edm2_RDW_lr3e-3 | 6.2224 | 6.2162 | 6.2126 | 0.020 |
| edm2_RDW_lr1e-2 | 5.9940 | 5.9613 | 5.9616 | 0.030 |
| **edm2_RDW_lr3e-2** | 5.8986 | 5.8330 | **5.8321** | 0.050 |
| edm2_RDW_lr1e-1 | 5.9802 | 5.8556 | 5.8554 | 0.040 |

The loss is lowest at lr 3e-2; lr 1e-1 was added because 3e-2 was the edge of the first grid. Post-hoc EMA alone
gains almost nothing over the run's own EMA (5.8459 against 5.8475).

### Phase 2 and 3: completion on V4 (validation, 1000 poses, K = 10)

New minus control, with 95% intervals:

| variant | pair | setting | new: mean / best / APD | Δ mean [95%] | Δ best of 10 [95%] | Δ APD | S |
|---|---|---|---|---|---|---|---|
| Ebase | s10 | t14 | 82.02 / 46.67 / 5.68 | +0.07 [−0.09, +0.22] | −0.13 [−0.32, +0.06] | +0.02 | −0.03 |
| Ebase | s10 | t91r5 | 86.77 / 47.26 / 6.28 | −0.06 [−0.19, +0.07] | −0.08 [−0.31, +0.14] | +0.01 | −0.07 |
| Ebase | s11 | t14 | 81.70 / 46.77 / 5.64 | +0.01 [−0.14, +0.17] | −0.14 [−0.33, +0.05] | +0.01 | −0.07 |
| Ebase | s11 | t91r5 | 86.66 / 47.35 / 6.27 | −0.06 [−0.20, +0.07] | −0.08 [−0.31, +0.14] | +0.01 | −0.07 |
| Ecasc | s10 | t14 | 83.50 / 47.91 / 5.65 | +1.54 [+0.86, +2.22] | +1.11 [+0.49, +1.72] | −0.01 | +1.33 |
| Ecasc | s10 | t91r5 | 88.30 / 48.40 / 6.31 | +1.47 [+1.02, +1.94] | +1.06 [+0.60, +1.55] | +0.04 | +1.26 |
| Ecasc | s11 | t14 | 83.52 / 47.93 / 5.65 | +1.83 [+1.15, +2.52] | +1.02 [+0.42, +1.64] | +0.03 | +1.43 |
| Ecasc | s11 | t91r5 | 88.28 / 48.42 / 6.31 | +1.56 [+1.15, +2.02] | +0.99 [+0.49, +1.49] | +0.05 | +1.28 |
| Ecasc_lo | s10 | t14 | 83.65 / 47.70 / 5.67 | +1.70 [+0.86, +2.50] | +0.90 [+0.23, +1.60] | +0.01 | +1.30 |
| Ecasc_lo | s10 | t91r5 | 89.80 / 49.35 / 6.44 | +2.97 [+2.50, +3.45] | +2.01 [+1.50, +2.54] | +0.16 | +2.49 |
| Ecasc_lo | s11 | t14 | 83.70 / 47.75 / 5.67 | +2.01 [+1.22, +2.81] | +0.84 [+0.20, +1.52] | +0.04 | +1.42 |
| Ecasc_lo | s11 | t91r5 | 89.83 / 49.38 / 6.43 | +3.10 [+2.62, +3.59] | +1.95 [+1.43, +2.50] | +0.18 | +2.53 |

Ebase is level with its control. Both cascades built on E lose in every row, and the two seeds agree within 0.15 mm
in S.

Per occlusion, new minus control, mean / best of 10 (mm):

| variant, pair, setting | left_leg | legs | arms | trunk |
|---|---|---|---|---|
| Ecasc s10 t14 | +0.40 / +1.05 | +2.77 / +2.66 | +2.20 / −0.39 | +0.82 / +1.10 |
| Ecasc s11 t14 | +0.40 / +0.50 | +2.68 / +2.16 | +3.07 / +0.15 | +1.18 / +1.28 |
| Ecasc s10 t91r5 | +0.86 / +0.67 | +1.94 / +2.01 | +1.82 / +0.77 | +1.25 / +0.78 |
| Ecasc s11 t91r5 | +0.88 / +0.51 | +1.72 / +1.74 | +2.15 / +0.76 | +1.48 / +0.95 |
| Ecasc_lo s10 t14 | +1.20 / +0.90 | +1.81 / +2.22 | +2.88 / −0.49 | +0.91 / +0.96 |
| Ecasc_lo s11 t14 | +1.10 / +0.31 | +1.92 / +1.85 | +3.73 / +0.02 | +1.28 / +1.16 |
| Ecasc_lo s10 t91r5 | +3.90 / +2.29 | +2.96 / +2.82 | +2.88 / +1.70 | +2.13 / +1.22 |
| Ecasc_lo s11 t91r5 | +3.87 / +2.02 | +2.95 / +2.68 | +3.19 / +1.68 | +2.40 / +1.41 |

The mean is worse in every occlusion. Legs and arms lose most at t14; at t91r5 Ecasc_lo loses 2-4 mm everywhere.

### The experts: validation loss on their own band during fine-tuning

| experts | lr | 1k → 10k steps, e1 / e2 / e3 |
|---|---|---|
| Ecasc, s10 | 3.87e-3 | +0.97% / +0.84% / +0.49% (e1 54.39 → 54.92) |
| Ecasc, s11 | 3.87e-3 | +0.93% / +0.85% / +0.46% |
| Ecasc_lo, s10 | 3.87e-4 | −0.36% / −0.37% / −0.07% (e1 54.54 → 54.34) |
| Ecasc_lo, s11 | 3.87e-4 | −0.35% / −0.37% / −0.09% |

At the higher lr every expert got worse on its own band while its training loss fell (e1 s10: 50.6 → 48.0).

For comparison, the classic fine-tune `expert_ft` from s10 also rose, by +0.3% (25.62 → 25.70). At a tenth of the lr
the experts improved, and they ended lower than at the higher lr.

### Denoising (validation, 200 chunks, the tuned settings of s10)

| pair | noise | Ecasc: MPJPE / MPVPE | control | Δ MPJPE [95%] | Δ MPVPE [95%] |
|---|---|---|---|---|---|
| s10 | 40 mm | 15.48 / 30.95 | 15.46 / 30.98 | +0.01 [−0.01, +0.03] | −0.03 [−0.17, +0.11] |
| s10 | 100 mm | 27.61 / 48.01 | 27.64 / 47.93 | −0.03 [−0.06, +0.01] | +0.07 [−0.05, +0.20] |
| s11 | 40 mm | 15.48 / 30.95 | 15.47 / 31.00 | +0.00 [−0.01, +0.02] | −0.04 [−0.18, +0.09] |
| s11 | 100 mm | 27.60 / 47.99 | 27.63 / 47.92 | −0.02 [−0.06, +0.01] | +0.07 [−0.05, +0.20] |

These settings use t in [0.023, 0.06], where only the third expert answers. Ebase therefore denoises exactly like its
control; this was checked on the Mac with bit-identical outputs. Ecasc_lo was not denoised.

## Conclusions

- **EDM2's recipe lowers the denoising loss of one network by 0.24%. The gain does not reach completion.**
  - Above t 0.06, E is interchangeable with s10.
  - Below t 0.06, every cascade built on E loses 1.3-2.5 mm in S.
- **The loss is at small noise, and it comes from E, not from how the experts are fine-tuned.**
  - With a lower lr the experts fit their bands better and stay closer to E, and the cascade gets worse, at t91r5
    nearly twice as much.
  - A lower loss on the band did not give better completion. The noise-expert line saw the same gap between the
    denoising loss and completion.
- **Negative.** The rule is met by no variant, and kx123 stays.
- **Not tested.** Why the magnitude-preserving network is worse at small t:
  - no biases;
  - the fixed weight norms;
  - the choice of σ_rel, which was made on the loss over all t.

## What it does not show

- **Validation only.** V4 has four datasets, and it orders cascades only to about 1 mm. The losses here are 1.3-2.5 mm
  and agree across two seeds, protocols and occlusions, but no test row was run.
- **One seed of E (10).** The two pairs share E, so the seed check covers the experts and the controls, not E.
- **A cascade of E alone (E as every expert, no fine-tuning) was not measured.** Ecasc_lo is the nearest to it.
- **No J or G of the regularization study.** Generation W and that study's completion protocol were not run.
- **Only EDM2's whole recipe at small t.** Its parts (the network, the optimizer, the post-hoc EMA) were not separated
  there. Phase 1 separates only the post-hoc EMA, which alone gives 0.03%.

## Where things are

- **Scripts.**
  - `explore/evaluation/rsgm_optimizers/edm2.py`: `choose`, `chain --part 0..3`, `summary`. It prints every table
    above.
  - Configs in `scripts/train_rsgm_posedflow.py`: `edm2_RDW_lr*`, `edm2_E3e-2_*`, `edm2_E3e-2lo_*`.
  - `scripts/make_band_model.py`: `make_with_base`.
  - `scripts/reconstruct_phema.py`.
- **Runs.** `~/data/experiments/edm2/`.
  - Phase 1 runs and `phema_*` reconstructions.
  - `E/` with `chosen.json`.
  - `experts/` and `composites/`; the weights are on the servers.
  - Logs: `chain_gpu0.log`, `phase2_part{0,1}.log` (workstation1), `phase3_part{2,3}.log` (workstation2).
- **Completion caches.** `~/data/experiments/completion/cache/valid/edm2_{Ebase_kx123,Ebase_g3s11,Ecasc_s10,Ecasc_s11,Ecasc_lo_s10,Ecasc_lo_s11}_V4_{t14,t91r5}`.
- **Denoising.** `~/data/experiments/denoising/edm2/s{10,11}/models_tuned.json`.
