# Does tuning the network and training of RSGM beat fact_RDW in completion, generation and denoising? (negative)

Line of work: one RSGM that is good at completion, generation and denoising. The base so far is `fact_RDW` at β 0
(residual timeres 1024 x 2, dropout 0.1; [score network report](2026-11-14_score_network_architectures.md), section
13; tested against DPoser and PoseD-Flow in section 19 of the
[completion report](2026-11-13_pose_completion_rsgm_vs_dposer.md)). Validation chooses, the test reports; which numbers
are which is said under every table.

## Summary

- **Search** (validation): Optuna TPE, 52 trials, of which 33 complete, over width, depth, dropout, lr, batch and weight
  decay, at a fixed budget of 123M training poses per trial. Two objectives: inpainting mean at one fixed point and W
  of generation; constraint inpainting APD > 5 cm.
  - The rule chose trial 15 (2048 x 3, dropout 0.05, lr 1.58e-3, batch 2048): 85.21 / 49.16 mm, APD 5.69 cm, W 14.28.
    The reference `fact_RDW` (trial 0) had 86.00 / 47.93 mm, APD 6.20 cm, W 14.54.
  - At equal APD the gain disappears. Across trials the mean rises with APD by 2.93 mm/cm, and trial 15 is 0.69 mm above
    that line; the reference is the lowest of all trials on it and has the best best of 10.
- **Test** of trial 15 (one row, one seed):
  - completion at the fixed point 79.95 / 44.83 mm, APD 5.81 cm (`fact_RDW` s10 at the same point: 84.61 / 46.31 / 6.36);
  - generation better than DPoser in W at 100 steps (16.04 against 16.21 deg);
  - but **motion denoising at 100 mm fails**: MPJPE 43.16 against 28.55 mm for `fact_RDW`.
- **The failure is specific to small-noise SDS** (validation):
  - at DPoser's default settings (t 0.25 to 0.1) trial 15 and the reference are level (35.08 against 35.21 mm);
  - at our tuned settings (t ≈ 0.05, SDS weight 4.38) trial 15 has 46.62 mm against 30.86;
  - it is not a failure at large noise.
- **Variants of trial 15 that fix denoising lose its gains** (validation, one seed each). LayerNorm, or a lower, smooth
  lr (cosine 1e-3), each restore denoising at 100 mm (30.85-31.38 mm), but they cost:
  - inpainting, 2.5-3.7 mm above the reference at equal APD;
  - best of 10, worse by 1.8-3.4 mm;
  - W, now 14.49-14.65.
- **Decision:** `fact_RDW` stays the base model; trial 15 is not adopted.
  - The denoising criterion that rejects it was added after its test; no choice was made on test numbers otherwise.
  - The training search is closed as negative: at this budget no setting of the six parameters beats `fact_RDW` on all
    three uses.

## Setup

- **Data:** AMASS c10 of PoseD-Flow, as `fact_RDW`.
  - Validation: inpainting on 1000 poses, generation on 8601, denoising on 100 sequences.
  - Test: the protocol of section 19 of the completion report (completion 5000 poses, generation 54200, denoising of
    section 19).
- **Model:** RSGM config `rdw`:
  - residual timeres, SiLU, no LayerNorm, net_level t;
  - β_f 7.5, loss_t_min 0.002, std weighting;
  - EMA 0.999, AdamW, step lr ×0.5 at 70%;
  - seed 10.
- **Search** (`scripts/tune_rsgm_joint.py`, study `rsgm_joint_inpaint_w`, plan written before any trial in
  `~/data/experiments/rsgm_joint/PLAN.md`):
  - **Space:** net_width {512, 1024, 1536, 2048}, net_blocks 2-6, dropout {0, 0.05, 0.1, 0.2}, lr 5e-4 to 3e-3
    (log), batch {2048, 4096, 8192}, weight_decay 1e-6 to 1e-3 (log). Networks above 30M parameters are pruned before
    training.
  - **Budget:** 30k × 4096 = 123M poses (60k steps at batch 2048, 15k at 8192); checkpoint every 1000 steps; the
    lowest validation loss is evaluated.
  - **Objectives** (validation, both minimised):
    1. inpainting mean MPVPE (mm) at the fixed point `rsgm_inpaint_mean_apd_rdw_b0 t99` of `fact_RDW` s10, 1000 poses,
       K = 10, mean of four occlusions;
    2. Wasserstein of generation (deg per joint), own sampler, 100 steps, 8601 poses.
  - **Constraint:** inpainting APD > 5.0 cm.
  - **Trials:** trial 0 is the reference `fact_RDW` settings; 10 random trials at the start; 40 complete trials planned.
  - **Choice rule:** feasible Pareto trials with W not above the reference's, the lowest inpainting mean.
  - **Known bias, accepted beforehand:** the mean at one point favours narrower hypotheses.
- **Machines:** workstation2, one RTX 4090, about 30 minutes per trial. The test of trial 15 also ran on workstation2.
  The denoising checks and the follow-up ran on workstation1, the follow-up on a GPU shared with another user.
- **Residual** used below: $\text{mean} - 2.93\,(\text{APD} - 6.2) - 86$ (mm), the inpainting mean taken to the
  reference's APD along the least-squares line over the complete trials. It is a post-hoc correction, not the rule.

## Results

### The search (validation)

52 trials:
- 33 complete;
- 8 pruned above 30M parameters;
- 11 failed. Trials 40-51 hit "database or disk is full" on workstation2, since other users filled its root disk.

![fronts](figures/2026-11-27_rsgm_joint_fronts.png)

The figure has three planes: the two objectives, mean against APD, and best of 10 against APD. Dashed lines are the
Pareto fronts with APD > 5. The star is the reference, the ring the rule's choice.
(`explore/evaluation/rsgm_joint/plot_fronts.py`).

| trial | network | dropout | lr | batch | inpainting mean / best of 10 (mm) | APD (cm) | residual (mm) | W | recall | precision |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 (ref, `fact_RDW`) | 1024 x 2 | 0.1 | 2.0e-3 | 4096 | 86.00 / **47.93** | 6.20 | **0.00** | 14.54 | 11.88 | 11.85 |
| 6 | 2048 x 3 | 0.05 | 1.1e-3 | 2048 | 85.22 / 48.70 | 5.89 | +0.13 | 14.45 | 11.87 | 11.76 |
| **15 (rule)** | 2048 x 3 | 0.05 | 1.6e-3 | 2048 | **85.21** / 49.16 | 5.69 | +0.69 | **14.28** | 11.73 | **11.50** |
| 21 | 2048 x 2 | 0.05 | 1.5e-3 | 2048 | 85.60 / 49.30 | 5.86 | +0.60 | 14.46 | 11.90 | 11.67 |
| 39 | 2048 x 3 | 0.05 | 2.9e-3 | 2048 | 86.39 / 49.03 | 5.98 | +1.02 | 14.57 | 11.89 | 11.93 |

What this shows:
- The rule picks trial 15, but its gain in the mean comes with narrower hypotheses. Across the 33 trials the mean rises
  with APD by 2.93 mm/cm (r = 0.76), and W correlates with inpainting APD (r = 0.89).
- Widths 1024-2048 differ by less than the spread between runs of one architecture at different lr: the five 2048 × 3
  trials have residuals from 0.12 to 1.78 mm.
- Trials with dropout 0 all have residuals of at least 1.15 mm.
- TPE moved to dropout 0 and 0.05 and drew 0.1 only twice, so dropout and width are confounded in the study.

### The test of trial 15 (test, once, one seed)

Leaders from section 19 of the completion report, at their own standard points.

| row | completion mean / best of 10 (mm) | APD (cm) | generation W, own 100 (deg) | precision | denoising 40 / 100 mm (MPJPE, mm) |
|---|---|---|---|---|---|
| trial 15, point t99 | **79.95** / **44.83** | 5.81 | **16.04** | **12.12** | 17.81 / **43.16** |
| `fact_RDW` s10, point t99 | 84.61 / 46.31 | 6.36 | 16.34 | 12.47 | 17.74 / 28.55 |
| DPoser full, own optimization / own 1000 | 81.19 / 47.22 | 5.36 | 16.21 | 12.42 | 17.89 / 29.10 |
| PoseD-Flow, D-Flow t17 / midpoint 100 | 81.40 / 49.13 | 5.10 | 16.82 | 13.08 | 18.62 / 33.77 |

What this shows:
- In completion trial 15 is better than both leaders on all three numbers at this point, which validation did not
  predict (there trial 15 was only 0.8 mm below the reference).
- In generation it is better than DPoser in W and precision.
- At 100 mm denoising it is 14.6 mm worse than `fact_RDW`.
- More test rows of trial 15: own 300 / 1000 steps W 15.86 / 15.77, Heun 16.70.

### Denoising: settings or network? (validation, 100 sequences)

MPJPE / MPVPE in mm, trial 0 as control, one setting per model.

| model | settings | 40 mm | 100 mm |
|---|---|---|---|
| trial 15 | `ours` (SDS of RSGM 512x4; 100 mm: t 0.045-0.052, weight 4.38) | 19.00 / 38.09 | **46.62 / 68.53** |
| trial 0 | `ours` | 18.65 / 37.84 | 30.86 / 51.26 |
| trial 15 | DPoser default (3 iterations; 100 mm: t 0.25 → 0.1, weight 1) | 20.13 / 39.38 | 35.08 / 53.61 |
| trial 0 | DPoser default | 20.18 / 39.41 | 35.21 / 53.65 |

What this shows:
- At larger noise levels trial 15 is level with the reference.
- It fails only where a pose far from the data, at 100 mm, is scored at a small noise level (Brownian time s ≈ 0.01,
  about 5-6 deg) with a large SDS weight.
- At `ours`, trials 6, 9, 12, 21 and 31 are within 0.1 mm of trial 0 (30.81-30.95). Trial 39 (lr 2.9e-3) fails too, at
  37.34.

### Variants of trial 15 (validation, one seed each)

The same network and budget as trial 15, at the fixed point and with the settings above.

| model | change | inpainting mean / best of 10 (mm) | APD (cm) | residual (mm) | W | recall | precision | denoising 40 / 100 mm (MPJPE) |
|---|---|---|---|---|---|---|---|---|
| trial 0 (ref) | – | 86.00 / **47.93** | 6.20 | **0.00** | 14.54 | 11.88 | 11.85 | 18.65 / 30.86 |
| trial 15 | – | **85.21** / 49.16 | 5.69 | +0.69 | **14.28** | 11.73 | **11.50** | 19.00 / 46.62 |
| n_step | + LayerNorm | 89.47 / 49.75 | 6.52 | +2.53 | 14.65 | 11.85 | 12.12 | **18.56** / 30.87 |
| cos_low | cosine lr 1e-3, warm-up 1000 | 89.69 / 51.31 | 6.21 | +3.66 | 14.49 | 11.78 | 11.85 | 18.75 / 31.38 |
| n_cos_low | both | 89.48 / 50.05 | 6.45 | +2.75 | 14.64 | 11.82 | 12.10 | 18.62 / **30.85** |

What this shows:
- Either change fixes the 100 mm denoising.
- Every fixed variant is worse than the reference in inpainting at equal APD and in best of 10, and loses the gain in W.
- The cost of LayerNorm next to residual agrees with the factorial: about +2 mm in inpainting, section 13 of the score
  network report.

## Conclusions

1. **The search does not beat `fact_RDW`.** The only feasible trials better on both objectives bought the mean with
   narrower hypotheses. At equal APD the reference is the best trial, and it has the best best of 10.
2. **Trial 15's gains and its denoising failure come together.** Its sharper score helps on the data (completion,
   generation, even on the test) and breaks on poses far from the data at small noise. Every change that removed the
   failure also removed the gains.
3. **Decision:** `fact_RDW` stays the base. Neither trial 15 nor its variants are adopted. Trial 6 (2048 × 3, lr
   1.1e-3) denoises well but is level with the reference at equal APD (+0.13 mm, best of 10 +0.8 mm), so it gives no
   reason to switch either.
4. **Training hyperparameters are not the lever at this budget.** Next is the architecture (ideas: a completion model
   trained with masks, self-attention over the joints last) or denoising settings tuned per model.

## What it does not show

- **Seeds:** one seed per row. The variants differ from the reference by 2.5-3.7 mm, more than the spread between
  trials of one architecture, but no second seed was run (seeds 11/12 of the rule were skipped by the user's decision).
- **One completion point:** t99 was tuned for `fact_RDW`, not for each trial. A trial with wider or narrower hypotheses
  may do better at its own point. The residual is a linear correction fitted post hoc.
- **Order of the criteria:** the denoising criterion was added after the test of trial 15. Its test completion and
  generation rows are reported as they are; they are not a reason to adopt it, since the choice now uses a criterion
  the plan did not have.
- **Denoising settings:** they were not tuned per model. Trial 15 might denoise well at settings of its own, and
  DPoser's row in section 19 was tuned that way.
- **Incomplete study:** 33 of the 40 planned complete trials, since the disk filled up. The study stopped short of its
  plan.
- **FID:** not recorded for the trials. The script stored the key `FID` while the row has `FID_val`; fixed after the
  study.

## Where things are

- **Search:**
  - script `scripts/tune_rsgm_joint.py` and tests `tests/test_tune_rsgm_joint.py`;
  - study database `~/data/experiments/rsgm_joint/optuna.db` (Mac), summary by `--summary`, log `worker0.log`;
  - plan and results `~/data/experiments/rsgm_joint/PLAN.md`;
  - trials `~/data/experiments/rsgm_joint/trials/trial_NNNN` on workstation2. Unimportant trials may have been moved
    to /mnt/seagate10tb; this was not checked.
- **Fronts:** `explore/evaluation/rsgm_joint/plot_fronts.py`, figure `figures/2026-11-27_rsgm_joint_fronts.png`.
- **Test of trial 15:** log `~/data/experiments/rsgm_joint_t15/test.log`; checkpoint
  `trials/trial_0015/rsgm_posedflow_rdw_s10/run_0001` (checkpoint_060000, the best one, equal to the last).
- **Denoising checks:** `~/data/experiments/rsgm_joint_t15/denoise_valid.log` (all trials at `ours`) and
  `denoise_default.log` (DPoser default settings). The copies of trials 0 and 15 used for it are in
  `~/data/experiments/rsgm_joint_t15/trial_00{00,15}` on workstation1.
- **Variants:** log `~/data/experiments/rsgm_joint_followup/followup.log` (Mac); runs in
  `~/data/experiments/rsgm_joint_followup/{n_step,cos_low,n_cos_low}/rsgm_posedflow_rdw_s10/run_0001` on workstation1.
