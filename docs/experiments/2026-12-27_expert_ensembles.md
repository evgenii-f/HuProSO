# Ensembles of noise-level experts: a V4 gain in completion that the test does not keep

## Summary

- Question: do K experts per band with an averaged score (an ensemble of the cascade kx123 with other cascades of
  the same three bands below t 0.06) give a better prior than kx123? The members differ more than seed copies:
  experts trained from scratch (scr) and kx123's recipe on a random half of the data (bag).
- **Validation (V4) says yes, for completion only.** all5 (2 scr + 2 bag + kx123) gains h −1.45 ± 0.23 mm at t14
  and −0.65 ± 0.14 mm at t91r5; scr2k (2 scr + kx123) as much (−1.37 ± 0.33 / −0.60 ± 0.21) at three members.
  The gain is about the same in all four V4 datasets (−0.8 to −2.0 mm). Generation, denoising and mesh recovery do
  not change (all differences far below the thresholds of the loose rule).
- **The averaging makes the gain, not the scratch experts.** One scr cascade alone is 2.28 ± 0.49 mm worse than
  kx123 at t14, two of them averaged +0.29 ± 0.46, with kx123 −1.37; four of them with kx123 (scr4k) −1.33. bag
  members barely differ from kx123 and add nothing (bag2k +0.00 ± 0.10).
- **TEST of scr2k, once: level with kx123 in all four tasks.** Completion h +0.01 ± 0.13 mm at t14, −0.13 ± 0.08 at
  t91r5; per occlusion the trunk loses 1.42 / 1.10 mm and the arms gain 1.13 / 1.07 mm, where V4 had the trunk
  gaining and the legs gaining most. Generation FID 0.0121 (as kx123), log-likelihood 147.27 against 146.75 nats;
  denoising +0.01 / +0.07 mm MPJPE; EHF −0.06 mm PA-MPJPE.
- The ensemble's experts and a 1536x6 base add up independently: scr2k_b1536 has scr2k's completion (−1.36 / −0.70)
  and kx123_b1536's generation (FID_val 0.0331 / 0.0314 against 0.0359 / 0.0339) and denoising (−0.12 mm at 40 mm).
- Decision: kx123 stays the baseline; no ensemble is adopted. scr2k_b1536 passes its validation rule but is not
  proposed for a test (its completion part did not transfer, its generation part is kx123_b1536's, already tested).
  The line is not closed; the open question is why V4 and the test disagree on the trunk (second case, after the
  regularized cascades of the [expert report](2026-12-02_small_noise_expert.md)).
- A bug found on the way: the anneal of denoising and mesh recovery took a cascade's experts by band index and with
  K > 1 members used the wrong networks (fixed in `050d0b7`); the first level-2 run of all5 is void.

## Setup

**Models.** All cascades are `rsgm_multiband` over the base s10 (`factorial/rsgm_posedflow_fact_RDW_s10/run_0001`,
1024x2) with hard switches at t 0.006, 0.02, 0.06; kx123 = `noise_expert/band/kx123` (experts fine-tuned from s10).
New members (`scripts/train_rsgm_posedflow.py`, configs `ens_scr_e{1,2,3}` and `ens_bag_e{1,2,3}`, run root
`~/data/experiments/noise_expert/ensemble`):

- scr_s{20,21,22,23}: the three experts trained from scratch on kx123's bands (t 0.002-0.009, 0.004-0.03,
  0.013-0.09), about 2.6 min each on a 4090;
- bag_s{20,21}: kx123's recipe (fine-tuned from s10) with sample weight 1 on a random half of the training poses
  and 0 on the rest (`bag_weights`), about 0.9 min each.

`rsgm_multiband` got `members=K` (`src/hp/models/band.py`): K experts per band, their scores and divergences
averaged. `scripts/make_ensemble_model.py` joins K cascades with the same base, edges and blend into one; its check
matches the mean of the cascades' scores bit for bit. Ensembles: scr2 = scr_s20 + scr_s21; bag2 = bag_s20 + bag_s21;
scr2k / bag2k = the pair + kx123; all5 = the four + kx123; scr4k = scr_s20 ... scr_s23 + kx123 (five members, as
all5); scr2k_b1536 = scr2k's experts over RSGM 1536x6 (`rsgm_posedflow_s10/run_0001`, via `rebase_cascade.py`).

For an average of K members the denoising loss splits exactly into the members' mean loss minus their spread
(the mean squared distance of the members' scores from their mean): an ensemble gains over its average member by the
spread alone.

**Cost.** An ensemble of K members makes K network calls per step below t 0.06. In the 100-step generation grid that
is 5 of 100 calls (+20% for K = 5); in completion and the anneals more steps fall there. Wall-clock times on
workstation1 were dominated by other users' load and do not show the difference.

**Levels and rules** (written in `explore/noise_expert/ensemble_bands.py` before each level):

- L0, DSM loss per band (4 log-spaced times per band, paired per pose, 2000 bootstrap draws) on 3000 training poses,
  V4 (1000) and 3DPW validation (1000). Round 1: seed copies of kx123's recipe (g3_s10, g3_s11), rule ≥ 2% lower on
  3DPW in 2 of 3 bands. Round 2: scr and bag members, rule ≥ 1% lower on 3DPW with the interval below 0 in 2 of 3
  bands and no V4 band above +0.5%.
- L1 (all5, outside the L0 rule by the user's decision of 2026-12-27, who doubted a 3DPW gate): completion on V4 at
  s10's points t14 and t91r5, generation with the own sampler and ode_sde. Pass: h ≤ −0.5 mm with the interval
  below 0 at either point, or FID_val ≥ 0.0025 lower; nothing worse (h ≤ +0.5 mm, W ≤ +0.10°).
- L2: denoising (adaptive SMC (1, 1), 200 validation chunks, 40 and 100 mm) and mesh recovery (anneal
  kx123_330_14_w50_toes on 330 3DPW validation images, seeds 0 and 1), by the loose rule (denoising MPJPE 0.3 mm,
  HMR PA-MPJPE 2 mm, generation FID_val 0.0025 or W 0.10°).
- L1b: scr2k and bag2k on completion; the row with h ≤ −1.0 mm at t14 (interval below 0) and ≤ 0 at t91r5 goes to
  the test, else all5.
- L1c (2026-12-28): the test of scr2k on all four tasks (the user's pick) with its validation alongside; scr_s20,
  scr2, scr4k on completion, descriptive, with margins for a later test (scr_s20 within 0.5 mm of scr2k at t14;
  scr4k at least 0.3 mm better); scr2k_b1536 on the four tasks, a candidate if its completion is within 0.5 mm of
  scr2k's and FID_val ≥ 0.0025 lower in one sampler and not higher in the other.

h = (Δ mean MPVPE + Δ best-of-10 MPVPE) / 2 against kx123, paired per pose, 95% interval. Completion: 1000 V4 poses
× 4 occlusions, K = 10 (validation); 5000 test poses (test). Generation: 8601 validation poses / 54200 test poses,
100 steps, one seed. kx123's own generation row on validation is the workstation1 control (0.0359), its ode_sde row
the Mac's (0.0339), as in the [sampler report](2026-12-23_generation_sampler_and_base_capacity.md).

## Results

### L0: the denoising loss does not see the gain

DSM loss per band against kx123, % of kx123's loss (round 2, `noise_expert/ensemble/l0.log`):

| row | 3DPW [0.002, 0.006) | [0.006, 0.02) | [0.02, 0.06) | V4 [0.002, 0.006) | [0.006, 0.02) | [0.02, 0.06) | spread on V4 |
|---|---|---|---|---|---|---|---|
| s10 (reference) | −2.1% | −9.5% | −7.9% | +0.3% | −0.8% | −0.7% | — |
| scr_s20 | −0.6% | +2.2% | +1.3% | +1.4% | +1.8% | +1.7% | — |
| bag_s20 | +2.3% | +0.0% | +0.2% | +0.1% | +0.0% | +0.1% | — |
| scr2 | −1.3% | +2.1% | +0.2% | +0.8% | +0.4% | +0.3% | 0.9-1.2% |
| bag2 | +0.4% | −0.0% | +0.1% | +0.0% | −0.1% | +0.0% | 0.1% |
| scr2k | −1.9% | +0.5% | −0.6% | −0.0% | −0.5% | −0.6% | 1.2-1.7% |
| all5 | −1.6% | −0.2% | −0.6% | −0.3% | −0.7% | −0.8% | 1.0-1.5% |

Every ensemble fails the L0 rule (scr2k and all5 pass 1 band of 3). On the training poses the scr members fit 2.6-7.5%
better than kx123 (more overfit); bagging from the s10 parent gives members within 0.1% of kx123. Round 1 (seed
copies, `noise_expert/ensemble_bands.log`): every change under 0.4% in the two upper bands, the members' spread
0.06-0.35%; fails.

### L1 and L2: all5 on the four tasks (validation)

| task | kx123 | all5 |
|---|---|---|
| completion t14: mean / best of 10 (mm), APD (cm) | 81.95 / 46.80 / 5.66 | 80.14 / 45.71 / 5.54, **h −1.45 ± 0.23** |
| completion t91r5 | 86.83 / 47.34 / 6.27 | 86.03 / 46.84 / 6.21, **h −0.65 ± 0.14** |
| generation own: FID_val, W | 0.0359, 14.51° | 0.0362, 14.49° |
| generation ode_sde: FID_val, W | 0.0339, 14.62° | 0.0340, 14.59° |
| denoising 40 / 100 mm: MPJPE (mm) | 15.13 / 27.29 | 15.13 / 27.29 (−0.00 / −0.00) |
| HMR 3DPW: PA-MPJPE one fit (mm) | 78.97 | 78.99 (+0.02 [−0.02, +0.05]) |

all5 passes L1 by completion; at L2 it changes nothing. Per occlusion at t14 the legs gain 1.8-2.4 mm, the trunk 1.0,
the arms 0.6. The first L2 run of all5 (MPVPE +60 mm, PA-MPJPE +32 mm) was the anneal's band bug, not the model;
`hp.hmr.anneal.score_jacobian` now takes the averaged members (test `test_members_average_the_experts_of_a_band`).

### L1b, L1c: which members carry the gain (validation, completion on V4)

| row | members per band | h t14 (mm) | h t91r5 (mm) |
|---|---|---|---|
| scr_s20 alone | 1 | +2.28 ± 0.49 | +0.95 ± 0.32 |
| scr2 (2 scr) | 2 | +0.29 ± 0.46 | −0.01 ± 0.30 |
| bag2k (2 bag + kx123) | 3 | +0.00 ± 0.10 | −0.03 ± 0.06 |
| **scr2k** (2 scr + kx123) | 3 | **−1.37 ± 0.33** | **−0.60 ± 0.21** |
| scr4k (4 scr + kx123) | 5 | −1.33 ± 0.36 | −0.62 ± 0.23 |
| all5 (2 scr + 2 bag + kx123) | 5 | −1.45 ± 0.23 | −0.65 ± 0.14 |
| scr2k_b1536 | 3 | −1.36 ± 0.36 | −0.70 ± 0.27 |
| kx123_b1536 (reference) | 1 | −0.08 ± 0.15 | −0.13 ± 0.17 |

scr2k goes to the test by L1b. Neither scr_s20 nor scr4k becomes a candidate by L1c. The gain needs members that
differ (scr) averaged with kx123; more scr members do not add.

scr2k per V4 dataset at t14, h (mm), 250 poses each:

| dataset | legs | left_leg | arms | trunk | all |
|---|---|---|---|---|---|
| HumanEva | −1.90 ± 1.22 | −4.28 ± 1.76 | +0.37 ± 1.27 | −1.33 ± 0.97 | −1.78 ± 0.68 |
| HDM05 | −1.17 ± 1.52 | −2.20 ± 2.20 | +0.60 ± 1.19 | −0.87 ± 0.92 | −0.91 ± 0.77 |
| SFU | −2.64 ± 1.00 | −1.07 ± 1.60 | +0.42 ± 1.15 | −0.02 ± 0.77 | −0.83 ± 0.59 |
| MoSh | −2.59 ± 1.24 | −2.05 ± 1.25 | −1.55 ± 1.51 | −1.61 ± 0.73 | −1.95 ± 0.61 |

Unlike pc_c18_l0.5 in the expert report (gain from HumanEva and HDM05 only), the gain is in every V4 dataset; all5
and scr4k look the same. kx123_b1536, which changes only the base above t 0.06, moves the trunk by at most 0.06 mm in
every dataset: the trunk's completion is decided below t 0.06.

### TEST of scr2k, once

| task | kx123 | scr2k |
|---|---|---|
| completion t14 (5000 poses): mean / best of 10 (mm), APD (cm) | 74.41 / 41.89 / 5.46 | 74.54 / 41.79 / 5.48, h +0.01 ± 0.13 |
| completion t91r5 | 82.06 / 43.63 / 6.33 | 81.94 / 43.50 / 6.30, h −0.13 ± 0.08 |
| generation own (54200): FID, APD, W, log-likelihood | 0.0121, 14.94, 16.33°, 146.75 nats | 0.0121, 14.93, 16.30°, 147.27 nats |
| generation ode_sde: FID, APD, W | 0.0117, 15.18, 16.53° | 0.0118, 15.06, 16.45° |
| denoising 190 HumanEva chunks, 40 / 100 mm: MPJPE (mm) | 15.19 / 26.53 | 15.20 / 26.60 (+0.01 [−0.00, +0.02] / +0.07 [+0.03, +0.12]) |
| HMR EHF, seeds 0-2: PA-MPJPE one fit (mm) | 52.59 | 52.53 (−0.06 [−0.12, −0.00]) |

Completion per occlusion on the test, h (mm), t14 / t91r5: legs +0.02 / +0.07, left_leg −0.26 / −0.61, arms
−1.13 / −1.07, trunk **+1.42 / +1.10**. On V4 the same row had legs −2.07 / −1.02, arms −0.04 / +0.79, trunk −0.96 /
−0.65. The test reproduces neither the size nor the pattern of the V4 gain.

### scr2k_b1536 on the other tasks (validation)

| task | kx123 | kx123_b1536 | scr2k | scr2k_b1536 |
|---|---|---|---|---|
| FID_val own / ode_sde | 0.0359 / 0.0339 | 0.0328 / 0.0311 | 0.0363 / 0.0341 | 0.0331 / 0.0314 |
| W own / ode_sde (°) | 14.51 / 14.62 | 14.55 / 14.66 | 14.48 / 14.59 | 14.54 / 14.64 |
| denoising MPJPE 40 / 100 mm, minus kx123 | — | −0.11 / −0.02 | +0.00 / +0.01 | −0.12 / −0.01 |
| HMR 3DPW PA-MPJPE, minus kx123 | — | −0.07 | +0.04 | −0.07 |

scr2k_b1536 is scr2k in completion and kx123_b1536 elsewhere; it passes its L1c rule (FID_val −0.0028 / −0.0025).

## Conclusions

- An ensemble of experts that differ (trained from scratch) averaged with kx123 gains 1.4 mm in completion on V4,
  evenly over V4's four datasets, at no change elsewhere. On the test (Transitions, SSM) it is level with kx123: the
  gain does not transfer. kx123 stays the baseline.
- This is the second time that a change of the experts below t 0.06 gains on V4 and loses on the test's trunk
  (the regularized cascades: +1.3 to +2.3 mm). V4 seems to reward a direction of the trunk that the test punishes; a
  large and uniform V4 gain of expert changes is a hypothesis until the test.
- The base (above 0.06) and the experts (below) act on different tasks and add up: generation and denoising follow
  the base, completion follows the experts.
- The L0 gate by the DSM loss on 3DPW would have stopped the ensemble that V4 likes; neither the DSM loss nor V4
  predicted the test here.
- scr2k_b1536 is not proposed for a test; whether to test it is the user's decision.

## What it does not show

- One seed of every procedure; validation rows were chosen among few candidates (all5, scr2k, bag2k), so a little
  selection on V4 is possible, but far less than the gap to the test.
- Which test dataset makes the trunk lose: the 5000 test poses have no dataset labels yet (as `valid_labels.py`
  made for V4). Open.
- Whether a weighting of the members (instead of the plain mean) or members trained on different data (true bagging
  from scratch) would transfer.
- The cost of the ensembles in wall-clock time (masked by the load of workstation1).

## Where things are

- Branch `experimental/expert-ensemble` (commits `3d39e0f` … `a68e545` and this report).
- Code: `src/hp/models/band.py` (members), `src/hp/hmr/anneal.py` (fix), `scripts/make_ensemble_model.py`,
  `scripts/train_rsgm_posedflow.py` (configs `ens_scr_*`, `ens_bag_*`, `bag_weights`),
  `explore/evaluation/generation_sampler/rebase_cascade.py` (members kept), `band_valid.sh` (`PART`), `band_test.sh`;
  `explore/noise_expert/ensemble_bands.py` (L0 and every rule), `ensemble_chain.sh` (members), `ensemble_night.sh`
  (the runs of 2026-12-28), `ensemble_tables.py` (every table here:
  `PYTHONPATH=src python explore/noise_expert/ensemble_tables.py l1 l1b l2 l1c valid2k test2k v4ds`).
- Runs and composites: `~/data/experiments/noise_expert/ensemble/` (members and `composites/`); scr_s22, scr_s23,
  scr2, scr4k and scr2k_b1536 composites only on workstation1. Logs: `l0.log`, `l1_all5.log`, `l2_all5.log`
  (void first run: `l2_all5_bad_split.log`), `l1b_*.log`, `night_gpu{0,1}.log`; round 1:
  `noise_expert/ensemble_bands.log`.
- Caches: `completion/cache/valid/<row>_V4_{t14,t91r5}`, `completion/cache/scr2k_T_{t14,t91r5}`,
  `generation_sampler/{valid,test}/<row>_*`, `posedflow_comparison/cache/scr2k`, `denoising/smc_<row>_p1_e1*`
  (void: `*_bad_split`), `hmr/valid3dpw/anneal_330_14_<row>`, `hmr/anneal_ehf_scr2k`.
