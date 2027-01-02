# Do the cascades narrow around the training poses? An earlier base checkpoint and rarity-weighted experts

Samples of the cascades sit nearer to the training poses than validation poses do (dNN 0.071-0.079 rad against 0.091)
and lack mass far from the mean pose (report `2026-12-26_tail_mass.md` on branch `experimental/tail-guidance`). Two checks of where that narrowing comes from and whether it can be undone on
validation: (1) an earlier checkpoint of the base 1536x6 chosen by validation loss, (2) the experts of kx123 trained
with the rarity weights of the data-weighting line while the base stays unweighted.

## Summary

- **The base 1536x6 narrows late in training, and its 20k checkpoint undoes part of it in generation only.** Its EMA
  validation loss has its minimum at 20k (5.861) and rises to 5.900 at 30k, right after the learning-rate step at 21k.
  kx123's experts over the 20k base give wider samples (APD 15.02 → 15.42 cm, dNN 0.071 → 0.076 rad, share above the
  95% radius edge 4.41 → 4.74%, FID_val of 50k 0.0270 → 0.0238) but W rises by 0.24 deg, so the rule written before
  the run is not met; completion on V4 is level (h −0.06 and +0.08 mm). The final weights stay.
- **s10 (kx123's base, dropout 0.1) shows no late narrowing**: validation loss 5.845 at 27k against 5.847 at 30k.
- **The experts' validation loss rises from the first check** (E1 54.34 at 1k → 55.04 at 10k, E2 45.62 → 46.21, E3
  30.11 → 30.40), while they gain 7.3 mm on the AMASS test; the validation loss cannot choose their checkpoints.
- **Rarity weights (β 3.3) in the experts only: the rule is not met**, because the rarest fifth of V4 gains only
  −0.34 / −0.50 mm (t14 / t91r5; rule −2 mm) and W rises by 0.113 deg (band 0.10). Measured beside the rule: a uniform
  gain on all V4 poses, h −0.69 [−1.14, −0.24] and −0.55 [−0.86, −0.25] mm, in all four datasets, and generation moves
  towards real poses (APD +0.15 cm, dNN 0.072 → 0.076 rad, FID_val −0.0012) without the cost the weights have in one
  network (there W +2.8 deg, FID_val doubled).
- **A test row of the weighted cascade runs outside the rule** (the user's decision, 2027-01-02); its result will be
  added here. For scale: kx123 with its experts' seed 11 differs on the same test by −0.34 mm [−0.41, −0.27] in mean.
- All other numbers are validation.

## Setup

- **Cascades** (`rsgm_multiband`, edges 0.006 / 0.02 / 0.06): `kx123` = s10 (`factorial/rsgm_posedflow_fact_RDW_s10`,
  TimeResNet 1024x2, dropout 0.1) above 0.06 and experts E1-E3 below (`noise_expert/rsgm_posedflow_kx_e{1,2,3}_s10`,
  fine-tuned from s10, 10k steps, lr 5e-4, seed 10). `kx123_b1536` = the same experts over RSGM 1536x6
  (`rsgm_posedflow_s10`, MLP, no dropout, 30k steps, checkpoints every 5k). Checked bit for bit: both cascades hold the
  final EMA weights (30k), and their experts are identical.
- **Check 1.** `kx123_b1536_c20k`: the experts over `rsgm_posedflow_s10/run_0001/checkpoint_020000` (built by
  `rebase_cascade.py`; above 0.06 it equals the 20k base, below it the cascade, difference 0).
- **Check 2.** `kx123_b3.3`: s10 and three experts trained with kx123's recipe and seed plus
  `train.sample_weights=data_weighting/weights_b3.3.pt` (rarity weights of
  [data weighting](2026-11-22_data_weighting.md): ESS 0.39 N, 9.9% of the poses at the cap 10, 14.2% at the floor
  0.1). β 3.3 is the one setting run.
- **Generation:** own sampler, 100 steps, 8601 validation poses (PoseD-Flow's c10 validation draw). Check 1: pools of
  100k samples per row drawn with the same seed (14) on the Mac; generation on 20 sets of 500, harness, mass above the
  95% / 99% edges of the training radius (Wilson 95%), far recall, FID of 50k. Check 2: `scripts/evaluate.py generation
  --like own --split valid` on workstation1, beside the stored kx123 row of the same machine.
- **Completion:** V4 validation (1000 poses: HumanEva, HDM05, SFU, MoSh), K = 10, s10's points t14 and t91r5 (the
  recipe of `scripts/expert_grid.py`); h = (Δ mean + Δ best of 10) / 2 in mm, paired over poses, bootstrap 95%.
- **Rarity of a V4 pose:** `rarity.py`'s measure (RMS angle per joint to the 5th nearest c100 training pose): median
  13.2 deg; the rarest fifth (200 poses) from 16.3 deg, fixed before any completion.
- **Rules**, written before the runs (in the scripts' docstrings):
  - Check 1: the checkpoint is the kept one with the lowest EMA validation loss (20k). Generation better if FID_val
    is lower by more than 0.0025 or W by more than 0.10 deg, or if at once the share above the 99% edge rises with
    disjoint intervals, APD by more than 0.17 cm and W is not worse by more than 0.10; worse if FID_val or W rise by
    more than those bands. V4: |h| > 1 mm at a point. Accepted if one procedure is better and none worse.
  - Check 2: h on the rarest fifth below −2 mm with its interval below 0 at t14 or t91r5; on all poses h ≤ +1 mm at
    both; FID_val at most 0.0025 and W at most 0.10 deg above kx123. All three: one test.

## Results

### Validation loss of the EMA weights (every 1k steps)

| network | lowest | final (last step) |
|---|---|---|
| 1536x6 (kx123_b1536's base) | 5.861 at 20k | 5.900 at 30k |
| s10 (kx123's base) | 5.845 at 27k | 5.847 at 30k |
| E1 [0.002, 0.009] | 54.34 at 1k | 55.04 at 10k |
| E2 [0.004, 0.03] | 45.62 at 1k | 46.21 at 10k |
| E3 [0.013, 0.09] | 30.11 at 1k | 30.40 at 10k |

Only 1536x6, the network without dropout, has an interior minimum; the experts get worse on validation from the
start (the same rise was noted in the [plan](../noise_expert_plan.md), section "A continuum of experts").

### Check 1: base 1536x6 at 20k against 30k (validation)

| row | FID_val | FID_val 50k | APD (cm) | dNN (rad) | W (deg) | precision | above 95% | above 99% | far recall (deg) |
|---|---|---|---|---|---|---|---|---|---|
| kx123_b1536 (30k) | 0.0339 ± 0.0015 | 0.0270 | 15.02 ± 0.18 | 0.0711 | 14.58 | 12.02 | 4.41% [4.29, 4.54] | 0.62% [0.57, 0.67] | 18.71 |
| kx123_b1536_c20k | 0.0302 ± 0.0013 | 0.0238 | 15.42 ± 0.20 | 0.0764 | 14.82 | 12.42 | 4.74% [4.61, 4.87] | 0.60% [0.55, 0.65] | 18.78 |
| real train poses | 0.0339 ± 0.0020 | | 15.56 ± 0.21 | | 14.75 | 12.15 | 5.12% [4.98, 5.26] | 1.02% [0.96, 1.09] | |

W and precision of real training poses are the harness's contrast. The 20k base moves APD, dNN, the mass above the
95% edge and the FIDs towards real poses; W passes the real row by 0.07 deg and precision by 0.27; the mass above the
99% edge does not move. By the rule generation is worse (W +0.24 deg).

| V4 point | kx123_b1536 (mean / best of 10 / APD) | c20k | h [95%] |
|---|---|---|---|
| t14 | 81.90 / 46.69 / 5.68 | 81.86 / 46.62 / 5.69 | −0.06 [−0.19, +0.07] |
| t91r5 | 86.70 / 47.21 / 6.29 | 86.89 / 47.18 / 6.34 | +0.08 [−0.05, +0.21] |

Completion does not respond to the wider base above t 0.06.

### Check 2: rarity-weighted experts (validation)

| V4 point | poses | kx123 (mean / best of 10 / APD) | kx123_b3.3 | h [95%] |
|---|---|---|---|---|
| t14 | all (1000) | 81.95 / 46.80 / 5.66 | 81.03 / 46.35 / 5.56 | −0.69 [−1.14, −0.24] |
| t14 | rarest fifth (200) | 80.48 / 44.76 / 5.63 | 79.66 / 44.91 / 5.54 | −0.34 [−1.29, +0.56] |
| t14 | other four fifths | 82.32 / 47.31 / 5.67 | 81.38 / 46.71 / 5.56 | −0.77 [−1.30, −0.24] |
| t91r5 | all (1000) | 86.83 / 47.34 / 6.27 | 86.22 / 46.86 / 6.22 | −0.55 [−0.86, −0.25] |
| t91r5 | rarest fifth (200) | 86.26 / 46.47 / 6.33 | 85.64 / 46.08 / 6.26 | −0.50 [−1.17, +0.15] |
| t91r5 | other four fifths | 86.97 / 47.56 / 6.26 | 86.36 / 47.05 / 6.21 | −0.56 [−0.90, −0.22] |

Per dataset h lies between −0.43 and −1.14 mm at t14 and between −0.47 and −0.62 mm at t91r5. The gain is uniform,
not concentrated on rare poses; APD is 0.05-0.10 cm lower.

| row | FID_val | FID own | APD (cm) | dNN (rad) | W (deg) | recall | precision | log-lik (nats) |
|---|---|---|---|---|---|---|---|---|
| kx123 | 0.0359 ± 0.0021 | 0.0087 | 14.94 ± 0.17 | 0.0720 | 14.51 | 11.82 | 11.84 | 137.80 |
| kx123_b3.3 | 0.0347 ± 0.0020 | 0.0085 | 15.09 ± 0.17 | 0.0758 | 14.62 | 11.87 | 12.05 | 138.36 |
| real train poses | 0.0339 | 0.0071 | 15.56 | | 14.75 | 11.78 | 12.15 | |

W is 0.113 deg higher (harness std about 0.03 deg), just over the rule's band; all columns move towards the real row.
The experts therefore shape the spread a little, not only the base.

### Test, outside the rule

Pending: kx123_b3.3 at t14 on 5000 test poses, paired with kx123 T t14 (`expert_weighting.py test`, workstation1).

## Conclusions

- Narrowing by late training is real for the base without dropout, and the validation loss finds it; undoing it
  widens generation but buys nothing in completion on V4. The final weights stay for kx123_b1536.
- The experts' validation loss is not a usable criterion: it falls only towards s10, which completion rejects.
- Weighting only the experts keeps generation near kx123 (unlike one weighted network) and gives a uniform V4 gain of
  about 0.6 mm, not the rare-pose gain it was meant for. By its rule it is not adopted; the test row outside the rule
  is information, and V4 gains of this size below t 0.06 have not carried over to the test before (pc_c18, scr2k).

## What it does not show

- One training seed for every row; the seed spread of kx123's experts is about 0.3 mm on V4 and on the test.
- One β (3.3) and one earlier checkpoint (20k); no grid.
- V4 resolves about 1 mm between cascades; 3DPW, where kx123 loses 20 mm to s10, is a test set and was not used.
- The Joint FM + score run that motivated the check (branch `experimental/joint-fm-score`, EMA at 20k better than 30k)
  has its numbers in no report.

## Where things are

- Scripts: `explore/noise_expert/expert_weighting.py` (this branch; commands `rarity`, `train`, `build`, `v4`,
  `generation`, `test`, `summary`); `explore/evaluation/generation_sampler/early_checkpoint.py` on branch
  `experimental/early-checkpoint` (it needs `tail_mass.py` and `rebase_cascade.py` of `experimental/tail-guidance`).
- Cascades: `~/data/experiments/noise_expert/band/{kx123_b1536_c20k, kx123_b3.3}` (Mac and workstation1).
- Weighted expert runs: `~/data/experiments/noise_expert/weighting_b3.3/rsgm_posedflow_kx_e{1,2,3}_s10` (workstation1
  only); V4 rarity `weighting_b3.3/v4_rarity.pt`; summaries `weighting_b3.3/summary.md`,
  `~/data/experiments/early_checkpoint/summary.md`.
- Completion rows: `~/data/experiments/completion/cache/valid/{kx123_b1536_c20k,kx123_b3.3}_V4_{t14,t91r5}`; test
  `completion/cache/kx123_b3.3_T_t14` (pending).
- Generation: `~/data/experiments/early_checkpoint/` (pools, `valid/`, `mass.json`, `far.json`, `fid50k.json`);
  `~/data/experiments/generation_b1536/valid/kx123_b3_3`.
- Logs: `~/data/experiments/early_checkpoint/run.log`, `noise_expert/early_ckpt_v4.log`,
  `noise_expert/expert_weighting.log`.
