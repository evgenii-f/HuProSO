# Generation of the cascade: the spread is lost in the base's band, and a wider base, not a band expert, returns part of it

## Summary

- **The sampler.** On validation, a sampler that integrates the probability flow ODE above $\sqrt{s}=0.5$ rad and the
  reverse SDE below (ode_sde) was chosen by the rule written before the grid: FID_val 0.0339 against 0.0377 for the own
  sampler, W 14.62 against 14.55 deg. On the test, run once, it ties kx123's own sampler: FID 0.0117 against 0.0121,
  APD 15.18 against 14.94 cm, W 16.53 against 16.33 deg.
- **Where the spread is lost** (validation diagnostic). Started from noised training poses at t 0.258, the own sampler
  ends at APD 14.92 cm; started at t 0.06 it ends at 15.52 cm, near the data (15.56). The spread is lost between t 0.26
  and 0.06. On kx123's 100-step grid that band is served by the base (s10, 1024x2): of 100 network calls the base makes
  95, E3 4, E2 1 and E1 none.
- **A band expert does not fix it.** E4 (1024x2 on [0.06, 0.2), kx1234) moves the end from 14.92 to 15.01 cm when
  started at 0.258, and 15.01 to 15.12 cm from 0.2. Two experts over a 1536x6 base, on [0.06, 0.26) (e4) or split at
  0.125 (e45), leave every metric of the four tasks where the 1536x6 base alone puts it, except dNN (0.069 against
  0.071) and MPVPE of denoising at 40 mm (−0.3 to −0.4 mm against kx123).
- **A wider base does.** kx123's experts over RSGM 1536x6 (kx123_b1536) on validation: FID_val 0.0328 against 0.0359
  (same machine), APD 15.23 against 14.94 cm, W 14.55 against 14.51 deg; completion, denoising and mesh recovery level
  with kx123. RSGM 1536x6 alone gives the same generation (0.0328, 15.25 cm): the gain is the base's, not the cascade's.
- **Test of kx123_b1536, once.** Nothing is worse than kx123; every difference is below the threshold of its task.
  Completion −0.15 / −0.18 mm (t14 / t91r5, intervals below zero, mostly arms); generation FID 0.0118 against 0.0121,
  APD +0.29 cm, W +0.06 deg; denoising −0.09 / +0.08 mm MPJPE (40 / 100 mm); EHF PA-MPJPE −1.2 mm [−2.9, +0.5].
  The test FID is computed against the training poses and cannot show the FID_val gain.
- **Open decision (user):** whether kx123_b1536 replaces kx123 as the cascade. On the test it is level or slightly
  better everywhere; its base has 12.2M parameters against s10's 4.4M.

## Setup

**Models.** kx123 = `noise_expert/band/kx123`: experts E1-E3 (1024x2, fine-tuned from fact_RDW s10) on t below 0.006,
0.02 and 0.06, the base s10 (1024x2) above. RSGM 1536x6 = `rsgm_posedflow_s10/run_0001` (the MLP of the main table,
the same data and c10 split). kx123_b1536 = kx123's experts over RSGM 1536x6 above 0.06
(`rebase_cascade.py`; its score equals the new base's above the edge and kx123's below it, bit for bit on the CPU).
Band experts over 1536x6, fine-tuned from it for 10000 iterations at lr 5e-4 (configs `b1536_e4*` of
`scripts/train_rsgm_posedflow.py`): b1536_e4 trained on t in [0.04, 0.39], used on [0.06, 0.26)
(kx123_b1536_e4); b1536_e4a on [0.04, 0.19] and b1536_e4b on [0.083, 0.39], used on [0.06, 0.125) and [0.125, 0.26)
(kx123_b1536_e45). kx1234 = kx123 plus E4 (1024x2 from s10, trained on [0.04, 0.3], used on [0.06, 0.2)), from the
2026-12-06 grid. One seed of every network.

The base of the cascade was never varied before: s10 was taken over as E1-E3's parent on 2026-12-03, when the
cascade was meant for completion only ([small noise report](2026-12-02_small_noise_expert.md)); wider experts were
tried, a wider base was not.

**Calls per band** on the 100-step uniform grid of generation (one call per step, at its start time):

| model | edges | calls, small t first |
|---|---|---|
| kx123 | 0.006, 0.02, 0.06 | 0, 1, 4, 95 |
| kx1234 | + 0.2 | 0, 1, 4, 14, 81 |
| kx123_b1536_e4 | + 0.26 | 0, 1, 4, 20, 75 |
| kx123_b1536_e45 | + 0.125, 0.26 | 0, 1, 4, 7, 13, 75 |

**Procedures** (the current ones of each task; kx123's rows of the same procedures exist):

- completion: RePaint + DPS at s10's points t14 and t91r5 (resample 5, guidance 0.0333) on V4 (1000 validation
  poses, K = 10), the recipe of `scripts/expert_grid.py`; test: 5000 AMASS test poses, `--together --batch 250`.
  h = (Δ mean + Δ best of 10) / 2 of MPVPE, paired over the poses.
- generation: PoseD-Flow's protocol, 100 steps, own sampler and ode_sde (`lambda_sampler.py`); validation 8601 poses
  (FID_val against the validation poses), test 54200 poses (FID against the training poses), harness W / recall /
  precision in deg per joint.
- denoising: SMC anneal with an acceleration term, (E, K) = (1, 1), at the term's scales 1, 0.25, 0.1; per chunk the
  largest scale whose fit residual is at most $\sigma^2$ (`denoising_smc/adaptive.py`); validation 200 chunks, test
  190 HumanEva chunks, 40 and 100 mm.
- mesh recovery: the anneal `kx123_330_14_w50_toes` (`explore/hmr/anneal_ehf.py`); validation 330 images of 3DPW,
  seeds 0-1; test EHF, 100 images, seeds 0-2. PA-MPJPE of one fit and of the Karcher mean, paired over the images.

**Rules, written before the runs.**

- Sampler (`lambda_sampler.py`, 2026-12-23): the setting with the lowest FID_val among those whose W is at most 0.10
  deg above the own sampler's; FID_val ties within 0.0025 (amended before any other row was computed, since one row's
  95% half-width is 0.0024) go to the higher APD; then one test.
- Base capacity and band experts (`rebase_cascade.py`, 2026-12-25, loose by the user's wish): a change counts beyond
  the noise of its task (completion h by 1 mm at either point; denoising MPJPE by 0.3 mm at either level; mesh
  recovery PA-MPJPE by 2 mm; generation FID_val by 0.0025 or W by 0.10 deg). A row is a candidate if it improves one
  task and worsens none, or if its gains clearly outweigh its losses, judged with the user; the candidates the user
  picks get the test once.

## Results

### 1. The sampler family (validation, kx123, 8601 poses, one seed)

$x\leftarrow x\exp\big(\tfrac{1+\lambda^2}{2}\beta s_\theta\,dt+\lambda\sqrt{\beta\,dt}\,z\big)$; $\lambda=1$ is the
own sampler, $\lambda=0$ the ODE; the switches change $\lambda$ at $\sqrt{s}=0.5$ rad (t 0.258).

| sampler | FID_val | FID own | APD (cm) | dNN (rad) | W (deg) | recall | precision |
|---|---|---|---|---|---|---|---|
| λ 1 (own) | 0.0377 | 0.0090 | 14.79 | 0.0720 | 14.55 | 11.85 | 11.93 |
| λ 0.75 | 0.0372 | 0.0087 | 14.87 | 0.0718 | 14.58 | 11.75 | 12.02 |
| λ 0.5 | 0.0354 | 0.0086 | 15.04 | 0.0739 | 14.76 | 11.77 | 12.19 |
| λ 0.25 | 0.0326 | 0.0082 | 15.48 | 0.0770 | 14.94 | 11.78 | 12.47 |
| λ 0 (ODE) | 0.0316 | 0.0083 | 15.69 | 0.0785 | 14.98 | 11.82 | 12.53 |
| SDE above, ODE below | 0.0354 | 0.0087 | 15.02 | 0.0743 | 14.67 | 11.73 | 12.18 |
| **ODE above, SDE below (ode_sde)** | **0.0339** | 0.0076 | 15.18 | 0.0736 | 14.62 | 11.81 | 12.06 |
| kx1234, λ 1 | 0.0367 | 0.0086 | 14.87 | 0.0707 | 14.57 | 11.84 | 11.99 |

Less noise widens the samples and lowers FID_val, at the cost of W; within the W guard ode_sde is lowest. Test, once
(54200 poses): ode_sde FID 0.0117, FID own 0.0076, APD 15.18, dNN 0.0736, W 16.53, recall 11.37, precision 12.84,
against kx123's own sampler 0.0121, 0.0087, 14.94, 0.0720, 16.33, 11.51, 12.49. A tie in FID, +0.24 cm APD, +0.20 deg
W.

### 2. Where the spread is lost (validation diagnostic, kx123)

A: the state of each sampler at t against the training poses noised to t (Fréchet distance on the joints, N = 10000;
real against real is the floor).

| t ($\sqrt{s}$, rad) | FD real (floor) | FD SDE | FD ODE | APD real | APD SDE | APD ODE |
|---|---|---|---|---|---|---|
| 0.600 (1.16) | 0.0031 | 0.0046 | 0.0055 | 40.07 | 39.97 | 39.62 |
| 0.260 (0.50) | 0.0023 | 0.0072 | 0.0119 | 35.49 | 36.05 | 36.39 |
| 0.060 (0.12) | 0.0009 | 0.0033 | 0.0071 | 18.83 | 19.20 | 19.73 |

B: the own sampler started at t from noised training poses; the end scored as generation (FID own and dNN are biased
low for late starts, since the start remembers its pose; FID_val and APD are not).

| start | FID_val | APD (cm) |
|---|---|---|
| own sampler from t = 1 | 0.0381 | 14.85 |
| ODE to 0.258, then SDE | 0.0341 | 15.20 |
| training poses at 0.6 | 0.0395 | 14.79 |
| training poses at 0.258 | 0.0355 | 14.92 |
| training poses at 0.2 | 0.0348 | 15.01 |
| training poses at 0.06 | 0.0327 | 15.52 |
| training poses at 0.02 | 0.0324 | 15.62 |
| kx1234 (E4 on [0.06, 0.2)): at 0.258 / 0.2 / 0.06 | 0.0347 / 0.0341 / 0.0327 | 15.01 / 15.12 / 15.54 |

A true state at 0.258 does not help (14.92 cm), a true state at 0.06 does (15.52): the spread is lost between t 0.26
and 0.06, in the base's band. ode_sde reaches 0.258 over-dispersed (APD 36.39 against 35.49) and so ends wider; it
compensates, it does not repair. E4 recovers 0.1 cm of the 0.6.

### 3. Base capacity and band experts (validation, one seed)

Completion, V4 (1000 poses, K = 10; MPVPE mean / best of 10 in mm, APD in cm; h against kx123, 95% interval):

| row | t14 | h | t91r5 | h |
|---|---|---|---|---|
| kx123 | 81.95 / 46.80 / 5.66 | – | 86.83 / 47.34 / 6.27 | – |
| kx123_b1536 | 81.90 / 46.69 / 5.68 | −0.08 ± 0.15 | 86.70 / 47.21 / 6.29 | −0.13 ± 0.17 |
| kx123_b1536_e4 | 81.96 / 46.78 / 5.66 | −0.01 ± 0.18 | 86.71 / 47.17 / 6.29 | −0.15 ± 0.21 |
| kx123_b1536_e45 | 81.93 / 46.75 / 5.66 | −0.04 ± 0.18 | 86.70 / 47.21 / 6.29 | −0.13 ± 0.22 |

Generation (8601 poses; FID_val / APD cm / dNN rad / W deg):

| row | own sampler | ode_sde |
|---|---|---|
| kx123, workstation1 | 0.0359 / 14.94 / 0.0720 / 14.51 | – |
| kx123, Mac | 0.0377 / 14.79 / 0.0720 / 14.55 | 0.0339 / 15.18 / 0.0736 / 14.62 |
| RSGM 1536x6 alone | 0.0328 / 15.25 / 0.0710 / 14.57 | – |
| kx123_b1536 | 0.0328 / 15.23 / 0.0711 / 14.55 | 0.0311 / 15.41 / 0.0723 / 14.66 |
| kx123_b1536_e4 | 0.0331 / 15.22 / 0.0686 / 14.53 | 0.0312 / 15.39 / 0.0697 / 14.63 |
| kx123_b1536_e45 | 0.0332 / 15.22 / 0.0680 / 14.54 | 0.0312 / 15.39 / 0.0691 / 14.63 |

The candidates ran on workstation1; kx123's own row differs by 0.0018 in FID_val between the Mac and workstation1
(same seed), so the own-sampler comparison uses the workstation1 control; the ode_sde comparison is Mac against workstation1 and carries that difference. Validation log-likelihood (own sampler,
nats): kx123 137.80, RSGM 1536x6 135.99, kx123_b1536 137.08.

Denoising, adaptive SMC (200 chunks; MPJPE / MPVPE in mm; minus kx123, paired, 95% interval). kx123: 15.13 / 32.45 at
40 mm, 27.29 / 46.83 at 100 mm.

| row | 40 mm | Δ MPJPE | Δ MPVPE | 100 mm | Δ MPJPE | Δ MPVPE |
|---|---|---|---|---|---|---|
| kx123_b1536 | 15.02 / 32.33 | −0.11 [−0.14, −0.08] | −0.13 [−0.37, +0.12] | 27.27 / 46.67 | −0.02 [−0.09, +0.07] | −0.16 [−0.48, +0.15] |
| kx123_b1536_e4 | 15.00 / 32.15 | −0.13 [−0.16, −0.10] | −0.30 [−0.57, −0.04] | 27.27 / 46.60 | −0.03 [−0.11, +0.07] | −0.23 [−0.55, +0.11] |
| kx123_b1536_e45 | 15.01 / 32.04 | −0.12 [−0.15, −0.09] | −0.41 [−0.67, −0.15] | 27.22 / 46.53 | −0.07 [−0.15, +0.01] | −0.30 [−0.63, +0.03] |

Mesh recovery, 3DPW validation (330 images, seeds 0-1; PA-MPJPE in mm, one fit / Karcher; minus kx123, 95%
interval). kx123: 78.97 / 77.75.

| row | one fit | Δ | Karcher | Δ |
|---|---|---|---|---|
| kx123_b1536 | 78.90 | −0.07 [−1.01, +0.87] | 77.62 | −0.13 [−1.16, +0.90] |
| kx123_b1536_e4 | 79.56 | +0.59 [−0.40, +1.60] | 78.27 | +0.51 [−0.52, +1.58] |
| kx123_b1536_e45 | 79.64 | +0.67 [−0.24, +1.59] | 78.35 | +0.60 [−0.34, +1.52] |

By the rule all three rows pass against kx123 through FID_val (−0.003) and worsen nothing. Against kx123_b1536 the
band experts add nothing beyond the noise; they lower dNN and denoising MPVPE a little and cost 0.6 mm of PA-MPJPE
(within the threshold). kx123_b1536 went to the test (user, 2026-12-26) before the e4 / e45 rows were in; they were not tested.

### 4. Test of kx123_b1536, once

| task | kx123 | kx123_b1536 | Δ [95% interval] |
|---|---|---|---|
| completion t14, mean / best / APD (5000 poses) | 74.41 / 41.89 / 5.46 | 74.18 / 41.82 / 5.45 | h −0.15 ± 0.06 |
| completion t91r5 | 82.06 / 43.63 / 6.33 | 81.86 / 43.48 / 6.36 | h −0.18 ± 0.07 |
| generation, own: FID / APD / dNN / W / log-lik. | 0.0121 / 14.94 / 0.0720 / 16.33 / 146.75 | 0.0118 / 15.23 / 0.0711 / 16.39 / 146.78 | – |
| generation, ode_sde: FID / APD / dNN / W | 0.0117 / 15.18 / 0.0736 / 16.53 | 0.0122 / 15.41 / 0.0723 / 16.52 | – |
| denoising 40 mm, MPJPE / MPVPE (190 chunks) | 15.19 / 30.36 | 15.10 / 30.41 | −0.09 [−0.12, −0.06] / +0.05 [−0.14, +0.24] |
| denoising 100 mm | 26.53 / 41.55 | 26.61 / 41.60 | +0.08 [+0.02, +0.14] / +0.05 [−0.16, +0.27] |
| EHF PA-MPJPE, one fit / Karcher (seeds 0-2) | 52.59 / 51.88 | 51.39 / 50.48 | −1.20 [−2.94, +0.50] / −1.40 [−3.24, +0.40] |

Completion gains come from the arms (h −0.56 ± 0.20 at t14, −0.60 ± 0.21 at t91r5); the other occlusions are level.
Every difference is below its task's threshold, and none is a loss beyond 0.1 mm. The APD gain of validation repeats
(+0.29 / +0.23 cm); the test FID, against the training poses, ties.

## Conclusions

- The cascade loses about 0.6 cm of APD in the band t 0.06-0.26, where its 1024x2 base makes 95 of 100 calls.
- Changing the sampler (ode_sde) hides part of the loss by over-dispersing the state at 0.26; it ties on the test.
- A band expert of kx123's recipe recovers little (0.1 cm), over either base. Capacity of the base helps: 1536x6
  recovers 0.3 cm of APD and 0.003 of FID_val, alone or under kx123's experts.
- kx123_b1536 is level with or slightly better than kx123 in all four tasks on the test, with no loss beyond 0.1 mm;
  none of its gains passes its threshold. Whether it replaces kx123 is the user's decision.
- The band experts e4 / e45 were not tested; nothing on validation asks for it.

## What it does not show

- One seed of every network and of every validation run; the FID_val half-width of one row is 0.0024.
- The FID_val gain, the reason for the test, has no counterpart on the test: the test FID is against training poses.
- The base and its width are confounded with its training: 1536x6 is the main table's MLP, not a 1536-wide copy of
  s10's recipe.
- The band experts used kx123's recipe (fine-tune 10000 iterations); a longer or regularized expert was not tried.
  dNN falls with them, which may mean samples closer to training poses rather than better ones.
- Cost: kx123_b1536's test completion took 24-30 min per occlusion at t91r5 on a shared GPU, against 12-15 for kx123
  on 2026-12-07; the GPUs were shared differently, so this is rough.

## Where things are

- Scripts (branch `experimental/generation-band`): `explore/evaluation/generation_sampler/lambda_sampler.py` (sampler
  grid, its rule and test), `noise_check.py` (section 2), `rebase_cascade.py` (kx123_b1536 and the rule of section 3),
  `band_valid.sh` / `band_test.sh` (the chains), `band_tables.py` (prints every number of sections 3 and 4 and the
  calls per band).
- Outputs: `~/data/experiments/generation_sampler/{valid,test}/` (generation rows), `noise_check*.json/log`,
  `summary.log`, `test.log`, `band_valid_gpu{0,1}.log`, `band_test_{t14,gpu0}.log`;
  `generation_b1536/valid/results.jsonl`; completion `completion/cache/valid/<row>_V4_{t14,t91r5}` and
  `completion/cache/kx123_b1536_T_{t14,t91r5}`; denoising `denoising/smc_<row>_p1_e1{,_s025,_s010}[_test]`; mesh
  recovery `hmr/valid3dpw/anneal_330_14_<row>`, `hmr/anneal_ehf_kx123_b1536`; generation test
  `posedflow_comparison/cache/kx123_b1536`.
- Models: `noise_expert/band/kx123_b1536` (Mac, workstation1, workstation2); `kx123_b1536_e4`, `kx123_b1536_e45` and
  the experts `noise_expert/rsgm_posedflow_b1536_e4{,a,b}_s10` on workstation1 only (e4a in `run_0002`; `run_0001`
  is an empty stub).
