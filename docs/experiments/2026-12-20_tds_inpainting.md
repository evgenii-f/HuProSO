# Can twisted SMC replace or support RePaint's repeats in pose completion?

## Summary

- Twisted SMC (TDS, Wu et al. 2023) is implemented for RSGM inpainting on SO(3)^J. Each hypothesis is a population
  of P particles. Each particle takes our guided (DPS) step as the proposal. The importance weights hold the ratio of
  the prior and proposal densities and a twist $\exp(-\sum_{vis} d(\hat x_0, y)^2 / (2\lambda s_j(t)))$. A population
  is resampled systematically when its ESS falls below P / 2.
- **Negative on validation V4.** Model kx123, 1000 poses, K = 10, at t91r5's budget (2000 network calls per
  hypothesis). TDS with P = 5 and no repeats is worse than RePaint r = 5 by
  - +7.7 mm in mean and +2.2 mm in best of 10;
  - S ≈ +5.0 mm, at every twist width λ ∈ {0.003, 0.01, 0.03} and on all four occlusions.
- The populations degenerate. At the end every population has one ancestor, so in practice TDS is a greedy pick of
  the best of P particles at each step.
- Selection helps against plain DPS (mean 12.2° against 14.6° on 100 poses on the Mac), but repeats of the same
  budget help more.
- **TDS with RePaint's repeats as the move** (resample-move SMC: P = 3, r = 5, the budget of t14) was checked on the
  Mac only, 100 poses, legs, K = 10, in deg.
  - Against t91r5 at a third of the calls: mean 11.16° against 11.31°.
  - Against t14 at the same calls: 10.56°.
  - The particles add 0.15° for three times the calls. The same calls spent on more repeats add 0.75°.
  - It was not run on V4: the user closed the line.
- The one advantage is wall time. Particles run in one batch, so at the same calls TDS is faster than repeats on the
  Mac (MPS): P5 16 s against 55 s for t91r5, and P3 r5 97-109 s against 174 s for t14.
- Decision: the line is closed (user, 2026-12-20). RePaint with DPS stays the completion sampler.

## Setup

- **Motivation.** In mesh recovery (HMR line) a heuristic SMC over particles gained 1.5-4 mm Karcher error on 3DPW
  validation. Part of that gain came from the temperature, and its weights were also degenerate. The question was
  whether a principled version (TDS) replaces RePaint's repeats in completion at equal network calls.
- **Model:** the cascade kx123 (`~/data/experiments/noise_expert/band/kx123`, the baseline from 2026-12-20).
- **Sampler** (`hp.models.inpainting.rsgm_inpaint`, `particles > 1`): 400 EDM steps, DPS without replacement.
  - The guidance of t91r5 is 0.0333; t14 has 0.0599.
  - The weight of a step:
    $\log w \mathrel{+}= \log p_\theta(x_{t'} \mid x_t) - \log q(x_{t'} \mid x_t, y) + \log \tilde p_{t'}(y \mid x_{t'}) - \log \tilde p_t(y \mid x_t)$.
    The first two terms are the Gaussians of the tangent step with means apart by the guidance term.
  - At the end the weight is the twist of x itself. One particle per hypothesis is drawn by the weights, and the
    visible joints are replaced.
  - Proposal "twist" (TDS's own step along $\nabla \log \tilde p_t$) was tried only in the smoke.
- **Repeats as the move:** with `resample` = r > 1, the step runs in this order:
  1. weights and resampling;
  2. r − 1 RePaint repeats (a guided step, then noise back to t), with no weight change;
  3. the weighted step.

  This is a heuristic: a RePaint repeat keeps the twisted target only approximately. It costs r × P calls per step.
- **Budgets:**

  | setting | network calls per hypothesis |
  |---|---|
  | t91r5 (RePaint r 5) | 2000 |
  | t14 (RePaint r 15) | 6000 |
  | TDS P5 | 5 × 400 = 2000 |
  | TDS P3 r5 | 3 × 5 × 400 = 6000 |

- **Validation:**
  - V4: 1000 poses, K = 10, four occlusions, MPVPE mm and APD cm.
  - S is the gain beyond s10's V4 front at equal APD: the mean of its mean and best-of-10 parts, TDS minus control,
    lower is better.
  - Rule, written before the grid:
    - choose λ by the lowest S at t91r5;
    - then the main rows must lower S by more than 0.5 mm at t14 and raise it by no more than 0.25 mm at t91r5,
      for kx123 and g3 s11.
- **Machines:** V4 rows on workstation2 (2 GPUs, 2026-12-20); smoke and checks on the Mac (MPS).

## Results

### Smoke (Mac, 50 V4 poses, legs, K = 2; hidden joints, deg)

| variant | s | error | spread | resampled steps | ancestors at the end |
|---|---|---|---|---|---|
| t91r5 (RePaint r 5) | 18 | 11.65 | 10.38 | | |
| DPS r 1 | 5 | 13.89 | 14.20 | | |
| TDS dps P5, λ 0.01 | 6 | 11.10 | 10.19 | 0.96 | 1.0 |
| TDS dps P5, λ 0.1 | 7 | 12.74 | 10.89 | 0.59 | |
| TDS dps P5, λ 1 | 7 | 13.57 | 14.17 | 0.51 | |
| TDS twist-proposal, λ 1 | 7 | 14.18 | 13.60 | 0.04 | |

The smoke's gain over t91r5 (11.10° against 11.65°) was noise of K = 2: see the checks at K = 10 below.

### Twist grid on V4 (validation, kx123, 1000 poses, K = 10; MPVPE mm, APD cm)

| row | mean / best / APD | Δ mean [95%] | Δ best of 10 [95%] | Δ APD | S |
|---|---|---|---|---|---|
| kx123 t91r5 (control) | 86.83 / 47.34 / 6.27 | | | | |
| TDS P5, λ 0.003 | 94.62 / 49.57 / 7.49 | +7.79 [+6.99, +8.51] | +2.22 [+1.51, +2.92] | +1.21 | +5.01 |
| TDS P5, λ 0.01 | 94.52 / 49.61 / 7.42 | +7.69 [+6.92, +8.40] | +2.27 [+1.52, +3.01] | +1.15 | +4.98 |
| TDS P5, λ 0.03 | 95.23 / 49.50 / 7.52 | +8.41 [+7.61, +9.17] | +2.16 [+1.38, +2.97] | +1.24 | +5.28 |

Every width is about 5 mm worse than RePaint at the same calls, even after the gain in diversity is accounted for.
By the rule λ = 0.01 would be chosen, but it fails the second gate at t91r5 by far (+4.98 against +0.25 mm). The main
rows were not run.

Per occlusion (mean / best of 10 / APD):

| occlusion | kx123 t91r5 | λ 0.003 | λ 0.01 | λ 0.03 |
|---|---|---|---|---|
| legs | 99.60 / 59.08 / 8.07 | 107.91 / 62.13 / 9.41 | 107.92 / 62.88 / 9.32 | 109.01 / 62.16 / 9.53 |
| left_leg | 77.10 / 38.19 / 6.15 | 85.27 / 40.17 / 7.65 | 84.69 / 39.49 / 7.57 | 86.42 / 39.83 / 7.79 |
| arms | 131.35 / 71.22 / 8.99 | 142.54 / 75.09 / 10.56 | 142.38 / 75.07 / 10.46 | 142.90 / 75.52 / 10.39 |
| trunk | 39.26 / 20.89 / 1.89 | 42.77 / 20.88 / 2.34 | 43.08 / 21.00 / 2.34 | 42.61 / 20.51 / 2.36 |

TDS is worse in mean on every occlusion. Best of 10 ties only on the trunk.

### Checks on the Mac at K = 10 (legs; hidden joints, deg)

50 poses, the same poses as the smoke:

| variant (calls) | s | mean | best of 10 | spread |
|---|---|---|---|---|
| t91r5 (2000) | 55 | 11.11 | 6.62 | 9.11 |
| TDS P5, λ 0.01 (2000) | 16 | 12.17 | 7.61 | 11.25 |
| DPS r 1 (400) | 11 | 14.61 | 7.69 | 15.15 |

The order agrees with V4, so the result is not an artefact of CUDA. Selection helps over plain DPS in mean, not in
best of 10.

100 poses, repeats as the move:

| variant (calls) | s | mean | best of 10 | spread |
|---|---|---|---|---|
| t91r5 (2000) | 57 | 11.31 | 7.32 | 9.72 |
| t14 r 15 (6000) | 174 | **10.56** | **6.98** | 8.65 |
| TDS P3 r5, λ 0.01 (6000) | 109 | 11.16 | 7.44 | 9.22 |
| TDS P3 r5, λ 1 (6000) | 97 | 11.22 | 7.16 | 9.61 |

At t14's budget, the particles on top of five repeats are 0.6° behind fifteen repeats. They are only 0.15° ahead of
five repeats with a third of the calls.

## Conclusions

- At equal network calls, RePaint's repeats beat particle selection. A repeat lets the hidden joints adapt to the
  visible ones at the same noise level. Selection can only pick among what the guided step already produced, and with
  P ≤ 5 it collapses to a greedy choice.
- The degeneracy matches the HMR line: there too all particles came from one parent after the first steps.
- Closed by the user on 2026-12-20. The code stays (`particles`, `twist`, `proposal`, and `resample` with particles)
  for a later use where wall time matters more than calls.

## What it does not show

- Only kx123 and only t91r5's budget were run on V4. P = 15 against t14 and the seed control g3 s11 were not run,
  because the gate at t91r5 failed by about 5 mm.
- TDS with repeats was measured on the Mac only: 100 poses, one occlusion, a joint-angle metric, with t14's own
  guidance (0.0599) against 0.0333 for TDS. Its S on V4 is unknown.
- Only the "dps" proposal was run on V4. Neither a larger P nor a tempered final weight was tried. Neither was a
  resampling restricted to a band of t.
- Wall times are from the Mac (MPS), from `mac_check.py`, which reproduced every error in the tables exactly. They
  were not measured on the GPUs of workstation2.

## Where things are

- **Code:** branch `experimental/tds-inpainting`, `src/hp/models/inpainting.py` (`_twisted_inpaint`,
  `systematic_resample`, `ess`). Tests are in `tests/test_inpainting.py`.
- **Scripts:**
  - `explore/evaluation/tds/smoke.py` (smoke);
  - `explore/evaluation/tds/v4.py` (V4 rows and the table of S);
  - `explore/evaluation/tds/mac_check.py` (the checks at K = 10).
- **V4 rows (validation cache):** `~/data/experiments/completion/cache/valid/tds_kx123_t91r5_tw{0.003,0.01,0.03}/`.
  These are on the Mac and on workstation2. The control is `valid/kx123_V4_t91r5/`.
- **workstation2:** the worktree `~/repos/HuProSO-tds` (detached at 5fb8f37) and the logs
  `~/data/experiments/completion/tds/grid_gpu{0,1}.log`.
