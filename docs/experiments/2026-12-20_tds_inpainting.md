# Can twisted SMC or a Langevin corrector improve RePaint's repeats in pose completion?

## Summary

- **Neither sampler moves beyond s10's front on validation V4.** TDS is worse than RePaint at the same network calls
  (S +2.1 mm). The Langevin corrector reaches the level of t14 at a third of its calls (r = 5, c = 3: S −0.03 mm
  against t14 on kx123, −0.16 on g3 s11), but against RePaint at its own budget it moves along the front (S −0.28 mm
  on kx123, −0.63 on g3 s11; the rule asked for −0.5 in both). It is a speed-up, not a gain in accuracy.
- All S in this report use the corrected V4 front (2026-12-21: the fronts of `expert_grid.v4_fronts` had swapped
  axes, so every earlier V4 S had no APD correction; see the section of that date).
- Twisted SMC (TDS, Wu et al. 2023) is implemented for RSGM inpainting on SO(3)^J. Each hypothesis is a population
  of P particles. Each particle takes our guided (DPS) step as the proposal. The importance weights hold the ratio of
  the prior and proposal densities and a twist $\exp(-\sum_{vis} d(\hat x_0, y)^2 / (2\lambda s_j(t)))$. A population
  is resampled systematically when its ESS falls below P / 2.
- **Negative on validation V4.** Model kx123, 1000 poses, K = 10, at t91r5's budget (2000 network calls per
  hypothesis). TDS with P = 5 and no repeats is worse than RePaint r = 5 by
  - +7.7 mm in mean and +2.2 mm in best of 10, with APD +1.2 cm;
  - S ≈ +2.1 to +2.4 mm, at every twist width λ ∈ {0.003, 0.01, 0.03}, worse in mean on all four occlusions.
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
- Decision: TDS closed (user, 2026-12-20). The corrector is kept as a cheaper way to t14's point; RePaint with DPS
  stays the completion sampler, and no setting is changed without a test (2026-12-22).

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
  - S is the gain beyond s10's V4 front at equal APD: the mean of its mean and best-of-10 parts, new minus control,
    lower is better. The front covers APD 5.44-6.81 cm for the mean and 6.19-6.81 cm for best of 10, and is held
    constant outside; rows outside that range get no APD correction there, so their S is less reliable.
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
| TDS P5, λ 0.003 | 94.62 / 49.57 / 7.49 | +7.79 [+7.01, +8.58] | +2.22 [+1.51, +2.91] | +1.21 | +2.16 |
| TDS P5, λ 0.01 | 94.52 / 49.61 / 7.42 | +7.69 [+6.93, +8.42] | +2.27 [+1.52, +3.00] | +1.15 | +2.14 |
| TDS P5, λ 0.03 | 95.23 / 49.50 / 7.52 | +8.41 [+7.68, +9.13] | +2.16 [+1.38, +2.90] | +1.24 | +2.44 |

Every width is more than 2 mm worse than RePaint at the same calls, after the gain in diversity is accounted for (the
APD of TDS lies above the front, where the front is held constant). By the rule λ = 0.01 would be chosen, but it fails
the second gate at t91r5 by far (+2.14 against +0.25 mm). The main rows were not run. (First reported as S +4.98 with
the swapped front.)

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

## 2026-12-21: Langevin corrector

**Idea.** A RePaint repeat (a reverse step to t' and the noise back to t) is a geodesic Langevin step at the level t,
$x \leftarrow x \exp(\varepsilon \nabla \log p_t + \sqrt{2\varepsilon} z)$ with the guidance term, of step size
$\varepsilon = \beta\,dt$ tied to the grid. `rsgm_inpaint(..., corrector=c)` makes every repeat but the last such a
move of step c β dt: the drift, the guidance, the noise of the step and the noise back to t are scaled by c. c = 1 is
RePaint exactly (a test checks it bit for bit); the network calls do not change. This is the predictor-corrector
scheme of Song et al. (2021) on SO(3)^J with DPS.

**Setup.** V4 (validation), 1000 poses, K = 10, 400 EDM steps, guidance 0.0333 (that of t91r5) scaled by c. Grid
c ∈ {2, 3, 4} at r = 5 on kx123 (announced, workstation1 GPU0); then c = 3 on the seed control g3 s11 and r = 15, c = 3
on kx123 (t14's budget). Rule, written before: choose c by the lowest S; a gain needs S below kx123 t91r5's by more
than 0.5 mm, then the same on g3 s11. Both controls (t91r5, t14) are rows of the same model. On the Mac (100 poses,
legs, K = 10, hidden joints, deg) the corrector had looked better than t14: r5 c4 mean 10.18° against 10.56°.

| row (calls per hypothesis) | mean / best / APD | Δ mean against t91r5 [95%] | Δ best against t91r5 [95%] | S against t91r5 | S against t14 |
|---|---|---|---|---|---|
| kx123 t91r5, r 5 (2000) | 86.83 / 47.34 / 6.27 | | | 0 | |
| kx123 t14, r 15 (6000) | 81.95 / 46.80 / 5.66 | | | −0.24 | 0 |
| kx123 r5 c2 (2000) | 83.11 / 46.57 / 5.74 | −3.72 [−4.07, −3.36] | −0.77 [−1.22, −0.35] | −0.10 | +0.14 |
| kx123 r5 c3 (2000) | 81.38 / 46.96 / 5.38 | −5.45 [−6.00, −4.92] | −0.39 [−0.92, +0.16] | −0.28 | −0.03 |
| kx123 r5 c4 (2000) | 80.98 / 47.77 / 5.19 | −5.85 [−6.46, −5.21] | +0.43 [−0.22, +1.06] | −0.07 | +0.18 |
| g3 s11 r5 c3 (2000) | 81.14 / 46.85 / 5.37 | −5.58 [−6.13, −5.05] | −0.58 [−1.12, −0.05] | −0.63 | −0.16 |
| kx123 r15 c3 (6000) | 78.91 / 48.00 / 4.86 | −7.92 [−8.84, −7.04] | +0.65 [−0.17, +1.48] | −0.99 | −0.75 |

The g3 s11 row is against g3 s11's own t91r5 (86.72 / 47.43 / 6.26) and t14 (81.69 / 46.91 / 5.63).

- c = 3 has the lowest S on kx123 (−0.28 mm), below the 0.5 mm the rule asks; on g3 s11 it is −0.63. The rule is not
  met in both models. The corrector lowers the mean by 5.5 mm by lowering APD by 0.9 cm: it moves along the front.
- Against t14 the rows at r = 5 tie (−0.03 and −0.16 mm) at a third of the network calls.
- r = 15, c = 3 is −0.75 mm against t14, but its APD (4.86 cm) lies below the whole front, where nothing corrects for
  APD; it is one seed. Not taken as a gain.
- With the swapped front (before the fix) the same rows read S −2.25 / −2.92 / −2.71 against t91r5; the fix changed
  the verdict from a gain to a move along the front.

Per occlusion (kx123, mean / best of 10 / APD):

| occlusion | t91r5 | t14 | r5 c3 | r15 c3 |
|---|---|---|---|---|
| legs | 99.60 / 59.08 / 8.07 | 94.61 / 58.45 / 7.22 | 93.63 / 58.95 / 6.84 | 92.20 / 60.31 / 6.21 |
| left_leg | 77.10 / 38.19 / 6.15 | 76.39 / 40.45 / 5.48 | 73.40 / 40.30 / 5.03 | 73.04 / 42.53 / 4.52 |
| arms | 131.35 / 71.22 / 8.99 | 116.61 / 66.22 / 8.13 | 120.41 / 66.57 / 8.08 | 112.13 / 66.23 / 7.27 |
| trunk | 39.26 / 20.89 / 1.89 | 40.20 / 22.08 / 1.82 | 38.09 / 22.01 / 1.59 | 38.25 / 22.91 / 1.44 |

**Mac check** (`mac_check.py corrector`, 100 poses, legs, K = 10, deg):

| variant (calls) | s | mean | best of 10 | spread |
|---|---|---|---|---|
| t91r5 (2000) | 59 | 11.31 | 7.32 | 9.72 |
| t14 r 15 (6000) | 176 | 10.56 | 6.98 | 8.65 |
| r5 c2 (2000) | 60 | 10.65 | 6.97 | 8.82 |
| r5 c4 (2000) | 60 | 10.18 | 6.92 | 7.84 |
| r3 c5 (1200) | 40 | 10.41 | 6.95 | 8.25 |

**Conclusion.** The corrector buys more mixing at t per network call; on V4 that reaches t14's point at a third of
the cost and no further. Repeats and corrector alike trade spread for mean along the same front, as sections 21-22 of
the completion report found for the repeats. No test was run.

**The V4 front fix (2026-12-21).** `front()` in `explore/noise_expert/front_gap.py` expects points (mean, APD, best of
10); `per_pose()` returns (mean, best of 10, APD). `expert_grid.v4_fronts`, `edm2.py` and this line's `v4.py` passed
`per_pose` points unchanged, so the front was interpolated over best of 10 instead of APD and the APD correction was
always 0 (S was the plain mean of Δ mean and Δ best). `v4.py` is fixed here; `expert_grid.py` and the earlier reports
are handled by the session "Fix V4 front axes, recheck past S against the test" (branch `claude/sleepy-kapitsa-2d94c6`).
That session found that the fixed S agrees with the test no better than the old one (Kendall 0.53 against 0.46,
21 rows; pairs ordered alike 89 against 91 of 123).

## Conclusions

- At equal network calls, RePaint's repeats beat particle selection. A repeat lets the hidden joints adapt to the
  visible ones at the same noise level. Selection can only pick among what the guided step already produced, and with
  P ≤ 5 it collapses to a greedy choice.
- The degeneracy matches the HMR line: there too all particles came from one parent after the first steps.
- Closed by the user on 2026-12-20. The code stays (`particles`, `twist`, `proposal`, and `resample` with particles)
  for a later use where wall time matters more than calls.
- The Langevin corrector (`corrector = c`) reaches t14's point at a third of the calls. It is a speed-up for
  completion and possibly HMR; it does not beat the front. Using it in a test row needs the user's decision.

## What it does not show

- Only kx123 and only t91r5's budget were run on V4. P = 15 against t14 and the seed control g3 s11 were not run,
  because the gate at t91r5 failed by about 5 mm.
- TDS with repeats was measured on the Mac only: 100 poses, one occlusion, a joint-angle metric, with t14's own
  guidance (0.0599) against 0.0333 for TDS. Its S on V4 is unknown.
- Only the "dps" proposal was run on V4. Neither a larger P nor a tempered final weight was tried. Neither was a
  resampling restricted to a band of t.
- The corrector: guidance was not retuned for c (it is scaled with the step); c was not combined with repeats only
  above t_c; r15 c3 has one seed and lies outside the front; no wall times on the GPU.
- Wall times are from the Mac (MPS), from `mac_check.py`, which reproduced every error in the tables exactly. They
  were not measured on the GPUs of workstation2.

## Where things are

- **Code:** branch `experimental/tds-inpainting`, `src/hp/models/inpainting.py` (`_twisted_inpaint`,
  `systematic_resample`, `ess`). Tests are in `tests/test_inpainting.py`.
- **Scripts:**
  - `explore/evaluation/tds/smoke.py` (smoke);
  - `explore/evaluation/tds/v4.py` (V4 rows and the table of S);
  - `explore/evaluation/tds/mac_check.py` (the checks at K = 10).
- **V4 rows (validation cache):** `~/data/experiments/completion/cache/valid/tds_kx123_t91r5_tw{0.003,0.01,0.03}/`
  (Mac and workstation2) and `valid/lc_kx123_t91r5_r5_c{2,3,4}/`, `valid/lc_kx123_t91r5_r15_c3/`,
  `valid/lc_g3s11_t91r5_r5_c3/` (Mac and workstation1). The controls are `valid/kx123_V4_{t91r5,t14}/` and
  `valid/g3_1024x2_d01_s11_V4_{t91r5,t14}/`. The table of S: `python explore/evaluation/tds/v4.py summary`.
- **Servers:** the worktree `~/repos/HuProSO-tds` on workstation2 (5fb8f37; logs
  `~/data/experiments/completion/tds/grid_gpu{0,1}.log`) and on workstation1 (884f009; logs `lc_gpu0.log`,
  `lc2_gpu0.log` in the same folder).
