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
- **2026-12-23, selection of finished samples** (section of that date). Collapsing clusters of the hypotheses is
  worse than the spread dial: there are no modes with removable noise. 30 samples of t91r5 reduced to 10 cluster
  centres improve best of 10 by about 3 mm against their own samples (V4 and test). The exact density of the model
  ranks samples beyond their geometry. At the same sampler calls none of it beats 15 repeats in the mean on the
  test (first 1000 poses): the best variant on V4 (mean equal, best of 10 −3.3 mm) is there 3.0 mm worse in mean
  and 1.9 mm better in best of 10. A crossover by limbs is ruled out: hybrids of two samples are 6 nats (legs)
  and 19 nats (arms) less likely for the model than the samples. SMC in completion closed (user, 2027-01-02).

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

## 2026-12-23: selection and reduction of finished samples

**Question.** An SMC seeks modes, which hurt completion when it was done inside the sampler (TDS above). Can the
same parts be used on the finished samples of inpainting + DPS instead: collapse the noise inside modes, reduce N
samples to K well-placed hypotheses, or weight the samples by the density of the model?

### Setup

- Model kx123, samples of t91r5 (r = 5 repeats, guidance 0.0333, 2000 network calls per sample). Everything is
  compared with t14 (r = 15, 6000 calls per hypothesis), the same sampler calls as 30 samples for 10 hypotheses.
- **Validation V4**, 1000 poses × 4 occlusions, K = 10, MPVPE in mm, APD in cm, unless a table says test.
- **Spread dial.** Hypotheses moved along geodesics towards their Karcher mean,
  $x_k(\tau) = m \exp(\tau \log(m^{-1} x_k))$. It lowers the APD and the mean and raises best of K. Two sets of
  hypotheses are compared at the same APD, the wider one dialled down; differences are paired over the poses, with
  95% bootstrap intervals.
- **Clusters.** k-means (farthest-point start) on the positions of the hidden joints; the hypothesis of a cluster is
  the Karcher mean of its members.
- **Density.** $\log p_t(\text{pose})$ of kx123 (weights_ema) by the probability-flow ODE from t to 1 (100 midpoint
  steps, exact divergence), at the model's eps = 0.0002 and at the smoothed levels t = 0.01 and 0.03. The visible
  joints of a hypothesis are those of the truth, so differences within a pose are those of
  $\log p(\text{hidden} \mid \text{visible})$. The calls of the density are not counted in any budget below.
- Rows: `kx123_V4_t91r5` and `kx123_V4_t14` (cached), and a new row with 30 samples per pose, `kx123_V4_t91r5_k30`
  (mean 86.73 mm, best of 30 37.79 mm, APD 6.28 cm; its first 10 samples are the row `kx123_V4_t91r5`).
- Rules were written in the docstrings of the scripts before each run; they are quoted with the results.

### Is there noise inside modes to remove?

Clusters of the 10 hypotheses collapsed to their centres, against the spread dial of the same row at the same APD
(`kx123_V4_t91r5`: 86.83 / 47.34 / 6.27).

| clusters | APD | Δ mean [95%] | Δ best of 10 [95%] |
|---|---|---|---|
| 2 | 2.82 | +3.40 [+3.22, +3.59] | +6.68 [+6.17, +7.19] |
| 3 | 4.15 | +2.82 [+2.69, +2.96] | +6.23 [+5.83, +6.63] |
| 4 | 4.92 | +2.05 [+1.95, +2.14] | +4.86 [+4.55, +5.17] |
| 6 | 5.72 | +0.93 [+0.89, +0.98] | +2.44 [+2.26, +2.62] |
| 8 | 6.10 | +0.30 [+0.28, +0.32] | +0.89 [+0.79, +0.98] |

Collapsing clusters is worse than the plain dial at every number of clusters and on every occlusion (same on
`kx123_V4_t14`). On synthetic Euclidean data with three true modes the same procedure beats the dial in best of K,
so the test can see modes; on the real hypotheses it sees none. The hypotheses look like one elongated cloud: the
largest 2 directions hold 82-94% of the variance of the hidden joints, the error grows steadily with the distance
from the centre (75.8 mm for the most central hypothesis, 113.2 mm for the least), and the best of 10 is the least
central one as often as the most central one (12.1% against 8.4%).

### Fewer, better placed hypotheses

m centres of the clusters of the 10 hypotheses against m of the 10 at random, at the same APD:

| row | m | Δ mean [95%] | Δ best of m [95%] |
|---|---|---|---|
| kx123_V4_t91r5 | 3 | −1.70 [−2.27, −1.12] | −5.60 [−6.07, −5.11] |
| kx123_V4_t91r5 | 5 | −1.10 [−1.48, −0.73] | −3.56 [−3.87, −3.22] |
| kx123_V4_t91r5 | 7 | −0.77 [−0.99, −0.54] | −2.14 [−2.31, −1.95] |
| kx123_V4_t14 | 5 | −1.19 [−1.46, −0.94] | −3.13 [−3.40, −2.86] |

Centres cover the cloud better than random members. For the protocol's K = 10 this needs more samples: N samples
of t91r5 reduced to 10 centres. Rule: the reduction goes on if 30 → 10 at t14's APD has a mean that is not worse
than t14's and a lower best of 10.

| hypotheses | calls | at t14's APD (5.66): Δ mean | Δ best of 10 | at the row's APD (6.27): Δ mean | Δ best of 10 |
|---|---|---|---|---|---|
| first 10 | 2000 | +2.29 [+1.43, +3.13] | +0.85 [+0.12, +1.59] | 0 | 0 |
| 20 → 10 | 4000 | +1.95 [+1.11, +2.82] | −1.11 [−1.78, −0.46] | −0.55 [−0.99, −0.14] | −2.55 [−3.01, −2.11] |
| 30 → 10 | 6000 | +2.21 [+1.34, +3.11] | −1.52 [−2.17, −0.83] | −0.38 [−0.93, +0.16] | −3.22 [−3.71, −2.73] |

The rule is not met: at the same sampler calls the reduction has a better best of 10 than t14 (−1.5 mm) and a worse
mean (+2.2 mm). The reduction buys best of 10, repeats buy the mean.

### Does the density of the model tell hypotheses apart?

| level t | log p, truth | log p, hypotheses | truth below all 10 hypotheses | Spearman of log p with MPVPE |
|---|---|---|---|---|
| 0.0002 | 141.34 | 146.30 | 39.0% | −0.24 [−0.25, −0.22] |
| 0.01 | 137.85 | 141.44 | 34.8% | −0.20 [−0.21, −0.19] |
| 0.03 | 127.96 | 129.97 | 26.1% | −0.16 [−0.18, −0.15] |

log p in nats, relative to the uniform distribution; "below all 10" would be 9.1% if the truth looked like one more
sample. The hypotheses sit in denser places than the truth.

Selection of 5 of the 10 hypotheses (rule: the density knows more than the samples if the 5 of highest log p have a
lower mean than 5 at random and a best of 5 that is not worse, which the 5 most central do not have):

| chosen | mean | best of 5 | Δ mean against random | Δ best against random | at the same APD: Δ mean | Δ best of 5 |
|---|---|---|---|---|---|---|
| 5 at random | 86.83 | 55.49 | | | | |
| 5 most central | 78.96 | 60.46 | −7.87 [−8.33, −7.41] | +4.96 [+4.37, +5.56] | +0.31 [−0.23, +0.86] | +2.43 [+1.76, +3.09] |
| highest log p, t = 0.0002 | 79.75 | 54.83 | −7.08 [−7.59, −6.60] | −0.66 [−1.16, −0.18] | −1.88 [−2.51, −1.29] | −1.22 [−1.94, −0.51] |
| highest log p, t = 0.01 | 80.92 | 55.83 | −5.91 [−6.40, −5.40] | +0.34 [−0.18, +0.83] | −0.73 [−1.33, −0.12] | −0.22 [−0.92, +0.47] |
| highest log p, t = 0.03 | 82.06 | 56.71 | −4.77 [−5.30, −4.28] | +1.22 [+0.64, +1.76] | +0.24 [−0.39, +0.87] | +0.73 [−0.01, +1.44] |

"At the same APD": against the first 5 hypotheses dialled to the APD of the selection. The rule is met at the exact
density only. Most of the −7 mm is narrowing; beyond the dial the exact density gains 1.9 mm in mean and 1.2 mm in
best of 5, and the gain is gone when the density is smoothed over 0.03.

### Selection by density at K = 10

The exact density of all 30 samples. Rule: the selection goes on if 30 → 10 against t14 at the same APD gains in one
of the mean and best of 10 and does not lose in the other. The last row (the 20 of highest log p, then 10 centres of
their clusters) was read next to it, not by the rule.

| hypotheses | sampler calls | mean | best of 10 | APD | against t14 at the same APD: Δ mean | Δ best of 10 |
|---|---|---|---|---|---|---|
| first 10 | 2000 | 86.83 | 47.34 | 6.27 | | |
| kx123_V4_t14 | 6000 | 81.95 | 46.80 | 5.66 | | |
| 20 → 10 by log p | 4000 | 79.31 | 47.60 | 4.78 | +0.90 [+0.05, +1.72] | +0.19 [−0.56, +0.90] |
| 30 → 10 by log p | 6000 | 77.90 | 48.57 | 4.37 | +0.94 [+0.09, +1.80] | +0.57 [−0.24, +1.39] |
| 30 → 20 by log p, then 10 centres | 6000 | 81.93 | 43.50 | 5.84 | −0.02 [−0.79, +0.72] | −3.30 [−4.01, −2.62] |

The rule is not met for 30 → 10 by log p. The last row has t14's mean and a best of 10 that is 3.3 mm lower; its
APD is above t14's, so it is compared with t14 itself.

### The same on the test (first 1000 test poses, run once)

Differences between models have been about twice as large on the test as on V4 (rows of the completion cache: s10
against kx123 at t14 is +3.3 mm in mean on V4 and +7.3 mm on the test), so the row of 30 samples and its density
were computed once on the first 1000 test poses, `kx123_T_t91r5_k30`, against the first 1000 poses of
`kx123_T_t14`. Its first 10 samples are the first 1000 poses of the row `kx123_T_t91r5`.
Nothing was chosen by it. Rule, written before the run: what V4 showed holds on the test if "30 → 20 by log p, then
10 centres" against `kx123_T_t14` has a lower best of 10 and a mean that is not worse.

| hypotheses (TEST, first 1000 poses) | sampler calls | mean | best of 10 | APD |
|---|---|---|---|---|
| first 10 | 2000 | 85.08 | 45.61 | 6.61 |
| kx123_T_t14 | 6000 | 77.26 | 43.55 | 5.73 |
| 20 → 10 by log p | 4000 | 76.45 | 44.27 | 5.23 |
| 30 → 10 by log p | 6000 | 74.36 | 44.19 | 4.84 |
| 30 → 20 by log p, then 10 centres | 6000 | 80.28 | 41.70 | 6.25 |

Differences at the same APD, V4 and test side by side (the last row against t14 itself on both: its APD is above
t14's, by 0.18 cm on V4 and by 0.52 cm on the test):

| hypotheses | against t14: Δ mean, V4 | Δ mean, test | Δ best of 10, V4 | Δ best of 10, test |
|---|---|---|---|---|
| first 10 | +2.29 | +4.04 [+3.19, +4.82] | +0.85 | +2.20 [+1.52, +2.81] |
| 30 → 10 centres | +2.21 | +4.60 [+3.79, +5.36] | −1.52 | +0.25 [−0.37, +0.86] |
| 30 → 10 by log p | +0.94 | +0.78 [+0.07, +1.49] | +0.57 | +0.32 [−0.29, +0.92] |
| 30 → 20 by log p, then 10 centres | −0.02 | +3.02 [+2.29, +3.70] | −3.30 | −1.85 [−2.46, −1.28] |

| hypotheses | against the first 10: Δ mean, V4 | Δ mean, test | Δ best of 10, V4 | Δ best of 10, test |
|---|---|---|---|---|
| 30 → 10 centres | −0.38 | +0.29 [−0.15, +0.73] | −3.22 | −2.97 [−3.43, −2.53] |
| 30 → 10 by log p | −1.70 | −3.56 [−4.04, −3.04] | −1.13 | −2.47 [−2.98, −1.92] |
| 30 → 20 by log p, then 10 centres | −3.06 | −3.23 [−3.61, −2.85] | −4.05 | −3.91 [−4.34, −3.47] |

The rule is not met on the test: the best of 10 is 1.9 mm lower, the mean is 3.0 mm worse. Against their own
samples the effects carry over (the centres) or double (the density). What changes is the value of repeats: going
from 5 to 15 repeats is worth 2.3 mm of mean beyond narrowing on V4 and 4.0 mm on the test, and no reordering of
5-repeat samples closes that. The closest is 30 → 10 by log p, 0.8 mm behind t14 in mean at the same sampler calls.

### A crossover by body parts: are the hidden limbs independent? (validation V4)

A block resampling inside an SMC (the left limb of one particle with the right limb of another) would remove the
collapse of the populations seen with TDS, but it is sound only if the hidden parts are close to independent given
the visible joints. A hybrid of two samples of one pose tests that: part A of sample k with part B of sample k + s,
30 hybrids per pose from the first 10 samples of `kx123_V4_t91r5_k30`. If the samples come from the model's
posterior, the mean log p of the hybrids minus that of the samples is minus the mutual information of the parts (and
a KL term), zero only for independent parts. The mean MPVPE cannot test it: it is a sum over the parts.

Rule, written before the run: block resampling by limb is built next if, for legs and for arms, the hybrids are
below their parents by less than half of the spread (standard deviation) of log p among the samples of a pose.

| split | hybrid minus the mean of its parents, nats [95%] | spread among the samples (sd) | drop / spread | hybrid below all 10 samples (9.1% if one more sample) | Δ best of 10, mm [95%] |
|---|---|---|---|---|---|
| legs: left / right | −6.09 [−6.24, −5.93] | 4.36 | 1.39 | 39.6% | +3.13 [+2.43, +3.83] |
| arms: left / right | −18.60 [−18.98, −18.24] | 6.03 | 3.08 | 76.8% | +10.51 [+9.26, +11.74] |
| trunk: spine / shoulders | −1.38 [−1.44, −1.32] | 2.19 | 0.63 | 20.0% | +0.01 [−0.01, +0.02] |

The rule is not met. The hidden limbs depend on each other strongly: a hybrid of the legs is as far below the
samples as the truth is (−6.3 nats), a hybrid of the arms three times as far. The best of 10 of the hybrids is worse
by 3 mm (legs) and 10.5 mm (arms) with the same mean, so a sample that is good in one limb tends to be good in the
other: the dependence is in the coarse structure, not at the seams. The split of the trunk, read next to the rule,
is the closest to independent.

### Conclusions of this section

- Mode seeking as a collapse of the hypotheses does not help: there are no modes with removable noise at K = 10.
- Reduction to cluster centres improves the coverage (best of 10 by about 3 mm against the same samples, on V4 and
  on the test) and leaves the mean to the sampler.
- The exact density of the model ranks the samples beyond what their geometry gives, more strongly on the test than
  on V4. It is expensive as computed here and was not counted.
- At the same sampler calls none of the variants is better than 15 repeats on the test in the mean; the mean is the
  measure that decides. Inpainting with repeats stays ahead even with the density counted as free, so a cheaper
  density would not change this.
- **Decision (user, 2026-12-23): the line is closed.** RePaint with DPS and repeats stays the completion sampler.
  Selection on top of samples of 15 repeats, against more repeats at that larger budget, was not run.
- A crossover by limbs (block resampling) is not built: the hidden limbs are far from independent for the model.
- **Decision (user, 2027-01-02): SMC and its genetic variant in completion are closed.**

### What this section does not show

- One model, one seed of the sampler. The test numbers are the first 1000 of the 5000 test poses (levels there are
  about 3 mm above the whole test for `kx123_T_t14`: 77.26 against 74.41 mm).
- The cost of the density in network calls was not measured (wall time on a GPU of workstation1: 120 000 poses in
  6 minutes).
- The last row of the selection has a wider APD than t14 and was not dialled down to it, so part of its +3.0 mm in
  mean on the test is spread.
- The hybrids: their drop of log p is the dependence of the parts only if the samples come from the model's
  posterior; the samples are denser than the truth, so the size in nats may be overstated. Samples of 5 repeats only.
- Not tried: the reduction or the weight inside the sampler (at a middle noise level), on samples of 15 repeats, or
  together with the Langevin corrector; a cheaper density (fewer steps, a stochastic divergence).
- The test rows of these variants have now been looked at; a later test of one of them is not a first look.

### Where this section's things are

- **Branch** `experimental/smc-modes`; **scripts** in `explore/evaluation/smc_modes/`: `cluster_dial.py`
  (`synthetic`, `rows`, `centrality`, `quantize`), `reduce.py` (`run`, `summary`), `density_rank.py` (`run`,
  `summary`, `front`, `select`), `hybrids.py` (`run`, `summary`); `--split test --poses 1000` for the test. The
  commands are in the docstrings.
- **Rows:** `~/data/experiments/completion/cache/valid/kx123_V4_t91r5_k30/` and
  `cache/test_first1000/kx123_T_t91r5_k30/` (Mac and workstation1).
- **Outputs and logs:** `~/data/experiments/completion/smc_modes/` on the Mac: `cluster_dial*.log`,
  `centrality.log`, `quantize.log`, `synthetic.log`, `reduce_k30.log`, `density_rank.log`, `density_front.log`,
  `density_select.log`, `reduce_test_first1000.log`, `select_test_first1000.log`, `hybrids.log`, and the per-pose
  `.pt` files of each (`density_*.pt` hold the log p of every sample).
- **Server:** the runs were made in a worktree `~/repos/HuProSO-smc-modes` on workstation1 (ed71272), removed
  when the line was closed; the rows, outputs and logs stay under `~/data/experiments/completion/` there.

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
