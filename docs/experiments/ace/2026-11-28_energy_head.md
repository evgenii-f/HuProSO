# An energy head for RSGM: equal on the data, worse off it

Branch `experimental/energy-head` (worktree `HuProSO-energy-head`), 2026-11-28/29. Validation only; no test was run.

## Summary

- **Question.** Can the score of RSGM be the gradient of an energy, $s = -\nabla_x \tilde E_\theta(x,t)$, with the
  network of `fact_RDW` as the energy (alone, or added to the interpretable P+L energy), and keep the network's
  quality in completion, generation and denoising? A model with such an energy would rank poses, give a density, and
  allow MCMC corrections.
- **On the data it is as good as the network or better.** Validation DSM loss: R alone 5.905, P+L+R 6.013, the energy
  of a two-head model 5.877, against 5.951 for the network. Paired by noise band, the energy is never worse than the
  network and better at $s < 10^{-3}$ (two-head energy −1.00 [−1.17, −0.83]). Generation (harness): 14.87° against
  14.86°.
- **In completion it loses 3.4–3.9 mm**, all of it made at $s < 0.04$. Inpainting t81, 200 poses, K = 10: R +3.74
  [+2.11, +5.43] mm, two-head energy +3.40 [+2.13, +4.68]. With R only at $s < 0.04$ it is +4.15; with R only at
  $s \ge 0.04$ it is −0.13 [−0.35, +0.10]. The seed spread of the base network is about 0.7 mm.
- **In denoising at 100 mm it loses about 11 mm.** At 40 mm it is level. DPoser's SDS, 100 sequences: R +11.97
  [+11.17, +12.78] mm, two-head energy +10.68, while the direct score of the same two-head trunk is +0.09. A
  conservative score is as good as a direct one on $p_t$ and much worse off the data.
- **A two-head model (one trunk, energy and direct score, joint DSM loss) does not help either head.** Direct score:
  inpainting +0.77 [−0.20, +1.76], generation −0.06°, denoising +0.00 / +0.09. The rule written before it ran fails:
  no head is better than the network by more than 0.7 mm in inpainting.
- **The network knows which of its completions are good.** Its own ODE log-likelihood picks among its 10 hypotheses
  as well as the Fisher energy: 76.67 against 76.43 mm, +0.24 [−1.88, +2.25]. The heads pick worse: 78.3–79.0 mm. Much
  of this gain is mode-seeking, which even a perfect sampler would show. It is not evidence of a broken sampler.
- **Reweighting generation by the Fisher energy does not help.** Of 20,000 network samples, 5000 drawn by
  $e^{-\beta E}$ or with the top 5–20% of E removed change Wasserstein by at most −0.1° (noise), while APD falls and
  FID rises 1.3–7×. E tracks how rare a pose is (Spearman +0.90 with the distance to the nearest validation pose), not
  whether it is wrong.
- **Decision.** The energy head is closed as a replacement for the network's score. Fine-tuning the network by the
  Fisher energy is not pursued. Natural-parameter heads (Fisher's variant B) are not supported: the network ranks as
  well as the energy.

## Setup

- **Reference.** `fact_RDW` s10 (`~/data/experiments/factorial/rsgm_posedflow_fact_RDW_s10/run_0001`, EMA weights);
  its noising and sampler are used by every energy. Settings and poses as in the line ([ACE README](README.md)).
- **Energy heads** (`explore/ace_energy/embedding.py`, `Embedded`):
  - **P+L+R:** `--residual`, the P+L energy (`energy_b_rich_products_jd_r0.001.pt`) plus R.
  - **R:** `--no-linear`, the network alone.
  - **Two heads:** `--no-linear --two-head`, one trunk whose output 0 is E and outputs 1–57 a direct scaled score r.
    The loss is $\mathcal{L}_{\text{DSM}}(-\nabla E) + \mathcal{L}_{\text{DSM}}(r)$ on the same draws.
  - R is the TimeResNet of `fact_RDW` (width 1024, 2 blocks, dropout 0.1, t at the input), its last layer zero at init.
  - Training on workstation1, GPU 0: 30,000 steps, batch 4096, AdamW (lr 2e-3, weight decay 1e-5), step schedule
    (×0.5 at 70%), clip 1.0, EMA 0.999; about 1.5 h.
- **Evaluation, all validation:**
  - **Inpainting:** t81 (DPS), `complete.py`, 200 poses, K = 10, 4 occlusions; paired against the network on the same
    poses (`diag2/inpaint_network_rank.pt`, 85.84 mm). `--band S_LO S_HI` uses the energy only in that band of s and
    the network elsewhere. `--head` picks a head of a two-head model; `band` is the energy at s ≥ 0.04 and r below.
  - **Generation:** `generate.py`, 5000 samples, seeds 0–3 (`--seed`, the harness's own seed).
  - **Denoising:** `denoise.py`, DPoser's SDS with the settings tuned for RSGM 512x4 c10 (`scripts/evaluate_denoising.py`,
    `SDS`), 100 validation sequences, workstation1.
  - **Loss by band:** `band_loss.py`, 60,000 draws of validation poses, paired.
  - **Ranking:** `likelihood_rank.py`, the network's 10 hypotheses per pose (`diag2/inpaint_network_rank.pt`).
  - **Reweighting:** `fisher_resample.py`, 20,000 network samples (`generate.py --samples 20000 --out`).

## Results

### Loss and generation of the heads

| model | valid DSM loss | Wasserstein (°) | precision (°) | FID_val | APD (cm) |
|---|---|---|---|---|---|
| network | 5.951 | 14.86 | 12.79 | 0.0337 | 14.88 |
| P+L+R | 6.013 | 14.95 | 12.96 | 0.0328 | 15.13 |
| R | 5.905 | 14.87 | 12.67 | 0.0355 | 14.70 |

The loss is on the 5000 validation draws of `embedding.py`. Generation is one harness run (`head/generate.log`). On
the data the heads match the network. Both trainings had single batches with losses up to about 1e5. In P+L+R they
dominate the running mean of the training loss (`head_pl.log`), but not the validation loss.

### Loss by noise band (paired, 60,000 validation draws)

| s band | draws | network loss | R − network | two heads: energy − network | two heads: score − network |
|---|---|---|---|---|---|
| [0, 0.001) | 842 | 52.49 | −0.54 [−0.71, −0.37] | −1.00 [−1.17, −0.83] | +0.03 [−0.12, +0.18] |
| [0.001, 0.004) | 951 | 40.79 | −0.13 [−0.29, +0.03] | −0.47 [−0.64, −0.31] | +0.11 [−0.03, +0.25] |
| [0.004, 0.01) | 1193 | 32.33 | −0.07 [−0.20, +0.06] | −0.11 [−0.24, +0.02] | +0.05 [−0.05, +0.16] |
| [0.01, 0.04) | 3042 | 21.72 | +0.02 [−0.04, +0.08] | −0.02 [−0.08, +0.04] | +0.02 [−0.03, +0.07] |
| [0.04, 0.4) | 13471 | 8.65 | −0.01 [−0.03, +0.01] | −0.06 [−0.08, −0.05] | +0.01 [+0.00, +0.02] |
| [0.4, ∞) | 40501 | 1.33 | −0.03 [−0.04, −0.03] | −0.04 [−0.05, −0.04] | +0.02 [+0.01, +0.02] |

The target's noise cancels in the paired difference, so this compares the squared errors to the true score. The
energies are never worse than the network on $p_t$, and best at the smallest s. The same check on training poses put
R +0.9 above the network at $s < 0.004$: the network fits the training poses more closely there.

### Inpainting (t81, 200 poses, K = 10, MPVPE mm; paired against the network)

| model | mean | best of 10 | APD (cm) | − network, mean | legs | arms | trunk |
|---|---|---|---|---|---|---|---|
| network | 85.84 | – | – | – | – | – | – |
| P+L+R | 89.73 | 49.21 | 6.64 | +3.89 | | | |
| R | 89.58 | 49.37 | 6.69 | +3.74 [+2.11, +5.43] | +6.40 | +0.05 | +2.70 |
| R at s < 0.04 only | 89.99 | 49.22 | 6.71 | +4.15 [+2.83, +5.48] | +6.24 | +2.31 | +2.56 |
| R at s ≥ 0.04 only | 85.71 | 47.02 | 6.29 | −0.13 [−0.35, +0.10] | −0.01 | −0.57 | −0.01 |
| two heads: energy | 89.24 | 48.19 | 6.74 | +3.40 [+2.13, +4.68] | +6.07 | +3.05 | +0.34 |
| two heads: score | 86.60 | 47.84 | 6.31 | +0.77 [−0.20, +1.76] | +1.07 | +0.77 | +0.23 |
| two heads: band | 86.55 | 47.59 | 6.33 | +0.71 [−0.31, +1.75] | +1.05 | +0.46 | +0.22 |

Without DPS (replacement of the visible joints), R gives 104.56 against 102.39 mm for the network, +2.17 [+1.16, +3.23].
So the guidance's derivative of the score is not the whole cause. The gap is made at $s < 0.04$, where the loss on
$p_t$ is equal or better: the inpainting trajectories leave the data there.

### Generation, seeds 0–3 (5000 samples; mean over the seeds)

| model | Wasserstein (°) | precision (°) | FID_val | APD (cm) | W − network, per seed |
|---|---|---|---|---|---|
| network | 14.56 | 12.03 | 0.0378 | 14.87 | – |
| two heads: energy | 14.78 | 12.37 | 0.0342 | 15.32 | +0.18, +0.29, +0.17, +0.24 |
| two heads: score | 14.50 | 11.94 | 0.0389 | 14.71 | −0.09, −0.02, −0.10, −0.04 |
| two heads: band | 14.53 | 12.02 | 0.0363 | 15.00 | −0.06, +0.04, −0.09, −0.01 |

R at s ≥ 0.04 with the network below (seeds 0–3) gives W −0.15, −0.09, −0.15, −0.08, but precision −0.2 to −0.3 and
FID +0.002 to +0.004, with APD −0.16 to −0.32 cm (`generate_band_0.04_inf*.log`). Its samples are slightly more
concentrated, not better. The network's own rows differ between runs (14.86 in `generate.log`, 14.65 at seed 0 later),
so only rows of one run are compared.

### Denoising (DPoser's SDS, 100 validation sequences, MPJPE mm; paired against the network)

| model | 40 mm | 100 mm |
|---|---|---|
| network | 18.66 | 30.84 |
| two heads: energy | +0.06 [−0.04, +0.16] | **+10.68 [+10.04, +11.30]** |
| two heads: score | +0.00 [−0.05, +0.06] | +0.09 [+0.02, +0.16] |
| R | +0.17 [+0.05, +0.30] | **+11.97 [+11.17, +12.78]** |

SDS works at $t \le 0.06$, below $s = 0.04$, so band equals score here and was not run. At 100 mm the optimization
passes through poses far from the data, and there $-\nabla E$ fails while the direct score of the same trunk does not.

### The rule of the two-head model (written before its training)

| head | inpainting: better than the network by > 0.7 mm | generation: W ≤ +0.1° | denoising: ≤ +0.3 mm |
|---|---|---|---|
| energy | +3.40, fails | +0.22, fails | +0.06 / +10.68, fails |
| score | +0.77, fails | −0.06, passes | +0.00 / +0.09, passes |
| band | +0.71, fails | −0.03, passes | as score |

### Ranking the network's 10 hypotheses (200 poses, MPVPE of the chosen one, mm)

| ranked by | left leg | legs | arms | trunk | mean | − mean of K |
|---|---|---|---|---|---|---|
| none (mean of K) | 82.85 | 102.75 | 115.91 | 41.83 | 85.84 | – |
| the network's ODE log p | 70.79 | 89.73 | 106.04 | 40.11 | 76.67 | −9.17 [−11.25, −7.14] |
| Fisher ML D^{2,3} (`pl/energy_bm_w123.pt`) | 71.55 | 89.97 | 103.88 | 40.32 | 76.43 | −9.41 [−11.36, −7.55] |
| mean of the two ranks | 71.58 | 89.93 | 105.11 | 38.55 | 76.29 | – |
| two heads: energy at s = 0.002 | | | | | 78.32 | −7.51 [−9.51, −5.49] |
| R at s = 0.002 | | | | | 78.75 | −7.09 [−9.28, −4.88] |
| P+L+R at s = 0.002 | | | | | 78.98 | −6.86 [−8.84, −4.65] |

- log p against Fisher: +0.24 [−1.88, +2.25]. The mean of the two ranks against Fisher: −0.14 [−1.59, +1.29].
- The two pick the same hypothesis in 23–42% of poses, and the oracle of the two would give 68.62 (a bound, not a
  method). They pick differently, but equally well, and their ranks do not combine.
- The heads' ranking at s = 0.02 is 1.4–1.8 mm worse than at s = 0.002. Each head ranking its own completions at
  s = 0.002: R 81.26, P+L+R 80.85 (`inpaint_head_*.pt`).
- How to read the gain: a random draw of the posterior is farther from the truth than its mode, even for an exact
  sampler (for a Gaussian, $\mathbb{E}\|x - x^\*\|^2$ is $2\sigma^2 d$ against $\sigma^2 d$). A ratio of
  85.84 / 76.5 ≈ 1.12 is compatible with that.

### Reweighting the network's samples by the Fisher energy (5000 of 20,000)

| draw | E mean (nats) | Wasserstein (°) | precision (°) | FID_val | APD (cm) | dNN |
|---|---|---|---|---|---|---|
| uniform | −3484.7 | 14.49 | 11.97 | 0.0378 | 14.69 | 0.0732 |
| β·std(E) = 0.5 | −3489.7 | 14.42 | 10.94 | 0.0729 | 13.00 | 0.0652 |
| β·std(E) = 1 | −3492.6 | 14.68 | 10.23 | 0.1114 | 11.91 | 0.0600 |
| β·std(E) = 2 | −3495.8 | 15.16 | 9.25 | 0.1850 | 10.52 | 0.0529 |
| β·std(E) = 4 | −3498.3 | 15.79 | 8.72 | 0.2766 | 9.42 | 0.0480 |
| top 5% of E removed | −3487.0 | 14.43 | 11.51 | 0.0499 | 14.00 | 0.0695 |
| top 10% removed | −3488.5 | 14.39 | 11.20 | 0.0620 | 13.47 | 0.0673 |
| top 20% removed | −3490.6 | 14.43 | 10.71 | 0.0838 | 12.64 | 0.0644 |

- The pool's E: mean −3484.4, std 15.9 nats. For 5000 validation poses: −3473.1, std 25.2.
- Spearman correlation of E and the distance to the nearest validation pose: +0.90. The mean distance is 0.066 for
  the lowest 10% of E and 0.157 for the highest 10%.
- Validation poses have APD 16.30 cm. The network is already narrower, and reweighting narrows it further.

## Conclusions

1. **A conservative score fits $p_t$ as well as a direct one but generalizes worse off the data.** The energy heads
   match or beat the network's loss in every band. They lose where the sampler leaves the data: at small noise in
   inpainting (+3.4–4.2 mm), and far from the data in denoising at 100 mm (+11 mm). The direct score of the same trunk
   loses neither. The same limit held for the linear ACE energies (92% of their gap below $s = 0.04$): it does not
   depend on the size of the energy.
2. **Joint training does not transfer the energy's lower loss to the direct score.** The direct head ends at the
   network's level (inpainting +0.77, within the seed spread), not above it.
3. **The interpretable energies hold no information about completions that the network lacks.** The network's
   likelihood ranks like the Fisher energy. So natural-parameter heads (variant B of the Fisher line) are not
   motivated by ranking.
4. **The Fisher energy measures how typical a pose is.** Used as a reward or a filter it narrows the samples. Fine-
   tuning the network by it is not pursued.
5. **Closed:** the energy head as the score of RSGM (P+L+R, R, two heads), fine-tuning by the Fisher energy.

## What it does not show

- One training per model (seed 0). The seed spread of the heads was not measured; that of the base network is about
  0.7 mm in inpainting.
- Only t81 inpainting and DPoser's SDS, with settings tuned for the network. Settings tuned for an energy might move
  its numbers (for P+L, tuning moved inpainting by 0.3 mm).
- MALA or other Metropolis corrections with the head's energy were not tried, and neither were a gradient penalty or
  training on off-data points (distillation of the network's score into the energy, discussed, not run).
- The ranking compares one pose per occlusion with the mean of K. A calibration check (the rank of the truth's log p
  among its hypotheses) would tell how much of the gain is mode-seeking. It was proposed, not run.
- The reweighting tests unconditional generation only, not completion with visible joints.

## Where things are

- **Runs:** `~/data/experiments/ace/head/` (Mac; trainings also on workstation1 in the same path).
  - Fits: `energy_head_pl.pt`, `energy_head_r.pt`, `energy_two_head.pt` with `.json` and logs `head_pl.log`,
    `head_r.log`, `two_head.log`.
  - Inpainting: `inpaint_head_{pl,r}`, `inpaint_head_r_band_0_0.04`, `inpaint_head_r_band_0.04_inf`,
    `inpaint_head_r_nodps`, `inpaint_network_nodps`, `inpaint_two_head_{energy,score,band}` (`.pt`, `.log`).
  - Generation: `generate.log`, `generate_band_0.04_inf.log` (seed 0), `generate_band_0.04_inf_seed{1,2,3}.log`,
    `generate_two_head_seed{0..3}.log`.
  - Denoising: `denoise_two_head.{pt,log}` (from workstation1).
  - Checks: `band_loss.log`, `likelihood_rank.{pt,log}` (log p per hypothesis), `pool_network/network.pt` (20,000
    samples), `fisher_resample.log`, `fisher_resample_trim.log`.
- **Network hypotheses:** `~/data/experiments/ace/diag2/inpaint_network_rank.pt`.
- **Scripts** (`explore/ace_energy/`): `embedding.py`, `complete.py`, `generate.py`, `denoise.py`, `band_loss.py`,
  `likelihood_rank.py`, `fisher_resample.py`, `inspect_energy.py`.
