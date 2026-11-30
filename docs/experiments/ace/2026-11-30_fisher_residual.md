# The network as a correction to the Fisher score

Plan and rule written on 2026-11-30, before any training of the model. Results are added below when the runs are done.

## Question

Does RSGM generalize better at small noise when its network only corrects the score of a fixed pairwise matrix-Fisher
energy? The completion gap of every energy of this line, and the energy head of RSGM, is made at s < 0.04
([energy head](2026-11-28_energy_head.md)); the Fisher energy fitted by maximum likelihood is mass-covering and was the
best judge of hypotheses ([Fisher and Boltzmann](2026-11-27_fisher_boltzmann.md)).

## Model

`fisher_RDW` (`scripts/train_rsgm_posedflow.py`): the network of `fact_RDW` (TimeResNet 1024 x 2, residual,
dropout 0.1, c10, 30,000 steps of 4096 poses, DSM with the std weighting), with

$$s_\theta(x, t) = a(s)\,\bigl(-\nabla_x E_F(x)\bigr) + r_\theta(x, t), \qquad a(s) = \frac{1}{1 + s_j(t)/s_0}, \quad s_0 = 0.0023,$$

`E_F` the maximum-likelihood Fisher energy with one-body D^2, D^3 (`~/data/experiments/ace/pl/energy_bm_w123.pt`),
fixed, kept as buffers of the model (`hp.models.fisher_energy`, RSGM `base="fisher"`). The pair `fact_RDW` /
`fisher_RDW` differs by the base only. a(s) is fixed, not learned (a deviation from the first plan, which had a small
learned a(t)): its form and s0 come from check 0.

## Check 0: how much of the score the base explains

`explore/ace_energy/fisher_base_check.py`, 60,000 draws of the 8601 validation poses, t uniform as in training, the
loss of a scaled score against the DSM target per band of s; the base `std (-grad E_F)` at the best scale a per band
(least squares), the zero score and the reference network (`fact_RDW` s10). The noise of the target is in every column
alike; only differences matter.

| s band | draws | zero score | base, a = 1 | base, best a | network | best a | 1/(1 + s/0.0023) at the band | share of the network's gain explained by the base |
|---|---|---|---|---|---|---|---|---|
| [0, 0.001) | 842 | 57.17 | 53.83 | 53.74 | 52.49 | 0.859 | 0.82 | 0.73 |
| [0.001, 0.004) | 951 | 57.28 | 54.48 | 44.64 | 40.79 | 0.531 | 0.54 | 0.77 |
| [0.004, 0.01) | 1193 | 57.44 | 157.63 | 37.34 | 32.33 | 0.290 | 0.25 | 0.80 |
| [0.01, 0.04) | 3042 | 55.82 | 1797.01 | 33.22 | 21.72 | 0.102 | 0.10 | 0.66 |
| [0.04, 0.4) | 13471 | 49.92 | 66140.18 | 31.58 | 8.65 | 0.016 | 0.017 | 0.44 |
| [0.4, inf) | 40501 | 14.07 | 296571.23 | 11.34 | 1.33 | 0.003 | 0.002 | 0.21 |

(The column of 1/(1 + s/0.0023) is at a typical s of the band: 0.0005, 0.002, 0.007, 0.02, 0.13, 1.) At s < 0.01 the
shrunk base alone takes 73-80% of the network's gain over the zero score; a(s) = 1/(1 + s/s0) follows the best scale
in every band. Log: `~/data/experiments/ace/fisher_residual/base_check.log`.

## Rule (fixed before the training)

Validation only. Three seeds of `fisher_RDW` (10, 11, 12) against the three seeds of `fact_RDW`
(`factorial/rsgm_posedflow_fact_RDW_s10`, `_s11`, `rdw_s12`), the means over the seeds compared, the same commands and
settings for all (the settings tuned for `fact_RDW` s10, not tuned again for `fisher_RDW`, which favours the network).

All three protocols by one command per seed, as for the seeds of `fact_RDW`
(`~/data/experiments/seeds_rdw/phase1.sh`, reports `~/data/experiments/seeds_rdw/valid/`):
`scripts/evaluate.py all --run "<name>=<run>" --like --methods inpaint` (generation: 8601 samples, settings of heun;
inpainting: 1000 poses, K = 10, the point rsgm_inpaint_mean_apd_rdw_b0 t91; motion denoising: 100 sequences, settings
of ours, 40 and 100 mm). The commands were made concrete on 2026-11-30, while the seeds trained, before any number of
`fisher_RDW`.

`fisher_RDW` is better if at least one of

1. inpainting: mean lower by at least 1 mm at an APD of at least 6.3 cm, or best of 10 lower by at least 1 mm;
2. generation: Wasserstein lower by at least 0.5 deg;

and nothing is worse beyond the noise: Wasserstein, recall and precision by at most 0.2 deg, the inpainting mean by at
most 1 mm, denoising MPJPE at 40 and 100 mm by at most 0.2 mm. Also reported, not part of the rule: the paired DSM loss
by band (`explore/ace_energy/band_loss.py`), FID, APD, the log-likelihood. A test only if the rule passes, once.

## What it cannot show

A full-capacity correction can learn to cancel the base, in which case `fisher_RDW` equals the network; a null result
then does not exclude a smaller correction, which would be a separate step, announced before it is run.

## Results (2026-11-30, validation)

Three seeds of each model, trained on workstation1 (RTX 4090, 5.2 min per seed for `fisher_RDW`), the validation of
`scripts/evaluate.py all --like --methods inpaint` at the commit of this branch. Mean over the seeds, the range over the
seeds in brackets; `fact_RDW` from the reports of the seeds plan (`~/data/experiments/seeds_rdw/valid/`).

| metric | fisher_RDW | fact_RDW | fisher - fact | rule |
|---|---|---|---|---|
| inpainting mean (mm) | 90.15 [90.00, 90.35] | 89.07 [88.77, 89.49] | +1.07 | worse beyond 1 mm: fails |
| inpainting best of 10 (mm) | 49.81 [49.62, 50.02] | 49.14 [48.85, 49.61] | +0.67 | no gain |
| inpainting APD (cm) | 6.60 [6.54, 6.67] | 6.49 [6.47, 6.50] | +0.12 | |
| inpainting mean to the front (mm) | -0.35 [-0.44, -0.30] | +0.09 [-0.28, +0.51] | -0.44 | reported only |
| Wasserstein (deg) | 15.41 [15.39, 15.43] | 15.28 [15.24, 15.30] | +0.13 | no gain, within 0.2 |
| recall (deg) | 12.00 [11.98, 12.01] | 11.98 [11.97, 12.00] | +0.01 | |
| precision (deg) | 13.26 [13.23, 13.31] | 13.03 [12.99, 13.06] | +0.23 | worse beyond 0.2: fails |
| FID_val | 0.0318 [0.0309, 0.0325] | 0.0329 [0.0327, 0.0333] | -0.0011 | reported only |
| APD of generation (cm; valid poses 16.23) | 16.27 [16.26, 16.29] | 16.05 [16.03, 16.08] | +0.22 | reported only |
| log-likelihood (nats) | 136.46 [136.38, 136.62] | 137.01 [136.87, 137.12] | -0.55 | reported only |
| denoising MPJPE 40 mm (mm) | 18.66 [18.64, 18.69] | 18.65 [18.62, 18.68] | +0.01 | within 0.2 |
| denoising MPJPE 100 mm (mm) | 30.82 [30.80, 30.84] | 30.85 [30.84, 30.86] | -0.02 | within 0.2 |
| validation DSM loss at the end of training | 5.880 [5.872, 5.887] | 5.848 (s10 only) | +0.03 | reported only |

The rule fails: no criterion of gain is met, and the inpainting mean (+1.07 mm) and the precision (+0.23 deg) are worse
beyond their limits. Denoising is unchanged.

The base makes the model more mass-covering, as the Fisher energy itself is: wider completions (APD +0.12 cm) and wider
samples (APD 16.27 against 16.05 cm, closer to the 16.23 cm of the validation poses; FID_val a little lower; precision
worse). The completions sit a little better relative to the front of the reference studies at their APD (-0.44 mm), a
shift along the trade of mean and spread rather than past it; the seed range of `fact_RDW` there is 0.8 mm, and the
rule does not use it.

## Conclusions

- **Negative.** A full-capacity network on top of the Fisher score is not better than the network alone in any protocol,
  and a little worse in inpainting mean and in precision. The base explains most of the score at small noise (check
  0), but the network learns that part alone as well, and the base pulls the model towards the mass-covering Fisher
  distribution.
- Not run, and not proposed now: a smaller correction (where the base would matter more) and tuning the completion of
  `fisher_RDW` on its own front (a study). The second is the only fair way to read the -0.44 mm to the front; it would
  be announced as a study first.

## Where things are

- Runs: `~/data/experiments/ace/fisher_residual/rsgm_posedflow_fisher_RDW_s{10,11,12}/run_0001` (Mac and workstation1);
  logs `train.log`, `valid.log`, reports `valid/fisher_RDW_s1N_valid.md`, check 0 `base_check.log`.
- Code: `src/hp/models/fisher_energy.py`, RSGM `base="fisher"` (`src/hp/models/rsgm.py`), config `fisher_RDW`
  (`scripts/train_rsgm_posedflow.py`), `explore/ace_energy/fisher_base_check.py`, `tests/test_fisher_energy.py`.
