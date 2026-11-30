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

`fisher_RDW` is better if at least one of

1. inpainting (`scripts/evaluate.py all --like --methods inpaint`, the completion protocol of the seeds plan): mean
   lower by at least 1 mm at an APD of at least 6.3 cm, or best of 10 lower by at least 1 mm;
2. the harness (`scripts/evaluate_model.py split=valid`): Wasserstein lower by at least 0.5 deg;

and nothing is worse beyond the noise: Wasserstein, recall and precision by at most 0.2 deg, the inpainting mean by at
most 1 mm, motion denoising (`scripts/evaluate_denoising.py`, its tuned SDS settings, 100 validation sequences, 40 and 100 mm)
by at most 0.2 mm. Also reported, not part of the rule: the paired DSM loss by band (`band_loss.py`), the
log-likelihood. A test only if the rule passes, once.

## What it cannot show

A full-capacity correction can learn to cancel the base, in which case `fisher_RDW` equals the network; a null result
then does not exclude a smaller correction, which would be a separate step, announced before it is run.
