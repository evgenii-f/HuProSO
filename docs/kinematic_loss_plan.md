# A body-weighted score loss for the small-noise experts (plan)

Status: 2026-12-09. The user chose the runs: one or two leaders with the new loss, through every protocol. The choice of
the two models and the reading of the results are proposals, written before any run. The code is written, nothing is
trained. Branch `experimental/body-loss`, from `experimental/noise-expert` (plan and results of the experts:
`docs/noise_expert_plan.md`).

## Question

Does weighting the error of the score by how far it moves the body, instead of counting every joint equally, make the
experts of kx123 better at completion? And what does it do to generation and denoising?

Our loss is one term, denoising score matching, with the same weight for a radian at the hip and at the wrist. MPVPE
is in millimetres of skin. DPoser also trains with one term; its authors tried an added loss on SMPL joints and
vertices after 10 denoising steps, about 8 times slower, and left it out (their appendix, read in a summary only).

## The loss

With $e = \sigma_t (s_\theta(x_t, t) - \nabla \log p_t(x_t \mid x_0))$, 3 coordinates per joint:

$$L = \frac{1}{1 + \lambda}\, E\,[\,e^T e + \lambda\, e^T \bar M(x_t)\, e\,], \qquad \lambda = 1$$

The factor keeps the size of the plain loss, so that the gradient clipping (norm 1) acts alike in both.

- **M(x)**: $e^T M(x) e$ is the mean squared displacement of the skin, per unit of area, when every joint j turns by
  $e_j$ in its own frame with the root fixed. It is the kinetic energy of a body of rigid bones. The mass, first
  moment and inertia of each bone are computed once from the SMPL-X template; toes go to the feet, fingers to the
  hands, jaw and eyes to the head.
- **Scale**: $\bar M = M / c$, c the mean diagonal of M over training poses (0.01126 m²/rad²), so both terms have
  about the same size (measured below) and λ = 1 is "half and half". One value, not a search.
- **The optimum does not move.** $\bar M$ depends on $x_t$ only and $I + \lambda \bar M$ is positive definite, so the
  minimizer is still the true score. M at the clean pose $x_0$, or a loss on the joints of the denoised pose, would
  not have this property. What changes is where a network of finite size and finite data makes its errors.
- **Area, not vertices or the hidden parts of the benchmark**: SMPL-X puts many vertices on the head and hands, and
  weights taken from the four occlusions would fit the loss to the evaluation.

## Measured before the plan (training and V4 validation poses, no test)

Script and log: `~/data/experiments/noise_expert/kinematic_probe/kin_probe.{py,log}` (Mac, 24000 draws per cell).

- **M is right.** Against finite differences of the SMPL-X mesh: ratio 1.02 in the median (1.01-1.08, 64 poses).
- **It changes a lot.** Mean weight per joint: lowest spine joint 3.8, hips 2.6, knees 0.57, shoulders 0.65,
  elbows 0.18, head 0.06, ankles 0.04, wrists 0.015. With λ = 1 the weights $1 + \bar M_{jj}$ run from 1.0 to 4.8.
- **It is cheap.** 5-10 ms for a batch of 4096 on the CPU of the Mac, one pass over 19 joints.
- **For it:** the part of s10's loss that does not generalize (V4 minus training) is larger in M than in I.
- **For it, weakly:** in I, kx123 looks worse than s10 on V4 in two of three bands, although it completes better. In M
  this sign is gone.
- **Against it:** the loss in M still does not predict completion. kxp has the best V4 loss of the four models in
  the two upper bands, in both metrics, and completes no better than s10.

| band of t | s10, V4 − train, I | s10, V4 − train, M | kx123 − s10 on V4, I | kx123 − s10 on V4, M | kxp − s10 on V4, M |
|---|---|---|---|---|---|
| 0.002-0.006 | +3.46 | +5.42 | −0.14 ± 0.04 | −0.45 ± 0.12 | −0.11 ± 0.05 |
| 0.006-0.02 | +8.40 | +11.64 | +0.33 ± 0.04 | −0.11 ± 0.12 | −0.54 ± 0.05 |
| 0.02-0.06 | +10.20 | +13.20 | +0.24 ± 0.03 | −0.09 ± 0.07 | −0.25 ± 0.04 |

± is a 95% interval over the draws. The 1000 V4 poses repeat about 24 times each, so over poses it is wider, and the
small differences are indications only.

**Expectation:** a small gain or none. It can also hurt: the heavy joints are where the gap between training and
validation is already largest, and more weight there may mean more memorization.

## Runs

Two models, each with the plain loss (control) and with the new one, seeds 10 and 11 of the fine-tuning. Only the loss
differs inside a pair. λ = 1 everywhere: no search.

| family | model | control |
|---|---|---|
| cascade | three experts on [0.002, 0.06] fine-tuned from s10, s10 above: the leader of completion (kx123's recipe) | `g3_1024x2_d01` of the grid, both seeds |
| single | s10 (`fact_RDW`, one network on all t) fine-tuned on all t for 10k steps | `ft_full`, trained here, both seeds |

Both start from s10 and not from kx123, so that the number of steps is the same with both losses.

Every protocol, validation only, one ready setting each:

| protocol | data | settings |
|---|---|---|
| completion | V4, 1000 poses | t14 and t91r5 |
| generation | PoseD-Flow's validation, 8601 poses | own sampler, with the log-likelihood |
| denoising | 100 sequences, 40 and 100 mm | SDS, "ours" |

`scripts/body_loss.py`: `train` (10 trainings of 1-2 minutes), `run --family cascade` (about 2.5 h), `run --family
single` (about 4 h), `summary`. One free GPU: about 7 h. The HMR protocol is on another branch and is not run.

## Reading the results (written before the runs)

1. **Completion decides** (rule B of the expert plan): S on V4 at t14, lower is better. The new loss is a candidate if
   the cascade has S < −3.44 (kx123's −3.357 minus the noise floor 0.087) for both seeds. For scale, the plain loss
   gives −3.345 and −3.432. t91r5 is reported.
2. **The single network** answers whether the loss helps without the cascade: body against plain has the same sign in
   both seeds and is larger than the difference of the two plain seeds. It becomes a candidate only if it also passes
   item 1.
3. **Generation and denoising must not get worse**: a change counts if it has the same sign in both seeds and is
   larger than the difference of the two plain seeds. A loss there is stated next to the gain in completion.
4. **If a candidate exists**, we discuss the test (once, seed 10, about 4.5 h for completion) and a control with
   constant weights per joint (the mean diagonal of M), which tells whether the pose-dependent part matters.
   Otherwise kx123 stays, the result is reported as negative, and λ is not tuned afterwards.

The runs of "After the grid" (width 2048, depth 3, edge 0.1) did not replace kx123 by rule B (V4 at t14, reported by the
session of the experts), so the reference and the threshold of item 1 stay as written.

## Code

- `src/hp/models/body_metric.py`: the bones from the SMPL-X file and $e^T \bar M(x) e$. It is read at the first training
  loss that needs it and is not saved, so that loading a checkpoint does not need the body model.
- `src/hp/models/rsgm.py`: `loss_body_weight` (λ, default 0), in training only. The validation loss stays the plain
  one, comparable with all other runs.
- `scripts/train_rsgm_posedflow.py`: configs `g3_{1,2,3}_1024x2_d01_body` and `ft_full_body`; `scripts/body_loss.py`: the
  trainings, the protocols and the tables.
- `tests/test_body_metric.py`: the metric against finite differences of a rigid body (exact) and of SMPL-X; positive and
  quadratic; λ = 0 gives the old loss bit for bit; the validation loss and the state dict do not change; a checkpoint
  loads without the body model; the true score stays the minimizer.

## What it cannot show

- Whether the loss helps a network trained with it from scratch: both models are fine-tuned from s10 for 10k steps.
- Whether another λ would do better.
- A gain under about 0.1 mm of S: it is inside the noise of the seed, which is known from one pair only.
