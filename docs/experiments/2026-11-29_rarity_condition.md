# RSGM conditioned on how rare a pose is: the tail comes back, the protocol does not move

Branch `experimental/rarity-cond` (worktree `HuProSO-rarity`), from `dev` be52a45. Validation numbers only; no test
was run. One seed. Motivated by the ACE line on branch `experimental/fisher-energy` (report
`docs/experiments/ace/2026-11-27_fisher_boltzmann.md` there).

## Summary

- **Diagnosis.** Under the ML pairwise matrix Fisher energy of the ACE line (`energy_bm_w123.pt`), 20,000 samples
  of a base RSGM (`~/data/experiments/ace/head/pool_network/network.pt`) have an energy std of 15.9 nats against 21.7 for training poses. The q99 of the joint angles is
  0.86-0.88 of the data for the spine and 0.92-0.98 for the limbs. Rarity is less coherent across the body:
  var(E) / sum of the per-joint variances is 0.35 against 0.55. More sampler steps make samples narrower, not wider,
  so the sampler is not the cause.
- **Model.** `condition="rarity"`: the network gets the z-scored Fisher energies of the legs, the spine and the arms of
  the clean pose. They are hidden in the loss with probability 0.2 (the whole condition, then each group). No condition
  is the null one, so inpainting, D-Flow, SDS and the likelihood use it as an unconditional model. Its sampler draws
  the conditions of training poses. Network and training as `fact_RDW` (5.2 min on workstation1).
- **The mechanism works.** The samples obey the condition: requested and achieved group energies correlate at
  0.94 / 0.97 / 0.95. With conditions drawn from the data, the energy std of the samples is 18.8 against 16.4 for
  `fact_RDW` (training poses 20.9 on the same draw), coherence 0.46 against 0.37 (0.52). The q99 of Spine2 and Spine1
  are 0.99 and 0.95 of the data, against 0.88 and 0.88.
- **The protocol does not move.**
  - Generation: Wasserstein 14.53 against 14.52 deg, recall 11.88 against 11.86, precision 11.80 against 11.83, all
    within the run-to-run spread.
  - Completion with the null condition: inpaint 89.81 against 88.77 mm (best of 10 49.45 against 48.85, APD 6.53
    against 6.47), D-Flow 92.28 against 92.61 mm. No gain either way.
  - Denoising is equal.
- **Why completion could not gain.** Rarity is a function of the pose itself, and in completion the hidden part is
  unknown, so the model has to average over it (the null condition). The condition adds control of generation, not
  information about the hidden joints. The network's own likelihood already ranks its hypotheses as well as the
  Fisher energy does.
- **Decision.** The direction is closed, with the branch not merged into `dev`. The Fisher energy stays a diagnostic
  and a cheap ranker of hypotheses, not a way to improve the network.

## Setup

- **Data:** c10 of PoseD-Flow's AMASS (`~/data/AMASS_rotations_posedflow_c10`, 1,861,105 training poses, 8601
  validation poses).
- **Energy:** `~/data/experiments/ace/pl/energy_bm_w123.pt` (ML by persistent contrastive divergence, one-body
  D^{2,3}), frozen in `src/hp/models/fisher_energy.py`.
  - The energy of a group is the sum of the one-body terms of its joints and half of every pair term with one of
    them, so the three groups add up to E.
  - Groups: legs = hips, knees, ankles; spine = Spine0-2, neck, head; arms = collars, shoulders, elbows, wrists.
  - Their statistics on the training poses: means −951.2 / −1610.2 / −921.4, std 15.7 / 20.2 / 16.6 nats
    (`rsgm_rarity_statistics.json`).
- **Model:** `src/hp/models/conditioning.py` and `rsgm.py`. A NaN entry is unknown: 0 plus a mask bit in the
  condition MLP (64 hidden, 64 features).
  - The loss computes the condition from the clean poses and hides it with `drop_groups(p = 0.2)`.
  - `sample(n)` draws conditions from a bank of the last 65,536 training conditions of the loss, a buffer saved with
    the weights.
  - The energy and its statistics are buffers, so a saved model loads without the fit file.
  - Tests: `tests/test_rarity_condition.py`.
- **Training:** config `rdw_rarity` of `scripts/train_rsgm_posedflow.py`, which is `rdw` / `fact_RDW` plus the
  condition. Timeres 1024 × 2, residual, dropout 0.1, isotropic noise, 30k steps × 4096, AdamW lr 2e-3, EMA 0.999,
  seed 10. 5.2 min on workstation1 (GPU 1).
- **Baseline:** `~/data/experiments/factorial/rsgm_posedflow_fact_RDW_s10/run_0001`, the same network without the
  condition, evaluated with the same commands at the same commit (961bde6).
- **Protocol:** `scripts/evaluate.py all --like rsgm generation=own`, validation.
  - Generation with the own sampler (Euler-Maruyama, 100 steps), 8601 samples.
  - Completion with the ready settings of the reference set of timeres 1024x2: inpaint t91 and D-Flow t48, 1000 poses,
    K = 10.
  - Denoising with the settings `ours`, 100 sequences.
- **Tail check:** `explore/rarity_cond/tail_check.py` on the Mac (MPS), EMA weights, 10,000 samples per model, and
  10,000 training poses.
  - Fisher energy: mean, std, q90, q99, and the coherence ratio.
  - Angle of every joint from its chordal mean over the training poses: q99 as a share of the training q99.
  - Correlation of requested and achieved conditions.
- **Rule.** The user chose to read this round first and to fix the rule after it. The guide written before the run
  (`~/data/experiments/rarity_cond/PLAN.md`):
  - recall lower by at least 0.3 deg;
  - Wasserstein and precision within 0.2 deg;
  - energy std of the samples at least 18.5;
  - null-mode completion within 1 mm.

## Results

### The tail (10,000 samples, own sampler, EMA weights)

| poses | E std | q99 of E | var(E) / Σ var(joints) | q99 angle / train: Spine2 / Spine1 / Spine0 / Neck / Head | LeftArm / RightArm / LeftUpLeg / LeftLeg |
|---|---|---|---|---|---|
| training poses | 20.9 | −3405.2 | 0.52 | 1.00 / 1.00 / 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 / 1.00 |
| rarity, conditions from the bank | **18.8** | **−3416.3** | **0.46** | 0.99 / 0.95 / 0.85 / 0.95 / 0.90 | 0.98 / 1.02 / 0.87 / 0.89 |
| `fact_RDW` | 16.4 | −3429.9 | 0.37 | 0.88 / 0.88 / 0.83 / 0.94 / 0.92 | 0.93 / 0.97 / 0.88 / 0.95 |
| rarity, null condition | 15.1 | −3434.6 | 0.32 | 0.86 / 0.81 / 0.87 / 0.90 / 0.90 | 0.92 / 0.96 / 0.89 / 0.94 |

The conditioned model closes about half of the gap in the energy std and the coherence. It brings the upper spine to
the data, leaves the lower spine and the legs as they were, and the knee slightly worse. Without a condition it is
narrower than `fact_RDW`.

At fixed conditions (2000 samples each, all three groups at the same z):

| condition | E std | q99 of E | achieved z, legs / spine / arms | q99 angle / train, Spine2 / Spine0 / LeftArm |
|---|---|---|---|---|
| −1 sd | 10.2 | −3495.4 | −0.66 / −0.27 / −0.21 | 0.59 / 0.26 / 0.17 |
| 0 sd | 5.2 | −3469.4 | −0.02 / −0.01 / +0.01 | 0.76 / 0.53 / 0.73 |
| +2 sd | 21.8 | −3346.8 | +1.55 / +1.51 / +1.25 | 1.62 / 1.20 / 1.09 |
| +3 sd | 28.8 | −3305.3 | +2.24 / +2.23 / +1.27 | 1.83 / 1.38 / 1.21 |

With conditions from the bank, requested and achieved z correlate at 0.94 / 0.97 / 0.95, mean absolute deviation
0.18 sd. The knob is obeyed up to about +2 sd and saturates beyond it, the arms first. Whether the poses at +2 and +3
sd are plausible is not checked; all three groups that rare at once is itself rare in the data.

### The protocol (validation)

| protocol | measure | `fact_RDW` s10 | RDW rarity |
|---|---|---|---|
| generation (8601, own, 100 steps) | FID_val / APD (cm) | 0.0364 / 14.92 | 0.0362 / 15.01 |
| | W / recall / precision (deg) | 14.52 / 11.86 / 11.83 | 14.53 / 11.88 / 11.80 |
| | log-likelihood (nats, 1000 poses) | 137.12 | 136.83 (null condition) |
| inpaint t91 (1000 poses, K = 10) | mean / best of 10 (mm) / APD (cm) | 88.77 / 48.85 / 6.47 | 89.81 / 49.45 / 6.53 |
| | to the front (mm) | 0.03 | −0.42 |
| D-Flow t48 (1000 poses, K = 10) | mean / best of 10 (mm) / APD (cm) | 92.61 / 51.01 / 6.51 | 92.28 / 50.80 / 6.45 |
| | to the front (mm) | 2.81 | 3.69 |
| denoising (100 sequences, `ours`) | MPJPE 40 / 100 mm | 18.66 / 30.84 | 18.65 / 30.85 |

The generation measures differ by less than the run-to-run spread of one model (0.1-0.2 deg). Recall does not reach
the −0.3 deg of the guide. The inpaint mean is 1.0 mm worse, at the edge of the guide, with an APD 0.06 cm higher; at
equal APD it is on the front of the reference studies. D-Flow is 0.3 mm better in the mean and 0.9 mm worse at equal
APD. With one seed and a paired spread of about 0.6 mm on 1000 poses, neither is a change.

## Conclusions

- The network can be told how rare a pose to make, and it obeys. Drawing that from the data restores part of the
  tail the energy diagnosis found: the energy spread, the coherence of rarity across the body, the upper spine.
- The per-joint measures of the generation harness do not see this. The restored edges are 1-2 deg at the q99 of the
  spine, and the coherence across the body does not enter a per-joint distance.
- Completion cannot gain from this condition: it is a function of the pose, unknown for the hidden joints, so the
  model averages over it. This is the common reason why everything built from the energy in the ACE line failed to
  improve completion: descriptors as inputs, pair features, energy heads, data weighting and now the condition. They
  are functions of the pose, which the network sees or infers itself, and none adds information about
  p(x_hidden | x_visible). Only training on that conditional (visible joints as the condition, as
  `condition="3D", cond_mask="random"` does for keypoints) would. That changes the class of the model, from a prior
  to a task-trained model, and is not part of this line.
- The direction is closed. The branch is not merged.

## What it does not show

- One seed of the conditioned model. The baseline is one seed too (s10). The tail measures of the two are on the same
  number of samples, but with other random draws.
- Conditions in completion per hypothesis (drawn from the bank, or from an estimate given the visible joints) were not
  tried. Inpainting calls the score without a condition. A gain in best of 10 or APD is possible, one in the mean is
  not expected.
- The plausibility of the poses at extreme conditions (+2 and +3 sd).
- Other strengths of the hiding (p = 0.2 fixed, not searched) and a guidance scale (w = 1 only).

## Where things are

- **Code** (branch `experimental/rarity-cond`): `src/hp/models/fisher_energy.py`, `src/hp/models/conditioning.py`
  (`RARITY_DIM`, `mask_size`, `drop_groups`), `src/hp/models/rsgm.py` (`rarity_*` arguments, `rarity_condition`,
  `draw_conditions`), `scripts/train_rsgm_posedflow.py` (`rdw_rarity`, `fitted_rarity_statistics`),
  `tests/test_rarity_condition.py`, `explore/rarity_cond/tail_check.py`.
- **Run:** `~/data/experiments/rarity_cond/rsgm_posedflow_rdw_rarity_s10/run_0001` (Mac and workstation1), training log
  `train_ws1.log` (Mac) / `train.log` (workstation1), statistics `rsgm_rarity_statistics.json`, plan `PLAN.md`.
- **Evaluation:** `~/data/experiments/rarity_cond/eval/` (generation, completion, denoising caches), summaries
  `eval_reports/RDW_rarity_valid.md` and `eval_reports/fact_RDW_s10_valid.md`, log `eval.log`.
- **Tail check:** `~/data/experiments/rarity_cond/tail_check.log`, samples `tail_check_samples.pt`.

Commands, from the root:

    python scripts/train_rsgm_posedflow.py --config rdw_rarity --run-root ~/data/experiments/rarity_cond --device cuda:0
    python scripts/evaluate.py all --run "RDW rarity=$HOME/data/experiments/rarity_cond/rsgm_posedflow_rdw_rarity_s10/run_0001" \
        --like rsgm generation=own --out ~/data/experiments/rarity_cond/eval --reports ~/data/experiments/rarity_cond/eval_reports
    python explore/rarity_cond/tail_check.py --device mps \
        --run ~/data/experiments/rarity_cond/rsgm_posedflow_rdw_rarity_s10/run_0001 \
        --base ~/data/experiments/factorial/rsgm_posedflow_fact_RDW_s10/run_0001
