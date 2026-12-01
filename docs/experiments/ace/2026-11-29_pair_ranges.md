# Limits on pairs of joints: the splits are real, but too few to pay

Branch `experimental/pair-limits` (worktree `HuProSO-pairlimits`), 2026-11-29. Validation only; no test was run. No
training: both checks read completed poses and samples saved by earlier phases.

## Summary

- **Question (the user's hypothesis).** In completion, the ACE energies sometimes put hidden legs into splits and side
  kicks. Is that because nothing limits how joints move relative to each other? Would a penalty beyond the ranges of
  pairs of joints in the training data remove these outliers? The single-joint ranges are already in P+L as soft joint
  densities, and dropping hypotheses outside them gains at most 1.45 mm for P+L
  ([compact basis](2026-11-27_compact_fisher_basis.md)).
- **The splits do break pair ranges.** On pose 189 (a crouch, legs hidden) the knn measure flags 7 of 10 P+L
  hypotheses and 10 of 10 MLP hypotheses. The pairs most often outside are LeftUpLeg–Spine0, LeftUpLeg–RightUpLeg and
  LeftUpLeg–LeftLeg.
- **But such hypotheses are few.** Pair ranges flag only about a quarter of the worst 5% of hypotheses: 26% for P+L
  and 27% for the MLP by knn. Dropping all flagged hypotheses, without the ground truth, gives P+L 97.49 → 95.90 mm
  (−1.58) and the MLP 95.71 → 93.96 mm (−1.75). Together with single-joint ranges P+L gets −1.83 mm. This is the bound
  of a barrier, against a gap of about 12 mm to the network.
- **By the rule** (written before the run) the result is in between. The bar was a gain of at least 3.0 mm with most of
  the worst hypotheses flagged; below 1.5 mm the idea would close. "In between" meant it went to discussion.
- **Generation has no pair defect.** By knn, 1000 unconditional samples fall outside pair ranges less often than real
  validation poses do (3.2%): P+L 2.9% (0.9×), MLP 1.3% (0.4×), network 0.8% (0.2×). By the rule for this check
  (at most 1.5× means closed), the case is closed.
- **Decision (user, 2026-11-30): the pair barrier is closed.** Most bad completions are wrong *inside* the ranges. The
  splits arise only under conditioning, not in generation. Equivariance is ruled out: the features are local rotations,
  invariant to a global rotation. What remains is the shape of the conditional energy at the clean end, at s < 0.04,
  where 92% of the completion gap is made.

## Setup

- **Data.** Training poses of c10 for the ranges and 8601 validation poses for the false alarms. Splits and rotations
  are those of `fit.py`.
- **Pairs.** 27 in all:
  - the 16 parent-child pairs among the 19 learned joints;
  - the 11 pairs of `so3_harmonics.WIGNER_PAIRS`: left-right, and the siblings at the root and at Spine2.
- **Measures of a pair (i, j)**, both from the training poses:
  - **box:** the relative rotation $\log(x_i^\top x_j)$ in the principal axes of its training values (SVD of 50,000
    poses). A pair is outside if a coordinate lies outside the 0.05–99.95% quantiles of 400,000 training poses. This is
    the same rule `joint_ranges.Ranges` applies to a single joint.
  - **knn:** the chordal distance of $(x_i, x_j)$ in SO(3)² to its nearest neighbour among 100,000 training poses. A
    pair is outside if this distance is above the 99.95% quantile of the same distance for 20,000 other training poses.
  - **knn+joint**, for reference, not part of the rule: outside by knn or by a single joint (`joint_ranges.Ranges`).
    This is the bound of both barriers together. It was added after the first run and before any decision.
  A hypothesis or sample is outside if any pair is outside.
- **Completion.** The saved completions of earlier phases: inpainting t81, the first 200 validation poses, K = 10, four
  occlusions, MPVPE in mm.
  - network `fact_RDW` s10: `diag2/inpaint_network_rank.pt` (85.84 mm; the run with saved poses);
  - P+L: `diag2/inpaint_products.pt`;
  - MLP K = 8 on P+L: `diag5/inpaint_mlp_pl_k8.pt`.
  "Dropped" averages, per pose, the hypotheses inside the ranges, or all K if none is inside. It is a bound on what a
  barrier could do, not a run with one.
- **Generation.** The 1000 samples per prior of the harness run of 2026-11-26 (`generate_mlp/`,
  [MLP embedding](2026-11-26_mlp_embedding.md)). dNN is the chordal distance in SO(3)^19 to the nearest of the
  100,000 training poses.
- **Rules**, written in the docstring of `pair_ranges.py` before each run:
  - **Completion:** if dropping by pairs (box or knn, whichever is larger) gains at least 3.0 mm for P+L (twice the
    single-joint 1.45) and the pairs flag most of the worst hypotheses, build a pair barrier at s < 0.04. Below 1.5 mm
    the idea is closed; in between it is discussed. The network row is reported only, since a barrier on the network
    is a product with it (deferred).
  - **Generation:** by knn, if P+L or MLP P+L has at least 3× the validation share of samples outside (and at least 2×
    by a pair only), discuss a barrier for generation. At most 1.5× it is closed; in between, discussed.
- **Script.** `explore/ace_energy/pair_ranges.py` (CPU, a few minutes). Without arguments it runs the completion
  check; `--generated <folder>` runs the generation check.

## Results: completion

200 validation poses, K = 10, inpainting t81, mean over the four occlusions (`pair_ranges.log`). The validation poses
themselves are outside in 7.4% (box), 3.2% (knn) and 7.7% (knn+joint) of cases; these are the measure's false alarms.

| prior | measure | mean all (mm) | mean, outside dropped (mm) | gain (mm) | worst 5% of hyp. flagged |
|---|---|---|---|---|---|
| network | box | 85.84 | 85.97 | +0.13 | 5% |
| network | knn | 85.84 | 85.72 | −0.12 | 2% |
| network | knn+joint | 85.84 | 85.70 | −0.14 | 6% |
| P+L | box | 97.49 | 96.58 | −0.91 | 24% |
| P+L | knn | 97.49 | **95.90** | **−1.58** | 26% |
| P+L | knn+joint | 97.49 | 95.66 | −1.83 | 34% |
| MLP P+L | box | 95.71 | 94.86 | −0.85 | 24% |
| MLP P+L | knn | 95.71 | **93.96** | **−1.75** | 27% |
| MLP P+L | knn+joint | 95.71 | 94.09 | −1.62 | 35% |

The pair barrier's bound for P+L is 1.58 mm, barely above the 1.45 mm of single joints, and both together give 1.83 mm.

Per occlusion for P+L by knn:

| occlusion | hyp. outside | error inside (mm) | error outside (mm) |
|---|---|---|---|
| left_leg | 2.0% | 97.7 | 215.1 |
| legs | 3.4% | 113.0 | 249.1 |
| arms | 3.8% | 117.8 | 246.9 |
| trunk | 3.2% | 47.0 | 127.5 |

The hypotheses outside are about twice as bad, but they are about 2–4% of all hypotheses.

- **Pairs most often outside, by knn.**
  - P+L: LeftHand–RightHand (49), LeftUpLeg–Spine0 (48), LeftUpLeg–RightUpLeg (37), LeftUpLeg–LeftLeg (30).
  - MLP: LeftUpLeg–Spine0 (58), LeftUpLeg–LeftLeg (40), LeftUpLeg–RightUpLeg (36).
  - These are the splits and side kicks. By box the arms dominate (LeftArm–RightArm, LeftArm–LeftElbow); the box is
    loose for these pairs and flags 7.4% of the validation poses.
- **Pose 189**, knn, hypotheses outside of 10 and the mean error of all 10:
  - P+L: legs 7/10 (418 mm), left_leg 5/10 (234 mm);
  - MLP: legs 10/10 (476 mm), left_leg 6/10 (340 mm);
  - network: 0/10 in every occlusion.
- **The network** gains nothing (−0.12 mm), and only 2% of its worst hypotheses are flagged.

## Results: generation

1000 samples per prior (`pair_ranges_generation.log`). The reference is the 8601 validation poses: outside in 7.4%
(box) and 3.2% (knn), by a pair only (knn, no single joint outside) 0.9%. Mean dNN of 1000 validation poses: 1.352.

| prior | measure | samples outside | × validation | mean dNN outside | mean dNN inside |
|---|---|---|---|---|---|
| network | box | 2.9% | 0.4 | 1.674 | 1.074 |
| network | knn | 0.8% | 0.2 | 2.044 | 1.083 |
| network | knn, pair only | 0.4% | 0.4 | | |
| P+L | box | 4.5% | 0.6 | 2.148 | 1.334 |
| P+L | knn | 2.9% | 0.9 | 2.284 | 1.344 |
| P+L | knn, pair only | 0.9% | 1.0 | | |
| MLP P+L | box | 3.6% | 0.5 | 1.960 | 1.219 |
| MLP P+L | knn | 1.3% | 0.4 | 2.304 | 1.232 |
| MLP P+L | knn, pair only | 0.4% | 0.4 | | |

Samples fall outside pair ranges no more often than real poses do, and on average they lie closer to the training
poses than the validation poses do.

- The few samples outside are far from the data: dNN about 2.3 against 1.3 inside. For P+L they are again the hips
  (LeftUpLeg–RightUpLeg 8, LeftUpLeg–LeftLeg 7, LeftUpLeg–Spine0 7 of 1000), but no more often than among real poses.

## Conclusions

1. **The splits are outside pair ranges, but they are a small part of the gap.** A pair barrier at s < 0.04 could gain
   P+L at most about 1.6 mm, or 1.8 mm with single joints, of the 12 mm gap to the network. About three quarters of
   the worst hypotheses are inside the ranges: plausible poses that are wrong. **The pair barrier is closed** (user's
   decision, 2026-11-30, after the "in between" verdict).
2. **The defect is conditional.** Unconditional samples respect pair ranges as well as real poses do, while the
   completions do not. The energy's joint density is fine, but its conditional, with the visible joints fixed, leads
   the hidden legs astray. Equivariance is not the cause: the features are local rotations, invariant to a global
   rotation.
3. **What remains open in the line** is the shape of the energy near the data at the clean end (s < 0.04), inside the
   ranges, where 92% of the completion gap is made ([compact basis](2026-11-27_compact_fisher_basis.md)).

## What it does not show

- Dropping hypotheses bounds what a barrier does, but it is not a barrier. A barrier could push a hypothesis to a
  better place, or only to the edge of a range. With a soft barrier the hypotheses would also move inside the ranges,
  which this check does not see.
- 200 poses and one training of each energy; 1000 samples, so a share of about 3% has a spread of about ±0.5%.
- The ranges are fixed quantiles (0.05–99.95%). A tighter threshold flags more hypotheses and more real poses alike.
- Only the 27 pairs above, with no triples or longer chains. The hips against the spine and against each other are
  among them.

## Where things are

- **Script.** `explore/ace_energy/pair_ranges.py`: the completion check without arguments; the generation check with
  `--generated ~/data/experiments/ace/generate_mlp`.
- **Logs** (`~/data/experiments/ace/`): `pair_ranges.log` (completion), `pair_ranges_generation.log` (generation).
- **Inputs** (`~/data/experiments/ace/`): `diag2/inpaint_network_rank.pt`, `diag2/inpaint_products.pt`,
  `diag5/inpaint_mlp_pl_k8.pt`, and `generate_mlp/{network,energy_b_rich_products_jd_r0.001,energy_mlp_pl_k8}.pt`.
