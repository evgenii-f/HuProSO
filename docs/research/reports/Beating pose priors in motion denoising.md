# Unobserved rotations, not filters, can separate the priors

No change that the evidence supports is likely to give RSGM a **clear MPJPE win at 40 mm** on the PoseD-Flow/DPoser
protocol. The tie with a retrained DPoser (test 15.34 against 15.32 mm) is structural: a Gaussian post-filter that
every prior can use does most of the denoising (validation 25.2 to 15.5 mm), and the published gaps between priors
shrink as the noise falls (Pose-NDF minus DPoser is 0.20 / 2.26 / 12.92 mm at 20 / 40 / 100 mm). What RSGM can claim
today is the **100 mm lead, −0.71 mm [−0.85, −0.57], better on 79 % of chunks, at half DPoser's network calls**, plus
wide leads over PoseD-Flow and the published VPoser and Pose-NDF rows once those rows run through the same pipeline.
Our own validation measurements overrule three hopes from the literature notes: the unsquared velocity term causes no
staircasing, averaging seeds or iterates is capped near 0.1–0.15 mm, and posterior samplers lose 1–10 mm, the worst
of them even with eight samples averaged. The one **prior-specific lever with measured headroom is the head and the two wrists**,
whose rotations move none of the 22 observed joints yet carry 80 % of the vertex error. A correct per-chunk constant
for them would cut validation MPVPE by 3.7 / 2.8 mm, but this moves **MPVPE only**, which the published Tab. 3 does
not report, and DPoser must get the same stage. Shared temporal changes (edge-aware or in-loop smoothing, a squared
Gaussian data term, a learned temporal model) can lower every prior's error by tenths of a millimetre to a few
millimetres. They must be given to all priors, and in the literature they compress the gaps between priors. Run
first: zero-cost diagnostics, the missing fairness rows, RSGM at DPoser's step budget, then the head-and-wrist stage.

## A shared filter, not the prior, sets the 40 mm number

The current test rows put both diffusion priors far below every published number. Both use tuned loss weights and
DPoser's own Gaussian post-filter over the axis-angle poses (σ 2 frames for RSGM, 1.5 for DPoser, window ±3).
Paired over the 190 chunks, RSGM minus DPoser is **+0.02 mm [−0.04, +0.08] in MPJPE at 40 mm and −0.71 mm
[−0.85, −0.57] at 100 mm**. In MPVPE it is −0.21 [−0.38, −0.03] and −0.13 [−0.45, +0.20] mm. RSGM runs 201 / 399
optimizer steps, DPoser 399 / 801 ([denoising report](../../experiments/2026-11-16_motion_denoising_rsgm_vs_dposer.md),
sections of 2026-12-06 and 2026-12-08, branch `experimental/denoise-weights`). PoseD-Flow's checkpoint runs at its
authors' settings without a filter, so its 3.3 / 7.7 mm deficit is not yet a fair comparison. The VPoser and Pose-NDF
rows exist only as published numbers. Where our reruns share a row with the paper, they come out 0.3–4.1 mm lower
than it ([denoising report](../../experiments/2026-11-16_motion_denoising_rsgm_vs_dposer.md)). Published and rerun
rows therefore cannot sit in one comparison.

| Row (test, 190 HumanEva chunks) | 40 mm MPJPE / MPVPE | 100 mm MPJPE / MPVPE | Pipeline |
|---|---|---|---|
| RSGM `fact_RDW` s10, tuned weights | 15.34 / 27.41 | 26.09 / 38.61 | SDS, 201 / 399 steps, filter σ 2 |
| DPoser (retrained), tuned weights | 15.32 / 27.62 | 26.79 / 38.73 | SDS, 399 / 801 steps, filter σ 1.5 |
| PoseD-Flow checkpoint, authors' settings | 18.62 / 31.76 | 33.77 / 55.04 | D-Flow, no filter, not tuned |
| Published DPoser / PoseD-Flow (MPJPE) | 19.87 / 18.88 | 33.18 / 34.68 | no filter; PoseD-Flow values unverified |
| Published w/o prior / VPoser / Pose-NDF (MPJPE) | 24.19 / 23.42 / 22.13 | 51.48 / 49.10 / 46.10 | copied from DPoser |

Published values come from DPoser's Tab. 5 and S-2 ([DPoser](https://arxiv.org/html/2312.05541v2)). The PoseD-Flow
values come from our brief and could not be checked against the paper PDF.

Our validation diagnostic shows what the tuned pipeline actually does. The optimization output before the filter
has **25.20 / 35.62 mm** MPJPE. The best Gaussian filter on the noisy joints alone, with no body model and no prior,
reaches 24.94 / 49.23 mm. The filter takes the fit to **15.49 / 27.67 mm**
([own diagnostic](../research_notes/Beating%20pose%20priors%20in%20motion%20denoising/own_validation_diagnostic.md)).
The tuned temporal weights are low (0.41 at 40 mm, 2.04 at 100 mm), so the optimization follows the per-frame noise.
In effect the pipeline projects each frame onto the prior-regularized pose set and then low-passes the result. Body
model, prior and optimization together are worth 9.5 / 21.5 mm beyond a joints-only filter, but part of that is the
skeleton (bone lengths, fixed pelvis, hips and spine1), not the prior. A "without prior" row with the same tuned
weights and filter has never been run. So the share of the 15.5 mm that any prior controls is still unknown.

A rough decomposition (own calculation) points to where the prior still matters. The ±3-frame kernel with σ = 2
scales white noise by $\sqrt{\sum_k w_k^2}/\sum_k w_k \approx 0.40$. Applied to the ground truth alone, the filter
costs 5.0 mm of bias. If the unfiltered residual were white, the filtered error would be about
$\sqrt{(0.40\cdot 25.2)^2+5.0^2}\approx 11.4$ mm at 40 mm and $\approx 15.3$ mm at 100 mm. The measured values are
15.5 and 27.7 mm. In quadrature this leaves roughly 10.5 mm (40 mm) and 23 mm (100 mm) of error that is correlated
across frames. This overstates the correlated part, because the in-loop temporal term already correlates the
residual. The direction is still clear: at 100 mm most of the remaining error is consistent per-frame bias that no
linear filter can remove. That is where a prior acts, and where RSGM leads.

The published tables show the same pattern across priors. At 20 mm DPoser, Pose-NDF and VPoser sit within 1.6 mm of
each other (13.64 / 13.84 / 15.20 mm). At 40 mm the spread is 3.6 mm, and at 100 mm it is 15.9 mm
([DPoser](https://arxiv.org/html/2312.05541v2)). At 40 mm the posterior over the observed degrees of freedom is
narrow and dominated by the data, so priors converge. Our tie at 40 mm and lead at 100 mm match this. A clear 40 mm
margin is unlikely for any prior on this protocol. The 100 mm level and harder data are where a margin can exist.

A shared lever can still separate priors. Tuning the weights together with the filter, a step common to both
priors, moved the 100 mm gap from −0.10 to −0.71 mm. RSGM's optimum took a 2–3.4× larger prior weight and an almost
flat data weight, while DPoser kept its data decay
([denoising report](../../experiments/2026-11-16_motion_denoising_rsgm_vs_dposer.md)). The literature shows the
opposite effect for strong temporal models. In NRMF's table, adding a learned transition field shrinks the DPoser
minus NRDF gap from 2.3 mm (25.1 against 22.8) to 0.6 mm (17.3 against 16.7). It also shrinks VPoser minus NRDF from
13.7 to 2.3 mm ([NRMF](https://arxiv.org/html/2509.09667v1)). Whether a shared lever widens or erases RSGM's margin
cannot be predicted. It has to be measured for both priors.

## Three literature hopes fail against our own measurements

The research notes made several inferences from image-restoration and biomechanics work. Our validation measurements
contradict three of them outright and shrink two more. Where the two disagree, the measurement wins.

| Hypothesis from the notes | Our measurement (validation) | Verdict |
|---|---|---|
| The unsquared vertex-velocity term is a group-TV penalty that causes staircasing, which the post-filter then undoes (temporal notes, after [Louchet & Moisan](https://arxiv.org/pdf/1402.0091)) | 0.0 % of unfiltered frames are still (< 0.5 mm/frame) against 0.7 % in the ground truth; median unfiltered speed 32.5 against 9.5 mm/frame | Refuted: the output is jittery, not staircased |
| The SDS noise floor is the top lever: average seeds or iterates, use antithetic or K-noise estimates | Seeds' filtered joints differ by 2.65 / 3.97 mm, but averaging 2–3 runs gains 0.10 / 0.06 mm | Refuted: ceiling ≈ 0.1–0.15 mm |
| An MMSE estimate by averaging posterior samples gains several mm at 100 mm | Reverse SDE from the SDS result, mean of 8: 40.93 against 30.84 mm; proximal reverse from t0 = 0.005: 28.50 against 27.56 mm | Refuted for observed joints |
| The filter bandwidth should grow as $\sigma^{2/5}$ (σ 2 to about 2.9 frames) | σ 3 is best at 100 mm, but only 27.54 against 27.67 mm | Direction confirmed, gain negligible |
| Limb twist costs 10–12 mm of vertex error, as in HybrIK | Forearms and upper arms hold 6.5 % of the vertex error; head and hands hold 80 % | Transfers only to the leaf joints |

Sources: [own diagnostic](../research_notes/Beating%20pose%20priors%20in%20motion%20denoising/own_validation_diagnostic.md),
[denoising report](../../experiments/2026-11-16_motion_denoising_rsgm_vs_dposer.md).

**Staircasing.** Total-variation penalties do produce piecewise-constant plateaus
([Louchet & Moisan](https://arxiv.org/pdf/1402.0091)), but only when their weight dominates. Ours is small. The
diagnostic finds no still frames and speeds three times the ground truth's before filtering. Replacing the term with
a Huber or squared-acceleration penalty for staircasing reasons is therefore unmotivated. It can still be tried as
part of a better in-loop temporal model (below).

**Averaging.** The averaging ceiling follows from the measured seed spread (own calculation). Write each run's error
as $e_i=b+n_i$ with independent $n_i$ and $\mathbb{E}\|n_i\|^2=s^2$. Then $\mathbb{E}\|n_1-n_2\|^2=2s^2$, and
averaging $K$ runs lowers the mean squared error by $s^2(1-1/K)$, at most $\tfrac12\mathbb{E}\|d\|^2$. With mean
pairwise distances of 2.65 / 3.97 mm and errors of about 16 / 29.5 mm, the RMSE can fall by at most about
**0.13 / 0.16 mm**. The measured gains with 2–3 seeds are 0.10 / 0.06 mm. The note had set its threshold for a real
noise floor at a 1–2 mm seed difference. That threshold was wrong: the spread enters squared, and the ±3-frame filter
already averages most of the jitter. This matches CARV's finding that cutting the variance of diffusion-teacher
gradients by an order of magnitude speeds convergence but leaves the converged result unchanged
([CARV](https://arxiv.org/html/2605.21489)).

**Sampling instead of a point estimate.** Theory explains why single samples lose: an exact posterior sample has
twice the MMSE, and the mean of $K$ samples has $\mathbb{E}\|\bar x_K-x\|^2=(1+1/K)\,\mathrm{MMSE}$
([PMRF](https://arxiv.org/html/2410.00418v3)). But our probe averaged eight samples and still lost 10 mm at 100 mm.
The proximal version lost about 1 mm even from a very small start time. The loss is bias, not variance: the
per-frame reverse pass pulls each frame toward typical poses, and averaging cannot undo a shared pull. The
image-restoration literature agrees on which paradigm wins. Our SDS term is RED-diff restricted to a small-$t$
window, and RED-diff beats DPS, ΠGDM and DDRM in PSNR ([RED-diff](https://ar5iv.labs.arxiv.org/html/2305.04391)).
Making DPS more MAP-like raises its PSNR by 1–2 dB ([DMAP](https://arxiv.org/html/2501.18913v2)). The remaining
knobs within that paradigm, such as descending windows, normalized updates and momentum, mostly buy convergence. Our
window study found a flat surface, with at most 0.04 mm to gain.

**Filter bandwidth and chunk edges.** These two predictions held, but their gains are small. Kernel theory puts the
optimal bandwidth at $h\propto\sigma^{2/5}$, about 1.44× wider at 100 mm than at 40 mm
([Hansen](https://users.ssc.wisc.edu/~bhansen/709/kernel.pdf)). The measured optimum moved the right way and gained
0.13 mm. For the chunk edges, the note predicted about 0.4 mm, and the measured upper bound is 0.39 / 0.59 mm. The
note assumed scipy's reflect padding. Our `smooth_poses` instead truncates the kernel and renormalizes (checked in
the code). That predicts an endpoint variance ratio of 1.32, below the measured 23.4 / 15.1 = 1.55. It also places
the first frame's estimate about 1.1 frames into the chunk, a lag bias of order 10 mm for a joint moving at the
median 9.5 mm/frame (own calculation). That lag, rather than variance, explains most of the edge excess. Local-linear
edges target it directly.

## Head and wrists hold 80 % of the vertex error, and no joint sees them

The 22-joint skeleton has three leaf rotations that matter for vertices: the head and both wrists. The toes are set
to rest in the metric. Leaf rotations move no observed joint, so MPJPE is blind to them. SMPL-X has a dense face and
dense fingers: **6464 of its 10475 vertices belong to the head or the hands**. MPVPE on SMPL-X is therefore largely
a head-and-hand orientation metric. Head and neck vertices hold 52.7 % of the vertex error at 40 mm, and hand
vertices 27.5 %
([own diagnostic](../research_notes/Beating%20pose%20priors%20in%20motion%20denoising/own_validation_diagnostic.md)).

| Leaf rotations (head, both wrists) set to | 40 mm MPVPE | 100 mm MPVPE |
|---|---|---|
| Identity | 33.52 | 49.12 |
| The starting mean pose | 32.93 | 48.60 |
| Prediction (current pipeline) | 31.19 | 48.17 |
| Ground truth, constant per chunk (oracle) | 27.52 | 45.40 |
| Ground truth per frame (oracle) | 25.24 | 43.87 |

Validation, filtered predictions; MPJPE is unchanged in every row
([own diagnostic](../research_notes/Beating%20pose%20priors%20in%20motion%20denoising/own_validation_diagnostic.md)).

The current SDS barely touches these joints. It moves them only 7–13° away from the mean-pose start, which gains 1.7
mm at 40 mm and 0.4 mm at 100 mm. The mean geodesic errors at 40 mm are 13.8° for the head and 24.4° / 27.2° for the
wrists. Every Optuna study optimized MPJPE, so no setting was ever chosen for what it does to these joints. Their
estimate is a by-product. From the start to the prediction, the mean leaf error fell by 3.2° for 1.7 mm of MPVPE.
From the prediction to the per-frame oracle it falls by 21.8° for 6.0 mm. Each degree removed is thus worth about
**0.3–0.5 mm of MPVPE at 40 mm** (own calculation).

The literature fixes the right estimator but limits the expected gain. For a rigid segment rotated by an unobserved
angle φ, the expected squared vertex error is minimized by the circular mean $\hat\varphi=\arg\mathbb{E}[e^{i\varphi}]$.
For a full unobserved rotation it is minimized by a projection of the posterior mean rotation, weighted by the
segment's vertex second moment, onto SO(3). The cheap form is the chordal mean
$\hat R=\mathrm{proj}_{SO(3)}\big(\tfrac1K\sum_k R_k\big)$ of $K$ conditional samples. HybrIK and MANIKIN regress
$(\cos\varphi,\sin\varphi)$ with an $\ell_2$ loss, which approximates exactly this
([HybrIK](https://ar5iv.labs.arxiv.org/html/2011.14672)). For RSGM's family the gain from averaging is measured:
HuProSO3's IK from joint positions falls from 8.2 mm and 0.163 rad with one sample to 5.5 mm and 0.121 rad with the
mean of ten ([HuProSO3](https://arxiv.org/html/2404.05675v1)). The counterweight is IK-GAT, a supervised regressor
from 22 clean AMASS joints. It still errs by 16.5° at the head and 26.9–29.4° at the wrists
([IK-GAT](https://arxiv.org/html/2604.16629)). That is no better than our SDS estimate from noisy joints. Single
frames carry little information about these rotations. A gain must come from estimating the conditional mean rather
than staying near the start, and from pooling over the chunk. The chunk-constant oracle captures 3.7 of the 6.0 mm,
so the truth varies slowly within a chunk.

The proposed stage, in increasing cost, has three steps. First, on cached poses, pool only the head and wrist
rotations over time (σ 4–8 frames, or a chunk chordal mean); this tells whether the per-frame leaf estimates are
noisy or biased. Second, run an SDS pass on the leaf joints alone, with the other joints frozen and an own window
and weight chosen on MPVPE. Third, inpaint head and wrists with RSGM given the fitted body, take K = 8–16 samples per
frame, average them chordally and pool over frames. The expected gain is **0.5–1.5 mm of validation MPVPE**, with the
chunk-constant oracle as ceiling (3.7 / 2.8 mm). MPJPE does not change by construction.

Two caveats limit how much this separates the priors. First, the stage is prior-specific in what it measures,
namely the quality of $p(\text{leaf}\mid\text{body})$, but DPoser has conditional machinery too. In our completion
study the two priors were on par under the same procedure (inpainting 90.05 against 91.71 mm on the test, reversed
on validation), and DPoser's own optimization was the best completion front at 86.85 mm
([completion report](../../experiments/2026-11-13_pose_completion_rsgm_vs_dposer.md)). Giving DPoser its best
conditional estimator could favour DPoser. Second, validation does not predict the test well for MPVPE. Validation
MPVPE is 31.2 mm against 27.4 mm on the test at similar MPJPE. RSGM's MPVPE lead in the best validation trials (31.19
against 33.37 mm at 40 mm) shrinks to 0.21 mm on the test
([denoising report](../../experiments/2026-11-16_motion_denoising_rsgm_vs_dposer.md)). HumanEva's head and hand share
may be smaller than that of HDM05, SFU and MoSh. And no published Tab. 3 has an MPVPE column, so any gain here serves
our own column, not the published comparison.

## Shared temporal levers lower everyone and can erase the margin

Every temporal term, filter, data-term form and optimizer choice is method-agnostic. Fairness requires running each
one for DPoser, PoseD-Flow, VPoser and Pose-NDF alike. Report the "protocol" rows and the "best temporal" rows
separately, as NRMF reports per-frame priors with "-t" smoothing and "X + T-Y" rows
([NRMF](https://arxiv.org/html/2509.09667v1)). The candidates differ in what the evidence says about their gain.

**Edges and per-joint bandwidth** are free post-hoc changes on cached poses. Local-linear or Savitzky–Golay `interp`
edges, or a Whittaker smoother with natural boundary conditions, remove the lag bias of a truncated kernel. Padding
changes cannot ([Schmid et al.](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9026279/)). The gain is capped at
0.39 / 0.59 mm. At our 30 Hz build, σ = 2 frames has a half-amplitude cutoff near 2.8 Hz, from
$H(f)=e^{-2\pi^2\sigma_t^2f^2}$. Biomechanics practice smooths the trunk at 1–3 Hz but the feet at 8–15 Hz
([CGA FAQ](https://clinicalgaitanalysis.com/faq/cutoff.html)). End effectors dominate MPJPE: wrists 28, feet 28,
ankles 24 and elbows 22 mm against 9–16 mm for spine, collars and shoulders (validation, 40 mm). A narrower σ for distal joints, or smoothing in
joint space followed by a short data-only refit, is worth a sweep. It is capped from above, though. If the 5.0 mm
filter bias were independent of the rest, even a bias-free smoother at equal variance would reach only about
14.7 / 27.2 mm (own calculation). On the joints alone, no Whittaker smoother of order 1–3 beats the Gaussian by more
than 0.13 mm.

**Pooling before the prior step** is the most interesting untested shared change, mainly at 100 mm. Today the prior
sees each frame at the full input noise (152 mm mean error at 100 mm), and the filter only averages afterwards. It
cannot remove the per-frame bias that, by the rough decomposition above, dominates at 100 mm. One option
reparameterizes the poses as $\theta=G*\phi$, a fixed Gaussian or B-spline synthesis inside forward kinematics. The
data, prior and temporal terms then see the smoothed poses the metric scores. A cheaper probe pre-filters the noisy
joints and fits those. One fact supports trying it: the tuned temporal weight at 100 mm (2.04) is five times the
40 mm one (0.41), so in-loop coupling already earns more at high noise. Two facts argue against it. Filtering
$\hat x_0$ inside the proximal reverse loop made that probe worse (18.15 against 15.43 mm), though there the reverse
pass itself was the culprit. And no published experiment compares in-loop and post-hoc smoothing in a
prior-regularized SMPL fit. The risk for the margin is direct. Lowering the effective noise the prior faces moves
the 100 mm regime toward the 40 mm one, where the priors tie.

**A squared data term** is a one-line change that needs new weights. Under i.i.d. Gaussian joint noise the negative
log-likelihood is $\|y-\mathrm{FK}(\theta)\|^2/2\sigma^2$. Our `dposer_denoise` uses the unsquared per-joint
distance, as DPoser's code does (checked in our code). DPoser's paper writes squared terms
([DPoser](https://arxiv.org/html/2312.05541v2)), and PoseD-Flow uses MSE
([PoseD-Flow code](https://raw.githubusercontent.com/circle-group/PoseDFlow/main/motion_denoising.py)). No source
measures the difference on this protocol.

**A learned temporal model** has the largest but least transferable evidence. SmoothNet adds 0.8–5.9 mm over the best
classical filter on real estimator jitter ([SmoothNet](https://arxiv.org/html/2112.13715v2)). A DCT trajectory prior
gave 1.1–2.5 mm on HumanEva from 2D input ([MuVS](https://ar5iv.arxiv.org/html/1707.07548)). NRMF's transition fields
cut a per-frame prior's error by about 31 % on the HuMoR protocol ([NRMF](https://arxiv.org/html/2509.09667v1)).
Against this, Holden found learned temporal networks "not significantly stronger" than a Savitzky–Golay filter after
a per-pose denoiser ([Holden 2018](https://theorangeduck.com/media/uploads/other_stuff/neural_solver.pdf)). And
NRMF's own table shows such models compressing the gaps between priors. Training one is a separate project. It
serves absolute numbers, as "+T" rows for every prior, not RSGM's margin.

## Four protocol conflicts decide what a table may claim

**Preprocessing.** The DPoser maintainer said in October 2025 that the data are the raw HumanEva .npz files with "no
other pre-processing like cropping or sub-sampling" ([issue #17](https://github.com/moonbow721/DPoser-X/issues/17)).
Our build cuts 10 % at both ends of each file and resamples to 30 Hz, and that is the only preprocessing that gives
exactly the paper's 190 chunks. The scripts as published give 1002 chunks, and 240 without the 10 % cut
([denoising report](../../experiments/2026-11-16_motion_denoising_rsgm_vs_dposer.md)). The chunk count is the
stronger evidence. DPoser also says it follows HuMoR, which subsamples AMASS to 30 Hz
([HuMoR](https://ar5iv.labs.arxiv.org/html/2105.04668)). The frame rate matters for every temporal claim. The same
σ = 2 frames is a 5.6 Hz cutoff at 60 Hz but 2.8 Hz at 30 Hz. After optimal filtering, the same per-frame noise
costs about √2 more at 30 Hz (own calculation in the temporal notes). All our rows use one build, so internal
comparisons are fair. Comparisons with published absolute numbers are not.

**DPoser's loss.** DPoser's appendix writes squared L2 data and temporal terms on joints. Its code uses unsquared
norms, with the temporal term on SMPL-X vertices
([DPoser](https://arxiv.org/html/2312.05541v2),
[code](https://raw.githubusercontent.com/moonbow721/DPoser/main/run/tester/body/motion_denoising.py)). The notes
disagree about DPoser-X: one reads its App. G.2 as repeating the squared terms, the other finds only
$L_{IK}+L_{DPoser}$ and no temporal term ([DPoser-X](https://arxiv.org/html/2508.00599v2)). We follow the code. The
staircasing worry this raised is settled by measurement, and the squared form remains an untested shared option.

**Provenance of published rows.** PoseD-Flow's Tab. 3 could not be read; its PDF was too large and the CVF copies
returned 403. As quoted in our brief, its VPoser, Pose-NDF and w/o-prior rows equal DPoser's to the hundredth, which
suggests they were copied rather than rerun. DPoser's own HuMoR and MVAE rows match HuMoR's protocol (global motion, 3 s clips, AMASS
test), not this one ([HuMoR](https://ar5iv.labs.arxiv.org/html/2105.04668)). In our reruns PoseD-Flow's published
40 mm advantage over DPoser (18.88 against 19.87) does not reproduce: 18.62 against 17.89 for DPoser at its authors'
settings ([denoising report](../../experiments/2026-11-16_motion_denoising_rsgm_vs_dposer.md)).

**Second dataset, aggregation, splits, seeds.** For HPS, DPoser samples 10 chunks per directory with seed 42, and
PoseD-Flow samples 50 with an unseeded `random.sample`
([PoseD-Flow code](https://raw.githubusercontent.com/circle-group/PoseDFlow/main/motion_denoising.py)). One sampling
rule has to be chosen and stated. DPoser concatenates per-frame errors, while PoseD-Flow averages per sequence and
then takes `nanmean`. With equal 60-frame chunks and no NaNs the two agree (inference). HumanEva lies in the priors'
validation split, so no prior has trained on it. Our validation chunks (HDM05, SFU, MoSh) come from the same split
but behave differently, as the MPVPE gap above shows. Every row so far rests on one training seed and one
optimization seed. Optimization seeds move results by ≤ 0.1 mm. Training seeds have not been checked for denoising.

## Ranked experiments, validation first

The order weighs expected gain, cost and fairness. Steps marked **study** run a search over many settings and must
be announced before they start, per the project rules. Every setting is chosen on validation, with the rule written
before the test, and each test row runs once.

| # | Experiment | Moves | Kind | Expected gain and basis | Cost, gate |
|---|---|---|---|---|---|
| 1 | Diagnostics on cached poses: split the filtered error per joint into a chunk-level low-frequency part and a residual, for RSGM and DPoser at both levels. Add "w/o prior" with the tuned temporal and data weights and filter σ 1–3 | Nothing directly; decides between #4 and #6 and bounds any prior's share of MPJPE | Shared diagnostic | None by itself. The white-residual model (11.4 / 15.3 against 15.5 / 27.7 mm) suggests most of the 100 mm error is low-frequency bias. The w/o-prior row is also needed for the paper | Minutes; no network calls |
| 2 | Fairness rows: PoseD-Flow with the same post-filter (σ chosen on validation, on its cached poses); RSGM tuned weights with the other two training seeds of `fact_RDW` | Competitors' MPJPE and MPVPE; robustness of the 100 mm lead | Shared, fairness | PoseD-Flow should gain about 1.5–2.3 mm (the filter alone gave "ours" that much on validation). Will the −0.71 mm survive training seeds? | Minutes plus 4 validation runs; one test row each |
| 3 | RSGM with tuned weights at DPoser's step budget (3 × 133 / 3 × 267), one setting | MPJPE up, MPVPE down | Prior-specific (spends RSGM's cheaper steps) | −0.1 to −0.2 mm MPJPE at 40 mm. Basis: the same trade before the filter phase (test −0.17 / −0.09 mm, MPVPE +0.36 / +0.21 mm) | 2 validation runs |
| 4 | Head-and-wrist stage: (a) temporal pooling of leaf rotations only; (b) leaf-only SDS pass with own window and weight, selected on MPVPE; (c) RSGM inpainting, K = 8–16, chordal mean, pooled over frames. Same stage for DPoser (its inpainting and its own optimization) | MPVPE only | Prior-specific measure; DPoser needs its equivalent | 0.5–1.5 mm validation MPVPE; ceiling 3.7 / 2.8 mm (chunk-constant oracle). At 0.3–0.5 mm per degree, IK-GAT limits per-frame information. The test may gain less | (a) minutes; (b) a few runs, then a 2–3-knob **study**; (c) hours. Gate: > 0.5 mm validation MPVPE |
| 5 | Edge-aware and per-joint smoothing: local-linear or SG `interp` edges, Whittaker with natural boundaries, narrower σ for distal joints, joint-space smoothing plus a data-only refit | MPJPE and MPVPE | Shared | ≤ 0.39 / 0.59 mm MPJPE from edges (measured ceiling), realistically 0.1–0.3 mm. Per-joint σ is capped by the ~0.8 / 0.5 mm bias bound | Minutes on cached poses, both priors |
| 6 | Pooling before the prior step at 100 mm: (a) pre-filtered joints, then the fit; (b) $\theta=G*\phi$ inside forward kinematics. One setting on 100 chunks first | MPJPE mainly at 100 mm | Shared; may shrink RSGM's lead | Unknown, plausibly 0–1.5 mm. Basis: projection-then-filter leaves per-frame bias; higher tuned temporal weight at 100 mm. Against: the in-loop filter of the reverse probe was worse | A code change and a few runs; a **study** for both priors only if > 0.3 mm |
| 7 | Squared Gaussian data term, optionally a squared joint-velocity term (DPoser's paper form) | MPJPE | Shared | Unknown. The Gaussian likelihood is squared; the code form is not; PoseD-Flow uses MSE | Needs new weights: a **study** per prior |
| 8 | HPS as a second test set and 20 mm as an extra level, all rows | Both | Evidence, not a lever | Prior gaps grow with noise (Pose-NDF minus DPoser 0.20 / 2.26 / 12.92 mm). A second dataset tests whether the 100 mm lead is specific to HumanEva | Data on hand; the HPS sampling rule must be chosen first |
| 9 | Learned temporal model (SmoothNet-like or a transition field), trained on AMASS train with i.i.d. joint noise at 30 Hz, added to every prior as "+T" rows | Both | Shared; compresses gaps in NRMF | 1–6 mm for everyone (SmoothNet, NRMF). Holden saw no gain over SG | Days of training; a separate project |

Experiments 1–3 cost almost nothing and settle what the current claim is worth. Experiment 4 is the only one that
can open a gap that belongs to the prior. Experiments 5–7 improve everyone and must be run for both priors before
any claim.

## Directions the evidence says to drop

| Direction | Evidence | Status |
|---|---|---|
| Reverse-process or guided posterior sampling (DPS-like, DiffPIR-like proximal, means of K samples) | 1–10 mm worse than SDS on validation; each frame is pulled toward typical poses; RED-diff-type point estimates beat samplers in PSNR | Closed |
| Seed, iterate, antithetic or K-noise averaging; lr decay against a noise floor | Measured ≤ 0.1 mm; ceiling about 0.13 / 0.16 mm; CARV: variance reduction speeds, does not improve | Drop |
| Re-tuning the SDS window, lr or steps | Window study: ≤ 0.04 mm, flat surface | Exhausted |
| Better linear smoothers or per-level bandwidth | On joints alone no Whittaker smoother of order 1–3 beats the Gaussian by more than 0.13 mm; σ 3 at 100 mm gains 0.13 mm | Drop, except edges (#5) |
| Staircasing fixes for the velocity term | No still frames measured | Drop as a staircasing fix |
| Noise-level experts, per-joint or per-axis noise, new score networks | Expert cascade ±0.03 mm MPJPE; per-joint 19.47 against 18.63 mm; isotropic networks within 0.06 mm ([per-joint noise report](../../experiments/2026-11-18_denoising_per_joint_noise.md)) | Closed for denoising |
| Exact-likelihood MAP via the probability-flow ODE; Gauss–Newton or Riemannian optimizers for SDS | 100–1000× cost per step and no accuracy evidence ([Feng & Bouman](https://arxiv.org/html/2309.01949)); high-density modes look atypical ([Karczewski et al.](https://arxiv.org/abs/2411.01293v4)); the SDS optimum is already reached | Speed only |
| D-Flow for RSGM; NFSD, CSD, DDS, VSD | D-Flow 19.94 / 32.29 mm against SDS on the test; the SDS variants need a conditional model or target sampling | Drop |
| Twist estimation for limbs (HybrIK-style) | Forearms and upper arms hold 6.5 % of the vertex error | Drop beyond head and wrists |

## Conclusion

On this protocol, MPJPE at 40 mm measures the data and the shared temporal pipeline more than the prior. The prior
shows in two places: at high noise, where the per-frame estimate carries correlated bias that no filter removes, and
in the rotations that no joint observes. RSGM already leads in the first. The second is the only place where a
prior-specific change has measured headroom. So "clearly beating" the competitors is mostly a matter of where the
comparison looks, not of a missing trick. Report the 100 mm lead with its paired interval and the halved network
cost, add HPS and a third noise level, and make the head-and-wrist estimate an explicit, fairly shared stage whose
quality is the prior's own.

Two decisions follow before more compute is spent. First, decide whether the paper serves the margin or the
absolute numbers. Shared temporal levers serve the absolute numbers and can erase the margin, as NRMF's compressed
table shows, so they belong in separate "+T" rows. Second, decide how much MPVPE should count. The published table
lacks it, but on SMPL-X it is mostly a measure of exactly the degrees of freedom that only a prior can set. A
leaf-rotation geodesic error or a head-and-hand MPVPE, reported next to MPJPE, would make the protocol sensitive to
the property a pose prior is meant to have.
