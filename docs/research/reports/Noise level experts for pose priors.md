# Noise-level experts: known in image diffusion, new for pose priors and inverse problems

The cascade of noise-level experts (copies of the trained score network fine-tuned on narrow low-noise bands, one
network per $t$ at sampling) is **not new as a technique**. eDiff-I (Balaji et al., 2022) trains one model, splits
it into experts for noise intervals, and has an explicit low-noise expert. Decouple-Then-Merge (DeMe, CVPR 2025)
fine-tunes copies of a pretrained model on timestep ranges. The SDXL refiner and Wan 2.2 use a separate low-noise
model. **It is new for human pose priors, and as far as found, for inverse problems with any prior.** None of about
twenty pose, body, motion and Lie-group models checked uses separate networks by noise level; the one motion model
that does (B2A-HDM) splits its range in equal halves for text-to-motion generation in a Euclidean latent space. No
work was found that evaluates noise-level experts of the prior on inpainting, completion or guided posterior
sampling. A paper can therefore claim the **diagnosis and its consequence** — the completion error of an SO(3)^J
pose prior sits at small noise, and a low-noise expert removes most of it while unconditional samples do not
change — not the cascade itself, and must cite eDiff-I and DeMe. Confidence that no published pose prior uses
noise-level experts: about 75%; that none evaluates them on an inverse problem: about 60% (image restoration is a
large literature and was searched less thoroughly).

## What exists in general diffusion

| Work | Split of the noise range | Experts obtained by | Motivation | Evaluated on | Distance to ours |
|---|---|---|---|---|---|
| eDiff-I (Balaji et al., 2022) | 2-3 intervals by training noise mass; one low-noise expert | one model trained, then "progressively split" and fine-tuned | capacity at fixed sampling cost | text-to-image generation | Closest in procedure; no diagnosis, no inverse problem |
| DeMe (Ma et al., CVPR 2025) | 4 equal ranges in $t$ | fine-tuned copies of a pretrained model, merged back into one | gradient conflict between timesteps | unconditional and text-to-image FID | Same procedure, gains placed at high noise, final model merged |
| ERNIE-ViLG 2.0 (2022) | 10 equal ranges | separate denoisers | capacity | text-to-image | Uniform split |
| MEME (Lee et al., 2023) | 4 ranges | different architectures per range | frequency content per noise level | generation | Architecture, not fine-tuning |
| SDXL refiner (Podell et al., 2023) | one low-noise refiner | separately trained model | detail | text-to-image | Low-noise model, generation only |
| Wan 2.2 (2025) | 2 experts, switch by an SNR rule | separate MoE experts | capacity | video generation | High/low split, generation only |
| Esfandiari et al. (2025) | hard switch at a time $\eta$ | two existing models (EDM high, VDM low) | likelihood vs quality | CIFAR-10: 2.63 bpd with FID 2.01 | Supports "a low-noise model raises likelihood, FID unchanged" |
| Go et al. (2023), negative transfer | clusters of timesteps | loss weighting / routing | conflict between noise levels | generation | Explains why an all-$t$ control gains less |

All splits found are fixed rules (uniform in $t$, equal training mass, an SNR threshold, clustering). None places
several log-spaced bands inside $t < 0.1$, and none chooses the bands from a measured error profile. The papers
disagree on which end matters: DeMe, ANT and DiT-MoE point to high noise; multi-stage diffusion, Remix-DiT and Soft
Truncation to low noise. Our result sides with the low-noise group, for completion. Hard switching at sampling is
standard (eDiff-I, ERNIE, Wan 2.2); a test of blending at band edges, as ours (no gain), was not found.

The step-matched control has precedents: DeMe reports that fine-tuning on all timesteps barely moves CIFAR-10 FID
(4.40 against 4.42 pretrained; this number comes from a model summary of the ablation, not read verbatim), and
Remix-DiT's continued training gains less than its experts. Our control (a third of the gain) fits.

## Pose, body, motion and Lie-group models

One network over the whole schedule in every pose or body prior checked: DPoser, DPoser-X (several networks, but
by body part), PoseD-Flow / PoseRFM, GFPose, ScoreHMR, BUDDI, PADS, NRDF, Pose-NDF. Motion models split by other
axes: trajectory and pose (RoHM, GMD), sequence time, person and joint (PriorMDM), quantization layer (MoMask); the
2024-2026 "refiners" for meshes and hands are later stages of a pipeline, not noise bands.

| Work | Noise-level experts | Relation to small noise | Distance to ours |
|---|---|---|---|
| B2A-HDM (Xie et al., arXiv 2023) | 2 denoisers in the advanced model, each on half of its steps, trained jointly in one procedure | none measured | Only motion work with interval experts; generation, Euclidean latent, equal halves, no diagnosis |
| MotionMix (2024) | one network; noisy annotated data above a pivot step, clean unannotated below | uses the split for data, not capacity | Same idea of a pivot in $t$, one network |
| DPoser / DPoser-X | none | optimizes only on $t \in [0.05, 0.2]$ | Chooses where to query one network |
| ScoreHMR, BUDDI, RoHM, PhysDiff | none | invert or guide only at low $t$; PhysDiff projects best at the end | Same: placement, not capacity |
| FrameDiff, FrameFlow (SE(3), proteins) | none | extra losses only for $t < T/4$; separate rotation schedule | Small noise matters on Lie groups too, one network |
| Zhang et al. (2026), manifold theory | small- and large-noise sub-networks joined by a time switch | small-noise error dominates (theory) | Strongest support; no experiments seen |
| AlignHuman (2025) | one LoRA per timestep segment of a shared base | — | Closest to "fine-tuned copies per band"; audio-driven video, not pose |

No pose prior measures its own error as a function of $t$, so the per-$t$ diagnosis (+4.15 mm of completion error
below $t = 0.1$, −0.13 mm above) appears new for this field.

## Why small noise: what the literature supports and where it disagrees

- **Not where the error is largest.** In images the largest fixable denoiser error is at intermediate noise (Niedoba
  et al.; the optimal-loss analysis of Xu et al. 2025). The claim should be that small noise is **most consequential
  for completion**, not that the network is worst there.
- **Small noise is invisible to FID and decisive for likelihood.** EDM calls low-noise denoising hard and irrelevant
  for FID; Soft Truncation, maximum-likelihood training (Song et al. 2021, VDM) and Esfandiari et al. tie likelihood to
  small $t$. This matches our generation tests (no change in FID, W, recall, precision; log-likelihood +2.2).
- **The DSM signature is the known signature of memorization at low noise.** Bonnaire et al. (NeurIPS 2025, oral)
  track the loss at $t = 0.01$: training loss keeps falling, test loss rises, FID stays flat. Our expert fits
  training poses much better and held-out poses slightly worse while completion improves. **No work shows that this
  regime helps a conditional task**, so our result is a new data point, and an uncomfortable one: a reviewer will
  read it as memorization unless completions are shown not to copy training poses.
- **Guided samplers are said to fail at intermediate $t$** (DPS-style error analyses; guidance unnecessary at low
  noise, Kynkäänniemi et al. 2024). Completion with hard constraints on visible joints is a different mechanism;
  this needs to be argued, not assumed.
- **Nothing found explains why the gain on validation is several times smaller than on test.**

## What a paper can claim

1. **Not new:** experts per noise interval, fine-tuned from a shared model; hard switching; a step-matched control
   gaining less. Cite eDiff-I, DeMe, the SDXL refiner, Wan 2.2, Go et al.
2. **New for pose priors (moderate confidence):** a score prior on SO(3)^J with noise-band experts; a per-$t$
   diagnosis of where the prior's completion error comes from; bands chosen from that diagnosis (log-spaced, inside
   $t < 0.1$) instead of a fixed rule.
3. **New, as far as found, for any prior:** noise-level experts of the prior evaluated on an inverse problem
   (RePaint + DPS completion), with a gain there and none in unconditional generation.
4. **Risks to address before claiming:** the memorization reading of the DSM numbers (distance of completions to the
   nearest training pose), the validation/test gap, one seed.

Checks suggested by the notes: the per-$t$ held-out DSM against an estimate of the optimal loss for s10 and the
expert; distances of completions, test and validation poses to the nearest training pose; ODE likelihood against the
ELBO for both models.

## Sources and how they were checked

Notes, with URLs and a verification mark per claim:
[general_diffusion_experts.md](../research_notes/Noise%20level%20experts%20for%20pose%20priors/general_diffusion_experts.md),
[pose_motion_lie_priors.md](../research_notes/Noise%20level%20experts%20for%20pose%20priors/pose_motion_lie_priors.md),
[small_noise_errors_inverse_problems.md](../research_notes/Noise%20level%20experts%20for%20pose%20priors/small_noise_errors_inverse_problems.md).
Five claims were re-read on the arXiv pages on 2026-12-07:

- eDiff-I (https://arxiv.org/abs/2211.01324): one model split into experts, an explicit low-noise expert — verified.
- Bonnaire et al. (https://arxiv.org/abs/2505.17638): loss at $t = 0.01$, train down, test up, FID flat; NeurIPS 2025
  oral — verified.
- Esfandiari et al. (https://arxiv.org/abs/2511.19434): hard switch EDM/VDM, 2.63 bpd at FID 2.01 — verified; the
  switch is a time $\eta$, and the venue in its comment should be checked before citing.
- B2A-HDM (https://arxiv.org/abs/2312.10960): two interval denoisers, latent space — verified; trained jointly, not
  separately; the one-denoiser FID 0.315 only from a summary.
- DeMe (https://arxiv.org/abs/2410.06664): fine-tuned copies on equal ranges, merged; CVPR 2025 — verified; the
  all-$t$ control (FID 4.40) not read verbatim.

About twelve motion, 3D-pose and SO(3) diffusion works were not re-read in this round and are marked so in the
notes; some of their arXiv numbers were written from memory and must be checked before citing.
