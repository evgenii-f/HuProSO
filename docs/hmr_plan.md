# Human mesh recovery (HMR) on EHF with our pose priors

Branch `feature/hmr`. Agreed with the user on 2026-12-08.

## Question

DPoser and PoseD-Flow both report the fitting of SMPL-X to 2D keypoints on EHF (PA-MPJPE). Where do our SO(3)^J priors
stand on this nonlinear inverse problem, with no tuning, against both under one protocol?

## Task

Unknowns: global orientation $R_0 \in SO(3)$, body pose $x \in SO(3)^{21}$, shape $\beta \in \mathbb{R}^{10}$, camera
translation $\tau \in \mathbb{R}^3$. SMPL-X gives 25 OpenPose joints $J_j(R_0, x, \beta)$ (skeleton joints plus the
vertices of nose, eyes, ears, toes and heels); the camera is perspective with identity rotation,
$\Pi(p) = f (p_x / p_z, p_y / p_z) + c$, $f = \sqrt{W^2 + H^2}$, $c$ the image centre.

Stage 1 (camera, 100 Adam steps, lr 1e-2), shoulders and hips $\mathcal{T} = \{2, 5, 9, 12\}$:
$$\min_{R_0, \tau} \sum_{j \in \mathcal{T}} c_j^2 \lVert \Pi(J_j + \tau) - k_j \rVert^2 + 100^2 (\tau_z - \tau_z^0)^2 .$$

Stage 2 (body, 5 stages x 100 Adam steps, lr 1e-2, camera frozen):
$$\min_{R_0, x, \beta} \sum_j c_j^2 \sum_{d} \rho_\sigma\big(\Pi(J_j + \tau)_d - k_{j,d}\big)
  + \lambda_p^2 E_p(x; t_k) + \lambda_a^2 E_a(x) + \lambda_\beta^2 \lVert \beta \rVert^2,$$
$\rho_\sigma(e) = \sigma^2 e^2 / (\sigma^2 + e^2)$ (GMoF, $\sigma = 100$ px), confidences 0 for OP Neck, RHip, LHip,
$E_a$ the SMPLify angle prior of elbows and knees, weights per stage
$\lambda_p = \lambda_\beta = (50, 20, 10, 5, 2)$, $\lambda_a = (150, 50, 30, 15, 5)$.

Prior $E_p$:

- DPoser (their method, their code `run/tester/body/smplify.py`): on the z-scored axis-angle $u$,
  $u_t = \alpha_t u + \sigma_t z$, $\hat u_0 = \mathrm{sg}[(u_t + \sigma_t^2 s_\theta(u_t, t)) / \alpha_t]$,
  $E_p = \frac{1}{B} \sum_b w(t) \lVert u - \hat u_0 \rVert^2$, $w = \frac12 \sqrt{1 + (\alpha_t / \sigma_t)^2}$,
  $t$ linear from 0.12 to 0.08 over the 500 steps.
- RSGM (ours, the same form on SO(3)^J, as `rsgm_complete`): $x_t = x \, \mathrm{Exp}(\varepsilon)$ with the IGSO(3)
  noise of Brownian time $s(t)$, $\hat x_0 = \mathrm{sg}[x_t \, \mathrm{Exp}(s(t) \, s_\theta(x_t, t))]$,
  $E_p = \frac{1}{B} \sum_b \sum_j w(t) \, d(x_j, \hat x_{0,j})^2 / \bar\sigma_j^2$ with DPoser's weight and units
  ($\bar\sigma_j^2$ the mean variance of the joint's three axis-angle coordinates in DPoser's normalizer, so that the
  term has the size of DPoser's for the same pose error); the toes (SMPL joints 10, 11), which our 19-joint models do
  not have, are fitted by the keypoints alone, without a prior term.
- PoseD-Flow (their method, `experiment/smplify.py`): D-Flow on the latent of PoseRFM, their weights (later step).

## Protocols

- "as theirs": their fixed bbox [400, 100, 1000, 1200] for the initial camera, the mean pose of
  `smpl_mean_params.npz` and their bend pose when the keypoint box starts below y = 400 px, the side-view flip with
  their batch-wide shoulder distance (which practically never fires). Needed to reproduce their numbers; main table.
- "clean" (supplement): camera from the torso length (their `guess_init`), the mean pose, the flip per image.

## Data

- EHF (100 images, SMPL-X ground truth meshes `*_align.ply`), from smpl-x.is.tue.mpg.de, in `~/data/ehf/EHF/`.
- ViTPose whole-body keypoints and CLIFF poses as used by PoseD-Flow (their Google Drive zip):
  `~/data/ehf/posedflow_zip/data/ehf/`.
- DPoser-X body checkpoint (Hugging Face `Moon-bow/DPoser-X`, `body/BaseMLP/last.ckpt`, EMA weights),
  converted to our format by `scripts/convert_dposer_x.py`; normalizer `body_normalizer/axis_normalize2.pt`.
- `smpl_mean_params.npz`, `bend_pose.npz`: the copies in PoseD-Flow's `examples/` are byte-identical to DPoser's
  `lib/data/` (same git blob hashes).

## Metrics

PA-MPJPE on the 22 SMPL-X body joints (J_regressor on both meshes, Procrustes with scale), PA-MPVPE on all 10475
vertices, PCK@50 (3D, after Procrustes; PoseD-Flow's paper calls it 2D), MPJPE after pelvis alignment. All 100 images
(PoseD-Flow evaluates 96).

## Rows, no tuning

Hyperparameters are the authors' for their models. Our models run DPoser's pipeline with all its weights; only the
time is translated, by a rule fixed before the test: at every step DPoser's time $t_D$ (0.12 to 0.08) is mapped to
the time $t$ of our model whose Brownian time, averaged over the joints, equals the variance of DPoser's noise in
axis-angle units averaged over the same joints, $\overline{s_j(t)} = \overline{\sigma_{t_D}^2 \bar\sigma_j^2}$; the
weight is DPoser's $w(t_D)$. Three seeds of the prior noise, mean and std.

| Row | Prior | Method |
|---|---|---|
| no prior | - | angle + shape priors only |
| DPoser-X (theirs) | their checkpoint | SDS, their settings |
| DPoser (ours) | `dposer_posedflow_s10` | SDS, their settings |
| PoseD-Flow | their checkpoint | D-Flow, their settings |
| RSGM 1536x6 s10, fact_RDW s10, kx123 | ours | SDS, DPoser's settings, translated t |

Gates: our DPoser-X row near the published DPoser number (PoseD-Flow Tab. 5: PA-MPJPE 56.05 mm); our PoseD-Flow row
near 54.85 mm. Outcome of the first (2026-12-08, [report](experiments/2026-12-08_hmr_ehf.md)): 56.05 mm is from
DPoser's arXiv v2 and no released checkpoint reaches it; our pipeline reproduces v1 (57.28 mm) and the no-fitting
108.57 mm, so the checks replace this gate.

## Later

Tuning on a synthetic validation set (AMASS validation poses projected with ViTPose-like noise), D-Flow for RSGM, DPS
(posterior sampling with the projection as the operator), CLIFF initialization.
