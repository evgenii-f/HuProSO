# Band diagnostic: where each procedure loses accuracy

**Question.** In which band of noise does each task's current procedure lose its accuracy, and does that differ
between models (the cascade kx123, the base s10, the wide base 1536x6)? Generation showed it for kx123 alone (part B
of `generation_sampler/noise_check.py`): started from training poses noised to t = 0.06 the own sampler keeps the
spread of the data, started at 0.26 it loses it, so the spread is lost in 0.06 < t < 0.26.

**Design.** The procedure starts at the first time t_g <= t_k of its own time grid from the true pose noised by
IGSO(3) of s(t_g), and runs the steps of that grid below t_g as it would from t = 1 (same settings, same steps). If the
error from t_k is that of the start from t = 1, the procedure loses its accuracy below t_k; if it is lower, above.
The difference of neighbouring starts is the share of the band between them. t_k = 0.6, 0.26, 0.12, 0.06, 0.02, 0.006
(sqrt(s) about 1.16, 0.50, 0.23, 0.12, 0.04, 0.01 rad; 0.26 is the anneal's switch, the last three kx123's edges).

| task | procedure (as `generation_sampler/band_valid.sh`) | validation | the truth | metrics |
|---|---|---|---|---|
| completion | RePaint + DPS at s10's points t14 and t91r5, 400 EDM steps | V4, 1000 poses, K = 10 | the pose (visible joints as observed) | mean, best of 10 (MPVPE), APD |
| generation | own sampler (lam1) and ode_sde, 100 steps | 8601 poses | training poses (no truth: a draw) | FID_val, FID own, APD, dNN, W, recall, precision |
| denoising | SMC (E, K) = (1, 1), acceleration term, scales 1, 0.25, 0.1 (adaptive read on the Mac) | 200 chunks, 40 and 100 mm | the clean motion | MPJPE, MPVPE |
| mesh recovery | anneal `kx123_330_14_w50_toes`, seeds 0 and 1 | 3DPW, 330 images | the body pose only (root, shape, camera of the camera stage) | PA-MPJPE one fit, Karcher of 8 |

The starts from t = 1 are the stored rows of `band_valid.sh` (kx123: completion/cache/valid/kx123_V4_*,
generation_sampler/valid/{lam1,ode_sde}, denoising/smc_kx123_p1_e1*, hmr/valid3dpw/anneal_330_14). It chooses
nothing: no setting, model or test follows from it.

**Details that matter for reading.**
- The anneal (denoising, mesh recovery) explores while sqrt(s) is above explore_until (0.5 rad in denoising, 0.25 in
  mesh recovery). A start below it has no exploring step: the K particles start apart and only refine (smc off).
- Mesh recovery: the true SMPL pose on SMPL-X already has PA-MPJPE 30.1 mm against 3DPW's joints (20 images): the
  floor of that column.
- Generation starts from training poses, so FID own and dNN (against the training poses) fall towards 0 as t_k -> 0;
  FID_val, APD and the harness do not. ode_sde differs from lam1 only above sqrt(s) = 0.5 rad, so only the starts
  above it have an ode_sde row.
- Denoising uses weights.pt of the model folder, as the stored rows from t = 1 (anneal_denoise.py's default); the other
  tasks use weights_ema.pt.

**Run.** `run.sh <model>` with PART = t14 | t91r5 | rest (three processes); outputs under
`~/data/experiments/band_oracle/`. Code: `common.py` (start times, the tail of the anneal's grid), `completion.py`,
`generation.py`, and `--oracle-t` of `denoising_smc/anneal_denoise.py` and of `explore/hmr/anneal_ehf.py run`.
