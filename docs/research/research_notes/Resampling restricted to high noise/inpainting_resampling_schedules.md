# Where in the noise schedule diffusion inpainting / inverse-problem methods resample (time travel, restart)

Convention in these notes: "high noise" = large t (start of sampling), "low noise" = small t (end of sampling).
"Verified in code" means I read the source file myself (downloaded as text, not run). "Verified in paper" means
the statement comes from the paper text (via arXiv HTML). Everything else is marked as inference.

## Q1. RePaint (Lugmayr et al., CVPR 2022): jump schedule (r, j) and the official code

### Takeaway
RePaint resamples at (almost) every step of the schedule by default (T=250, j=10, r=10). The official
`get_schedule_jump` has a `start_resampling` parameter, but it restricts resampling to the **low-noise** side
(`t <= start_resampling`), i.e. the opposite of "high noise only". The only reported use of a restricted start
(T=100, "start resampling below t=50") also resamples only in the low-noise half. No early-vs-late ablation exists.

### Cited Findings
- Paper setting: "we use T=250 timesteps, and applied r=10 times resampling with jumpy size j=10" (Sec. 5.1). — [RePaint arXiv HTML](https://arxiv.org/html/2201.09865v4)
- Appendix G (video / visualisation): "we set the number of diffusion steps to T=100 and start resampling below t=50", jump length j=5, r=9. This is the only place the paper restricts the time range, and it restricts to the LOW-noise half. — [RePaint arXiv HTML](https://arxiv.org/html/2201.09865v4)
- Ablation Table 3 (CelebA, LaMa Wide, 32 images, LPIPS): r in {5,10,15} x j in {1,5,10}; e.g. r=10: j=1 0.088, j=5 0.073, j=10 0.068. Text: larger j=10 is better; j=1 gives blurrier outputs; more resamplings help. Fig. 3: benefit "saturates at about n=10 resamplings". No ablation over WHERE in time resampling is applied. — [RePaint arXiv HTML](https://arxiv.org/html/2201.09865v4)
- Table 2 (ImageNet, equal compute): slowing down T=250..1000 gives LPIPS 0.161–0.179, resampling T=250 r=1..4 gives 0.168 -> 0.134; "there is no visible improvement at slowing down". — [RePaint arXiv HTML](https://arxiv.org/html/2201.09865v4)
- Comparison to SDEdit-style resampling "which repeats the reverse process from t=T/2 to t=0 several times" (Table 4): RePaint's per-jump resampling is substantially better, especially for super-resolution masks. — [RePaint arXiv HTML](https://arxiv.org/html/2201.09865v4)
- Diversity: Appendix E / Table 6 reports a "Diversity Score" per mask type (CelebA-HQ, 32 images; e.g. Wide 16.40, Half 17.31, Expand 17.11), but only for the default schedule — no diversity vs. resampling-placement study. — [RePaint arXiv HTML](https://arxiv.org/html/2201.09865v4)
- **Code (verified, `guided_diffusion/scheduler.py`)**: signature
  `get_schedule_jump(t_T, n_sample, jump_length, jump_n_sample, jump2_length=1, jump2_n_sample=1, jump3_length=1, jump3_n_sample=1, start_resampling=100000000)`.
  - Jump positions: `for j in range(0, t_T - jump_length, jump_length): jumps[j] = jump_n_sample - 1` -> with t_T=250, jump_length=10 jumps happen at t = 230, 220, ..., 10, 0, each `jump_n_sample-1` = 9 times (so r=10 passes). Only the top ~20 steps (t > 230) have no jump.
  - Restriction: a jump fires only if `jumps.get(t, 0) > 0 and t <= start_resampling - jump_length`; the per-step resampling (`n_sample`) fires only if `t + 1 < t_T - 1 and t <= start_resampling`. So `start_resampling` = upper bound on t: resampling is allowed only at LOW noise (t below the threshold). There is no parameter for an upper-only (high-noise) window. Default `100000000` = no restriction.
  - `get_schedule_jump_paper()` hard-codes t_T=250, jump_length=10, jump_n_sample=10 (no restriction); the plotting helper `get_schedule_jump_test` calls it with `start_resampling=250` (= t_T, i.e. effectively no restriction).
  - Config `confs/face_example.yml`: `schedule_jump_params: t_T: 250, n_sample: 1, jump_length: 10, jump_n_sample: 10` (no `start_resampling`). — [RePaint scheduler.py](https://github.com/andreas128/RePaint/blob/main/guided_diffusion/scheduler.py); [face_example.yml](https://github.com/andreas128/RePaint/blob/main/confs/face_example.yml)
- Critique of early steps: TD-Paint notes "In the first inpainting step, inputs contain a high noise level and limited information about the condition", and removes resampling entirely by giving known pixels t=0 ("we can eliminate RePaint's resampling mechanism"); RePaint needs ~5k network evaluations per image. — [TD-Paint arXiv HTML](https://arxiv.org/html/2410.09306)

### Inferences
- To get "resample only at high noise" with the RePaint code one would need to edit the condition to `t >= threshold` (or post-filter the jumps dict); the shipped switch goes the other way. RePaint's authors evidently thought of restricting resampling to the low-noise part (Appendix G), not the high-noise part.
- Since jumps are j=10 steps long, a jump starting at t lands at t+10; with `start_resampling` the forward jumps also never exceed `start_resampling` (condition `t <= start_resampling - jump_length`).

### Gaps
- No RePaint experiment compares resampling in early vs. late segments, nor diversity as a function of placement.

## Q2. DDNM / DDNM+ (Wang et al., ICLR 2023) time-travel

### Takeaway
DDNM+'s time travel (travel length l, interval s, repeat r) is applied uniformly over the whole schedule; neither the paper nor the code has a time-range restriction. The public configs actually disable it (`travel_repeat: 1`).

### Cited Findings
- Paper: time travel is Algorithm 2 (DDNM+), parameters l = "travel length", s "controls the interval of using the time-travel trick", r "determines the repeat times"; it fixes poor "Realness" / global harmony when range-space content is "too local to guide the reverse diffusion process" (large-mask inpainting, large-scale SR, low-ratio CS). No restriction to a stage of sampling is described. — [DDNM arXiv HTML](https://arxiv.org/html/2212.00490v2)
- Settings: Sec. 4.2 "T=250, l=s=20, r=3 for DDNM+" (to match DDNM T=1000 compute); Fig. 3 uses l=s=10, r=5. Table 2 (right): time travel improves FID, e.g. colorization 22.79 -> 18.23, CS 10% PSNR 15.74 -> 26.33. — [DDNM arXiv HTML](https://arxiv.org/html/2212.00490v2)
- **Code (verified)**: `guided_diffusion/diffusion.py` defines `get_schedule_jump(T_sampling, travel_length, travel_repeat)` = RePaint's jump function without any `start_resampling` argument: `for j in range(0, T_sampling - travel_length, travel_length): jumps[j] = travel_repeat - 1`; jump whenever `jumps.get(t, 0) > 0`. Same in `functions/svd_ddnm.py`. — [DDNM diffusion.py](https://github.com/wyhuai/DDNM/blob/main/guided_diffusion/diffusion.py)
- Configs (verified): `configs/celeba_hq.yml`, `imagenet_256.yml`, `imagenet_256_cc.yml` all have `time_travel: T_sampling: 100, travel_length: 1, travel_repeat: 1` -> `travel_repeat - 1 = 0` jumps, i.e. time travel OFF by default. The `hq_demo` uses a copy of RePaint's `scheduler.py` (byte-identical, so it carries `start_resampling`, unused) with `schedule_jump_params: t_T: 100, n_sample: 1, jump_length: 10, jump_n_sample: 3`. — [DDNM README / configs](https://github.com/wyhuai/DDNM); [hq_demo inet256.yml](https://github.com/wyhuai/DDNM/blob/main/hq_demo/confs/inet256.yml)

### Inferences
- DDNM's reported finding is "time travel helps realness", not where it helps; there is no evidence from DDNM on early vs late.

### Gaps
- Did not read DDNM's appendix past ~100k characters; an appendix ablation on l/s/r might exist but none on placement was found in the main text.

## Q3. Restart sampling (Xu et al., NeurIPS 2023): interval placement

### Takeaway
Restart's single interval is placed at LOW noise (EDM sigma in [0.05–0.14, 0.3] out of sigma_max = 80) because accumulated error is largest at the end; but on ImageNet-64 its multi-level configuration adds restart intervals across the schedule, including one at very high noise [19.35, 40.79] with K=1–3. Sensitivity: FID is best with t_min close to 0 on VP.

### Cited Findings
- CIFAR-10 VP: "[t_min,t_max]=[0.05,0.3]" (Sec. 4.1); NFE=75: t_min=0.06, t_max=0.30, K=10. The interval is placed "towards the end of the main backward process", where accumulated error is largest; Theorem 2: restart contracts the accumulated error at t_max, while extra sampling error grows ~linearly with K (sweet spot in K, Fig. 5). — [Restart arXiv HTML](https://arxiv.org/html/2306.14878v2)
- Table 3 (CIFAR-10): VP (N_main, N_Restart, K, t_min, t_max) e.g. (18, 3, 10, 0.06, 0.30); VP + DPM-Solver-3 uses t_max = 1 at low NFE; EDM / PFGM++: (18, 3, 2, 0.14, 0.30). — [Restart arXiv HTML](https://arxiv.org/html/2306.14878v2)
- Table 5 (ImageNet 64, EDM), multi-level, e.g. NFE 623: N_main 36; intervals (N_Restart, K, t_min, t_max) = (10, 3, 19.35, 40.79), (10, 3, 1.09, 1.92), (7, 6, 0.59, 1.09), (7, 6, 0.30, 0.59), (7, 25, 0.06, 0.30). Note K grows toward LOW noise (25 restarts at [0.06,0.3] vs 1–3 at high noise). "a 1-level Restart is sufficient for CIFAR-10"; multi-level helps on harder data. — [Restart arXiv HTML](https://arxiv.org/html/2306.14878v2)
- Table 10 (Stable Diffusion v1.5, N_main=30): w=3: (10, 2, 0.1, 3); w=5,8: (10, 2, 0.1, 2); w=2: (5, 2, 1, 9), (5, 2, 5, 10) — i.e. at low guidance the restarts move to higher noise (as printed in the paper). — [Restart arXiv HTML](https://arxiv.org/html/2306.14878v2)
- Appendix D.2 sensitivity: t_min swept with t_max = t_min + 0.3, and interval length swept with t_min = 0.06. "FID scores achieve a minimum at a t_min close to 0 on VP, indicating higher accumulated errors at the end of sampling and poor neural estimations at small t"; V-shaped trend in interval length ("a longer interval enhances contraction but may add more additional sampling errors"); "selecting t_max close to the dataset's radius usually ensures effective mixing when t_min is small". — [Restart arXiv HTML](https://arxiv.org/html/2306.14878v2)
- Abstract: in Stable Diffusion, Restart better balances text-image alignment, visual quality and diversity. — [Restart arXiv abstract](https://arxiv.org/abs/2306.14878)

### Inferences
- Restart is unconditional/text-conditional sampling, not inpainting; its error-contraction argument favours low-noise placement for sample quality (FID). The SD w=2 row and the ImageNet top level are the only places it restarts at high noise, and there with few repeats.

### Gaps
- Fig. 10 numbers (sensitivity curves) are only in the figure; I could not read numeric values.

## Q4. CoPaint (Zhang et al., ICML 2023): time-travel schedule

### Takeaway
CoPaint-TT applies RePaint-style time travel (tau=10, K=1) over the whole schedule in the paper, but the **official code has an explicit switch `time_travel_filter_type` with options `firstp-X`, `firstn-N` (time travel only in the first X% / first N steps of sampling = HIGH noise only) and `lastp-X`, `lastn-N` (LOW noise only)**. This is the closest official-code match to "resample only at high noise". Default is `none`, and the paper reports no ablation on it.

### Cited Findings
- Paper: time travel every tau steps when "t mod tau = 0 and t <= T - tau", K rewind rounds; CoPaint-TT uses tau=10, K=1, G=2 gradient steps, 250 steps. Table 2 (CelebA-HQ, Half): K=1/2/5 -> LPIPS 0.180/0.179/0.181; tau=2/5/10/20 -> 0.186/0.178/0.180/0.181 ("K=1 is sufficient"; tau "does not have a significant impact ... with tau>=5"). No early/late ablation and no diversity metric reported. — [CoPaint arXiv HTML](https://arxiv.org/html/2304.03322)
- **Code (verified, `guided_diffusion/new_scheduler.py`)**:
  ```python
  def repaint_step_filter(filter_type, max_T):
      if filter_type == "none":
          return lambda x: False
      elif filter_type.startswith("firstp"):
          percent = float(filter_type.split("-")[1])
          return lambda x: x < max_T * (1.0 - percent / 100.0)  # this isreverse
      elif filter_type.startswith("lastp"):
          percent = float(filter_type.split("-")[1])
          return lambda x: x > max_T * percent / 100.0  # this isreverse
      elif filter_type.startswith("firstn"):
          num = int(filter_type.split("-")[1])
          return lambda x: x < max_T - num
      elif filter_type.startswith("lastn"):
          num = int(filter_type.split("-")[1])
          return lambda x: x > num
  ```
  and in `ddim_repaint_timesteps(num_inference_steps, ddpm_num_steps, jump_length=10, jump_n_sample=10, device=None, time_travel_filter_type="none")`:
  `for j in range(0, num_inference_steps - jump_length, jump_length): if step_filter(j): continue  # don't do time travel when t is close to T`, then `jumps[j] = jump_n_sample - 1`.
  The filter returns True = SKIP. Hence `firstp-X` keeps jumps only at j >= max_T(1 - X/100) (first X% of the reverse pass, high noise); `firstn-N` keeps j >= max_T - N; `lastp-X` keeps j <= max_T*X/100; `lastn-N` keeps j <= N. — [CoPaint new_scheduler.py](https://github.com/UCSB-NLP-Chang/CoPaint/blob/master/guided_diffusion/new_scheduler.py)
- Config / scripts (verified): `configs/celebahq.yaml` -> `ddim.schedule_params: num_inference_steps: 250, ddpm_num_steps: 250, jump_length: 1, jump_n_sample: 1, use_timetravel: false, time_travel_filter_type: none`; `optimize_xt.optimize_before_time_travel: true`. `scripts/copaint-tt.sh` runs `--ddim.schedule_params.jump_length 10 --ddim.schedule_params.jump_n_sample 2 --ddim.schedule_params.use_timetravel` (jump_n_sample 2 = K=1 rewind), without any filter. README documents only `use_timetravel`, `jump_length` (tau), `jump_n_sample` (K). — [CoPaint repo](https://github.com/UCSB-NLP-Chang/CoPaint)

### Inferences
- The in-loop comment "don't do time travel when t is close to T" contradicts what `firstp`/`firstn` do (they keep only the jumps close to T); the "this isreverse" comments suggest the authors experimented with both directions. The filter compares a step index j (in inference-step units) with `max_T = ddpm_num_steps`, so it is only consistent when `num_inference_steps == ddpm_num_steps` (true for the CelebA-HQ config, 250/250). This is a code reading, not a reported result.

### Gaps
- No published result for `firstp`/`lastp`; whatever the authors found is unreported.

## Q5. Other follow-ups (ReSample, DAPS, FreeDoM, TD-Paint, DPS/MCG/PiGDM, others)

### Takeaway
The explicit placements found point both ways: ReSample applies its hard-consistency + resampling only in the LOWER two-thirds of time (skips high noise); FreeDoM's official code applies time travel only in an intermediate, fairly high-noise window (t in [500, 800] of 1000 for ImageNet; DDIM index 40–69 of 100 for SD/ControlNet), skipping both the highest-noise "chaotic" stage and the low-noise "refinement" stage. DAPS re-noises at every annealing step. No method found resamples strictly in [t_c, T] with a plain pass below, except as an unused option in CoPaint's code.

### Cited Findings
- **ReSample (Song et al., ICLR 2024)**: "we divide T into three sub-intervals and only apply the optimization in the latter two intervals"; justification: near t=T "the estimated z0(zt) can deviate significantly from the ground truth. In this regime, we find that hard data consistency provides only marginal benefits"; data consistency "is primarily beneficial for the semantic and refinement stages (the latter two stages when t is closer to 0)". Applied every ~10 steps ("skip step size of 10"); stochastic resampling at the same set of steps C. Skip-size ablation (chest CT, PSNR): 1: 31.74, 10: 31.72, 50: 30.86, 200: 28.74. No early-vs-late ablation. — [ReSample arXiv HTML](https://arxiv.org/html/2307.08123)
- **FreeDoM (Yu et al., ICCV 2023)**, paper: three stages; chaotic (early): "we do not need to employ the time-travel strategy"; semantic: the only stage where it is applied; refinement: "the time-travel strategy is useless"; "the range of the semantic stage is an experimental choice depending on the specific diffusion models"; no quantitative stage ablation (qualitative Fig. 2/3); small domains (faces) need no time travel. — [FreeDoM arXiv HTML](https://arxiv.org/html/2303.09833)
- FreeDoM code (verified): `Face-GD/functions/denoising.py` `clip_ddim_diffusion`: `if domain == "face": repeat = 1` / `elif domain == "imagenet": if 800 >= i >= 500: repeat = 10 else: repeat = 1` (DDPM t out of 1000). `SD_style/ldm/models/diffusion/ddim.py`: `if index >= 70: repeat = 1 / elif 70 > index >= 40: repeat = 3 / else: repeat = 1`, guidance only for `start(70) > index >= end(30)`; `CN/ldm/models/diffusion/ddim.py` likewise repeat=3 for 40 <= index < 70. — [FreeDoM repo](https://github.com/vvictoryuki/FreeDoM)
- **DAPS (Zhang et al., 2024)**: re-noises every annealing step, x_{t_{i-1}} ~ N(x0_hat, sigma_{t_{i-1}}^2 I), from sigma_max (100 for DAPS, 10 for LatentDAPS) down to sigma_min = 0.1; DAPS-1K: 250 annealing steps x 4 ODE NFE; DAPS-4K: 400 x 10; near-optimal when steps > 200; no study of which noise levels matter; no quantitative diversity metric. — [DAPS arXiv HTML](https://arxiv.org/html/2407.01521)
- **TD-Paint (2024/ICLR 2025)**: no resampling; uses per-pixel time (known pixels t=0) so conditioning is informative "since the early step"; reports Diversity Score (10 samples x 100 inputs, CelebA-HQ), RePaint-1 most diverse. — [TD-Paint arXiv HTML](https://arxiv.org/html/2410.09306)
- Blind inverse problems with T2I LDM (2024): uses time travel over 150 steps with 4 repetitions; more time travel helps up to a point, then trades perceptual clarity vs fidelity. — [arXiv 2412.00557](https://arxiv.org/html/2412.00557v2)
- Dreamguider (2024) notes time-travel sampling helps early-step guidance issues but "careful parameter tuning is required". — [Dreamguider arXiv](https://arxiv.org/pdf/2406.02549)
- InverseBench (ICLR 2025) treats time-travel steps as a tunable hyperparameter of plug-and-play methods. — [InverseBench](https://arxiv.org/pdf/2503.11043)
- RePaint bias analysis: "a non-trivial bias in the original RePaint algorithm" with a corrected RePaint+. — [arXiv 2302.01217](https://arxiv.org/html/2302.01217)

### Inferences
- DPS, MCG and PiGDM (from my background knowledge, not re-verified here) have no forward re-noising/time-travel loop; they apply guidance at every step, so they offer no placement evidence.
- Two "stage" arguments coexist: (a) high-noise steps carry little semantic info, so consistency there is wasted (ReSample, FreeDoM's chaotic stage, TD-Paint); (b) semantic layout is decided at moderately high noise, so re-sampling for harmony belongs there and is "useless" at low noise (FreeDoM refinement stage). RePaint's j=10 jumps and SDEdit comparisons support (b) indirectly: harmonisation needs long jumps that reach higher noise.

### Gaps
- Not checked: "Fill in the ____" (arXiv 2403.16016), LatentPaint, GradPaint, and the 2024 "decoupled noise annealing" follow-ups beyond DAPS; their schedules are unverified.
- Spectral guidance paper (arXiv 2605.28900) reportedly locates a semantic transition window (t ~ 400 CIFAR-10, ~700 CelebA-HQ), but I only saw it via a search summary, not read.

## Q6. Diversity of inpainting results vs. where resampling is applied

### Takeaway
I found no paper that measures sample diversity (LPIPS diversity, Diversity Score) as a function of where in time resampling is applied. Diversity is reported only for fixed default schedules (RePaint, TD-Paint).

### Cited Findings
- RePaint reports a Diversity Score per mask for its default schedule only (Table 6). — [RePaint arXiv HTML](https://arxiv.org/html/2201.09865v4)
- TD-Paint reports Diversity Score for RePaint-1, RePaint-20 and TD-Paint (RePaint-1 most diverse), i.e. more resampling is not the most diverse, but not by placement. — [TD-Paint arXiv HTML](https://arxiv.org/html/2410.09306)
- CoPaint and DAPS report no diversity metric. — [CoPaint arXiv HTML](https://arxiv.org/html/2304.03322); [DAPS arXiv HTML](https://arxiv.org/html/2407.01521)

### Inferences
- An early-only (high-noise) resampling vs. late-only comparison with diversity measured would be a novel ablation; CoPaint's `firstp-X`/`lastp-X` filter is ready-made code for it on images.

### Gaps
- Exact TD-Paint Table 4 values not extracted.
