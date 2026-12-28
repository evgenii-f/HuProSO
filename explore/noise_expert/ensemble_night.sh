#!/usr/bin/env bash
# The ensemble line's runs of 2026-12-28 on workstation1, one chain per GPU (plan and rules: ensemble_bands.py,
# "Level 1c"). Every step skips its finished output (the scripts it calls do), a failed step is logged and the chain
# goes on, nothing is overwritten. Run from the repository root with the GPU pinned outside:
#
#     CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 bash explore/noise_expert/ensemble_night.sh gpu0
#     CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 bash explore/noise_expert/ensemble_night.sh gpu1
#
# gpu0, in order: TEST of scr2k, completion t14 and t91r5 (band_test.sh); scr2 (scr_s20 + scr_s21), completion on V4.
# gpu1, in order: scr2k's validation on generation, denoising and HMR (band_valid.sh, completion is there); scr_s20
# alone, completion on V4; TEST of scr2k, generation, denoising and HMR; experts from scratch with seeds 22 and 23,
# their cascades and scr4k (scr_s20 ... scr_s23 + kx123), completion on V4; scr2k over RSGM 1536x6 (scr2k_b1536),
# validation on the four tasks.
# Outputs (new): band_valid.sh's and band_test.sh's (tags scr2k, scr2, scr_s20, scr4k, scr2k_b1536);
# noise_expert/ensemble/rsgm_posedflow_ens_scr_e{1,2,3}_s{22,23}/, composites/{scr2,scr_s22,scr_s23,scr4k,scr2k_b1536}.
set -uo pipefail
R=~/data/experiments/noise_expert/ensemble
C=$R/composites
KX=~/data/experiments/noise_expert/band/kx123
S10=~/data/experiments/factorial/rsgm_posedflow_fact_RDW_s10/run_0001
B1536=~/data/experiments/rsgm_posedflow_s10/run_0001
V=explore/evaluation/generation_sampler
export PYTHONPATH=src

step() {  # run one step; a failure is logged, the chain goes on
    echo "== step: $* ($(date))"
    "$@" || echo "== FAILED ($?): $* ($(date))"
}
last_run() {  # the newest run folder of a run name that has its EMA weights
    { ls -d "$R/$1"/run_* 2>/dev/null || true; } | while read -r d; do if [ -f "$d/weights_ema.pt" ]; then echo "$d"; fi; done | tail -n 1
}
cascade() {  # composites/scr_s<seed>: the three scratch experts of a seed over s10
    local seed=$1 out=$C/scr_s$1 experts=() run
    [ -f "$out/weights_ema.pt" ] && { echo "composite scr_s$seed: there"; return 0; }
    for e in 1 2 3; do
        run=$(last_run rsgm_posedflow_ens_scr_e${e}_s$seed)
        [ -n "$run" ] || { echo "no finished run of ens_scr_e${e}_s$seed"; return 1; }
        experts+=("$run")
    done
    python -u scripts/make_band_model.py --base "$S10" --expert "${experts[@]}" --t-s 0.006 0.02 0.06 --out "$out"
}
ensemble() {  # ensemble <tag> <cascade>...: composites/<tag> from the cascades (members averaged per band)
    local tag=$1; shift
    [ -f "$C/$tag/weights_ema.pt" ] && { echo "composite $tag: there"; return 0; }
    python -u scripts/make_ensemble_model.py --cascades "$@" --out "$C/$tag"
}
train() {  # the scratch experts of seeds 22 and 23, unless all six are there (a second start would add run_0002)
    local missing=0
    for seed in 22 23; do for e in 1 2 3; do [ -n "$(last_run rsgm_posedflow_ens_scr_e${e}_s$seed)" ] || missing=1; done; done
    [ $missing = 0 ] && { echo "scratch experts of seeds 22 and 23: there"; return 0; }
    python -u scripts/train_rsgm_posedflow.py --config ens_scr_e1 ens_scr_e2 ens_scr_e3 --seeds 22 23 --run-root "$R" \
        --device cuda:0
}
rebase() {
    [ -f "$C/scr2k_b1536/weights_ema.pt" ] && { echo "composite scr2k_b1536: there"; return 0; }
    python -u $V/rebase_cascade.py --cascade "$C/scr2k" --base "$B1536" --out "$C/scr2k_b1536"
}

echo "== ensemble night $1 $(date)"
case $1 in
gpu0)
    step env PART=t14 bash $V/band_test.sh scr2k "$C/scr2k"
    step env PART=t91r5 bash $V/band_test.sh scr2k "$C/scr2k"
    step ensemble scr2 "$C/scr_s20" "$C/scr_s21"
    step env PART=completion bash $V/band_valid.sh scr2 "$C/scr2"
    ;;
gpu1)
    step env PART=all bash $V/band_valid.sh scr2k "$C/scr2k"
    step env PART=completion bash $V/band_valid.sh scr_s20 "$C/scr_s20"
    step env PART=rest bash $V/band_test.sh scr2k "$C/scr2k"
    step train
    step cascade 22
    step cascade 23
    step ensemble scr4k "$C/scr_s20" "$C/scr_s21" "$C/scr_s22" "$C/scr_s23" "$KX"
    step env PART=completion bash $V/band_valid.sh scr4k "$C/scr4k"
    step rebase
    step env PART=all bash $V/band_valid.sh scr2k_b1536 "$C/scr2k_b1536"
    ;;
*) echo "gpu0 or gpu1" >&2; exit 1 ;;
esac
echo "== ensemble night $1 done $(date)"
