#!/usr/bin/env bash
# TEST, once, of one band cascade chosen on validation (band_valid.sh), with kx123's test procedures. Each step is
# skipped when its output is there, so a second start continues and nothing is overwritten. Run from the repository
# root with the GPU pinned outside; PART picks the steps (all by default) so two GPUs can share the work:
#
#     CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PART=rest bash \
#         explore/evaluation/generation_sampler/band_test.sh kx123_b1536 ~/data/experiments/noise_expert/band/kx123_b1536
#
# PART: t14 | t91r5 | rest (generation, denoising, HMR) | all. Outputs (new names, <tag> the first argument):
#   completion/cache/<tag>_T_{t14,t91r5}                5000 test poses, --together --batch 250 (as kx123_T_*)
#   posedflow_comparison/cache (row <tag>)              generation, own sampler, with log-likelihood (as kx123)
#   generation_sampler/test/<tag>_ode_sde               generation, ode_sde, without log-likelihood (as ode_sde)
#   denoising/smc_<tag>_p1_e1{,_s025,_s010}_test        HumanEva 190 chunks; adaptive row read on the Mac
#   hmr/anneal_ehf_<tag>/kx123_330_14_w50_toes_s{0,1,2}.pt   EHF, seeds 0-2
set -euo pipefail
TAG=$1
DIR=$(cd "$2" && pwd)
PART=${PART:-all}
E=~/data/experiments
export PYTHONPATH=src
POINT="RDW b0 factorial/rsgm_posedflow_fact_RDW_s10, rsgm_inpaint_mean_apd_rdw_b0_wide t14"
want() { [ "$PART" = all ] || [ "$PART" = "$1" ]; }
for f in ~/data/experiments/denoising/sequences.pt ~/data/ehf/EHF \
         ~/data/ehf/posedflow_zip/data/ehf/EHF_keypoints/vitpose_keypoints/predictions \
         ~/data/body_models/smplx/SMPLX_NEUTRAL.npz "$DIR/weights_ema.pt"; do
    [ -e "$f" ] || { echo "missing: $f"; exit 1; }
done
echo "== $TAG test, part $PART ($DIR) $(date)"

for point in t14 t91r5; do
    want "$point" || continue
    extra=()
    [ "$point" = t91r5 ] && extra=(--set resample=5 guidance=0.03330060246460422)
    if [ -f "$E/completion/cache/${TAG}_T_${point}/trunk_metrics.pt" ]; then echo "completion $point: there"; else
        python -u scripts/evaluate.py completion --run "$TAG T $point=$DIR" --like "$POINT" "${extra[@]}" \
            --split test --together --batch 250 --device cuda:0
    fi
done

if want rest; then
    python -u scripts/evaluate.py generation --run "$TAG=$DIR" --like own --split test --device cuda:0
    python -u explore/evaluation/generation_sampler/lambda_sampler.py test --model "$TAG=$DIR" --device cuda:0

    for scale in 1 0.25 0.1; do
        case $scale in 1) out=smc_${TAG}_p1_e1_test ;; 0.25) out=smc_${TAG}_p1_e1_s025_test ;;
                       0.1) out=smc_${TAG}_p1_e1_s010_test ;; esac
        if [ -f "$E/denoising/$out/test_40mm.pt" ] && [ -f "$E/denoising/$out/test_100mm.pt" ]; then
            echo "denoising $out: there"; else
            python -u explore/evaluation/denoising_smc/anneal_denoise.py --split test --chunks 190 --levels 100 40 \
                --temporal acceleration --particles 1 --explore 1 --chunks-per-batch 10 --scale $scale \
                --model "$DIR" --device cuda:0 --out "$E/denoising/$out"
        fi
    done

    for seed in 0 1 2; do
        if [ -f "$E/hmr/anneal_ehf_$TAG/kx123_330_14_w50_toes_s$seed.pt" ]; then echo "hmr seed $seed: there"; else
            python -u explore/hmr/anneal_ehf.py run --setting kx123_330_14_w50_toes --model "$DIR" --seed $seed \
                --device cuda:0 --out "$E/hmr/anneal_ehf_$TAG"
        fi
    done
fi
echo "== $TAG test, part $PART done $(date)"
