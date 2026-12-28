#!/usr/bin/env bash
# VALIDATION of one band cascade on the four tasks with the current procedures (plan and rule: rebase_cascade.py).
# Each step is skipped when its output is there, so a second start continues; kx123's rows of the same procedures
# exist already. Run from the repository root with the GPU pinned outside:
#
#     CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 bash explore/evaluation/generation_sampler/band_valid.sh \
#         kx123_b1536 ~/data/experiments/noise_expert/band/kx123_b1536
#
# Outputs (new names, <tag> the first argument):
#   completion/cache/valid/<tag>_V4_{t14,t91r5}        inpainting at s10's points t14 and t91r5 (expert_grid.py)
#   generation_sampler/valid/<tag>_{lam1,ode_sde}       own sampler and ode_sde (lambda_sampler.py)
#   denoising/smc_<tag>_p1_e1{,_s025,_s010}            SMC (1, 1) with acceleration at scales 1, 0.25, 0.1; the
#                                                       adaptive row is read on the Mac (adaptive.py --runs)
#   hmr/valid3dpw/anneal_330_14_<tag>/                  anneal kx123_330_14_w50_toes, seeds 0 and 1
#
# PART=l1 runs completion and generation only, PART=completion completion only, PART=l2 denoising and HMR only,
# PART=all (default) everything.
set -euo pipefail
PART=${PART:-all}
case $PART in l1|completion|l2|all) ;; *) echo "PART must be l1, completion, l2 or all" >&2; exit 1 ;; esac
TAG=$1
DIR=$(cd "$2" && pwd)
E=~/data/experiments
export PYTHONPATH=src
POINT="RDW b0 factorial/rsgm_posedflow_fact_RDW_s10, rsgm_inpaint_mean_apd_rdw_b0_wide t14"
echo "== $TAG ($DIR) part $PART $(date)"

if [ "$PART" != l2 ]; then
for point in t14 t91r5; do
    extra=()
    [ "$point" = t91r5 ] && extra=(--set resample=5 guidance=0.03330060246460422)
    if [ -f "$E/completion/cache/valid/${TAG}_V4_${point}/trunk_metrics.pt" ]; then echo "completion $point: there"; else
        python -u scripts/evaluate.py completion --run "$TAG V4 $point=$DIR" --like "$POINT" "${extra[@]}" \
            --split valid --rotations ~/data/AMASS_rotations_v4 --device cuda:0
    fi
done

if [ "$PART" = completion ]; then echo "== $TAG part completion done $(date)"; exit 0; fi
python -u explore/evaluation/generation_sampler/lambda_sampler.py run --model "$TAG=$DIR" --device cuda:0
fi
[ "$PART" = l1 ] && { echo "== $TAG part l1 done $(date)"; exit 0; }

for scale in 1 0.25 0.1; do
    case $scale in 1) out=smc_${TAG}_p1_e1 ;; 0.25) out=smc_${TAG}_p1_e1_s025 ;; 0.1) out=smc_${TAG}_p1_e1_s010 ;; esac
    if [ -f "$E/denoising/$out/valid_40mm.pt" ] && [ -f "$E/denoising/$out/valid_100mm.pt" ]; then
        echo "denoising $out: there"; else
        python -u explore/evaluation/denoising_smc/anneal_denoise.py --chunks 200 --levels 100 40 \
            --temporal acceleration --particles 1 --explore 1 --chunks-per-batch 10 --scale $scale \
            --model "$DIR" --device cuda:0 --out "$E/denoising/$out"
    fi
done

for seed in 0 1; do
    if [ -f "$E/hmr/valid3dpw/anneal_330_14_$TAG/kx123_330_14_w50_toes_s$seed.pt" ]; then echo "hmr seed $seed: there"; else
        python -u explore/hmr/anneal_ehf.py run --setting kx123_330_14_w50_toes --model "$DIR" --seed $seed \
            --valid ~/data/hmr_valid/3dpw_valid_330.pt --device cuda:0 --out "$E/hmr/valid3dpw/anneal_330_14_$TAG"
    fi
done
echo "== $TAG done $(date)"
