#!/usr/bin/env bash
# Band diagnostic of one model on the four tasks with their current procedures (README.md of this folder),
# VALIDATION only. Each step is skipped when its output is there, so a second start continues and nothing is
# overwritten. Run from the repository root with the GPU pinned outside; PART picks the steps so that 2-3 processes
# can share the work:
#
#     CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PART=t14 bash explore/evaluation/band_oracle/run.sh kx123
#
# PART: t14 (completion t14) | t91r5 (completion t91r5, then generation) | rest (denoising, then HMR) | all.
# Outputs under ~/data/experiments/band_oracle/ (new):
#   completion/<model>_<point>_<t>/<occlusion>.pt, completion/results.jsonl
#   generation/valid/<model>_<t>_{lam1,ode_sde}/{generation,harness}.json
#   denoising/<model>_<t>{,_s025,_s010}/valid_{100,40}mm.pt   (the adaptive row is read on the Mac: adaptive.py)
#   hmr/<model>_<t>/kx123_330_14_w50_toes_s{0,1}.pt
# SCALE=<curve> (score_scale.py): the prior's score times a(t) in completion, denoising and HMR (not generation);
# the outputs get _a<curve> in their names (completion <model>_a<curve>_<point>_<t>, denoising <model>_a<curve>_<t>,
# HMR <setting>_a<curve>_s<seed>.pt). TIMES="..." overrides the starts.
set -euo pipefail
MODEL=${1:-kx123}
PART=${PART:-all}
TIMES=${TIMES:-"0.6 0.26 0.12 0.06 0.02 0.006"}
SCALE=${SCALE:-}
SS=${SCALE:+--score-scale $SCALE}
SFX=${SCALE:+_a$SCALE}
E=~/data/experiments
O=$E/band_oracle
case $MODEL in
    kx123) DIR=$E/noise_expert/band/kx123 ;;
    s10) DIR=$E/factorial/rsgm_posedflow_fact_RDW_s10/run_0001 ;;
    1536x6) DIR=$E/rsgm_posedflow_s10/run_0001 ;;
    *) echo "unknown model $MODEL"; exit 1 ;;
esac
export PYTHONPATH=src
want() { [ "$PART" = all ] || [ "$PART" = "$1" ]; }
for f in ~/data/AMASS_rotations_v4/PoseDFlow_valid.pt ~/data/experiments/denoising/sequences.pt \
         ~/data/hmr_valid/3dpw_valid_330.pt ~/data/hmr_valid/3dpw_valid_330_gt.pt \
         ~/data/body_models/smplx/SMPLX_NEUTRAL.npz "$DIR/weights_ema.pt"; do
    [ -e "$f" ] || { echo "missing: $f"; exit 1; }
done
echo "== $MODEL band diagnostic, part $PART ($DIR) $(date)"

for point in t14 t91r5; do
    want "$point" || continue
    python -u explore/evaluation/band_oracle/completion.py --model "$MODEL" --point $point --times $TIMES \
        --device cuda:0 $SS
done

if want t91r5 && [ -z "$SCALE" ]; then
    python -u explore/evaluation/band_oracle/generation.py --model "$MODEL" --times $TIMES --device cuda:0
fi

if want rest; then
    # the weights of the stored rows from t = 1 (smc_kx123_p1_e1*: weights.pt, the default of anneal_denoise.py)
    for t in $TIMES; do
        for scale in 1 0.25 0.1; do
            case $scale in 1) out=${MODEL}${SFX}_t$t ;; 0.25) out=${MODEL}${SFX}_t${t}_s025 ;;
                0.1) out=${MODEL}${SFX}_t${t}_s010 ;; esac
            if [ -f "$O/denoising/$out/valid_40mm.pt" ] && [ -f "$O/denoising/$out/valid_100mm.pt" ]; then
                echo "denoising $out: there"; else
                python -u explore/evaluation/denoising_smc/anneal_denoise.py --chunks 200 --levels 100 40 \
                    --temporal acceleration --particles 1 --explore 1 --chunks-per-batch 10 --scale $scale \
                    --model "$DIR" --oracle-t "$t" --device cuda:0 --out "$O/denoising/$out" $SS
            fi
        done
    done
    for t in $TIMES; do
        for seed in 0 1; do
            if [ -f "$O/hmr/${MODEL}_t$t/kx123_330_14_w50_toes${SFX}_s$seed.pt" ]; then echo "hmr $t seed $seed: there"; else
                python -u explore/hmr/anneal_ehf.py run --setting kx123_330_14_w50_toes --model "$DIR" --seed $seed \
                    --valid ~/data/hmr_valid/3dpw_valid_330.pt --oracle-t "$t" --device cuda:0 \
                    --out "$O/hmr/${MODEL}_t$t" $SS
            fi
        done
    done
fi
echo "== $MODEL part $PART done $(date)"
