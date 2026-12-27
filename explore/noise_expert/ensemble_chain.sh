#!/usr/bin/env bash
# Members of the ensemble pilot (explore/noise_expert/ensemble_bands.py, round 2): 12 experts on kx123's three bands,
# from scratch (ens_scr_e*) and bagged (ens_bag_e*, kx123's recipe on a random half of the training poses), seeds 20
# and 21, then four cascades over s10 (scr_s20, scr_s21, bag_s20, bag_s21). A finished run or an existing composite is
# skipped, nothing is overwritten. Run from the repository root with the GPU pinned outside:
#
#     CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 bash explore/noise_expert/ensemble_chain.sh
#
# Outputs (new): ~/data/experiments/noise_expert/ensemble/rsgm_posedflow_ens_{scr,bag}_e{1,2,3}_s{20,21}/run_*,
# bag_weights_s{20,21}.pt, composites/{scr,bag}_s{20,21}.
set -euo pipefail
R=~/data/experiments/noise_expert/ensemble
S10=~/data/experiments/factorial/rsgm_posedflow_fact_RDW_s10/run_0001
export PYTHONPATH=src
last_run() {  # the newest run folder of a run name that has its EMA weights (a stub without them is skipped)
    { ls -d "$R/$1"/run_* 2>/dev/null || true; } | while read -r d; do if [ -f "$d/weights_ema.pt" ]; then echo "$d"; fi; done | tail -n 1
}
echo "== ensemble members $(date)"
python -u scripts/train_rsgm_posedflow.py --config ens_scr_e1 ens_scr_e2 ens_scr_e3 ens_bag_e1 ens_bag_e2 ens_bag_e3 \
    --seeds 20 21 --run-root "$R" --device cuda:0
for kind in scr bag; do
    for seed in 20 21; do
        out=$R/composites/${kind}_s$seed
        if [ -f "$out/weights_ema.pt" ]; then echo "composite ${kind}_s$seed: there"; continue; fi
        experts=()
        for e in 1 2 3; do
            run=$(last_run rsgm_posedflow_ens_${kind}_e${e}_s$seed)
            [ -n "$run" ] || { echo "no finished run of ens_${kind}_e${e}_s$seed"; exit 1; }
            experts+=("$run")
        done
        python -u scripts/make_band_model.py --base $S10 --expert "${experts[@]}" --t-s 0.006 0.02 0.06 --out "$out"
    done
done
echo "== ensemble members done $(date)"
