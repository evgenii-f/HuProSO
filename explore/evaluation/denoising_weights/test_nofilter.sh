#!/usr/bin/env bash
# The test predictions WITHOUT the filter over the frames that test_filter.py needs: RSGM fact_RDW s10 and DPoser at
# the best trials of rsgm_rdw_weights_{40,100}mm and dposer_weights_{40,100}mm, post_smooth 0. One setting per row and
# noise level, no search; 190 test sequences; about 25 minutes on a free GPU. The tables printed here are the errors
# without the filter, not the rows of the test. Run from the root, with the environment's python first in PATH:
#
#     PYTHONPATH=src bash explore/evaluation/denoising_weights/test_nofilter.sh --device cuda:0
#
# Arguments go to every scripts/evaluate.py call (--dry-run: only show what would be computed).
set -euo pipefail
OUT=~/data/experiments/denoising/tuned_weights_test_nofilter
RSGM="RSGM fact_RDW s10 tuned weights no filter=$HOME/data/experiments/factorial/rsgm_posedflow_fact_RDW_s10/run_0001"
DPOSER="DPoser tuned weights no filter=$HOME/data/experiments/full/dposer_posedflow_s10/run_0001"

row() {  # LABEL=PATH, noise (m), settings; the arguments of this script are in EXTRA
    python -u scripts/evaluate.py denoising --run "$1" --method dposer --split test --sigmas "$2" \
        --set "${@:3}" post_smooth=0.0 --out "$OUT" "${EXTRA[@]}"
}

EXTRA=(--batch 10 "$@")
row "$RSGM" 0.04 t_max=0.05949959532179853 t_min=0.02303128890956487 sds_weight=16.050408440858934 \
    lr=0.04133605348828209 steps_per_iter=67 temp_weight=0.41169106786596477 data_decay=0.24171122108410492
row "$RSGM" 0.1 t_max=0.05147455761154559 t_min=0.045336296162606045 sds_weight=14.839354251312955 \
    lr=0.042200143285960834 steps_per_iter=133 temp_weight=2.036058137908667 data_decay=0.09305833580752915
row "$DPOSER" 0.04 t_max=0.2244177443120188 t_min=0.07874710674316099 sds_weight=1.1711246141045364 \
    lr=0.0406711936379964 steps_per_iter=133 temp_weight=0.4328333966192212 data_decay=0.8254215546760014
row "$DPOSER" 0.1 t_max=0.37543588378633885 t_min=0.1819462811945939 sds_weight=0.25871879051429686 \
    lr=0.021884365766058848 steps_per_iter=267 temp_weight=0.4243584486845519 data_decay=0.8347824690385761
echo "test predictions without the filter: all done"
