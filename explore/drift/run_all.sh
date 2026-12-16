#!/bin/sh
# The drift diagnostics of explore/drift on held-out AMASS for three of the four tests (the fourth, generation, is the
# prior check, explore/drift/prior.py), one GPU, one run after another. Every run writes one file in the folder and is
# skipped if that file exists (nothing is overwritten). Validation only; single settings, no search: 16 runs,
# about 1.5 h on one GPU. From the root of the repository:
#   CUDA_VISIBLE_DEVICES=0 nohup sh explore/drift/run_all.sh ~/data/experiments/drift > drift_run_all.log 2>&1 &
# then the tables: PYTHONPATH=src python explore/drift/common.py ~/data/experiments/drift
OUT=${1:?the output folder}
DEV=${DEVICE:-cuda:0}
export PYTHONPATH=src
mkdir -p "$OUT"

run() {
  name=$1
  shift
  if [ -e "$OUT/$name.pt" ]; then
    echo "skip $name (exists)"
    return
  fi
  echo "== $(date '+%H:%M') $name: $*"
  python "$@" --device "$DEV" --out "$OUT/$name.pt" || echo "FAILED $name"
}

# completion: the reference inpainting of fact_RDW, 250 poses x 4 occlusions x 10 hypotheses
run completion_usual explore/drift/completion.py --start usual
run completion_truth_0.1 explore/drift/completion.py --start truth --start-at 0.1
run completion_truth_0.5 explore/drift/completion.py --start truth --start-at 0.5
# mesh recovery, SDS: 200 synthetic images
run hmr_sds_usual explore/drift/hmr.py run --procedure sds --start usual
run hmr_sds_truth explore/drift/hmr.py run --procedure sds --start truth
# motion denoising: the settings of "ours", or no prior; 100 validation chunks
for sigma in 0.04 0.1; do
  mm=$(python -c "print(round($sigma * 1000))")
  run denoising_${mm}_sds_usual explore/drift/denoising.py --sigma $sigma --procedure sds --start usual
  run denoising_${mm}_sds_truth explore/drift/denoising.py --sigma $sigma --procedure sds --start truth
  run denoising_${mm}_none_usual explore/drift/denoising.py --sigma $sigma --procedure none --start usual
done
# mesh recovery, D-Flow and the annealed posterior (K = 8)
run hmr_dflow_usual explore/drift/hmr.py run --procedure dflow --start usual
run hmr_dflow_truth explore/drift/hmr.py run --procedure dflow --start truth
run hmr_anneal_usual explore/drift/hmr.py run --procedure anneal --start usual
run hmr_anneal_truth_0.1 explore/drift/hmr.py run --procedure anneal --start truth --start-at 0.1
run hmr_anneal_truth_0.5 explore/drift/hmr.py run --procedure anneal --start truth --start-at 0.5
echo "== $(date '+%H:%M') all done"
