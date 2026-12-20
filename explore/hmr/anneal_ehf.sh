#!/bin/sh
# The 15 runs of explore/hmr/anneal_ehf.py on EHF (5 settings x seeds 0-2), one after another on one GPU, or the
# settings named after the folder (smc_t050: the one chosen on validation, run once). A run whose file exists is
# skipped, nothing is overwritten. From the root of the repository:
#   CUDA_VISIBLE_DEVICES=1 nohup sh explore/hmr/anneal_ehf.sh ~/data/experiments/hmr/anneal_ehf > anneal_ehf.log 2>&1 &
OUT=${1:?the output folder}
shift
NAMES=${*:-base k32 smc repeats smc_repeats}
DEV=${DEVICE:-cuda:0}
export PYTHONPATH=src
failed=0
for seed in 0 1 2; do
  for setting in $NAMES; do
    if [ -e "$OUT/${setting}_s$seed.pt" ]; then
      echo "skip ${setting}_s$seed (exists)"
      continue
    fi
    echo "== $(date '+%H:%M') $setting, seed $seed"
    python explore/hmr/anneal_ehf.py run --setting $setting --seed $seed --device "$DEV" --out "$OUT" \
      || { echo "FAILED $setting, seed $seed"; failed=1; }
  done
done
[ $failed = 0 ] && echo "all done" || echo "finished with failures"
