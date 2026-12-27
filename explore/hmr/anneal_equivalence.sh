#!/bin/sh
# The old and the new anneal code (explore/hmr/anneal_equivalence.py) in the EHF setting on the 330 images of the
# 3DPW validation set, seeds 0, 1, 2, interleaved on one GPU, after the speed test of the new code, as in the tests
# (800 exploring rows per batch) and with all 100 images in one batch. Run from the checkout of the new code; OLD is a
# checkout of the old one (3435785). Existing files are skipped, nothing is overwritten:
#   OLD=~/repos/HuProSO-hmr-old CUDA_VISIBLE_DEVICES=0 nohup sh explore/hmr/anneal_equivalence.sh <out> <speed out> > <out>/run.log 2>&1 &
OUT=${1:?the output folder}
SPEED=${2:?the folder of the speed results}
OLD=${OLD:?a checkout of the old code}
NEW=$(pwd)
DEV=${DEVICE:-cuda:0}
export PYTHONPATH=src
mkdir -p "$OUT" "$SPEED"
failed=0
for rows in 800 3200; do
  out="$SPEED/ws1_gpu0_fast_$rows.json"
  if [ -e "$out" ]; then
    echo "skip $out (exists)"
    continue
  fi
  echo "== $(date '+%H:%M') speed, $rows exploring rows per batch"
  python explore/hmr/speed.py --rows anneal_k8 anneal_k1 --anneal-rows "$rows" --device "$DEV" --out "$out" \
    || { echo "FAILED speed $rows"; failed=1; }
done
for seed in 0 1 2; do
  for code in old new; do
    dir=$NEW
    [ $code = old ] && dir=$OLD
    out="$OUT/${code}_s$seed.pt"
    if [ -e "$out" ]; then
      echo "skip $out (exists)"
      continue
    fi
    echo "== $(date '+%H:%M') $code code, seed $seed"
    (cd "$dir" && python explore/hmr/anneal_fit.py --every 1 --particles 8 --seed "$seed" --smc 32 \
      --temperature 0.5 --images-per-batch 25 --device "$DEV" --out "$out") || { echo "FAILED $code $seed"; failed=1; }
  done
done
[ $failed = 0 ] && echo "all done" || echo "finished with failures"
