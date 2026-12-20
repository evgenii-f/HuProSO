#!/bin/sh
# The temperature of the exploring noise (AnnealSettings.temperature) on the 66 images of the 3DPW validation set
# (anneal_fit.py --every 5), with the setting confirmed on the other 264 (explore/hmr/anneal_rest.sh): camera free
# while refining, MidHip out, SMC with 32 explorers, 8 particles, seed 0. Two queues, one per GPU; existing files are
# skipped, nothing is overwritten. Read by explore/hmr/anneal_temp.py, which holds the rule. From the root:
#   CUDA_VISIBLE_DEVICES=0 nohup sh explore/hmr/anneal_temp.sh <out> a > <out>/a.log 2>&1 &
#   CUDA_VISIBLE_DEVICES=1 nohup sh explore/hmr/anneal_temp.sh <out> b > <out>/b.log 2>&1 &
OUT=${1:?the output folder}
QUEUE=${2:?a or b}
DEV=${DEVICE:-cuda:0}
export PYTHONPATH=src
case $QUEUE in
  a) runs="t100 t050 t000" ;;
  b) runs="t070 t030" ;;
  *) echo "queue must be a or b"; exit 1 ;;
esac
failed=0
for run in $runs; do
  if [ -e "$OUT/$run.pt" ]; then
    echo "skip $run (exists)"
    continue
  fi
  temperature=$(echo "$run" | sed 's/t\(.\)\(..\)/\1.\2/')
  echo "== $(date '+%H:%M') $run, temperature $temperature"
  python explore/hmr/anneal_fit.py --every 5 --particles 8 --seed 0 --free-transl --ignore-midhip --smc 32 \
    --temperature "$temperature" --images-per-batch 66 --device "$DEV" --out "$OUT/$run.pt" \
    || { echo "FAILED $run"; failed=1; }
done
[ $failed = 0 ] && echo "queue $QUEUE: all done" || echo "queue $QUEUE: finished with failures"
