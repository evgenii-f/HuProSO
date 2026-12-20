#!/bin/sh
# The temperature of the exploring noise (AnnealSettings.temperature) on the 66 images of the 3DPW validation set
# (anneal_fit.py --every 5) in the standard protocol of SMPLify, SPIN, DPoser and PoseD-Flow: the camera translation
# frozen after the camera stage; SMC with 32 explorers, 8 particles, seed 0; MidHip in (runs t...) or out of the
# data term (runs n...), temperatures 1, 0.7, 0.5, 0.3, 0. (A first grid with the camera free was stopped and deleted:
# the camera stays frozen.) Two queues, one per GPU;
# existing files are skipped, nothing is overwritten. Read by explore/hmr/anneal_temp.py, which holds the rule:
#   CUDA_VISIBLE_DEVICES=0 nohup sh explore/hmr/anneal_temp.sh <out> a > <out>/a.log 2>&1 &
#   CUDA_VISIBLE_DEVICES=1 nohup sh explore/hmr/anneal_temp.sh <out> b > <out>/b.log 2>&1 &
OUT=${1:?the output folder}
QUEUE=${2:?a or b}
DEV=${DEVICE:-cuda:0}
export PYTHONPATH=src
case $QUEUE in
  a) runs="t100 t050 t000 n070 n030" ;;
  b) runs="t070 t030 n100 n050 n000" ;;
  *) echo "queue must be a or b"; exit 1 ;;
esac
failed=0
for run in $runs; do
  if [ -e "$OUT/$run.pt" ]; then
    echo "skip $run (exists)"
    continue
  fi
  temperature=$(echo "$run" | sed 's/[tn]\(.\)\(..\)/\1.\2/')
  case $run in
    n*) midhip="--ignore-midhip" ;;
    *) midhip="" ;;
  esac
  echo "== $(date '+%H:%M') $run, temperature $temperature $midhip"
  python explore/hmr/anneal_fit.py --every 5 --particles 8 --seed 0 --smc 32 $midhip \
    --temperature "$temperature" --images-per-batch 66 --device "$DEV" --out "$OUT/$run.pt" \
    || { echo "FAILED $run"; failed=1; }
done
[ $failed = 0 ] && echo "queue $QUEUE: all done" || echo "queue $QUEUE: finished with failures"
