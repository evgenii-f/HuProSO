#!/bin/sh
# The check on the other 264 images of the 3DPW validation set (anneal_fit.py --rest), 8 particles, in two queues, one
# per GPU. Existing files are skipped, nothing is overwritten. Read by explore/hmr/anneal_rest.py, which holds the
# rules. Queues c and d: the confirmation of the frozen-camera grid (explore/hmr/anneal_temp.py chose n050: SMC,
# temperature 0.5, MidHip out) against base at seeds 0-2, read by explore/hmr/anneal_confirm.py. From the root:
#   CUDA_VISIBLE_DEVICES=0 nohup sh explore/hmr/anneal_rest.sh <out> a > <out>/a.log 2>&1 &
#   CUDA_VISIBLE_DEVICES=1 nohup sh explore/hmr/anneal_rest.sh <out> b > <out>/b.log 2>&1 &
OUT=${1:?the output folder}
QUEUE=${2:?a or b}
DEV=${DEVICE:-cuda:0}
export PYTHONPATH=src
case $QUEUE in
  a) runs="base_s0 nomidhip_s0 nomidhip_s1 nomidhip_s2" ;;
  b) runs="smc_s0 smc_s1 smc_s2" ;;
  c) runs="n050_s0 n050_s1" ;;
  d) runs="n050_s2 base_s1 base_s2" ;;
  *) echo "queue must be a, b, c or d"; exit 1 ;;
esac
failed=0
for run in $runs; do
  if [ -e "$OUT/$run.pt" ]; then
    echo "skip $run (exists)"
    continue
  fi
  setting=${run%_s*}
  seed=${run##*_s}
  case $setting in
    base) options="" ;;
    nomidhip) options="--free-transl --ignore-midhip" ;;
    smc) options="--free-transl --ignore-midhip --smc 32" ;;
    n050) options="--ignore-midhip --smc 32 --temperature 0.5" ;;
  esac
  echo "== $(date '+%H:%M') $run"
  python explore/hmr/anneal_fit.py --rest --particles 8 --seed "$seed" $options --images-per-batch 66 \
    --device "$DEV" --out "$OUT/$run.pt" || { echo "FAILED $run"; failed=1; }
done
[ $failed = 0 ] && echo "queue $QUEUE: all done" || echo "queue $QUEUE: finished with failures"
