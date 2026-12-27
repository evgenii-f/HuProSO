#!/bin/sh
# What moves when in the annealed fitting (hp.hmr.anneal), on the 66 images of the 3DPW validation set: four settings,
# 8 particles, seed 0, one after another on one GPU. Existing files are skipped, nothing is overwritten. Read by
# explore/hmr/anneal_free.py, which holds the rule. From the root of the repository:
#   CUDA_VISIBLE_DEVICES=0 nohup sh explore/hmr/anneal_free.sh ~/data/experiments/hmr/valid3dpw/anneal_free > anneal_free.log 2>&1 &
OUT=${1:?the output folder}
DEV=${DEVICE:-cuda:0}
export PYTHONPATH=src
failed=0
for setting in base joint transl all; do
  if [ -e "$OUT/$setting.pt" ]; then
    echo "skip $setting (exists)"
    continue
  fi
  case $setting in
    base) options="" ;;
    joint) options="--joint" ;;
    transl) options="--free-transl" ;;
    all) options="--joint --free-transl" ;;
  esac
  echo "== $(date '+%H:%M') $setting"
  python explore/hmr/anneal_fit.py --every 5 --particles 8 --seed 0 $options --device "$DEV" --out "$OUT/$setting.pt" \
    || { echo "FAILED $setting"; failed=1; }
done
[ $failed = 0 ] && echo "all done" || echo "finished with failures"
