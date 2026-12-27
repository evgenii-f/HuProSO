#!/bin/sh
# The grid over the shape weight of the anneal (#14, kx123) on all 330 3DPW validation images: explore/hmr/anneal_ehf.py
# run --setting kx123_330_14 --shape-weight w for each weight given, at each seed of SEEDS (default 0). A run whose file
# exists is skipped, nothing is overwritten. The rule is in the docstring of explore/hmr/anneal_ehf.py. From the root:
#   CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 SEEDS="0 1" nohup sh explore/hmr/anneal_shape_grid.sh \
#     ~/data/experiments/hmr/valid3dpw/anneal_330_14 6 12 50 >> grid_gpu0.log 2>&1 &
OUT=${1:?the output folder}
shift
WEIGHTS=${*:?the shape weights}
DEV=${DEVICE:-cuda:0}
export PYTHONPATH=src
failed=0
for seed in ${SEEDS:-0}; do
  for w in $WEIGHTS; do
    if [ -e "$OUT/kx123_330_14_w${w}_s$seed.pt" ]; then
      echo "skip w$w, seed $seed (exists)"
      continue
    fi
    echo "== $(date '+%H:%M') shape weight $w, seed $seed"
    python -u explore/hmr/anneal_ehf.py run --setting kx123_330_14 --shape-weight "$w" --seed "$seed" \
      --valid ~/data/hmr_valid/3dpw_valid_330.pt --device "$DEV" --out "$OUT" \
      || { echo "FAILED w$w, seed $seed"; failed=1; }
  done
done
[ $failed = 0 ] && echo "all done" || echo "finished with failures"
