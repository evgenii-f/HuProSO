#!/usr/bin/env bash
# VALIDATION (V4): inpainting of kx123 with the radius guidance (plan and rule: tail_inpaint.py). Run from the
# repository root; the arguments are the GPUs:
#
#     bash explore/evaluation/generation_sampler/tail_inpaint.sh 0 1    # control and profile on GPU 0, far on GPU 1
#     bash explore/evaluation/generation_sampler/tail_inpaint.sh 0      # the three rows on GPU 0, one after another
#
# Every step is skipped when its output is there, so a second start continues. Output and logs (rows_gpu<n>.log):
# ~/data/experiments/generation_sampler/tail_inpaint/.
set -euo pipefail
A=$1
B=${2:-}
OUT=~/data/experiments/generation_sampler/tail_inpaint
S=explore/evaluation/generation_sampler/tail_inpaint.py
export PYTHONPATH=src CUDA_DEVICE_ORDER=PCI_BUS_ID
mkdir -p "$OUT"
echo "== start $(date)"
CUDA_VISIBLE_DEVICES=$A python -u $S classifier --device cuda:0
echo "== classifier done $(date)"
if [ -n "$B" ]; then
    CUDA_VISIBLE_DEVICES=$B python -u $S run --rows far --device cuda:0 \
        >> "$OUT/rows_gpu$B.log" 2>> "$OUT/rows_gpu$B.err" &
    other=$!
    CUDA_VISIBLE_DEVICES=$A python -u $S run --rows control profile --device cuda:0 \
        >> "$OUT/rows_gpu$A.log" 2>> "$OUT/rows_gpu$A.err"
    wait $other
else
    CUDA_VISIBLE_DEVICES=$A python -u $S run --rows control profile far --device cuda:0 \
        >> "$OUT/rows_gpu$A.log" 2>> "$OUT/rows_gpu$A.err"
fi
echo "== rows done $(date)"
python -u $S summary
echo "== done $(date)"
