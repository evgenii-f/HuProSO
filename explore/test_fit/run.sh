#!/bin/sh
# The test-fit studies on two GPUs of one host, one call per GPU, from the root of the checkout:
#     nohup sh explore/test_fit/run.sh 0 > ~/data/experiments/test_fit/gpu0.log 2>&1 &
#     nohup sh explore/test_fit/run.sh 1 > ~/data/experiments/test_fit/gpu1.log 2>&1 &
# GPU 0: the inpainting study, the refinement study, two occlusions of the confirmation. GPU 1: mesh recovery on EHF,
# then it joins the inpainting study and confirms the other two occlusions. The same call continues a stopped run.
gpu=$1
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$gpu" PYTHONPATH=src PYTHONUNBUFFERED=1
completion="python explore/test_fit/completion.py"
hmr="python explore/test_fit/hmr.py"
case "$gpu" in
0)
    $completion inpaint && $completion refine && $completion confirm --occlusions left_leg legs
    ;;
1)
    for row in rsgm_sds rsgm_dflow; do
        $hmr fit --row $row && $hmr confirm --row $row
    done
    $completion inpaint && $completion confirm --occlusions arms trunk
    ;;
*)
    echo "usage: run.sh 0|1" >&2
    exit 2
    ;;
esac
status=$?
echo "gpu $gpu: finished with status $status"
exit $status
