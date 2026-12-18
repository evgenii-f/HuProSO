#!/bin/sh
# The second round of the test-fit studies: the expert cascade on EHF and in denoising, the validation check of its
# completion settings, and DPoser with the same budget. One call per GPU, from the root of the checkout:
#     nohup sh explore/test_fit/run_control.sh cascade 0 > ~/data/experiments/test_fit/cascade.log 2>&1 &
#     nohup sh explore/test_fit/run_control.sh dposer 1 > ~/data/experiments/test_fit/dposer.log 2>&1 &
# The DPoser chain is shorter and then joins the last study of the cascade. A third chain, added later (2026-12-18), is
# the control of PoseD-Flow's own model on EHF:
#     nohup sh explore/test_fit/run_control.sh posedflow 1 > ~/data/experiments/test_fit/posedflow.log 2>&1 & The same call continues a stopped run; a
# step that fails is reported at the end and does not stop the others.
chain=$1 gpu=$2
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$gpu" PYTHONPATH=src PYTHONUNBUFFERED=1
export PYTHONWARNINGS=ignore PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
failed=""
step() {
    python "$@" || failed="$failed
    $*"
}
completion=explore/test_fit/completion.py
hmr=explore/test_fit/hmr.py
denoising=explore/test_fit/denoising.py
[ -n "$gpu" ] || { echo "usage: run_control.sh cascade|dposer|posedflow <gpu>" >&2; exit 2; }
case "$chain" in
cascade)
    step $completion valid
    for row in cascade_sds cascade_dflow; do
        step $hmr fit --row $row
        step $hmr confirm --row $row
    done
    for mm in 40 100; do
        step $denoising fit --row cascade --mm $mm
        step $denoising confirm --row cascade --mm $mm
    done
    ;;
dposer)
    step $completion dposer
    step $completion dposer-confirm
    step $hmr fit --row dposer_sds
    step $hmr confirm --row dposer_sds
    for mm in 40 100; do
        step $denoising fit --row dposer --mm $mm
        step $denoising confirm --row dposer --mm $mm
    done
    step $denoising fit --row cascade --mm 100
    ;;
posedflow)
    step $hmr fit --row posedflow_dflow
    step $hmr confirm --row posedflow_dflow
    ;;
*)
    echo "usage: run_control.sh cascade|dposer|posedflow <gpu>" >&2
    exit 2
    ;;
esac
if [ -n "$failed" ]; then
    echo "$chain: finished, FAILED steps:$failed"
    exit 1
fi
echo "$chain: finished, all steps done"
