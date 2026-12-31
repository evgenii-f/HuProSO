#!/bin/sh
# The toes at rest (scripts/evaluate_hmr.py --toes-at-rest) in the SDS and D-Flow rows of our 19-joint priors, one
# after another on one GPU. Each row is first run on 3DPW validation (330 images, seeds 0-2) and compared with its
# stored row with free toes; only a row that passes the rule of explore/hmr/toes_rows.py check is then run on EHF,
# once (D-Flow with kx123 also with free toes: that EHF row did not exist). Rows: sds (kx123), dposer (DPoser ours,
# s10), dflow (kx123); default all three. A result whose .json exists is skipped, nothing is overwritten.
#   sh explore/hmr/toes_rows.sh [--out <folder>] [--stored <folder>] [rows...]
# --out: where the results go (default ~/data/experiments/hmr; validation in its valid3dpw/, EHF in it). --stored:
# where the stored rows with free toes v3_sds_kx123_ctl and v3e_kx123_dflow are read, from its valid3dpw/ (default
# ~/data/experiments/hmr, whatever --out is; DPoser's row with free toes is run here, into --out). From the root:
#   CUDA_VISIBLE_DEVICES=1 nohup sh explore/hmr/toes_rows.sh >> ~/data/experiments/hmr/toes_rows.log 2>&1 &
#   mkdir -p ~/hmr_toes && CUDA_VISIBLE_DEVICES=1 nohup sh explore/hmr/toes_rows.sh --out ~/hmr_toes >> ~/hmr_toes/toes_rows.log 2>&1 &
PY=${PYTHON:-python}
DEV=${DEVICE:-cuda:0}
KX123=~/data/experiments/noise_expert/band/kx123
DPOSER=~/data/experiments/full/dposer_posedflow_s10/run_0001
VALID=~/data/hmr_valid/3dpw_valid_330.pt
HMR=~/data/experiments/hmr
STORED=~/data/experiments/hmr
while [ $# -gt 0 ]; do
  case $1 in
    --out) HMR=${2:?--out needs a folder}; shift 2 ;;
    --stored) STORED=${2:?--stored needs a folder}; shift 2 ;;
    -*) echo "unknown option $1"; exit 1 ;;
    *) break ;;
  esac
done
ROWS=${*:-sds dposer dflow}
export PYTHONPATH=src

run() {  # result name, output folder, then the arguments of evaluate_hmr.py
  name=$1 out=$2
  shift 2
  if [ -e "$out/$name.json" ]; then
    echo "skip $name (exists)"
    return 0
  fi
  echo "== $(date '+%H:%M') $name"
  $PY -u scripts/evaluate_hmr.py --name "$name" --out "$out" --device "$DEV" --seeds 0 1 2 "$@"
}

check() {  # free, toes, folder of free (3DPW validation)
  $PY explore/hmr/toes_rows.py check "$1" "$2" --folder "$HMR/valid3dpw" --free-folder "$3/valid3dpw"
}

failed=0
for row in $ROWS; do
  case $row in
    sds)
      run v3_sds_kx123_toes $HMR/valid3dpw --prior rsgm --model $KX123 --valid $VALID --toes-at-rest \
        && check v3_sds_kx123_ctl v3_sds_kx123_toes "$STORED" \
        && run rsgm_kx123_toes $HMR --prior rsgm --model $KX123 --toes-at-rest ;;
    dposer)
      run v3_dposer_ours_s10 $HMR/valid3dpw --prior dposer --model $DPOSER --valid $VALID \
        && run v3_dposer_ours_s10_toes $HMR/valid3dpw --prior dposer --model $DPOSER --valid $VALID --toes-at-rest \
        && check v3_dposer_ours_s10 v3_dposer_ours_s10_toes "$HMR" \
        && run dposer_ours_s10_toes $HMR --prior dposer --model $DPOSER --toes-at-rest ;;
    dflow)
      run v3e_kx123_dflow_toes $HMR/valid3dpw --prior rsgm-dflow --model $KX123 --valid $VALID --toes-at-rest \
        && check v3e_kx123_dflow v3e_kx123_dflow_toes "$STORED" \
        && run rsgm_kx123_dflow $HMR --prior rsgm-dflow --model $KX123 \
        && run rsgm_kx123_dflow_toes $HMR --prior rsgm-dflow --model $KX123 --toes-at-rest ;;
    *)
      echo "unknown row $row"
      false ;;
  esac || { echo "STOPPED $row (failed, or the rule failed)"; failed=1; }
done
[ $failed = 0 ] && echo "toes rows: all done" || echo "toes rows: finished, some stopped"
