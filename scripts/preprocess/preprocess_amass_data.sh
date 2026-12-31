#!/bin/bash
# Paths come from config/paths.yaml (amass_raw, amass_rotations); see config/paths.example.yaml.
#   bash scripts/preprocess/preprocess_amass_data.sh [--out <folder>]
# --out: where the <Dataset>.pt files go instead of amass_rotations (preprocess_data.py --save_dir).
SAVE=()
while [ $# -gt 0 ]; do
  case $1 in
    --out) SAVE=(--save_dir "${2:?--out needs a folder}"); shift 2 ;;
    *) echo "unknown argument $1"; exit 1 ;;
  esac
done

myArray=("TotalCapture" "EKUT" "ACCAD" "CMU" "KIT" "BMLmovi" "BMLrub" "EyesJapanDataset" "HDM05" "HumanEva" "MoSh" "SSM" "TCDHands" "Transitions" "WEIZMANN" "PosePrior" "SFU")

for dataset in ${myArray[@]}; do
    echo $dataset
    python ./scripts/preprocess/preprocess_data.py --dataset ${dataset} "${SAVE[@]}"
done
