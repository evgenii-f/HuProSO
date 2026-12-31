#!/bin/bash
# Extract the AMASS archives (*.tar.bz2) into one folder per dataset.
#   bash scripts/preprocess/extract_amass_datasets.sh [--out <folder>] [--tars <folder>]
# --out: where the datasets go (default ~/data/amass); --tars: the folder of the archives (default
# ~/Documents/amass_subsets).

# Define target directory
SAVE_DIR="$HOME/data/amass"
DIR_OF_TAR_FILES="$HOME/Documents/amass_subsets"
while [ $# -gt 0 ]; do
  case $1 in
    --out) SAVE_DIR=$(cd "${2:?--out needs a folder}" && pwd) || exit 1; shift 2 ;;
    --tars) DIR_OF_TAR_FILES=${2:?--tars needs a folder}; shift 2 ;;
    *) echo "unknown argument $1"; exit 1 ;;
  esac
done

cd $DIR_OF_TAR_FILES

for file in *.tar.bz2; do

  tar -xf "$file"  
  extracted_folder_name=$(basename "${file:0:-11}.tar.bz2" .tar.bz2)
  echo "Extracted folder name: $extracted_folder_name"
  echo "${SAVE_DIR}/${extracted_folder_name}"
  
  mv "$extracted_folder_name" "${SAVE_DIR}/${extracted_folder_name}"
done
