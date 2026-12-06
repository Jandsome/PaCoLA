#!/usr/bin/env bash

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"

if [[ $# -lt 2 || $# -gt 4 ]]; then
  echo "Usage: $0 <config-name> <data-root> [physical-gpu] [output-dir]" >&2
  echo "Example: $0 mmimdb_image_r05 /path/to/mora_dataset 0 outputs/mmimdb_image_r05" >&2
  exit 2
fi

CONFIG_NAME="${1%.yaml}"
DATA_ROOT="$(realpath -m "$2")"
GPU="${3:-0}"
OUTPUT_DIR="${4:-${ROOT}/outputs/${CONFIG_NAME}}"
OUTPUT_DIR="$(realpath -m "${OUTPUT_DIR}")"
CONFIG="${ROOT}/configs/reproduction/${CONFIG_NAME}.yaml"

if [[ ! -f "${CONFIG}" ]]; then
  echo "Unknown reproduction config: ${CONFIG_NAME}" >&2
  exit 2
fi

case "${CONFIG_NAME}" in
  food101_*) DATASET="food101" ;;
  hatememes_*) DATASET="hatememes" ;;
  mmimdb_*) DATASET="mmimdb" ;;
  *) echo "Cannot infer dataset from ${CONFIG_NAME}" >&2; exit 2 ;;
esac

SETTING="${CONFIG_NAME#${DATASET}_}"
MISSING_TYPE="${SETTING%%_r*}"
RATIO_CODE="${SETTING##*_r}"
case "${RATIO_CODE}" in
  05) RATIO="0.5" ;;
  07) RATIO="0.7" ;;
  09) RATIO="0.9" ;;
  *) echo "Unsupported missing-ratio code: ${RATIO_CODE}" >&2; exit 2 ;;
esac

MASK_TEMPLATE="${ROOT}/assets/missing_tables/${DATASET}/${DATASET}_split__SPLIT___missing_${MISSING_TYPE}_${RATIO}.pt"
for split in train val test; do
  mask="${MASK_TEMPLATE/__SPLIT__/${split}}"
  if [[ ! -f "${mask}" ]]; then
    echo "Missing official mask: ${mask}" >&2
    exit 2
  fi
done

mkdir -p "${OUTPUT_DIR}"
export CUDA_VISIBLE_DEVICES="${GPU}"

cd "${ROOT}"
exec "${PYTHON_BIN}" src/main.py \
  --config-path="${ROOT}/configs/reproduction" \
  --config-name="${CONFIG_NAME}" \
  DATA_DIR="${DATA_ROOT}" \
  "+dataset.missing_params.FIXED_TABLE_PATH=${MASK_TEMPLATE}" \
  train.GPU=0 \
  test.DEFER_FINAL_TEST=false \
  "+test.UNIFIED_FINAL_EVAL=true" \
  "+test.UNIFIED_FINAL_OUTPUT_SUBDIR=final_prediction" \
  "+test.UNIFIED_FINAL_BATCH_SIZE=256" \
  "+test.UNIFIED_FINAL_NUM_WORKERS=8" \
  "+test.UNIFIED_FINAL_KMEANS_SEED=2026072101" \
  "+test.UNIFIED_FINAL_BOOTSTRAP_SAMPLES=2000" \
  "+test.UNIFIED_FINAL_BOOTSTRAP_SEED=2027" \
  EXP_NOTE="Reproduce_${CONFIG_NAME}" \
  hydra.run.dir="${OUTPUT_DIR}"
