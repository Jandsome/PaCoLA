#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"

if [[ $# -ne 2 ]]; then
  echo "Usage: $0 <food101|hatememes|mmimdb> <data-root>" >&2
  exit 2
fi

DATASET="${1,,}"
DATA_ROOT="$(realpath -m "$2")"

case "${DATASET}" in
  food101)
    DATASET_DIR="${DATA_ROOT}/Food101"
    ;;
  hatememes)
    DATASET_DIR="${DATA_ROOT}/hateful_memes"
    ;;
  mmimdb)
    DATASET_DIR="${DATA_ROOT}/mmimdb"
    ;;
  *)
    echo "Unsupported dataset: ${DATASET}" >&2
    echo "Supported datasets: food101, hatememes, mmimdb" >&2
    exit 2
    ;;
esac

if [[ ! -d "${DATASET_DIR}" ]]; then
  echo "Dataset directory does not exist: ${DATASET_DIR}" >&2
  exit 2
fi

cd "${ROOT}"
exec "${PYTHON_BIN}" src/utils/preprocess.py \
  "dataset=${DATASET}" \
  "DATA_DIR=${DATA_ROOT}"
