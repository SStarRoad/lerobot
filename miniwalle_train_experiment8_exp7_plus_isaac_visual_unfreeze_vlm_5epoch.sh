#!/usr/bin/env bash
set -euo pipefail

# Experiment 8: Exp7 15-D black-mock + Isaac v3 visual data, 60/20/20 source mix, bs4, full VLM unfreeze, 5 epochs.
#
# Config:
#   vla_wa/configs/experiments/experiment8_exp7_plus_isaac_visual_unfreeze_vlm_5epoch.yaml

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT_DIR}"

PYTHON="${PYTHON:-.venv/bin/python}"
CONFIG="${CONFIG:-vla_wa/configs/experiments/experiment8_exp7_plus_isaac_visual_unfreeze_vlm_5epoch.yaml}"
GPU="${GPU:-3}"
BUILD_DATASET="${BUILD_DATASET:-1}"
DATASET_OVERWRITE="${DATASET_OVERWRITE:-1}"

if [[ ! -x "${PYTHON}" ]]; then
  echo "Python venv not found or not executable: ${PYTHON}" >&2
  exit 1
fi
if [[ ! -f "${CONFIG}" ]]; then
  echo "Experiment config not found: ${CONFIG}" >&2
  exit 1
fi

export HF_HOME="${HF_HOME:-${ROOT_DIR}/.cache/huggingface}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${ROOT_DIR}/.cache/hf_datasets}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
if [[ -n "${GPU}" ]]; then
  export CUDA_VISIBLE_DEVICES="${GPU}"
fi

echo "MiniWalle SmolVLA experiment8 exp7-15d + isaac v1/v2 visual, 60/20/20, bs4, unfreeze VLM, 5 epochs"
echo "  config:        ${CONFIG}"
echo "  build dataset: ${BUILD_DATASET}"
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  echo "  cuda gpus:     ${CUDA_VISIBLE_DEVICES}"
fi
echo

if [[ "${BUILD_DATASET}" == "1" ]]; then
  DATASET_ARGS=()
  if [[ "${DATASET_OVERWRITE}" == "1" ]]; then
    DATASET_ARGS+=(--overwrite)
  fi
  "${PYTHON}" -B vla_wa/scripts/build_miniwalle_exp7_body_chassis_v1_dataset.py "${DATASET_ARGS[@]}"
fi

exec "${PYTHON}" -B vla_wa/scripts/train_smolvla_miniwalle.py --config "${CONFIG}" "$@"
