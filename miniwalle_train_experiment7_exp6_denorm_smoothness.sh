#!/usr/bin/env bash
set -euo pipefail

# Experiment 7: Exp6 data scale-up with Experiment5 denormalized joint-space smoothness loss.
#
# Config:
#   vla_wa/configs/experiments/experiment7_exp6_denorm_smoothness.yaml

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT_DIR}"

PYTHON="${PYTHON:-.venv/bin/python}"
CONFIG="${CONFIG:-vla_wa/configs/experiments/experiment7_exp6_denorm_smoothness.yaml}"
GPU="${GPU:-3}"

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

echo "MiniWalle SmolVLA experiment7 exp6 + denorm smoothness entry"
echo "  config:    ${CONFIG}"
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  echo "  cuda gpus: ${CUDA_VISIBLE_DEVICES}"
fi
echo

exec "${PYTHON}" -B vla_wa/scripts/train_smolvla_miniwalle.py --config "${CONFIG}" "$@"
