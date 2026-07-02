#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

PYTHON="${PYTHON:-./.venv/bin/python}"
CHECKPOINTS_DIR="${CHECKPOINTS_DIR:-outputs/train/miniwalle_smolvla_experiment8_exp7_15d_isaac_visual_60_20_20_bs4_unfreeze_vlm_5epoch/checkpoints}"
CHECKPOINT="${CHECKPOINT:-}"
DEVICE="${DEVICE:-cuda}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-10002}"
FPS="${FPS:-10}"
ACTIONS_PER_CHUNK="${ACTIONS_PER_CHUNK:-0}"
INFERENCE_LATENCY="${INFERENCE_LATENCY:-}"
OBS_QUEUE_TIMEOUT="${OBS_QUEUE_TIMEOUT:-2}"

ARGS=(
  vla_wa/scripts/serve_smolvla_policy_server.py \
  --device "$DEVICE" \
  --host "$HOST" \
  --port "$PORT" \
  --fps "$FPS" \
  --actions-per-chunk "$ACTIONS_PER_CHUNK" \
  --obs-queue-timeout "$OBS_QUEUE_TIMEOUT"
)
if [[ -n "$INFERENCE_LATENCY" ]]; then
  ARGS+=(--inference-latency "$INFERENCE_LATENCY")
fi
if [[ -n "$CHECKPOINT" ]]; then
  ARGS+=(--checkpoint "$CHECKPOINT")
else
  ARGS+=(--checkpoints-dir "$CHECKPOINTS_DIR")
fi

exec "$PYTHON" "${ARGS[@]}"
