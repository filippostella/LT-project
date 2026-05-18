#!/usr/bin/env bash
# Wrapper locale per fase 1 structured: pretraining MLM.
set -euo pipefail

CONFIG_PATH="${1:-configs/structured_small.yaml}"
RESUME_CKPT="${2:-}"

CMD=(python -m src.training.train_mlm --config "$CONFIG_PATH")

if [[ -n "$RESUME_CKPT" ]]; then
  CMD+=(--resume-checkpoint "$RESUME_CKPT")
fi

"${CMD[@]}"