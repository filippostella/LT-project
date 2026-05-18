#!/usr/bin/env bash
# Wrapper locale per fase 2 structured: fine-tuning contrastive retrieval.
set -euo pipefail

CONFIG_PATH="${1:-configs/structured_contrastive.yaml}"
INIT_CKPT="${2:-}"
RESUME_CKPT="${3:-}"

CMD=(python -m src.training.train_contrastive --config "$CONFIG_PATH")

if [[ -n "$INIT_CKPT" ]]; then
  CMD+=(--init-checkpoint "$INIT_CKPT")
fi

if [[ -n "$RESUME_CKPT" ]]; then
  CMD+=(--resume-checkpoint "$RESUME_CKPT")
fi

"${CMD[@]}"