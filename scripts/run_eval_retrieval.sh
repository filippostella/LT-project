#!/usr/bin/env bash
# Wrapper locale per valutazione retrieval su checkpoint già addestrati.
# Seleziona il config in base al tipo di encoder.
set -euo pipefail

# Argomento 1: baseline | structured
MODE="${1:-baseline}"
# Argomento 2: path checkpoint (obbligatorio)
CHECKPOINT="${2:-}"

if [[ -z "$CHECKPOINT" ]]; then
  echo "Usage: $0 <baseline|structured> <checkpoint_path>"
  exit 1
fi

if [[ "$MODE" == "baseline" ]]; then
  # Baseline: retrieval con embedding pooled e coseno.
  python -m src.evaluation.eval_retrieval --config configs/eval_baseline.yaml --checkpoint "$CHECKPOINT"
elif [[ "$MODE" == "structured" ]]; then
  # Structured: retrieval con componente vettoriale + matriciale.
  python -m src.evaluation.eval_retrieval --config configs/eval_structured.yaml --checkpoint "$CHECKPOINT"
else
  echo "Invalid mode: $MODE (expected baseline or structured)"
  exit 1
fi
