#!/usr/bin/env bash
# SLURM entrypoint per fine-tuning contrastive retrieval.
# Tipicamente parte da checkpoint MLM del modello scelto.
#SBATCH --job-name=lp_contrastive
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
#SBATCH --time=08:00:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --account=3343513

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"

# Config contrastive (baseline o structured) passato da CLI.
CONFIG_PATH="${1:-configs/baseline_contrastive.yaml}"
# Checkpoint opzionale da cui inizializzare il fine-tuning.
INIT_CKPT="${2:-}"

mkdir -p logs
VENV_PATH="${VENV_PATH:-.venv}"

if [[ -f "$VENV_PATH/bin/activate" ]]; then
  source "$VENV_PATH/bin/activate"
else
  echo "Virtualenv not found at: $VENV_PATH"
  echo "Set VENV_PATH=/path/to/venv or create .venv in the project root."
  exit 1
fi
export TOKENIZERS_PARALLELISM=false

CONFIG_PATH="${1:-configs/baseline_contrastive.yaml}"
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
