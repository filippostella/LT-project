#!/usr/bin/env bash
# SLURM entrypoint per la fase 1: pretraining MLM.
#SBATCH --job-name=lp_mlm
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
#SBATCH --time=08:00:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --account=3343513
#SBATCH --partition=stud
#SBATCH --qos=stud

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"


VENV_PATH="${VENV_PATH:-.venv}"

if [[ -f "$VENV_PATH/bin/activate" ]]; then
  source "$VENV_PATH/bin/activate"
else
  echo "Virtualenv not found at: $VENV_PATH"
  echo "Set VENV_PATH=/path/to/venv or create .venv in the project root."
  exit 1
fi

export TOKENIZERS_PARALLELISM=false

CONFIG_PATH="${1:-configs/baseline_small.yaml}"
RESUME_CKPT="${2:-}"

CMD=(python -m src.training.train_mlm --config "$CONFIG_PATH")

if [[ -n "$RESUME_CKPT" ]]; then
  CMD+=(--resume-checkpoint "$RESUME_CKPT")
fi

"${CMD[@]}"