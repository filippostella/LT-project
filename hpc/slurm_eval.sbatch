#!/usr/bin/env bash
# SLURM entrypoint per la valutazione retrieval post-training.
# In base alla modalità selezionata (baseline/structured), usa il config corretto.
#SBATCH --job-name=lp_eval
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
#SBATCH --time=04:00:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --account=3343513
#SBATCH --partition=stud
#SBATCH --qos=stud

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"

# Argomento 1: tipo di modello da valutare.
MODE="${1:-baseline}"
# Argomento 2: checkpoint del modello (obbligatorio).
CHECKPOINT="${2:-}"

if [[ -z "$CHECKPOINT" ]]; then
  echo "Usage: sbatch $0 <baseline|structured> <checkpoint_path>"
  exit 1
fi

mkdir -p logs
# Ambiente locale del progetto (dipendenze già installate).
VENV_PATH="${VENV_PATH:-.venv}"

if [[ -f "$VENV_PATH/bin/activate" ]]; then
  source "$VENV_PATH/bin/activate"
else
  echo "Virtualenv not found at: $VENV_PATH"
  echo "Set VENV_PATH=/path/to/venv or create .venv in the project root."
  exit 1
fi
# Evita over-subscription CPU lato tokenizer su nodi condivisi.
export TOKENIZERS_PARALLELISM=false

if [[ "$MODE" == "baseline" ]]; then
  # Valutazione baseline: pooling vettoriale + similarità coseno.
  python -m src.evaluation.eval_retrieval --config configs/eval_baseline_scifact_large_matched_stacked4.yaml --checkpoint "$CHECKPOINT"
elif [[ "$MODE" == "structured" ]]; then
  # Valutazione structured: similarità composita vettore + matrice.
  python -m src.evaluation.eval_retrieval --config configs/eval_structured_scifact_large_alpha0_stacked4.yaml --checkpoint "$CHECKPOINT"
else
  echo "Invalid mode: $MODE"
  echo "Usage: sbatch $0 <baseline|structured> <checkpoint_path>"
  exit 1
fi
