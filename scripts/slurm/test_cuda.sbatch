#!/bin/bash
#SBATCH --job-name=test_cuda
#SBATCH --account=3343513
#SBATCH --partition=stud
#SBATCH --qos=stud
#SBATCH --output=test_cuda_%j.out
#SBATCH --error=test_cuda_%j.err
#SBATCH --time=00:10:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --gres=gpu:1

set -euo pipefail

cd "$SLURM_SUBMIT_DIR/../.."
source .venv/bin/activate

echo "Node: $(hostname)"
nvidia-smi || true

python - <<'PY'
import torch
print("torch:", torch.__version__)
print("cuda available:", torch.cuda.is_available())
print("cuda device count:", torch.cuda.device_count())
if torch.cuda.is_available():
    print("device name:", torch.cuda.get_device_name(0))
PY