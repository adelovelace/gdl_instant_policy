#!/bin/bash
# Train all four variants on the CEDIA HPC, one per array task.
#
#   sbatch scripts/train_all.slurm
#
# Every variant gets the SAME --steps. That is the whole point: a comparison
# between variants trained for different budgets measures the budget.
#
# Queue limits (hpc.cedia.edu.ec/en/infraestructura, checked 2026-12-02):
#   cpu-dev 5d | cpu 2d | cpu-max 1d | gpu-dev 4d | gpu 2d | gpu-max 1d
# gpu-dev gives the longest GPU wall time at 4 days. Hardware is 3x DGX A100
# with 8x A100 40 GB each, so the array's 4 tasks fit on one node. If a run
# needs more than 4 days, CEDIA ask you to contact the NOC *before* launching.
#SBATCH --job-name=ip-train
#SBATCH --array=0-3
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --partition=gpu-dev
#SBATCH --time=4-00:00:00
#SBATCH --output=logs/train_%A_%a.out
#SBATCH --error=logs/train_%A_%a.err

set -euo pipefail
mkdir -p logs

VARIANTS=(baseline history collision full)
DATASETS=(pd_vanilla pd_vanilla pd_collision pd_collision)
V=${VARIANTS[$SLURM_ARRAY_TASK_ID]}
D=${DATASETS[$SLURM_ARRAY_TASK_ID]}

STEPS=${STEPS:-20000}
DATA_DIR=${DATA_DIR:-data/pd}

source "${CONDA_PREFIX:-$HOME/miniconda3}/etc/profile.d/conda.sh"
conda activate ip-train

echo "variant=$V dataset=$D steps=$STEPS"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader

python3 train.py \
    --variant "$V" \
    --data "${DATA_DIR}/${D}.npz" \
    --steps "$STEPS" \
    --amp \
    --out checkpoints

# Checkpoints are plain state_dicts, so they load in the evaluation container
# (Python 3.8) even though training ran under 3.10. Verify before copying back.
python3 -c "
import torch
ck = torch.load('checkpoints/$V/model.pt', map_location='cpu', weights_only=True)
print('checkpoint ok:', ck['variant'], 'step', ck['step'], len(ck['state_dict']), 'tensors')
"
