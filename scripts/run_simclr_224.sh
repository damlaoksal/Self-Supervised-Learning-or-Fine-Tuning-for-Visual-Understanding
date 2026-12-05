#!/bin/bash
#SBATCH --job-name=CMP722_SimCLR224
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/simclr_224_%j.out
#SBATCH --error=logs/simclr_224_%j.err
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$PWD}"
CONDA_BASE="${CONDA_BASE:-$HOME/miniconda3}"
CONDA_ENV="${CONDA_ENV:-CMP722_Assignment_ENV}"
source "$CONDA_BASE/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

mkdir -p logs checkpoints results

echo "======================================"
echo "CMP722 - SimCLR 224x224 Pretraining"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURMD_NODENAME"
echo "Start time: $(date)"
echo "======================================"

nvidia-smi

python -u -m src.train_simclr_224 \
    --epochs 50 \
    --batch-size 128 \
    --lr 0.0003 \
    --weight-decay 0.000001 \
    --temperature 0.5 \
    --projection-dim 128 \
    --seed 42 \
    --amp

echo "======================================"
echo "SimCLR 224x224 pretraining finished: $(date)"
echo "======================================"
