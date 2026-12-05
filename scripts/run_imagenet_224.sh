#!/bin/bash
#SBATCH --job-name=CMP722_ImageNet224
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/imagenet224_%j.out
#SBATCH --error=logs/imagenet224_%j.err
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$PWD}"
CONDA_BASE="${CONDA_BASE:-$HOME/miniconda3}"
CONDA_ENV="${CONDA_ENV:-CMP722_Assignment_ENV}"
source "$CONDA_BASE/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

mkdir -p logs checkpoints/imagenet results/imagenet

echo "======================================"
echo "CMP722 - ImageNet Fine-tuning (224x224)"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURMD_NODENAME"
echo "Start time: $(date)"
echo "======================================"

nvidia-smi

python -u -m src.finetune_imagenet \
    --epochs 50 \
    --batch-size 128 \
    --encoder-lr 0.0001 \
    --head-lr 0.001 \
    --weight-decay 0.001 \
    --patience 12 \
    --min-delta 0.0001 \
    --seed 42 \
    --amp \
    --checkpoint-dir checkpoints/imagenet \
    --results-dir results/imagenet

echo "======================================"
echo "ImageNet 224 fine-tuning finished: $(date)"
echo "======================================"
