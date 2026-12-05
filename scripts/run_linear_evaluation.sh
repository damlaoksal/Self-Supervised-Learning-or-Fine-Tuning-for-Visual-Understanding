
#!/bin/bash
#SBATCH --job-name=CMP722_LinearEval
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/linear_eval_%j.out
#SBATCH --error=logs/linear_eval_%j.err
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$PWD}"
CONDA_BASE="${CONDA_BASE:-$HOME/miniconda3}"
CONDA_ENV="${CONDA_ENV:-CMP722_Assignment_ENV}"
source "$CONDA_BASE/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

mkdir -p logs checkpoints/simclr/linear_evaluation results/linear_evaluation

echo "======================================"
echo "CMP722 - SimCLR Linear Evaluation"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURMD_NODENAME"
echo "Start time: $(date)"
echo "======================================"

nvidia-smi

python -u -m src.linear_evaluation

echo "======================================"
echo "Linear evaluation finished: $(date)"
echo "======================================"
