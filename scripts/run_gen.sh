#!/bin/bash
#SBATCH --job-name=llama32_test
#SBATCH --partition=capella            # GPU partition
#SBATCH --gres=gpu:1                   # 1 GPU
#SBATCH --cpus-per-task=8              # CPU cores for data loading
#SBATCH --nodes=1
#SBATCH --mem=64G                      # RAM
#SBATCH --time=24:00:00                # Max walltime
#SBATCH --output=llama32_test_%j.out    # stdout+stderr log

# Paths: export PROJECT_ROOT, DATA_ROOT and VENV_DIR, or rely on these defaults
# (run from the repository root).
PROJECT_ROOT=${PROJECT_ROOT:-$(pwd)}
DATA_ROOT=${DATA_ROOT:-$(dirname "$PROJECT_ROOT")}
VENV_DIR=${VENV_DIR:-$PROJECT_ROOT/.venv}

# --- 1) Load modules ---
module purge
module load release/24.04 GCCcore/11.3.0
module load Python/3.10.4

# --- 2) Move to project directory ---
cd ${DATA_ROOT} || { echo "Project dir not found"; exit 1; }

# --- 3) Activate virtual environment ---
source ${VENV_DIR}/bin/activate
echo "[INFO] Virtual env loaded: $VIRTUAL_ENV"

# --- 4) PyTorch HPC settings ---
#export TOKENIZERS_PARALLELISM=false
#export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
#export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
#export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# good to keep, reduces fragmentation:
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# --- 5) Optional: Hugging Face token (if model gated) ---
# export HUGGING_FACE_HUB_TOKEN=your_token_here

# DDP launch (uses $SLURM_GPUS_ON_NODE if set)
GPUS=${SLURM_GPUS_ON_NODE:-2}

# --- 6) Run training ---
echo "[INFO] Starting finetuning..."
start=$(date +%s)
srun torchrun --standalone --nproc_per_node=${GPUS} finetune_llama_gen.py
end=$(date +%s)
echo "[TIME] Elapsed: $((end-start)) seconds"

# --- 7) Exit status ---
status=$?
echo "[INFO] Job finished with exit code $status"
exit $status
