#!/bin/bash
#SBATCH --job-name=Preproc
#SBATCH --partition=capella            # GPU partition
#SBATCH --gres=gpu:1 
#SBATCH --cpus-per-task=14             # Increased CPUs for faster data processing
#SBATCH --nodes=1
#SBATCH --mem=96G                      # Increased RAM for large dataframes
#SBATCH --time=24:00:00                # Max walltime
#SBATCH --output=logs/preprocess/history_aware_%j.out # stdout+stderr log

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
cd ${PROJECT_ROOT} || { echo "Project dir not found"; exit 1; }

# --- 3) Activate virtual environment ---
source ${VENV_DIR}/bin/activate
echo "[INFO] Virtual env loaded: $VIRTUAL_ENV"

# --- 4) Create log directory if it doesn't exist ---
mkdir -p logs/preprocess

# --- 6) Check available disk space and memory ---
echo "[INFO] Available disk space: $(df -h . | awk 'NR==2 {print $4}') remaining"
echo "[INFO] Total memory: $(free -h | awk '/Mem:/ {print $2}') with $(free -h | awk '/Mem:/ {print $4}') available"

# --- 7) Run preprocessing for ICD-9 ---
echo "[INFO] History-Aware Dataset Creation for MIMIC-IV ..."
start_icd9=$(date +%s)

python -u dataset/history_aware_dataset.py \

end_icd9=$(date +%s)
echo "[TIME] History-Aware Dataset Creation completed in $((end_icd9-start_icd9)) seconds"


# --- 11) Exit status ---
status=$?
echo "[INFO] Job finished with exit code $status"
exit $status