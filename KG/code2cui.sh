#!/bin/bash
#SBATCH --job-name=KG
#SBATCH --partition=capella            # GPU partition
#SBATCH --gres=gpu:1                   # 1 GPU
#SBATCH --cpus-per-task=8              # CPU cores for data loading
#SBATCH --nodes=1
#SBATCH --mem=64G                      # RAM
#SBATCH --time=03:00:00                # Max walltime
#SBATCH --output=logs/KGBuild2/code2cui_%j.out    # stdout+stderr log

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
cd ${PROJECT_ROOT}/KG || { echo "Project dir not found"; exit 1; }

# --- 3) Activate virtual environment ---
source ${VENV_DIR}/bin/activate
echo "[INFO] Virtual env loaded: $VIRTUAL_ENV"

python code2cui.py \
  --mrconso ./UMLS/2025AA/META/MRCONSO.RRF \
  --out-dir ./KG/output \
  --langs ENG \
  --chunk-size 1000000 \
  --with_names \
  --dataset-codes ./dataset/merged_icd9.pkl \
  --allow-suppress-for-dataset


status=$?
echo "[INFO] Job finished with exit code $status"
exit $status