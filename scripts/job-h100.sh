#!/bin/bash
#
#SBATCH --job-name=t2i_h100
#SBATCH --partition=h100
#SBATCH --gres=gpu:h100:1
#SBATCH --output=logs/t2i_h100_%j.txt
#SBATCH --time=1-0
#
# Submit with:
#   sbatch scripts/job-h100.sh -i sd -p "an astronaut riding a horse" -- \
#       --negative-prompt "blurry, low quality, watermark" --output out.png
#   sbatch scripts/job-h100.sh -i qwen -p "a sign that says OPEN" -- \
#       --negative-prompt "blurry, distorted text" --lora-path ./my_lora

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

nvidia-smi -L

# Adjust this path if conda/miniforge lives elsewhere on the compute nodes.
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate t2i-lora-h100

scripts/run_inference.sh "$@"
