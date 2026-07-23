#!/bin/bash
#
#SBATCH --job-name=t2i_a6000
#SBATCH --partition=a6000
#SBATCH --gres=gpu:a6000:1
#SBATCH --output=logs/t2i_a6000_%j.txt
#SBATCH --time=1-0
#
# Submit with:
#   sbatch scripts/job-a6000.sh -i sd -p "an astronaut riding a horse" -- \
#       --negative-prompt "blurry, low quality, watermark" --output out.png
#   sbatch scripts/job-a6000.sh -i qwen -p "a sign that says OPEN" -- \
#       --negative-prompt "blurry, distorted text" --lora-path ./my_lora

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

nvidia-smi -L

# Adjust this path if conda/miniforge lives elsewhere on the compute nodes.
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate t2i-lora-a6000

scripts/run_inference.sh "$@"
