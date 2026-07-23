#!/usr/bin/env bash
# Pick a T2I interface and run inference. Assumes the correct conda env is
# already active (job-<gpu>.sh scripts handle that before calling this).
#
# Usage:
#   scripts/run_inference.sh --interface <sd|qwen> \
#       --prompt "<text prompt>" [--device-id <cuda index>] [-- <extra python args>]
#
# Examples:
#   scripts/run_inference.sh -i sd -p "an astronaut riding a horse" -- --output out.png
#   scripts/run_inference.sh -i qwen -p "a sign that says OPEN" -d 1 -- --lora-path ./my_lora --steps 40
#
# Under sbatch, SLURM copies this script to a spool file before running it, so
# ${BASH_SOURCE[0]} no longer points at its real path in the repo. We use
# $SLURM_SUBMIT_DIR (the directory `sbatch` was invoked from, always set
# correctly by SLURM) as the repo root when present, falling back to the
# BASH_SOURCE-based resolution for direct (non-SLURM) invocation.

set -euo pipefail

if [[ -n "${SLURM_SUBMIT_DIR:-}" ]]; then
    SCRIPT_DIR="$SLURM_SUBMIT_DIR"
else
    SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
fi

if [[ -f "$SCRIPT_DIR/.env" ]]; then
    set -a
    source "$SCRIPT_DIR/.env"
    set +a
fi

usage() {
    grep '^#' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//' | sed -n '2,$p'
    exit "${1:-0}"
}

INTERFACE=""
PROMPT=""
DEVICE_ID="0"
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        -i|--interface) INTERFACE="$2"; shift 2 ;;
        -p|--prompt)    PROMPT="$2"; shift 2 ;;
        -d|--device-id) DEVICE_ID="$2"; shift 2 ;;
        -h|--help)      usage 0 ;;
        --) shift; EXTRA_ARGS=("$@"); break ;;
        *) echo "Unknown argument: $1" >&2; usage 1 ;;
    esac
done

[[ -z "$INTERFACE" ]] && { echo "Error: --interface is required" >&2; usage 1; }
[[ -z "$PROMPT" ]]    && { echo "Error: --prompt is required" >&2; usage 1; }

case "$INTERFACE" in
    sd|stable-diffusion) PY_SCRIPT="$SCRIPT_DIR/src/sd_interface.py" ;;
    qwen|qwen-image)     PY_SCRIPT="$SCRIPT_DIR/src/qwen_image_interface.py" ;;
    *) echo "Error: --interface must be 'sd' or 'qwen', got '$INTERFACE'" >&2; exit 1 ;;
esac

export CUDA_VISIBLE_DEVICES="$DEVICE_ID"

echo "Interface : $INTERFACE ($PY_SCRIPT)"
echo "Python    : $(command -v python) (CUDA_VISIBLE_DEVICES=$DEVICE_ID)"
echo "Prompt    : $PROMPT"

exec python "$PY_SCRIPT" "$PROMPT" "${EXTRA_ARGS[@]}"
