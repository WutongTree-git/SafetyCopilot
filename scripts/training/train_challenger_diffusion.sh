#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python3}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SAFETY_COPILOT_ROOT="${SAFETY_COPILOT_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
CHALLENGER_ATG_ROOT="${CHALLENGER_ATG_ROOT:-${SAFETY_COPILOT_ROOT}/navsim/challenger/atg}"
export PYTHONPATH="${CHALLENGER_ATG_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
TRAINER="${CHALLENGER_ATG_ROOT}/advtg/Scene_Cond_Diff/train_con_dmodel.py"
DATASET_PATH="${CHALLENGER_ATG_ROOT}/data/context_aware_trajectory_dataset.pt"
SAVE_DIR="${1:-${CHALLENGER_ATG_ROOT}/ckpts/ablation/Hybrid_Loss_4/combined}"

command -v "${PYTHON_BIN}" >/dev/null 2>&1 || { echo "Missing Python executable: ${PYTHON_BIN}" >&2; exit 2; }
[[ -f "${TRAINER}" ]] || { echo "Missing canonical Challenger trainer: ${TRAINER}" >&2; exit 2; }
[[ -f "${DATASET_PATH}" ]] || {
  echo "Missing prepared dataset: ${DATASET_PATH}" >&2
  echo "Run scripts/training/prepare_challenger_data.sh first." >&2
  exit 2
}
[[ -f "${CHALLENGER_ATG_ROOT}/ckpts/checkpoints/ig360_adv.ckpt" ]] || {
  echo "Missing unconditional Challenger teacher checkpoint." >&2
  exit 2
}

cd "${CHALLENGER_ATG_ROOT}"
echo "Starting a new conditional-diffusion training run; this does not claim an existing checkpoint is Hybrid_Loss_4."
exec "${PYTHON_BIN}" "${TRAINER}" --save_dir "${SAVE_DIR}" --use_semantic --use_context
