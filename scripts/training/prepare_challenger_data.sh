#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SAFETY_COPILOT_ROOT="${SAFETY_COPILOT_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
NAVSIM_EXP_ROOT="${NAVSIM_EXP_ROOT:-${SAFETY_COPILOT_ROOT}/exp}"
INPUT_PATH="${1:-${NAVSIM_EXP_ROOT}/challenger_data_extraction/navsim_atg_train_data/navsim_atg_train_final.pkl}"
CHALLENGER_ATG_ROOT="${CHALLENGER_ATG_ROOT:-${SAFETY_COPILOT_ROOT}/navsim/challenger/atg}"
OUTPUT_PATH="${2:-${CHALLENGER_ATG_ROOT}/data/context_aware_trajectory_dataset.pt}"
PREPARER="${SAFETY_COPILOT_ROOT}/navsim/challenger/atg/advtg/Scene_Cond_Diff/data_prep.py"

command -v "${PYTHON_BIN}" >/dev/null 2>&1 || { echo "Missing Python executable: ${PYTHON_BIN}" >&2; exit 2; }
[[ -f "${PREPARER}" ]] || { echo "Missing SafetyCopilot data preparer: ${PREPARER}" >&2; exit 2; }
[[ -f "${INPUT_PATH}" ]] || {
  echo "Missing CEM extraction output: ${INPUT_PATH}" >&2
  echo "Run: ${PYTHON_BIN} -m navsim.planning.script.run_data_extraction after NAVSIM train logs are available." >&2
  exit 2
}

"${PYTHON_BIN}" "${PREPARER}" --input "${INPUT_PATH}" --output "${OUTPUT_PATH}"
echo "Prepared Challenger dataset at ${OUTPUT_PATH}"
