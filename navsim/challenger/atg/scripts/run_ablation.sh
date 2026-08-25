#!/bin/bash
# run_ablation.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ATG_ROOT="${CHALLENGER_ATG_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

echo "Starting Ablation Study..."

BASE_SAVE_DIR="${ATG_ROOT}/ckpts/ablation/Hybrid_Loss_4"
TRAINER="${ATG_ROOT}/advtg/Scene_Cond_Diff/train_con_dmodel.py"

# # --- 实验 1: 无条件模型 (Baseline) ---
# "${PYTHON_BIN}" "${TRAINER}" \
#     --save_dir "$BASE_SAVE_DIR/unconditional"

# # --- 实验 2: 纯语义条件模型 ---
# "${PYTHON_BIN}" "${TRAINER}" \
#     --save_dir "$BASE_SAVE_DIR/semantic_only" \
#     --use_semantic

# # --- 实验 3: 纯场景条件模型 ---
# "${PYTHON_BIN}" "${TRAINER}" \
#     --save_dir "$BASE_SAVE_DIR//context_only" \
#     --use_context

# --- 实验 4: 完全体模型 (Combined) ---
"${PYTHON_BIN}" "${TRAINER}" \
    --save_dir "$BASE_SAVE_DIR/combined" \
    --use_semantic \
    --use_context

echo "Ablation Study Finished!"
