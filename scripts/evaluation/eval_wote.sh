#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SAFETY_COPILOT_ROOT="${SAFETY_COPILOT_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
CONFIG_NAME="${CONFIG_NAME:-default}"
RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)}"
RISK_SUBSET="${RISK_SUBSET:-all}"
WOTE_CKPT_PATH="${WOTE_CKPT_PATH:-${SAFETY_COPILOT_ROOT}/exp/WoTE/default/lightening_logs/version_0/checkpoints/epoch=29-step=19950.ckpt}"
CHALLENGER_ATG_ROOT="${CHALLENGER_ATG_ROOT:-${SAFETY_COPILOT_ROOT}/navsim/challenger/atg}"
CHALLENGER_CKPT_PATH="${CHALLENGER_CKPT_PATH:-${CHALLENGER_ATG_ROOT}/ckpts/ablation/Hybrid_Loss_4/combined/best_model_by_ade.ckpt}"
KG_GRAPH_PATH="${KG_GRAPH_PATH:-${SAFETY_COPILOT_ROOT}/navsim/challenger/atg/advtg/Knowledge_Graph/assets/original_graph_first_up.json}"
NAVSIM_EXP_ROOT="${NAVSIM_EXP_ROOT:-${SAFETY_COPILOT_ROOT}/exp}"
OPENSCENE_DATA_ROOT="${OPENSCENE_DATA_ROOT:-${SAFETY_COPILOT_ROOT}/dataset}"
NUPLAN_MAPS_ROOT="${NUPLAN_MAPS_ROOT:-${OPENSCENE_DATA_ROOT}/maps}"
METRIC_CACHE_ROOT="${METRIC_CACHE_ROOT:-${NAVSIM_EXP_ROOT}/metric_cache}"

case "${RISK_SUBSET}" in
    all|brake|cut_in) ;;
    *) echo "RISK_SUBSET must be one of: all, brake, cut_in" >&2; exit 2 ;;
esac

if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
    echo "Missing required executable: ${PYTHON_BIN}" >&2
    exit 1
fi

for required_path in \
    "${SAFETY_COPILOT_ROOT}/navsim/planning/script/run_pdm_score_clean_info_with_minttc.py" \
    "${KG_GRAPH_PATH}" \
    "${WOTE_CKPT_PATH}" \
    "${CHALLENGER_CKPT_PATH}"; do
    if [[ ! -f "${required_path}" ]]; then
        echo "Missing required file: ${required_path}" >&2
        exit 1
    fi
done

for required_path in \
    "${OPENSCENE_DATA_ROOT}/navsim_logs/test" \
    "${OPENSCENE_DATA_ROOT}/sensor_blobs/test" \
    "${METRIC_CACHE_ROOT}" \
    "${NUPLAN_MAPS_ROOT}"; do
    if [[ ! -d "${required_path}" ]]; then
        echo "Missing required directory: ${required_path}" >&2
        exit 1
    fi
done

export PYTHONPATH="${SAFETY_COPILOT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export NUPLAN_MAP_VERSION="nuplan-maps-v1.0"
export NUPLAN_MAPS_ROOT
export NAVSIM_EXP_ROOT
export NAVSIM_DEVKIT_ROOT="${SAFETY_COPILOT_ROOT}"
export OPENSCENE_DATA_ROOT

cd "${SAFETY_COPILOT_ROOT}"
printf '\n===== Running adversarial evaluation: subset=%s =====\n' "${RISK_SUBSET}"
DRY_RUN_ARGS=()
if [[ "${EVAL_CONFIG_DRY_RUN:-0}" == "1" ]]; then
    DRY_RUN_ARGS=(--cfg job --resolve)
fi
exec "${PYTHON_BIN}" ./navsim/planning/script/run_pdm_score_clean_info_with_minttc.py "${DRY_RUN_ARGS[@]}" \
    agent=WoTE_agent \
    "agent.checkpoint_path='${WOTE_CKPT_PATH}'" \
    "agent.config._target_='navsim.agents.WoTE.configs.${CONFIG_NAME}.WoTEConfig'" \
    "experiment_name=eval/WoTE/${CONFIG_NAME}_adversarial_${RUN_ID}/" \
    split=test \
    scene_filter=navtest \
    +adversary=challenger \
    "adversary.ckpt_path='${CHALLENGER_CKPT_PATH}'" \
    "adversary.kg_graph_path='${KG_GRAPH_PATH}'" \
    +single_eval=true \
    "+risk_subset=${RISK_SUBSET}" \
    +ttc_local_before_use_minttc_adv=false
