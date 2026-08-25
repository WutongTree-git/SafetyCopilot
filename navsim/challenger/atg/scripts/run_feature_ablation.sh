#!/bin/bash
# run_feature_ablation.sh

echo "Starting Feature Ablation Study for 'Cut In' Behavior..."

# 公共参数
TRAIN_SCRIPT="advtg/Scene_Cond_Diff/train_Scene_cond.py"
BASE_SAVE_DIR="ckpts/feature_ablation_cut_in/Hybrid_Loss_3"

# --- 实验 1: 基线 (无场景条件) ---
echo -e "\n\n===== Running Exp A: Baseline (No Context) ====="
python $TRAIN_SCRIPT \
    --save_dir "$BASE_SAVE_DIR/A_baseline"

# --- 实验 2: 只有位置 ---
echo -e "\n\n===== Running Exp B: Position-Only ====="
python $TRAIN_SCRIPT \
    --save_dir "$BASE_SAVE_DIR/B_pos_only" \
    --use_pos

# --- 实验 3: 位置 + 速度 ---
echo -e "\n\n===== Running Exp C: Position + Velocity ====="
python $TRAIN_SCRIPT \
    --save_dir "$BASE_SAVE_DIR/C_pos_vel" \
    --use_pos \
    --use_vel

# --- 实验 4: 位置 + 速度 + 自身速度 ---
echo -e "\n\n===== Running Exp D: Pos + Vel + Speed ====="
python $TRAIN_SCRIPT \
    --save_dir "$BASE_SAVE_DIR/D_pos_vel_speed" \
    --use_pos \
    --use_vel \
    --use_speed

# --- 实验 5: 完全体 ---
echo -e "\n\n===== Running Exp E: Full Context ====="
python $TRAIN_SCRIPT \
    --save_dir "$BASE_SAVE_DIR/E_full_context" \
    --use_pos \
    --use_vel \
    --use_speed \
    --use_heading

echo -e "\n\n===== Feature Ablation Study Finished! ====="