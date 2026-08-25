import torch
import os
import numpy as np
import pickle
import matplotlib.pyplot as plt
from pathlib import Path
from con_dmodel import AdvKinematicDiffusionModel
from advtg.utils import global_to_standard_local # 确保 utils.py 在路径中

# =========================== 1. 可视化函数 =================================
def visualize_ablation_study(history_global, trajectories: dict, title: str, save_path: str):
    """
    为消融实验专门设计的可视化函数。
    """
    fig, ax = plt.subplots(1, 1, figsize=(8, 8))
    
    # --- 绘制历史轨迹 (使用权威变换) ---
    hist_for_transform = history_global.squeeze(0).cpu()
    origin_state = hist_for_transform[-1, :].unsqueeze(0)
    past_states = hist_for_transform[:-1, :]
    hist_reordered = torch.cat([origin_state, past_states], dim=0)
    history_std_local = global_to_standard_local(hist_reordered)
    hist_xy = history_std_local[:, :2].numpy()
    ax.plot(hist_xy[1:, 0], hist_xy[1:, 1], 'o-', color='gray', alpha=0.7, markersize=5, label='History')
    ax.plot(0, 0, 'ko', markersize=10, label='Start Point')

    # --- 绘制所有未来轨迹 ---
    colors = {'Ground Truth': 'blue', 'Baseline': 'black', 'Semantic-Only': 'green', 'Context-Only': 'purple', 'Combined': 'red'}
    styles = {'Ground Truth': 'bo--', 'Baseline': 'ko:', 'Semantic-Only': 'g^-', 'Context-Only': 'mD-', 'Combined': 'ro-'}
    
    for label, traj in trajectories.items():
        traj_xy = traj.reshape(16, 3)[:, :2].cpu().numpy()
        ax.plot(traj_xy[:, 0], traj_xy[:, 1], styles[label], markersize=5, label=label)

    # --- 设置绘图属性 ---
    ax.set_title(title)
    ax.set_xlabel("Local X (m)"); ax.set_ylabel("Local Y (m)")
    ax.axis('equal'); ax.grid(True)
    ax.legend()
    ax.set_xlim(-15, 15); ax.set_ylim(-15, 30)
    
    plt.tight_layout()
    fig.savefig(save_path)
    print(f"Ablation study visualization saved to: {save_path}")
    plt.close(fig)

# =========================== 2. 主分析函数 =================================
def main():
    # --- 配置 ---
    atg_root = Path(__file__).resolve().parents[2]
    EXPERIMENT_DIR = os.environ.get(
        "CHALLENGER_EXPERIMENT_DIR",
        str(atg_root / "ckpts/ablation/Hybrid_Loss_4/combined"),
    )
    MODEL_CKPT_PATH = os.path.join(EXPERIMENT_DIR, "best_model_by_ade.ckpt")
    VAL_INDICES_PATH = os.path.join(EXPERIMENT_DIR, "validation_indices.pkl") # <--- 验证集索引文件路径

    DATASET_PATH = os.environ.get(
        "CHALLENGER_DATASET_PATH",
        str(atg_root / "data/context_aware_trajectory_dataset.pt"),
    )
    SAVE_DIR = os.environ.get(
        "CHALLENGER_ANALYSIS_DIR",
        str(atg_root / "ckpts/ablation/Hybrid_Loss_4/analyze_full_model"),
    )
    os.makedirs(SAVE_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 目标行为：我们只分析 'cut_in' 的样本
    TARGET_LABEL_ID = 1 # 'cut_in'

    # --- 加载模型和数据 ---
    print("Loading model and data...")
    dataset_dict = torch.load(DATASET_PATH)
    
    # # 找到所有 'cut_in' 样本的索引
    # target_indices = (dataset_dict['semantic_labels'].flatten() == TARGET_LABEL_ID).nonzero().flatten()
    # if len(target_indices) == 0:
    #     print(f"Error: No samples found with label ID {TARGET_LABEL_ID}."); return
    
    # print(f"Found {len(target_indices)} samples for 'Cut In'. Analyzing the first one.")
    # sample_idx = target_indices[220].item()

    ################################ --- (*** 核心修正：加载并筛选验证集索引 ***) ---####################################
    if not os.path.exists(VAL_INDICES_PATH):
        print(f"Error: Validation indices file not found at {VAL_INDICES_PATH}")
        print("Please re-run the training script to generate it.")
        return
        
    with open(VAL_INDICES_PATH, 'rb') as f:
        validation_indices = pickle.load(f)
    print(f"Loaded {len(validation_indices)} indices from the validation set.")

    # 从【验证集】中，找到所有 'cut_in' 样本的【原始】索引
    val_labels = dataset_dict['semantic_labels'][validation_indices].flatten()
    cut_in_indices_in_val_set = (val_labels == TARGET_LABEL_ID).nonzero().flatten()
    if len(cut_in_indices_in_val_set) == 0:
        print(f"Error: No samples with label ID {TARGET_LABEL_ID} found in the validation set."); return
    
    # 将验证集内部的索引，映射回数据集的全局索引
    # 例如，验证集里的第0个cut_in样本，它的全局索引是 validation_indices[cut_in_indices_in_val_set[0]]
    target_original_indices = [validation_indices[i] for i in cut_in_indices_in_val_set]
    print(f"Found {len(target_original_indices)} 'Cut In' samples in the validation set.")
    sample_idx = target_original_indices[10] # 选择验证集中的第n个 "cut_in" 样本
    ########################################################################################################

    # 提取单个样本的所有数据
    history = dataset_dict['histories_global'][sample_idx].unsqueeze(0).to(device)
    gt_future_std = dataset_dict['futures_std'][sample_idx].unsqueeze(0).to(device)
    sem_label = dataset_dict['semantic_labels'][sample_idx].unsqueeze(0).to(device)
    dyn_cond = dataset_dict['dynamic_conditions'][sample_idx].unsqueeze(0).to(device)

    # 实例化模型
    # (确保这里的参数与您训练时使用的完全一致)
    model = AdvKinematicDiffusionModel(
        use_semantic_embedding=True, num_semantic_classes=3,
        use_dynamic_conditions=True, condition_vector_dim=6
    ).to(device)
    model.load_state_dict(torch.load(MODEL_CKPT_PATH))
    model.eval()

    # --- 执行消融实验 ---
    print("Performing ablation study...")
    with torch.no_grad():
        # 编码历史特征 (所有生成共用)
        state_features = model.encode_scene_features(history)
        
        # 1. 基线 (无条件)
        baseline_actions = model.generate_trajectory(state_features, None, None)
        baseline_future_std = model.standardizer.untransform_features(history, baseline_actions)
        
        # 2. 语义条件
        semantic_only_actions = model.generate_trajectory(state_features, sem_label, None)
        semantic_only_future_std = model.standardizer.untransform_features(history, semantic_only_actions)

        # 3. 场景条件
        context_only_actions = model.generate_trajectory(state_features, None, dyn_cond)
        context_only_future_std = model.standardizer.untransform_features(history, context_only_actions)

        # 4. 组合条件
        combined_actions = model.generate_trajectory(state_features, sem_label, dyn_cond)
        combined_future_std = model.standardizer.untransform_features(history, combined_actions)

    # --- 整理并可视化结果 ---
    trajectories_to_plot = {
        'Ground Truth': gt_future_std.squeeze(0),
        'Baseline': baseline_future_std.squeeze(0),
        'Semantic-Only': semantic_only_future_std.squeeze(0),
        'Context-Only': context_only_future_std.squeeze(0),
        'Combined': combined_future_std.squeeze(0)
    }

    save_path = os.path.join(SAVE_DIR, f"ablation_cut_in_sample_{sample_idx}.png")
    visualize_ablation_study(
        history_global=history.squeeze(0),
        trajectories=trajectories_to_plot,
        title=f"Ablation Study for Cut In (Sample {sample_idx})",
        save_path=save_path
    )

if __name__ == '__main__':
    main()
