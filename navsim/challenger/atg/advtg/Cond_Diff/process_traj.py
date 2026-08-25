import os
import pickle
import numpy as np
import torch
from tqdm import tqdm

# ==============================================================================
# ======================== 1. 轨迹分析与标注核心函数 ============================
# ==============================================================================

# 定义语义标签的映射
# 我们可以增加一个 "straight" 和 "other" 类别，以容纳无法明确分类的有效轨迹
SEMANTIC_LABELS = {
    'straight': 0,
    'lane_change_left': 1,
    'lane_change_right': 2,
    'evasive_braking': 3,
    'other': 4, # 其他复杂或不明确的行为
}
NUM_SEMANTIC_CLASSES = len(SEMANTIC_LABELS)

def analyze_and_label_trajectory(trajectory_local: np.ndarray):
    """
    分析单条局部坐标系下的轨迹，进行质量检查并打上标签。
    
    Args:
        trajectory_local (np.ndarray): 形状为 (H, 3) 的轨迹，列为 (x, y, heading)。
                                       假设 y 轴为车辆前方，x 轴为左方。

    Returns:
        tuple: (is_valid, label_id, quality_metrics)
               is_valid (bool): 轨迹是否质量合格。
               label_id (int): 轨迹的语义标签ID。
               quality_metrics (dict): 用于调试的质量指标。
    """
    
    # --- 1. 提取关键点和计算基本指标 ---
    start_point = trajectory_local[0, :2]
    end_point = trajectory_local[-1, :2]
    
    # 计算位移 (Displacement)
    displacement = end_point - start_point
    lateral_displacement = displacement[0]  # 横向位移 (x轴)
    longitudinal_displacement = displacement[1] # 纵向位移 (y轴)
    
    # 计算路径长度 (Path Length)
    path_length = np.sum(np.sqrt(np.sum(np.diff(trajectory_local[:, :2], axis=0)**2, axis=1)))
    
    # 计算速度和加速度 (近似)
    # 假设时间间隔 dt = 0.1s
    dt = 0.1
    velocities = np.diff(trajectory_local[:, :2], axis=0) / dt
    start_velocity_longitudinal = velocities[0, 1] if len(velocities) > 0 else 0
    end_velocity_longitudinal = velocities[-1, 1] if len(velocities) > 1 else start_velocity_longitudinal
    
    # --- 2. 质量检查 (Filtering Bad Trajectories) ---
    is_valid = True
    
    # 检查1: 原地打转或后退
    # 如果纵向位移很小甚至为负，或者路径效率极低，则认为是坏轨迹
    if longitudinal_displacement < 1.0: # 至少要前进1米
        is_valid = False
    
    # 路径效率 = 直线位移 / 路径长度。对于正常轨迹，这个值接近1。对于打转轨迹，这个值接近0。
    # 加上一个很小的数避免除以零
    path_efficiency = np.linalg.norm(displacement) / (path_length + 1e-6)
    if path_efficiency < 0.5: # 效率低于50%认为是打转
        is_valid = False
        
    # 检查2: 航向角剧烈变化
    headings = trajectory_local[:, 2]
    # 处理航向角跳变 (e.g., from +pi to -pi)
    unwrapped_headings = np.unwrap(headings)
    total_heading_change = np.abs(unwrapped_headings[-1] - unwrapped_headings[0])
    if total_heading_change > np.pi * 1.5: # 总转向超过270度，可能是在掉头或打转
        is_valid = False

    if not is_valid:
        return False, -1, {}

    # --- 3. 语义标注 (Labeling Good Trajectories) ---
    label_id = SEMANTIC_LABELS['other'] # 默认为 "other"

    # 定义阈值
    LANE_CHANGE_LAT_THRESH = 1.5  # 横向位移超过1.5米才算变道
    BRAKING_VEL_DROP_THRESH = 3.0 # 纵向速度下降超过 3.0 m/s (约 11 km/h) 才算刹车

    # 规则1: 避让/刹车 (最高优先级)
    # 如果速度显著下降，我们首先将其标记为避让/刹车
    if (start_velocity_longitudinal - end_velocity_longitudinal) > BRAKING_VEL_DROP_THRESH:
        label_id = SEMANTIC_LABELS['evasive_braking']
    
    # 规则2: 变道
    elif lateral_displacement > LANE_CHANGE_LAT_THRESH:
        label_id = SEMANTIC_LABELS['lane_change_left']
        
    elif lateral_displacement < -LANE_CHANGE_LAT_THRESH:
        label_id = SEMANTIC_LABELS['lane_change_right']
        
    # 规则3: 直行
    # 如果不满足以上任何条件，且横向位移很小，则认为是直行
    elif abs(lateral_displacement) < 0.5: # 横向位移小于0.5米
        label_id = SEMANTIC_LABELS['straight']

    # 其他所有情况，标签保持为 'other'

    quality_metrics = {
        'lateral_disp': lateral_displacement,
        'longitudinal_disp': longitudinal_displacement,
        'path_efficiency': path_efficiency,
        'heading_change': total_heading_change,
        'vel_drop': start_velocity_longitudinal - end_velocity_longitudinal
    }
    
    return True, label_id, quality_metrics


# ==============================================================================
# ============================ 2. 主处理脚本 ===================================
# ==============================================================================

def process_and_save_dataset(data_dir: str, output_path: str):
    """
    遍历目录中的所有 data_packet 文件，处理并保存为一个大的训练数据集。
    """
    all_valid_histories = []
    all_valid_futures = []
    all_valid_labels = []

    file_list = [f for f in os.listdir(data_dir) if f.endswith('_data_collection.pkl')]
    
    if not file_list:
        print(f"Error: No '*_data_collection.pkl' files found in '{data_dir}'")
        return

    print(f"Found {len(file_list)} data files to process.")

    for filename in tqdm(file_list, desc="Processing files"):
        filepath = os.path.join(data_dir, filename)
        with open(filepath, 'rb') as f:
            data_packets = pickle.load(f)

        for packet in data_packets:
            history_trajectory = packet['history_trajectory'] # Shape: [1, 5, 7]
            
            # 遍历 packet 中所有生成的轨迹
            for traj_info in packet['generated_trajectories_info']:
                # 我们需要局部坐标的轨迹进行分析
                # future_traj_local 的 shape 是 [48]，需要 reshape
                future_traj_flat = traj_info['future_trajectory_local']
                future_traj_local = future_traj_flat.reshape(-1, 3).numpy()

                is_valid, label_id, _ = analyze_and_label_trajectory(future_traj_local)
                
                if is_valid:
                    all_valid_histories.append(history_trajectory)
                    all_valid_futures.append(future_traj_flat)
                    all_valid_labels.append(torch.tensor([label_id])) # 标签应该是 [1] 形状

    if not all_valid_histories:
        print("Warning: No valid trajectories found after processing all files.")
        return

    # --- 组合成最终的数据集 ---
    final_histories = torch.cat(all_valid_histories, dim=0)
    final_futures = torch.stack(all_valid_futures, dim=0)
    final_labels = torch.stack(all_valid_labels, dim=0)

    # --- 保存 ---
    final_dataset = {
        'histories': final_histories,
        'futures': final_futures,
        'labels': final_labels,
        'label_map': SEMANTIC_LABELS # 保存标签映射以供参考
    }
    
    with open(output_path, 'wb') as f:
        pickle.dump(final_dataset, f)

    print("\n--- Processing Complete ---")
    print(f"Saved {len(final_histories)} labeled trajectories to '{output_path}'")
    
    # 打印标签分布统计
    label_counts = {name: 0 for name in SEMANTIC_LABELS.keys()}
    unique_labels, counts = torch.unique(final_labels, return_counts=True)
    for label_val, count in zip(unique_labels, counts):
        for name, idx in SEMANTIC_LABELS.items():
            if idx == label_val.item():
                label_counts[name] = count.item()
    print("Label distribution:")
    for name, count in label_counts.items():
        print(f"  - {name}: {count} samples")


if __name__ == '__main__':
    # ================== 用户需要配置的路径 ==================
    # 包含所有 `..._data_collection.pkl` 文件的目录
    INPUT_DATA_DIRECTORY = "outputs/results" 
    # 清理和标注后，最终的训练集保存路径
    OUTPUT_DATASET_PATH = "datasets/labeled_nuscenes_train.pkl"
    # ========================================================
    
    os.makedirs(os.path.dirname(OUTPUT_DATASET_PATH), exist_ok=True)
    process_and_save_dataset(INPUT_DATA_DIRECTORY, OUTPUT_DATASET_PATH)