# import os
# import glob
# import pickle
# import torch
# from tqdm import tqdm
# import numpy as np

# # ==============================================================================
# # =========================== 核心：轨迹分析与标注函数 ===========================
# # ==============================================================================
# def standardize_trajectory(history_global, future_pseudo_local):
#     """
#     将历史和未来轨迹都转换到标准的局部坐标系。
#     (以历史最后一帧为原点，车头朝向Y轴正方向)
    
#     Args:
#         history_global (torch.Tensor): 全局历史, shape [5, 7]
#         future_pseudo_local (torch.Tensor): 伪局部未来轨迹, shape [16, 3]
        
#     Returns:
#         (torch.Tensor, torch.Tensor): 标准化后的历史和未来轨迹, 形状不变
#     """
#     # 1. 获取参考系 (历史的最后一帧)
#     origin_state = history_global[-1, :] # [7]
#     origin_pos = origin_state[:2]
#     origin_heading = origin_state[6]
    
#     cos_h = torch.cos(-origin_heading)
#     sin_h = torch.sin(-origin_heading)

#     # 2. 标准化历史轨迹
#     history_pos_global = history_global[:, :2]
#     history_pos_translated = history_pos_global - origin_pos
    
#     hist_local_x = history_pos_translated[:, 0] * cos_h - history_pos_translated[:, 1] * sin_h
#     hist_local_y = history_pos_translated[:, 0] * sin_h + history_pos_translated[:, 1] * cos_h
    
#     hist_local_heading = history_global[:, 6] - origin_heading
#     hist_local_heading = torch.atan2(torch.sin(hist_local_heading), torch.cos(hist_local_heading))
    
#     # 我们只需要 history 的 x,y,h
#     history_standardized = torch.stack([hist_local_x, hist_local_y, hist_local_heading], dim=1)

#     # 3. 标准化未来轨迹
#     # future_pseudo_local 的坐标已经是相对于原点的了，只需要旋转
#     future_pos_pseudo_local = future_pseudo_local[:, :2]
    
#     future_local_x = future_pos_pseudo_local[:, 0] * cos_h - future_pos_pseudo_local[:, 1] * sin_h
#     future_local_y = future_pos_pseudo_local[:, 0] * sin_h + future_pos_pseudo_local[:, 1] * cos_h
    
#     # 它的航向角是相对于全局的，也需要转换
#     future_heading_global = future_pseudo_local[:, 2] + origin_heading # 还原回全局朝向
#     future_local_heading = future_heading_global - origin_heading
#     future_local_heading = torch.atan2(torch.sin(future_local_heading), torch.cos(future_local_heading))
    
#     future_standardized = torch.stack([future_local_x, future_local_y, future_local_heading], dim=1)
    
#     return history_standardized, future_standardized
    


# def label_and_filter_trajectory(traj_local_physical: torch.Tensor):
#     """
#     分析单条标准的物理局部轨迹 (Y轴朝前)，进行过滤和分类。
#     """
#     traj = traj_local_physical.reshape(16, 3)
    
#     # --- 过滤不合理的轨迹 ---
#     if torch.any(torch.abs(traj[:, :2]) > 100.0): return None, None

#     final_pos = traj[-1, :2]
#     final_x, final_y = final_pos[0].item(), final_pos[1].item()
#     total_distance = torch.norm(final_pos).item()
    
#     if final_y < -1.0: return None, None

#     start_heading = traj[0, 2].item(); final_heading = traj[-1, 2].item()
#     total_heading_change = abs(final_heading - start_heading)
#     if total_heading_change > np.pi: total_heading_change = 2 * np.pi - total_heading_change
#     if total_heading_change > np.pi / 2 and total_distance < 3.0: return None, None

#     # --- 根据规则进行标注 (按优先级) ---
#     LABEL_MAP = {'right_lc': 0, 'left_lc': 1, 'brake': 2, 'straight': 3}
    
#     BRAKE_DIST_THRESH = 2.0
#     LC_LATERAL_THRESH, LC_FORWARD_THRESH = 2.5, 5.0
#     STR_FORWARD_THRESH, STR_LATERAL_THRESH = 5.0, 1.5
    
#     label = None
#     if total_distance < BRAKE_DIST_THRESH: label = LABEL_MAP['brake']
#     elif final_y > LC_FORWARD_THRESH:
#         if final_x > LC_LATERAL_THRESH: label = LABEL_MAP['right_lc']
#         elif final_x < -LC_LATERAL_THRESH: label = LABEL_MAP['left_lc']
#     elif final_y > STR_FORWARD_THRESH and abs(final_x) < STR_LATERAL_THRESH: label = LABEL_MAP['straight']
    
#     if label is None: return None, None

#     return label, traj_local_physical


# # ==============================================================================
# # =========================== 主函数：构建数据集 =================================
# # ==============================================================================
# def main():
#     DATA_SOURCE_DIR = "outputs/results"
#     DATASET_SAVE_PATH = "data/labeled_trajectory_dataset.pt"
#     os.makedirs(os.path.dirname(DATASET_SAVE_PATH), exist_ok=True)

#     search_pattern = os.path.join(DATA_SOURCE_DIR, "*_data_collection.pkl")
#     pkl_files = glob.glob(search_pattern)
#     print(f"找到了 {len(pkl_files)} 个数据文件，开始处理...")

#     all_histories_global, all_futures_std, all_labels = [], [], []
#     label_counts = {i: 0 for i in range(4)}
    
#     for pkl_file in tqdm(pkl_files, desc="Processing files"):
#         with open(pkl_file, 'rb') as f:
#             data_packets = pickle.load(f)
            
#         for packet in data_packets:
#             history_global = packet['history_trajectory'] # Shape: [1, 5, 7]
            
#             for traj_info in packet['generated_trajectories_info']:
#                 # 核心：直接使用，不再做任何画蛇添足的变换
#                 future_local_physical = traj_info['future_trajectory_local_physical']
                
#                 label, future_traj_flat = label_and_filter_trajectory(future_local_physical)
                
#                 if label is not None:
#                     all_histories_global.append(history_global)
#                     all_futures_std.append(future_traj_flat.unsqueeze(0))
#                     all_labels.append(torch.tensor([[label]], dtype=torch.long))
#                     label_counts[label] += 1
    
#     if not all_histories_global:
#         print("处理完成，但没有提取到任何合格的轨迹。请检查标注逻辑或数据源。")
#         return

#     torch.save({
#         'histories_global': torch.cat(all_histories_global, dim=0),
#         'futures_std': torch.cat(all_futures_std, dim=0),
#         'labels': torch.cat(all_labels, dim=0),
#     }, DATASET_SAVE_PATH)
    
#     print("\n" + "="*50)
#     print(f"数据集创建成功！总计样本数: {len(all_histories_global)}")
#     print("\n标签分布情况:")
#     for i in range(4): print(f"  - Label {i}: {label_counts.get(i, 0)} 条")
#     print("="*50)


# if __name__ == '__main__':
#     main()


# import os
# import glob
# import pickle
# import torch
# from tqdm import tqdm
# import numpy as np

# # ==============================================================================
# # =========================== 核心：轨迹分析与标注函数 ===========================
# # ==============================================================================

# def global_to_standard_local(global_traj_7d: torch.Tensor):
#     """
#     Converts a global trajectory (in 7D format) to a standardized local frame.
#     The local frame is defined by the first point of the trajectory.
#     The output trajectory starts at (0,0) and faces the +Y direction.
    
#     Args:
#         global_traj_7d (torch.Tensor): Global trajectory, shape [N, 7].
        
#     Returns:
#         torch.Tensor: Standardized local trajectory, shape [N, 3] (x, y, heading).
#     """
#     origin_state = global_traj_7d[0, :]
#     origin_pos = origin_state[:2]
#     origin_heading = origin_state[6]

#     cos_h = torch.cos(-origin_heading)
#     sin_h = torch.sin(-origin_heading)
    
#     # Translate and rotate positions
#     pos_translated = global_traj_7d[:, :2] - origin_pos
#     local_x = pos_translated[:, 0] * cos_h - pos_translated[:, 1] * sin_h
#     local_y = pos_translated[:, 0] * sin_h + pos_translated[:, 1] * cos_h
    
#     # Normalize headings
#     local_heading = global_traj_7d[:, 6] - origin_heading
#     # Wrap to [-pi, pi]
#     local_heading = torch.atan2(torch.sin(local_heading), torch.cos(local_heading))

#     # The coordinate system after rotation is: X right, Y forward
#     # The desired system for labeling is: X right, Y forward
#     # This is correct. Let's return the standardized trajectory.
#     return torch.stack([local_x, local_y, local_heading], dim=1)


# def label_and_filter_trajectory(traj_standard_local: torch.Tensor):
#     """
#     Analyzes a single standardized local trajectory for labeling.
#     The input trajectory is guaranteed to start at (0, 0) and face along +Y.
    
#     Args:
#         traj_standard_local (torch.Tensor): Shape [16, 3] (x, y, heading).
        
#     Returns:
#         (int, torch.Tensor) or (None, None): The label and the flattened trajectory, or None if filtered out.
#     """
#     # --- Filter unreasonable trajectories ---
#     # Extreme coordinates are unlikely in a 16-step (3.2s) future
#     if torch.any(torch.abs(traj_standard_local[:, :2]) > 50.0): return None, None 

#     final_pos = traj_standard_local[-1, :2]
#     final_x, final_y = final_pos[0].item(), final_pos[1].item()
    
#     # Calculate total distance traveled from origin
#     total_distance = torch.norm(final_pos).item()
    
#     # Filter out trajectories that go backward significantly
#     if final_y < -2.0: return None, None
    
#     # Filter out "原地打转" (spinning in place)
#     final_heading = traj_standard_local[-1, 2].item()
#     if abs(final_heading) > np.pi / 2 and total_distance < 3.0: return None, None

#     # --- Rule-based labeling (prioritized) ---
#     LABEL_MAP = {'right_lc': 0, 'left_lc': 1, 'brake': 2, 'straight': 3}
    
#     # Thresholds
#     BRAKE_DIST_THRESH = 3.0 # If total travel is less than this, it's a brake/stop.
#     LC_LATERAL_THRESH, LC_FORWARD_THRESH = 2.5, 4.0 # For a lane change
#     STR_FORWARD_THRESH, STR_LATERAL_THRESH = 5.0, 2.0 # For going straight

#     label = None
#     if total_distance < BRAKE_DIST_THRESH:
#         label = LABEL_MAP['brake']
#     elif final_y > LC_FORWARD_THRESH:
#         if final_x > LC_LATERAL_THRESH:
#             label = LABEL_MAP['right_lc']
#         elif final_x < -LC_LATERAL_THRESH:
#             label = LABEL_MAP['left_lc']
    
#     # If not a brake or lane change, check for straight
#     if label is None and final_y > STR_FORWARD_THRESH and abs(final_x) < STR_LATERAL_THRESH:
#         label = LABEL_MAP['straight']
    
#     if label is None:
#         return None, None

#     return label, traj_standard_local.reshape(-1) # Return flattened [48] tensor

# # ==============================================================================
# # =========================== 主函数：构建数据集 =================================
# # ==============================================================================
# def main():
#     DATA_SOURCE_DIR = "outputs/results"
#     DATASET_SAVE_PATH = "data/labeled_trajectory_dataset.pt"
#     os.makedirs(os.path.dirname(DATASET_SAVE_PATH), exist_ok=True)

#     search_pattern = os.path.join(DATA_SOURCE_DIR, "*_data_collection.pkl")
#     pkl_files = glob.glob(search_pattern)
#     print(f"Found {len(pkl_files)} data files, starting processing...")

#     all_histories, all_futures, all_labels = [], [], []
#     label_counts = {i: 0 for i in range(4)}
    
#     for pkl_file in tqdm(pkl_files, desc="Processing files"):
#         with open(pkl_file, 'rb') as f:
#             data_packets = pickle.load(f)
            
#         for packet in data_packets:
#             # history_trajectory shape: [1, 5, 7], representing global state at st_ts
#             history_global_st_ts = packet['history_trajectory']
            
#             # This contains the full executed global trajectory from st_ts onwards
#             full_future_global_7d = packet['final_full_trajectory_global'] # [N, 7]
#             st_ts = packet['attack_st_ts']
            
#             for traj_info in packet['generated_trajectories_info']:
#                 # This is the "pure" model output: a 16-step local physical trajectory
#                 future_local_physical = traj_info['future_trajectory_local_physical'].reshape(16, 3)

#                 # === Step 1: Get the planning origin's global state ===
#                 plan_ts = traj_info['plan_timestamp']
#                 # The index into `full_future_global_7d` is relative to st_ts
#                 time_idx = plan_ts - st_ts
#                 if time_idx < 0 or time_idx >= full_future_global_7d.shape[0]:
#                     continue # Skip if data is inconsistent
                
#                 planning_origin_global_state = full_future_global_7d[time_idx] # [7]
#                 origin_pos = planning_origin_global_state[:2]
#                 origin_heading = planning_origin_global_state[6]

#                 # === Step 2: Convert "pure" local future to global future ===
#                 # This requires careful rotation and translation
#                 cos_h, sin_h = torch.cos(origin_heading), torch.sin(origin_heading)
                
#                 # The model's local frame is X-right, Y-forward
#                 # We need to rotate its local displacements and add to global origin
#                 global_x = origin_pos[0] + future_local_physical[:, 0] * cos_h - future_local_physical[:, 1] * sin_h
#                 global_y = origin_pos[1] + future_local_physical[:, 0] * sin_h + future_local_physical[:, 1] * cos_h
#                 global_heading = origin_heading + future_local_physical[:, 2]
                
#                 # Combine into a [16, 7] tensor (l,w,h are just placeholders)
#                 future_global_7d = torch.zeros(16, 7)
#                 future_global_7d[:, 0] = global_x
#                 future_global_7d[:, 1] = global_y
#                 future_global_7d[:, 6] = global_heading

#                 # === Step 3: Standardize the global future for labeling ===
#                 # This is a bit redundant as we just constructed it, but it's a clean way
#                 # to ensure it's in the standard frame (starts at 0,0, faces +Y)
#                 # NOTE: We need to prepend the origin to do this correctly
#                 future_to_standardize = torch.cat([planning_origin_global_state.unsqueeze(0), future_global_7d], dim=0)
#                 future_standardized = global_to_standard_local(future_to_standardize)
#                 # We only need the future part (remove the origin point we added)
#                 future_standardized = future_standardized[1:] # [16, 3]

#                 # === Step 4: Label and filter ===
#                 label, future_traj_flat = label_and_filter_trajectory(future_standardized)
                
#                 if label is not None:
#                     # We save the original history and the successfully labeled future trajectory
#                     all_histories.append(history_global_st_ts) # Shape [1, 5, 7]
#                     all_futures.append(future_traj_flat.unsqueeze(0)) # Shape [1, 48]
#                     all_labels.append(torch.tensor([[label]], dtype=torch.long))
#                     label_counts[label] += 1
    
#     if not all_histories:
#         print("Processing complete, but no valid trajectories were extracted. Check labeling logic or data source.")
#         return

#     # Save dataset
#     torch.save({
#         'histories': torch.cat(all_histories, dim=0),
#         'futures': torch.cat(all_futures, dim=0),
#         'labels': torch.cat(all_labels, dim=0),
#     }, DATASET_SAVE_PATH)
    
#     print("\n" + "="*50)
#     print(f"Dataset creation successful! Total samples: {len(all_histories)}")
#     print(f"Data saved to: {DATASET_SAVE_PATH}")
#     print("\nLabel distribution:")
#     LABEL_NAMES = {0: 'Right LC', 1: 'Left LC', 2: 'Brake/Stop', 3: 'Straight'}
#     for i in range(4):
#         print(f"  - Label {i} ({LABEL_NAMES[i]}): {label_counts[i]} trajectories")
#     print("="*50)

# if __name__ == '__main__':
#     main()


import os
import glob
import pickle
import torch
from tqdm import tqdm
import numpy as np

# ==============================================================================
# =========================== 核心：轨迹分析与标注函数 ===========================
# ==============================================================================

def global_to_standard_local(global_traj_7d: torch.Tensor):
    """
    Converts a global trajectory (in 7D format) to a standardized local frame.
    The local frame is defined by the first point of the trajectory.
    The output trajectory starts at (0,0) and faces the +Y direction.
    """
    origin_state = global_traj_7d[0, :]
    origin_pos = origin_state[:2]
    # IMPORTANT: The heading from corners_to_7d is -atan2(y,x). To get a standard math angle
    # (where +X is 0 rad), we need to adjust. Your model convention seems to be Y-forward.
    # We will standardize so that the initial heading corresponds to the +Y axis.
    origin_heading = origin_state[6]

    # Rotation matrix to align origin_heading with the +Y axis (pi/2)
    # Total rotation needed is (pi/2 - origin_heading)
    rot = torch.tensor(np.pi/2) - origin_heading
    cos_r, sin_r = torch.cos(rot), torch.sin(rot)
    
    # First, translate all points to the origin
    pos_translated = global_traj_7d[:, :2] - origin_pos
    
    # Then, rotate them
    local_x = pos_translated[:, 0] * cos_r - pos_translated[:, 1] * sin_r
    local_y = pos_translated[:, 0] * sin_r + pos_translated[:, 1] * cos_r
    
    # Rotate headings
    local_heading = global_traj_7d[:, 6] + rot
    # Wrap to [-pi, pi]
    local_heading = torch.atan2(torch.sin(local_heading), torch.cos(local_heading))

    return torch.stack([local_x, local_y, local_heading], dim=1)


def label_and_filter_trajectory(traj_standard_local: torch.Tensor):
    """
    Analyzes a single standardized local trajectory for labeling.
    The input trajectory is guaranteed to start at (0, 0) and face along +Y.
    """
    # --- Filter unreasonable trajectories ---
    if torch.any(torch.abs(traj_standard_local[:, :2]) > 60.0): return None, None 

    final_pos = traj_standard_local[-1, :2]
    final_x, final_y = final_pos[0].item(), final_pos[1].item()
    total_distance = torch.norm(final_pos).item()
    
    if final_y < -2.0: return None, None
    
    final_heading = traj_standard_local[-1, 2].item()
    # In standardized frame, initial heading is pi/2. We care about deviation from that.
    total_heading_change = abs(final_heading - np.pi/2)
    if total_heading_change > np.pi / 2 and total_distance < 3.0: return None, None

    # --- Rule-based labeling (prioritized) ---
    LABEL_MAP = {'right_lc': 0, 'left_lc': 1, 'brake': 2, 'straight': 3}
    BRAKE_DIST_THRESH = 3.0
    LC_LATERAL_THRESH, LC_FORWARD_THRESH = 2.5, 4.0
    STR_FORWARD_THRESH, STR_LATERAL_THRESH = 5.0, 2.0

    label = None
    if total_distance < BRAKE_DIST_THRESH:
        label = LABEL_MAP['brake']
    elif final_y > LC_FORWARD_THRESH:
        if final_x > LC_LATERAL_THRESH: label = LABEL_MAP['right_lc']
        elif final_x < -LC_LATERAL_THRESH: label = LABEL_MAP['left_lc']
    
    if label is None and final_y > STR_FORWARD_THRESH and abs(final_x) < STR_LATERAL_THRESH:
        label = LABEL_MAP['straight']
    
    if label is None: return None, None
    return label, traj_standard_local.reshape(-1)

# =========================== 主函数：构建数据集 =================================
def main():
    DATA_SOURCE_DIR = "outputs/results"
    DATASET_SAVE_PATH = "data/labeled_trajectory_dataset.pt"
    os.makedirs(os.path.dirname(DATASET_SAVE_PATH), exist_ok=True)

    search_pattern = os.path.join(DATA_SOURCE_DIR, "*_data_collection.pkl")
    pkl_files = glob.glob(search_pattern)
    print(f"Found {len(pkl_files)} data files, starting processing...")

    all_histories_global, all_futures_std, all_labels = [], [], []
    label_counts = {i: 0 for i in range(4)}
    
    for pkl_file in tqdm(pkl_files, desc="Processing files"):
        with open(pkl_file, 'rb') as f:
            data_packets = pickle.load(f)
            
        for packet in data_packets:
            history_global_st_ts = packet['history_trajectory']
            full_future_global_7d = packet['final_full_trajectory_global']
            st_ts = packet['attack_st_ts']
            
            for traj_info in packet['generated_trajectories_info']:
                plan_ts = traj_info['plan_timestamp']
                time_idx = plan_ts - st_ts
                if time_idx < 0 or time_idx >= full_future_global_7d.shape[0]:
                    continue
                
                # Use the physics-simulated global trajectory for labeling
                future_global_sim_3d = traj_info['future_trajectory_global_sim'] # [81, 3]
                
                # Downsample to 16 steps to match model output
                indices = np.round(np.linspace(0, 80, 16)).astype(int)
                future_global_16step = future_global_sim_3d[indices] # [16, 3]

                # Create a 7D global tensor for standardization
                future_global_7d = torch.zeros(16, 7)
                future_global_7d[:, :2] = future_global_16step[:, :2]
                future_global_7d[:, 6] = future_global_16step[:, 2]

                planning_origin_global_state = full_future_global_7d[time_idx]
                future_to_standardize = torch.cat([planning_origin_global_state.unsqueeze(0), future_global_7d], dim=0)
                future_standardized = global_to_standard_local(future_to_standardize)[1:]

                label, future_traj_flat = label_and_filter_trajectory(future_standardized)
                
                if label is not None:
                    all_histories_global.append(history_global_st_ts)
                    all_futures_std.append(future_traj_flat.unsqueeze(0))
                    all_labels.append(torch.tensor([[label]], dtype=torch.long))
                    label_counts[label] += 1
    
    if not all_histories_global:
        print("Processing complete, but no valid trajectories were extracted.")
        return

    # Use clear key names
    torch.save({
        'histories_global': torch.cat(all_histories_global, dim=0),
        'futures_std': torch.cat(all_futures_std, dim=0),
        'labels': torch.cat(all_labels, dim=0),
    }, DATASET_SAVE_PATH)
    
    print("\n" + "="*50)
    print(f"Dataset creation successful! Total samples: {len(all_histories_global)}")
    LABEL_NAMES = {0: 'Right LC', 1: 'Left LC', 2: 'Brake/Stop', 3: 'Straight'}
    for i in range(4):
        print(f"  - Label {i} ({LABEL_NAMES[i]}): {label_counts[i]} trajectories")
    print("="*50)

if __name__ == '__main__':
    main()