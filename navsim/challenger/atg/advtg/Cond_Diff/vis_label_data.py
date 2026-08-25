import torch
import matplotlib.pyplot as plt
import os
import numpy as np
from tqdm import tqdm

# def visualize_labeled_dataset(dataset_path, save_dir, samples_per_class=200):
#     if not os.path.exists(dataset_path):
#         raise FileNotFoundError(f"Dataset file not found: '{dataset_path}'")

#     os.makedirs(save_dir, exist_ok=True)
#     print(f"Loading dataset from: {dataset_path}")
    
#     data = torch.load(dataset_path)
#     histories_global = data['histories_global']
#     futures_std = data['futures_std']
#     labels = data['labels'].squeeze()

#     print(f"Dataset loaded. Total samples: {len(labels)}")
    
#     LABEL_MAP = {0: 'Right_LC', 1: 'Left_LC', 2: 'Brake_Stop', 3: 'Straight'}
#     COLORS = {0: 'green', 1: 'red', 2: 'purple', 3: 'blue'}
    
#     # 将历史和未来轨迹按标签分组
#     grouped_data = {label: [] for label in LABEL_MAP.keys()}
#     for i in range(len(labels)):
#         label_id = labels[i].item()
#         if label_id in grouped_data:
#             grouped_data[label_id].append({
#                 'history': histories_global[i],
#                 'future': futures_std[i]
#             })
    
#     for label_id, class_name in tqdm(LABEL_MAP.items(), desc="Generating plots per class"):
#         fig, ax = plt.subplots(figsize=(10, 10))
#         class_data = grouped_data[label_id]
        
#         if not class_data:
#             print(f"Class '{class_name}' has no samples, skipping plot.")
#             plt.close(fig)
#             continue
            
#         num_to_plot = min(len(class_data), samples_per_class)
#         indices_to_plot = np.random.choice(len(class_data), num_to_plot, replace=False)

#         for i in indices_to_plot:
#             sample = class_data[i]
            
#             # --- 绘制未来轨迹 ---
#             future_traj = sample['future'].reshape(16, 3)[:, :2].numpy()
#             ax.plot(future_traj[:, 0], future_traj[:, 1], 'o-', 
#                     color=COLORS[label_id], alpha=0.2, markersize=3, linewidth=1)

#             # *** 核心修正：添加历史轨迹绘制 ***
#             history_global = sample['history'].squeeze(0) # from [1,5,7] to [5,7]
#             if history_global.shape == (5, 7):
#                 # 将全局历史转换到以其最后一点为原点的标准局部坐标系
#                 origin_state = history_global[-1, :]
#                 origin_pos = origin_state[:2].numpy()
#                 origin_heading = origin_state[6].numpy()
                
#                 rot = np.pi/2 - origin_heading
#                 cos_r, sin_r = np.cos(rot), np.sin(rot)
                
#                 hist_pos_global = history_global[:, :2].numpy()
#                 hist_translated = hist_pos_global - origin_pos
#                 hist_local_x = hist_translated[:, 0] * cos_r - hist_translated[:, 1] * sin_r
#                 hist_local_y = hist_translated[:, 0] * sin_r + hist_translated[:, 1] * cos_r
#                 hist_local = np.stack([hist_local_x, hist_local_y], axis=1)
                
#                 ax.plot(hist_local[:, 0], hist_local[:, 1], 'o-', 
#                         color='gray', alpha=0.3, markersize=3, linewidth=1)

#         # 绘制一个统一的起点和图例
#         ax.plot(0, 0, 'ko', markersize=10, label='Start Point')
#         ax.plot([], [], 'o-', color='gray', alpha=0.5, label='History')
#         ax.plot([], [], 'o-', color=COLORS[label_id], label=f'{class_name} Trajectories')
#         ax.legend()
        
#         ax.axis('equal'); ax.grid(True)
#         ax.set_title(f"Label: {class_name} ({num_to_plot} samples)", fontsize=16)
#         ax.set_xlabel("Standardized Local X (m)", fontsize=12)
#         ax.set_ylabel("Standardized Local Y (m)", fontsize=12)
#         ax.set_xlim(-30, 30); ax.set_ylim(-30, 50)
        
#         save_path = os.path.join(save_dir, f"class_{label_id}_{class_name}.png")
#         plt.savefig(save_path, dpi=150, bbox_inches='tight')
#         plt.close(fig)
        
#     print(f"\nVisualization complete! Images saved to '{save_dir}'.")


def visualize_labeled_dataset(dataset_path, save_dir, samples_per_class=200):
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Dataset file not found: '{dataset_path}'")

    os.makedirs(save_dir, exist_ok=True)
    print(f"Loading dataset from: {dataset_path}")
    
    data = torch.load(dataset_path)
    histories_global = data['histories_global']
    futures_std = data['futures_std']
    labels = data['labels'].squeeze()

    print(f"Dataset loaded. Total samples: {len(labels)}")
    
    LABEL_MAP = {0: 'Right_LC', 1: 'Left_LC', 2: 'Brake_Stop', 3: 'Straight'}
    COLORS = {0: 'green', 1: 'red', 2: 'purple', 3: 'blue'}
    
    grouped_data = {label: [] for label in LABEL_MAP.keys()}
    for i in range(len(labels)):
        label_id = labels[i].item()
        if label_id in grouped_data:
            grouped_data[label_id].append({
                'history': histories_global[i],
                'future': futures_std[i]
            })
    
    for label_id, class_name in tqdm(LABEL_MAP.items(), desc="Generating plots per class"):
        fig, ax = plt.subplots(figsize=(10, 10))
        class_data = grouped_data[label_id]
        
        if not class_data:
            plt.close(fig)
            continue
            
        num_to_plot = min(len(class_data), samples_per_class)
        indices_to_plot = np.random.choice(len(class_data), num_to_plot, replace=False)

        for i in indices_to_plot:
            sample = class_data[i]
            
            # --- 绘制未来轨迹 ---
            future_traj = sample['future'].reshape(16, 3)[:, :2].numpy()
            ax.plot(future_traj[:, 0], future_traj[:, 1], 'o-', 
                    color=COLORS[label_id], alpha=0.2, markersize=3, linewidth=1)

            # --- 鲁棒的历史轨迹绘制 (核心修正) ---
            history_global = sample['history'].squeeze(0)
            if history_global.shape == (5, 7):
                origin_pos = history_global[-1, :2].numpy()
                
                # *** 使用最后两点确定方向，而不是依赖heading数值 ***
                # 这能抵抗heading的异常值
                p_last = history_global[-1, :2].numpy()
                p_prev = history_global[-2, :2].numpy()
                direction_vec = p_last - p_prev
                
                # 如果车辆静止，则使用heading作为备用方案
                if np.linalg.norm(direction_vec) < 0.1:
                    heading = history_global[-1, 6].numpy()
                    direction_vec = np.array([np.cos(heading), np.sin(heading)])

                # 计算从该方向旋转到+Y轴(0,1)所需的角度
                current_angle = np.arctan2(direction_vec[1], direction_vec[0])
                target_angle = np.pi / 2
                rot = target_angle - current_angle
                
                cos_r, sin_r = np.cos(rot), np.sin(rot)
                
                hist_pos_global = history_global[:, :2].numpy()
                hist_translated = hist_pos_global - origin_pos
                hist_local_x = hist_translated[:, 0] * cos_r - hist_translated[:, 1] * sin_r
                hist_local_y = hist_translated[:, 0] * sin_r + hist_translated[:, 1] * cos_r
                hist_local = np.stack([hist_local_x, hist_local_y], axis=1)
                
                ax.plot(hist_local[:, 0], hist_local[:, 1], 'o-', 
                        color='gray', alpha=0.3, markersize=3, linewidth=1)

        # 统一图例
        ax.plot(0, 0, 'ko', markersize=10, label='Start Point')
        ax.plot([], [], 'o-', color='gray', alpha=0.5, label='History')
        ax.plot([], [], 'o-', color=COLORS[label_id], label=f'{class_name} Trajectories')
        ax.legend(fontsize=12)
        
        ax.axis('equal'); ax.grid(True)
        ax.set_title(f"Label: {class_name} ({num_to_plot} samples)", fontsize=16)
        ax.set_xlabel("Standardized Local X (m)", fontsize=12)
        ax.set_ylabel("Standardized Local Y (m)", fontsize=12)
        ax.set_xlim(-40, 40); ax.set_ylim(-30, 50) # 调整Y轴范围以更好地显示历史
        
        save_path = os.path.join(save_dir, f"class_{label_id}_{class_name}.png")
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        
    print(f"\nVisualization complete! Images saved to '{save_dir}'.")


if __name__ == '__main__':
    DATASET_FILE = "data/labeled_trajectory_dataset.pt"
    SAVE_DIRECTORY = "data/dataset_visualizations"
    SAMPLES_TO_PLOT_PER_CLASS = 200
    
    visualize_labeled_dataset(DATASET_FILE, SAVE_DIRECTORY, SAMPLES_TO_PLOT_PER_CLASS)