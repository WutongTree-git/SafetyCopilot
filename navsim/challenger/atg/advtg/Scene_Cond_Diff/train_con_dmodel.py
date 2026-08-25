import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm  # 使用 tqdm 库来显示漂亮的进度条
import os
import pickle
import numpy as np
import matplotlib.pyplot as plt
import argparse
from con_dmodel import AdvKinematicDiffusionModel 
from sklearn.model_selection import train_test_split
# from your_dataset_file import LabeledNuScenesDataset

def global_to_standard_local(global_traj_7d: torch.Tensor):
    """
    Converts a global trajectory (in 7D format) to a standardized local frame.
    The local frame is defined by the first point of the trajectory.
    The output trajectory starts at (0,0) and faces the +Y axis.
    """
    # ... (函数内容保持不变) ...
    origin_state = global_traj_7d[0, :]
    origin_pos = origin_state[:2]
    origin_heading = origin_state[6]

    rot = torch.tensor(np.pi/2) - origin_heading
    cos_r, sin_r = torch.cos(rot), torch.sin(rot)
    
    pos_translated = global_traj_7d[:, :2] - origin_pos
    local_x = pos_translated[:, 0] * cos_r - pos_translated[:, 1] * sin_r
    local_y = pos_translated[:, 0] * sin_r + pos_translated[:, 1] * cos_r
    
    local_heading = global_traj_7d[:, 6] + rot
    local_heading = torch.atan2(torch.sin(local_heading), torch.cos(local_heading))

    return torch.stack([local_x, local_y, local_heading], dim=1)

# =========================== 1. 辅助函数 ======================================#
def check_collisions_and_offroad(generated_traj, scene_context):
    """
    一个伪函数，代表了你检查碰撞和越界的复杂逻辑。
    它应该返回一个布尔张量，表示每条轨迹是否安全。
    """
    # 在实际应用中，你需要在这里集成你的碰撞和地图检测逻辑
    batch_size = generated_traj.shape[0]
    # 假设所有轨迹都是安全的作为示例
    is_safe = torch.ones(batch_size, dtype=torch.bool, device=generated_traj.device)
    return is_safe

# =========================== 2. 计算 ADE 和 FDE =================================
def calculate_ade_fde(pred_traj_xy, gt_traj_xy):
    """
    计算 ADE 和 FDE。
    输入已经是只包含 xy 坐标的 [B, H, 2] 张量。
    """
    error = torch.sqrt(((pred_traj_xy - gt_traj_xy) ** 2).sum(dim=2)) # Shape: [B, H]
    ade = error.mean(dim=-1)
    fde = error[:, -1]
    return ade, fde

# =========================== 3. 新的混合损失函数 =================================
def hybrid_diffusion_loss_v2(predicted_noise, gt_noise, noisy_actions, history_global, scheduler, t):
    """
    【最终版】混合损失函数，具备以下特点：
    1. 主要在噪声空间进行监督，保证稳定性。
    2. 在物理空间施加【低权重】的辅助损失，用于引导姿态和方向。
    3. 对物理空间的辅助损失进行【时间步加权】，更关注远期预测。
    """
    # 1. 核心损失：在噪声空间的MSE (黄金标准)
    loss_noise_mse = F.mse_loss(predicted_noise, gt_noise)

    # --- 准备计算物理空间的辅助损失 ---
    with torch.no_grad(): # (重要！) 辅助损失的计算不应影响梯度，只用于加权
        # 从真实的噪声，反推出真实的 "干净" 动作 x_0
        alphas_cumprod = scheduler.alphas_cumprod.to(gt_noise.device)
        sqrt_alpha_prod_t = (alphas_cumprod[t] ** 0.5).flatten().view(-1, 1)
        sqrt_one_minus_alpha_prod_t = ((1 - alphas_cumprod[t]) ** 0.5).flatten().view(-1, 1)
        gt_actions_x0 = (noisy_actions - sqrt_one_minus_alpha_prod_t * gt_noise) / sqrt_alpha_prod_t
        
        # 解码为物理轨迹
        from con_dmodel import VerletStandardizer
        standardizer = VerletStandardizer()
        gt_traj_std = standardizer.untransform_features(history_global, gt_actions_x0)
        gt_traj_3d = gt_traj_std.reshape(-1, 16, 3)

    # (为了计算物理损失，我们仍然需要解码预测的动作，但这部分在混合损失中是必要的)
    pred_actions_x0 = (noisy_actions - sqrt_one_minus_alpha_prod_t * predicted_noise) / sqrt_alpha_prod_t
    pred_traj_std = standardizer.untransform_features(history_global, pred_actions_x0)
    pred_traj_3d = pred_traj_std.reshape(-1, 16, 3)
    
    # --- 计算带时间权重的物理损失 ---
    # a. 创建一个从0.5线性增加到1.5的权重向量
    H = 16 # 轨迹长度
    time_weights = torch.linspace(0.5, 1.5, H, device=predicted_noise.device)

    # b. 航向角损失 (Heading Loss)
    pred_headings = pred_traj_3d[..., 2]
    gt_headings = gt_traj_3d[..., 2]
    heading_diff = pred_headings - gt_headings
    error_heading_per_step = torch.atan2(torch.sin(heading_diff), torch.cos(heading_diff))**2
    # 施加时间权重
    loss_heading_phys = (error_heading_per_step * time_weights).mean()

    # c. 方向损失 (Direction Loss) - 这个比较复杂，可以先只对航向角加权
    # 为了保持简单和稳定，我们暂时不对方向损失加权

    # d. 最终位置损失 (FDE Loss) - 这是时间加权的最直接体现
    loss_fde_phys = F.mse_loss(pred_traj_3d[:, -1, :2], gt_traj_3d[:, -1, :2])

    # --- 组合所有损失 ---
    # (*** 关键修正 ***) 大幅降低物理损失的权重
    total_loss = (loss_noise_mse * 1.0 +           # 主要驱动力
                  loss_heading_phys * 0.0005 +       # 姿态引导 (权重非常小)
                  loss_fde_phys * 0.0001)           # 终点引导 (权重较小)
    
    return total_loss

def visualize_trajectories(history_global, gt_future_std, pred_future_std, label, epoch, save_dir):
    """【最终正确版】可视化函数，接收并绘制【标准化】轨迹。"""
    num_to_vis = min(4, history_global.shape[0])
    fig, axes = plt.subplots(1, num_to_vis, figsize=(5 * num_to_vis, 5)) # 调整画布大小
    if num_to_vis == 1: axes = [axes]
    
    LABEL_NAMES = {
        0: 'Lane Following',
        1: 'Cut In',
        2: 'Sudden Brake'
    }
    
    for i in range(num_to_vis):
        ax = axes[i]
        
        # 1. 使用权威函数变换【历史】轨迹
        hist_for_transform = history_global[i].squeeze(0).cpu()
        origin_state = hist_for_transform[-1, :].unsqueeze(0)
        past_states = hist_for_transform[:-1, :]
        # 确保 history 至少有最后两帧用于变换
        if hist_for_transform.shape[0] > 1:
            hist_reordered = torch.cat([origin_state, past_states], dim=0)
            history_std_local = global_to_standard_local(hist_reordered)
            hist_xy = history_std_local[:, :2].numpy()
            # 绘制变换后的历史轨迹 (原点现在是第一个点)
            ax.plot(hist_xy[1:, 0], hist_xy[1:, 1], 'o-', color='gray', alpha=0.7, markersize=4, label='History')
        
        # 绘制起点
        ax.plot(0, 0, 'ko', markersize=8, label='Start Point')
        
        # 2. 【直接绘制】未来轨迹
        gt_traj_xy = gt_future_std[i].reshape(16, 3)[:, :2].cpu().numpy()
        pred_traj_xy = pred_future_std[i].reshape(16, 3)[:, :2].cpu().numpy()
        
        ax.plot(gt_traj_xy[:, 0], gt_traj_xy[:, 1], 'bo--', markersize=5, label='Ground Truth')
        ax.plot(pred_traj_xy[:, 0], pred_traj_xy[:, 1], 'ro-', markersize=5, label='Prediction')
        
        # # 3. 修正箭头绘制
        # pred_traj_3d = pred_future_std[i].reshape(16, 3).cpu().numpy()
        # last_pred_point = pred_traj_3d[-1]
        # final_angle_in_std_frame = np.pi/2 + last_pred_point[2]
        # dx = np.cos(final_angle_in_std_frame) * 2.0
        # dy = np.sin(final_angle_in_std_frame) * 2.0
        # ax.arrow(last_pred_point[0], last_pred_point[1], dx, dy, head_width=1.0, head_length=1.5, fc='r', ec='r', zorder=10)
        
        ax.set_title(f"Label: {LABEL_NAMES.get(label[i].item(), 'Unknown')}")
        ax.set_xlabel("Local X (m)"); ax.set_ylabel("Local Y (m)")
        ax.axis('equal'); ax.grid(True)
        ax.set_xlim(-20, 20); ax.set_ylim(-15, 45) # 调整Y轴范围以显示历史

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=4, bbox_to_anchor=(0.5, 1.05)) # 调整图例位置
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    
    save_path = os.path.join(save_dir, f"epoch_{epoch+1}_qualitative_validation.png")
    fig.savefig(save_path)
    plt.close(fig)


# # =========================== 2. 可视化函数 (最终版) ===============================
# def visualize_trajectories(history_global, gt_future_std, pred_future_std, label, epoch, save_dir):
#     """
#     在标准的局部坐标系中可视化轨迹，并包含历史轨迹。
#     """
#     gt_traj_3d = gt_future_std.reshape(-1, 16, 3)
#     pred_traj_3d = pred_future_std.reshape(-1, 16, 3)
#     gt_traj = gt_traj_3d[:, :, :2].cpu().numpy()
#     pred_traj = pred_traj_3d[:, :, :2].cpu().numpy()
    
#     num_to_vis = min(4, gt_traj.shape[0])
#     fig, axes = plt.subplots(1, num_to_vis, figsize=(num_to_vis * 6, 6))
#     if num_to_vis == 1: axes = [axes]
    

#     # (*** 核心修正 ***) 使用与 data_prep.py 完全一致的标签名称映射
#     LABEL_NAMES = {
#         0: 'Lane Following', # 对应 'lane_following'
#         1: 'Cut In',         # 对应 'cut_in'
#         2: 'Sudden Brake'    # 对应 'sudden_brake'
#     }
    
#     for i in range(num_to_vis):
#         ax = axes[i]
        
#         # *** 核心修正：添加历史轨迹绘制 ***
#         history = history_global[i].squeeze(0)
#         if history.shape == (5, 7):
#             origin_pos = history[-1, :2].cpu().numpy()
#             p_prev = history[-2, :2].cpu().numpy()
#             direction_vec = origin_pos - p_prev
#             current_angle = np.arctan2(direction_vec[1], direction_vec[0])
#             rot = np.pi/2 - current_angle
#             cos_r, sin_r = np.cos(rot), np.sin(rot)
            
#             hist_pos_global = history[:, :2].cpu().numpy()
#             hist_translated = hist_pos_global - origin_pos
#             hist_local_x = hist_translated[:, 0] * cos_r - hist_translated[:, 1] * sin_r
#             hist_local_y = hist_translated[:, 0] * sin_r + hist_translated[:, 1] * cos_r
            
#             ax.plot(hist_local_x, hist_local_y, 'o-', color='gray', alpha=0.7, markersize=4, linewidth=1.5, label='History')

#         ax.plot(0, 0, 'ko', markersize=8, label='Start Point')
        
#         # 绘制未来轨迹
#         ax.plot(gt_traj[i, :, 0], gt_traj[i, :, 1], 'bo--', markersize=5, label='Ground Truth')
#         ax.plot(pred_traj[i, :, 0], pred_traj[i, :, 1], 'ro-', markersize=5, label='Prediction')
        
#         # 绘制箭头
#         last_pred_point_3d = pred_traj_3d[i, -1, :].cpu().numpy()
#         angle = last_pred_point_3d[2]
#         math_angle = angle + np.pi/2
#         dx = np.cos(math_angle) * 2.0
#         dy = np.sin(math_angle) * 2.0
#         ax.arrow(last_pred_point_3d[0], last_pred_point_3d[1], dx, dy, head_width=1.0, head_length=1.5, fc='r', ec='r', zorder=10)

#         ax.set_title(f"Label: {LABEL_NAMES.get(label[i].item(), 'Unknown')}")
#         ax.set_xlabel("Local X (m)"); ax.set_ylabel("Local Y (m)")
#         ax.axis('equal'); ax.grid(True)
#         ax.set_xlim(-20, 20); ax.set_ylim(-20, 45) # 调整Y轴范围以显示历史

#     handles, labels = axes[0].get_legend_handles_labels()
#     by_label = dict(zip(labels, handles))
#     fig.legend(by_label.values(), by_label.keys(), loc='upper center', ncol=4, bbox_to_anchor=(0.5, 1.02))
#     plt.tight_layout(rect=[0, 0, 1, 0.95])
    
#     save_path = os.path.join(save_dir, f"epoch_{epoch+1}_qualitative_validation.png")
#     fig.savefig(save_path)
#     plt.close(fig)

###########################################语义-场景条件扩散模型训练脚本#########################################
# def train_conditional_diffusion_model():
#     # --- 配置参数 (保持不变) ---
#     BATCH_SIZE = 128
#     LEARNING_RATE = 1e-4
#     NUM_EPOCHS = 200
#     NUM_SEMANTIC_CLASSES = 3
#     PRETRAINED_CKPT_PATH = "ckpts/checkpoints/ig360_adv.ckpt"
#     DATASET_PATH = "data/context_aware_trajectory_dataset.pt" # <--- 使用新数据集
#     VALIDATE_INTERVAL = 10
#     SAVE_DIR = "ckpts/cond_ckpts"
#     os.makedirs(SAVE_DIR, exist_ok=True)
#     VIS_DIR = os.path.join(SAVE_DIR, "visualizations")
#     os.makedirs(VIS_DIR, exist_ok=True)
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#     # --- 实例化模型和优化器 ---
#     model = AdvKinematicDiffusionModel(
#         use_semantic_embedding=True,
#         num_semantic_classes=NUM_SEMANTIC_CLASSES,
#         use_dynamic_conditions=True, # <--- 开启场景条件
#         condition_vector_dim=6     # <--- 指定场景向量维度
#     ).to(device)

#     # (加载权重部分保持不变)
#     if PRETRAINED_CKPT_PATH and os.path.exists(PRETRAINED_CKPT_PATH):
#         print(f"Loading pretrained weights from {PRETRAINED_CKPT_PATH}")
#         model.load_state_dict(torch.load(PRETRAINED_CKPT_PATH), strict=False)

#     optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

#     # --- 准备数据 ---
#     if not os.path.exists(DATASET_PATH):
#         raise FileNotFoundError(f"Dataset not found at {DATASET_PATH}.")
        
#     dataset_dict = torch.load(DATASET_PATH)
    
#     # *** 核心修正：创建Verlet动作作为训练目标 ***
#     # 模型将学习预测这些动作，而不是直接的坐标
#     verlet_actions_gt = model.standardizer.transform_features(
#         dataset_dict['histories_global'], dataset_dict['futures_std'] 
#     )
    
#     full_dataset = TensorDataset(
#         dataset_dict['histories_global'],
#         dataset_dict['futures_std'],      # <--- 验证用
#         verlet_actions_gt,                # <--- 训练目标
#         dataset_dict['semantic_labels'],  # <--- 条件1
#         dataset_dict['dynamic_conditions']# <--- 条件2
#     )
    
#     # (数据集划分部分保持不变)
#     indices = list(range(len(full_dataset)))
#     train_indices, val_indices = train_test_split(indices, test_size=0.1, random_state=42, stratify=dataset_dict['semantic_labels'].numpy())
#     train_dataset = torch.utils.data.Subset(full_dataset, train_indices)
#     val_dataset = torch.utils.data.Subset(full_dataset, val_indices)
    
#     train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)
#     val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
#     print(f"Dataset: {len(train_dataset)} train, {len(val_dataset)} val samples.")

#     # --- 训练与验证循环 ---
#     best_val_ade = float('inf')
#     train_losses_history, val_ade_history = [], []
    
#     print("Starting training...")
#     for epoch in range(NUM_EPOCHS):
#         model.train()
#         epoch_train_loss = 0.0
#         progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{NUM_EPOCHS}", leave=False)
#         # *** 核心修正：使用正确的训练目标 ***
#         for history, _, future_actions_gt, sem_label, dyn_cond in progress_bar:
#             history, future_actions_gt, sem_label, dyn_cond = \
#                 history.to(device), future_actions_gt.to(device), sem_label.to(device), dyn_cond.to(device)
            
#             optimizer.zero_grad()
#             state_features = model.encode_scene_features(history)
            
#             # 噪声的目标是Verlet动作
#             noise = torch.randn_like(future_actions_gt)
#             t = torch.randint(0, model.T, (future_actions_gt.shape[0],), device=device).long()
            
#             noisy_actions = model.scheduler.add_noise(future_actions_gt, noise, t)
#             predicted_noise = model.denoise(noisy_actions, t, state_features, 
#                                             semantic_condition=sem_label, 
#                                             dynamic_conditions=dyn_cond)
            
#             loss = F.mse_loss(predicted_noise, noise)
#             loss.backward()
#             torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
#             optimizer.step()
            
#             epoch_train_loss += loss.item()
#             progress_bar.set_postfix(loss=f"{loss.item():.4f}")

#         train_losses_history.append(epoch_train_loss / len(train_loader))

#         # --- 验证 ---
#         if (epoch + 1) % VALIDATE_INTERVAL == 0:
#             model.eval()
#             total_val_ade, total_val_fde = 0, 0
#             is_first_batch = True
#             with torch.no_grad():
#                 # *** 核心修正：使用正确的验证逻辑 ***
#                 for history, future_gt_local, _, sem_label, dyn_cond in tqdm(val_loader, desc="Validation"):
#                     history, future_gt_local, sem_label, dyn_cond = \
#                         history.to(device), future_gt_local.to(device), sem_label.to(device), dyn_cond.to(device)
                    
#                     state_features = model.encode_scene_features(history)
                    
#                     # a. 模型生成的是【Verlet动作】
#                     generated_actions = model.generate_trajectory(state_features, sem_label, dyn_cond)
                    
#                     # b. 将预测的【动作】逆变换回【物理轨迹】
#                     generated_future_local = model.standardizer.untransform_features(history, generated_actions)
                    
#                     # c. 在物理轨迹上计算指标和可视化
#                     pred_traj_3d = generated_future_local.reshape(-1, 16, 3)
#                     gt_traj_3d = future_gt_local.reshape(-1, 16, 3)
                    
#                     ade, fde = calculate_ade_fde(pred_traj_3d[:, :, :2], gt_traj_3d[:, :, :2])
#                     total_val_ade += ade.sum().item()
#                     total_val_fde += fde.sum().item()

#                     # *** 核心修正：可视化时，标签是 sem_label ***
#                     if is_first_batch:
#                         visualize_trajectories(history, future_gt_local, generated_future_local, sem_label, epoch, VIS_DIR)
#                         is_first_batch = False
            
#             avg_ade = total_val_ade / len(val_dataset)
#             val_ade_history.append(avg_ade)
#             print(f"\nEpoch {epoch+1} Val ADE: {avg_ade:.4f}, FDE: {(total_val_fde / len(val_dataset)):.4f}")
#             if avg_ade < best_val_ade:
#                 best_val_ade = avg_ade
#                 torch.save(model.state_dict(), os.path.join(SAVE_DIR, "best_model_by_ade.ckpt"))
#                 print(f"New best model saved with ADE: {best_val_ade:.4f}")
#         torch.save(model.state_dict(), os.path.join(SAVE_DIR, "latest_model.ckpt"))

#     print("Training finished!")
    
#     # --- 绘制并保存损失曲线 (保持不变) ---
#     plt.figure(figsize=(12, 5))
#     ax1 = plt.subplot(1, 2, 1)
#     ax1.plot(train_losses_history, label='Training Loss')
#     ax1.set_xlabel('Epoch'); ax1.set_ylabel('MSE Loss'); ax1.set_title('Training Loss Curve')
#     ax1.legend(); ax1.grid(True)
    
#     ax2 = plt.subplot(1, 2, 2)
#     val_epochs = range(VALIDATE_INTERVAL, NUM_EPOCHS + 1, VALIDATE_INTERVAL)
#     ax2.plot(list(val_epochs), val_ade_history, 'r-', label='Validation ADE')
#     ax2.set_xlabel('Epoch'); ax2.set_ylabel('ADE (m)'); ax2.set_title('Validation ADE Curve')
#     ax2.legend(); ax2.grid(True)
    
#     plt.tight_layout()
#     loss_curve_path = os.path.join(SAVE_DIR, "loss_curves.png")
#     plt.savefig(loss_curve_path)
#     print(f"Loss curves saved to {loss_curve_path}")


# if __name__ == '__main__':
#     train_conditional_diffusion_model()       



def train_conditional_diffusion_model(args): # <--- 2. 函数接收 args 参数
    # --- 配置参数 (保持不变) ---
    BATCH_SIZE = 128
    LEARNING_RATE = 1e-4
    NUM_EPOCHS = 1000
    NUM_SEMANTIC_CLASSES = 3
    PRETRAINED_CKPT_PATH = "ckpts/checkpoints/ig360_adv.ckpt"
    DATASET_PATH = "data/context_aware_trajectory_dataset.pt" # <--- 使用新数据集
    VALIDATE_INTERVAL = 5
    
    # 3. (*** 核心修改 ***) 使用 args 来配置输出目录和模型类型
    SAVE_DIR = args.save_dir 
    USE_SEMANTIC = args.use_semantic
    USE_CONTEXT = args.use_context
    # ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

    os.makedirs(SAVE_DIR, exist_ok=True)
    VIS_DIR = os.path.join(SAVE_DIR, "visualizations")
    os.makedirs(VIS_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("\n" + "="*50)
    print(f"Starting Experiment: {os.path.basename(SAVE_DIR)}")
    print(f"Semantic Conditioning: {USE_SEMANTIC}, Context Conditioning: {USE_CONTEXT}")
    print("="*50 + "\n")

    # --- 实例化模型和优化器 ---
    model = AdvKinematicDiffusionModel(
        use_semantic_embedding=USE_SEMANTIC, # <--- 从 args 控制
        num_semantic_classes=NUM_SEMANTIC_CLASSES,
        use_dynamic_conditions=USE_CONTEXT, # <--- 从 args 控制
        condition_vector_dim=6
    ).to(device)

    # (加载权重部分保持不变)
    if PRETRAINED_CKPT_PATH and os.path.exists(PRETRAINED_CKPT_PATH):
        print(f"Loading pretrained weights from {PRETRAINED_CKPT_PATH}")
        model.load_state_dict(torch.load(PRETRAINED_CKPT_PATH), strict=False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

    # --- 准备数据 ---
    if not os.path.exists(DATASET_PATH):
        raise FileNotFoundError(f"Dataset not found at {DATASET_PATH}.")
        
    dataset_dict = torch.load(DATASET_PATH)
    
    # *** 核心修正：创建Verlet动作作为训练目标 ***
    # 模型将学习预测这些动作，而不是直接的坐标
    verlet_actions_gt = model.standardizer.transform_features(
        dataset_dict['histories_global'], dataset_dict['futures_std'] 
    )
    
    full_dataset = TensorDataset(
        dataset_dict['histories_global'],
        dataset_dict['futures_std'],      # <--- 验证用
        verlet_actions_gt,                # <--- 训练目标
        dataset_dict['semantic_labels'],  # <--- 条件1
        dataset_dict['dynamic_conditions']# <--- 条件2
    )
    
    # (数据集划分部分保持不变)
    indices = list(range(len(full_dataset)))
    train_indices, val_indices = train_test_split(indices, test_size=0.1, random_state=42, stratify=dataset_dict['semantic_labels'].numpy())
    # ==========================================================
    # (*** 核心修正：保存验证集的索引 ***)
    # 我们将验证集索引保存到与模型相同的目录，方便管理
    val_indices_path = os.path.join(args.save_dir, "validation_indices.pkl")
    with open(val_indices_path, 'wb') as f:
        pickle.dump(val_indices, f)
    print(f"Validation set indices saved to: {val_indices_path}")
    # ==========================================================
    train_dataset = torch.utils.data.Subset(full_dataset, train_indices)
    val_dataset = torch.utils.data.Subset(full_dataset, val_indices)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    print(f"Dataset: {len(train_dataset)} train, {len(val_dataset)} val samples.")

    # --- 训练与验证循环 ---
    best_val_ade = float('inf')
    train_losses_history, val_ade_history = [], []
    
    print("Starting training...")
    # for epoch in range(NUM_EPOCHS):
    #     model.train()
    #     epoch_train_loss = 0.0
    #     progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{NUM_EPOCHS}", leave=False)
    #     # *** 核心修正：使用正确的训练目标 ***
    #     for history, _, future_actions_gt, sem_label, dyn_cond in progress_bar:
    #         history, future_actions_gt, sem_label, dyn_cond = \
    #             history.to(device), future_actions_gt.to(device), sem_label.to(device), dyn_cond.to(device)
            
    #         optimizer.zero_grad()
    #         state_features = model.encode_scene_features(history)
            
    #         # 噪声的目标是Verlet动作
    #         noise = torch.randn_like(future_actions_gt)
    #         t = torch.randint(0, model.T, (future_actions_gt.shape[0],), device=device).long()
            
    #         noisy_actions = model.scheduler.add_noise(future_actions_gt, noise, t)

    #         # 4. (*** 核心修改 ***) 根据开关传递条件
    #         predicted_noise = model.denoise(noisy_actions, t, state_features, 
    #                                         semantic_condition=(sem_label if USE_SEMANTIC else None), 
    #                                         dynamic_conditions=(dyn_cond if USE_CONTEXT else None))
    #         # ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
            
    #         loss = F.mse_loss(predicted_noise, noise)
    #         loss.backward()
    #         torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    #         optimizer.step()
            
    #         epoch_train_loss += loss.item()
    #         progress_bar.set_postfix(loss=f"{loss.item():.4f}")

    for epoch in range(NUM_EPOCHS):
        model.train()
        epoch_train_loss = 0.0
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{NUM_EPOCHS}", leave=False)
        # *** 核心修正：使用正确的训练目标 ***
        for history, _, future_actions_gt, sem_label, dyn_cond in progress_bar:
            history, future_actions_gt, sem_label, dyn_cond = \
                history.to(device), future_actions_gt.to(device), sem_label.to(device), dyn_cond.to(device)
            
            optimizer.zero_grad()
            state_features = model.encode_scene_features(history)
            
            # 噪声的目标是Verlet动作
            noise = torch.randn_like(future_actions_gt)
            t = torch.randint(0, model.T, (future_actions_gt.shape[0],), device=device).long()
            
            noisy_actions = model.scheduler.add_noise(future_actions_gt, noise, t)

            # 4. (*** 核心修改 ***) 根据开关传递条件
            predicted_noise = model.denoise(noisy_actions, t, state_features, 
                                            semantic_condition=(sem_label if USE_SEMANTIC else None), 
                                            dynamic_conditions=(dyn_cond if USE_CONTEXT else None))
            # ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
            
            # ==========================================================
            # (*** 核心修正：使用混合损失函数 ***)
            loss = hybrid_diffusion_loss_v2(
                predicted_noise, noise, noisy_actions, history, model.scheduler, t
            )
            # ==========================================================

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
            epoch_train_loss += loss.item()
            progress_bar.set_postfix(loss=f"{loss.item():.4f}")

        train_losses_history.append(epoch_train_loss / len(train_loader))

        # --- 验证 ---
        if (epoch + 1) % VALIDATE_INTERVAL == 0:
            model.eval()
            total_val_ade, total_val_fde = 0, 0
            is_first_batch = True
            with torch.no_grad():
                # *** 核心修正：使用正确的验证逻辑 ***
                for history, future_gt_local, _, sem_label, dyn_cond in tqdm(val_loader, desc="Validation"):
                    history, future_gt_local, sem_label, dyn_cond = \
                        history.to(device), future_gt_local.to(device), sem_label.to(device), dyn_cond.to(device)
                    
                    state_features = model.encode_scene_features(history)
                    
                    # 5. (*** 核心修改 ***) 根据开关传递条件
                    generated_actions = model.generate_trajectory(state_features, 
                                                                  (sem_label if USE_SEMANTIC else None), 
                                                                  (dyn_cond if USE_CONTEXT else None))
                    # ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
                    
                    # b. 将预测的【动作】逆变换回【物理轨迹】
                    generated_future_local = model.standardizer.untransform_features(history, generated_actions)
                    
                    # c. 在物理轨迹上计算指标和可视化
                    pred_traj_3d = generated_future_local.reshape(-1, 16, 3)
                    gt_traj_3d = future_gt_local.reshape(-1, 16, 3)
                    
                    ade, fde = calculate_ade_fde(pred_traj_3d[:, :, :2], gt_traj_3d[:, :, :2])
                    total_val_ade += ade.sum().item()
                    total_val_fde += fde.sum().item()

                    # *** 核心修正：可视化时，标签是 sem_label ***
                    if is_first_batch:
                        visualize_trajectories(history, future_gt_local, generated_future_local, sem_label, epoch, VIS_DIR)
                        is_first_batch = False
            
            avg_ade = total_val_ade / len(val_dataset)
            val_ade_history.append(avg_ade)
            print(f"\nEpoch {epoch+1} Val ADE: {avg_ade:.4f}, FDE: {(total_val_fde / len(val_dataset)):.4f}")
            if avg_ade < best_val_ade:
                best_val_ade = avg_ade
                torch.save(model.state_dict(), os.path.join(SAVE_DIR, "best_model_by_ade.ckpt"))
                print(f"New best model saved with ADE: {best_val_ade:.4f}")
        torch.save(model.state_dict(), os.path.join(SAVE_DIR, "latest_model.ckpt"))

    print("Training finished!")

    # 6. (*** 核心修改 ***) 将验证历史保存到文件，以便后续绘图
    results_dict = {
        'train_losses': train_losses_history,
        'val_ade': val_ade_history,
        'val_epochs': list(range(VALIDATE_INTERVAL, NUM_EPOCHS + 1, VALIDATE_INTERVAL))
    }
    results_path = os.path.join(SAVE_DIR, "training_results.pt")
    torch.save(results_dict, results_path)
    print(f"Training results saved to {results_path}")
    # ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
    
    # --- 绘制并保存损失曲线 (保持不变) ---
    plt.figure(figsize=(12, 5))
    ax1 = plt.subplot(1, 2, 1)
    ax1.plot(train_losses_history, label='Training Loss')
    ax1.set_xlabel('Epoch'); ax1.set_ylabel('MSE Loss'); ax1.set_title('Training Loss Curve')
    ax1.legend(); ax1.grid(True)
    
    ax2 = plt.subplot(1, 2, 2)
    val_epochs = range(VALIDATE_INTERVAL, NUM_EPOCHS + 1, VALIDATE_INTERVAL)
    ax2.plot(list(val_epochs), val_ade_history, 'r-', label='Validation ADE')
    ax2.set_xlabel('Epoch'); ax2.set_ylabel('ADE (m)'); ax2.set_title('Validation ADE Curve')
    ax2.legend(); ax2.grid(True)
    
    plt.tight_layout()
    loss_curve_path = os.path.join(SAVE_DIR, "loss_curves.png")
    plt.savefig(loss_curve_path)
    print(f"Loss curves saved to {loss_curve_path}")


if __name__ == '__main__':
    # 7. (*** 核心修改 ***) 添加命令行解析器
    parser = argparse.ArgumentParser(description="Train a conditional diffusion model for trajectory generation.")
    parser.add_argument('--save_dir', type=str, required=True, help="Directory to save checkpoints and results.")
    parser.add_argument('--use_semantic', action='store_true', help="Enable semantic label conditioning.")
    parser.add_argument('--use_context', action='store_true', help="Enable dynamic context conditioning.")
    
    args = parser.parse_args()
    
    train_conditional_diffusion_model(args)