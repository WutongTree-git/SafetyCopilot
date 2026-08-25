import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm  # 使用 tqdm 库来显示漂亮的进度条
import os
import numpy as np
import matplotlib.pyplot as plt
from con_dmodel import AdvKinematicDiffusionModel 
from sklearn.model_selection import train_test_split
# from your_dataset_file import LabeledNuScenesDataset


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


# def visualize_trajectories(history_global, gt_unstd_3d, pred_unstd_3d, label, epoch, save_dir):
#     """
#     可视化函数，接收全局历史和【物理世界】的未来轨迹。
#     """
#     gt_traj = gt_unstd_3d[:, :, :2].cpu().numpy()
#     pred_traj = pred_unstd_3d[:, :, :2].cpu().numpy()
    
#     num_to_vis = min(4, gt_traj.shape[0])
#     fig, axes = plt.subplots(1, num_to_vis, figsize=(num_to_vis * 6, 5))
#     if num_to_vis == 1: axes = [axes]
    
#     LABEL_NAMES = {0: 'Right LC', 1: 'Left LC', 2: 'Brake/Stop', 3: 'Straight'}
    
#     for i in range(num_to_vis):
#         ax = axes[i]
        
#         # --- 绘制历史轨迹 (标准化) ---
#         hist = history_global[i]
#         origin_pos = hist[-1, :2].cpu().numpy()
#         origin_heading = hist[-1, 6].cpu().numpy()
#         cos_h, sin_h = np.cos(-origin_heading), np.sin(-origin_heading)
        
#         hist_pos_global = hist[:, :2].cpu().numpy()
#         hist_translated = hist_pos_global - origin_pos
#         hist_local_x = hist_translated[:, 0] * cos_h - hist_translated[:, 1] * sin_h
#         hist_local_y = hist_translated[:, 0] * sin_h + hist_translated[:, 1] * cos_h
#         hist_local = np.stack([hist_local_x, hist_local_y], axis=1)

#         ax.plot(hist_local[:, 0], hist_local[:, 1], 'o-', color='gray', alpha=0.7, markersize=4, linewidth=1.5, label='History')
#         ax.plot(hist_local[-1, 0], hist_local[-1, 1], 'ko', markersize=8, label='Start')
        
#         # --- 绘制未来轨迹 ---
#         ax.plot(gt_traj[i, :, 0], gt_traj[i, :, 1], 'bo--', markersize=5, label='Ground Truth')
#         ax.plot(pred_traj[i, :, 0], pred_traj[i, :, 1], 'ro-', markersize=5, label='Prediction')
        
#         # --- 绘制箭头 ---
#         last_point_pred = pred_unstd_3d[i, -1, :].cpu().numpy()
#         # 物理轨迹的航向角是相对于起点的，所以可以直接用
#         dx = np.sin(last_point_pred[2]) * 2.5
#         dy = np.cos(last_point_pred[2]) * 2.5
#         ax.arrow(last_point_pred[0], last_point_pred[1], dx, dy, head_width=1.5, head_length=2, fc='r', ec='r', zorder=10)
        
#         ax.set_title(f"Label: {LABEL_NAMES.get(label[i].item(), 'Unknown')}")
#         ax.set_xlabel("Local X (m)"); ax.set_ylabel("Local Y (m)")
#         ax.axis('equal'); ax.grid(True)
#         ax.set_xlim(-45, 45); ax.set_ylim(-25, 65)
    
#     # --- 统一图例 ---
#     handles, labels = axes[0].get_legend_handles_labels()
#     # 移除重复的图例项
#     by_label = dict(zip(labels, handles))
#     fig.legend(by_label.values(), by_label.keys(), loc='upper center', ncol=4, bbox_to_anchor=(0.5, 1.02))

#     plt.tight_layout(rect=[0, 0, 1, 0.95])
#     save_path = os.path.join(save_dir, f"epoch_{epoch+1}_qualitative_validation.png")
#     fig.savefig(save_path)
#     plt.close(fig)


# =========================== 2. 可视化函数 (最终版) ===============================
def visualize_trajectories(history_global, gt_future_std, pred_future_std, label, epoch, save_dir):
    """
    在标准的局部坐标系中可视化轨迹，并包含历史轨迹。
    """
    gt_traj_3d = gt_future_std.reshape(-1, 16, 3)
    pred_traj_3d = pred_future_std.reshape(-1, 16, 3)
    gt_traj = gt_traj_3d[:, :, :2].cpu().numpy()
    pred_traj = pred_traj_3d[:, :, :2].cpu().numpy()
    
    num_to_vis = min(4, gt_traj.shape[0])
    fig, axes = plt.subplots(1, num_to_vis, figsize=(num_to_vis * 6, 6))
    if num_to_vis == 1: axes = [axes]
    
    LABEL_NAMES = {0: 'Right LC', 1: 'Left LC', 2: 'Brake/Stop', 3: 'Straight'}
    
    for i in range(num_to_vis):
        ax = axes[i]
        
        # *** 核心修正：添加历史轨迹绘制 ***
        history = history_global[i].squeeze(0)
        if history.shape == (5, 7):
            origin_pos = history[-1, :2].cpu().numpy()
            p_prev = history[-2, :2].cpu().numpy()
            direction_vec = origin_pos - p_prev
            current_angle = np.arctan2(direction_vec[1], direction_vec[0])
            rot = np.pi/2 - current_angle
            cos_r, sin_r = np.cos(rot), np.sin(rot)
            
            hist_pos_global = history[:, :2].cpu().numpy()
            hist_translated = hist_pos_global - origin_pos
            hist_local_x = hist_translated[:, 0] * cos_r - hist_translated[:, 1] * sin_r
            hist_local_y = hist_translated[:, 0] * sin_r + hist_translated[:, 1] * cos_r
            
            ax.plot(hist_local_x, hist_local_y, 'o-', color='gray', alpha=0.7, markersize=4, linewidth=1.5, label='History')

        ax.plot(0, 0, 'ko', markersize=8, label='Start Point')
        
        # 绘制未来轨迹
        ax.plot(gt_traj[i, :, 0], gt_traj[i, :, 1], 'bo--', markersize=5, label='Ground Truth')
        ax.plot(pred_traj[i, :, 0], pred_traj[i, :, 1], 'ro-', markersize=5, label='Prediction')
        
        # 绘制箭头
        last_pred_point_3d = pred_traj_3d[i, -1, :].cpu().numpy()
        angle = last_pred_point_3d[2]
        math_angle = angle + np.pi/2
        dx = np.cos(math_angle) * 2.0
        dy = np.sin(math_angle) * 2.0
        ax.arrow(last_pred_point_3d[0], last_pred_point_3d[1], dx, dy, head_width=1.0, head_length=1.5, fc='r', ec='r', zorder=10)

        ax.set_title(f"Label: {LABEL_NAMES.get(label[i].item(), 'Unknown')}")
        ax.set_xlabel("Local X (m)"); ax.set_ylabel("Local Y (m)")
        ax.axis('equal'); ax.grid(True)
        ax.set_xlim(-20, 20); ax.set_ylim(-20, 45) # 调整Y轴范围以显示历史

    handles, labels = axes[0].get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    fig.legend(by_label.values(), by_label.keys(), loc='upper center', ncol=4, bbox_to_anchor=(0.5, 1.02))
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    
    save_path = os.path.join(save_dir, f"epoch_{epoch+1}_qualitative_validation.png")
    fig.savefig(save_path)
    plt.close(fig)


# def train_conditional_diffusion_model():
#     # --- 配置参数 ---
#     BATCH_SIZE = 128
#     LEARNING_RATE = 1e-4
#     NUM_EPOCHS = 100
#     NUM_SEMANTIC_CLASSES = 4
#     PRETRAINED_CKPT_PATH = "ckpts/checkpoints/ig360_adv.ckpt"
#     DATASET_PATH = "data/labeled_trajectory_dataset.pt"
#     VALIDATE_INTERVAL = 5
#     SAVE_DIR = "ckpts/cond_ckpts"
#     os.makedirs(SAVE_DIR, exist_ok=True)
#     VIS_DIR = os.path.join(SAVE_DIR, "visualizations")
#     os.makedirs(VIS_DIR, exist_ok=True)
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#     # --- 实例化模型和优化器 ---
#     model = AdvKinematicDiffusionModel(
#         use_semantic_embedding=True,
#         num_semantic_classes=NUM_SEMANTIC_CLASSES,
#     ).to(device)

#     if PRETRAINED_CKPT_PATH and os.path.exists(PRETRAINED_CKPT_PATH):
#         print(f"Loading pretrained weights from {PRETRAINED_CKPT_PATH}")
#         model.load_state_dict(torch.load(PRETRAINED_CKPT_PATH), strict=False)

#     optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

#     # --- 准备数据 ---
#     if not os.path.exists(DATASET_PATH):
#         raise FileNotFoundError(f"Dataset not found at {DATASET_PATH}. Run data_label.py first.")
        
#     dataset_dict = torch.load(DATASET_PATH)
    
#     # 模型的训练目标是标准化的物理轨迹，不再需要VerletStandardizer
#     full_dataset = TensorDataset(
#         dataset_dict['histories_global'], # 输入
#         dataset_dict['futures_std'],      # 目标
#         dataset_dict['labels']            # 条件
#     )
    
#     indices = list(range(len(full_dataset)))
#     train_indices, val_indices = train_test_split(
#         indices, test_size=0.1, random_state=42, stratify=dataset_dict['labels'].numpy()
#     )
#     train_dataset = torch.utils.data.Subset(full_dataset, train_indices)
#     val_dataset = torch.utils.data.Subset(full_dataset, val_indices)
    
#     train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)
#     val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
#     print(f"Dataset: {len(train_dataset)} train, {len(val_dataset)} val samples.")

#     # --- 训练与验证循环 ---
#     best_val_ade = float('inf')
#     train_losses_history = []
#     val_ade_history = []
    
#     print("Starting training...")
#     for epoch in range(NUM_EPOCHS):
#         model.train()
#         epoch_train_loss = 0.0
#         progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{NUM_EPOCHS}", leave=False)
#         for history, future_gt_std, label in progress_bar:
#             history, future_gt_std, label = history.to(device), future_gt_std.to(device), label.to(device)
            
#             optimizer.zero_grad()
#             state_features = model.encode_scene_features(history)
            
#             noise = torch.randn_like(future_gt_std)
#             t = torch.randint(0, model.T, (future_gt_std.shape[0],), device=device).long()
            
#             noisy_future = model.scheduler.add_noise(future_gt_std, noise, t)
#             predicted_noise = model.denoise(noisy_future, t, state_features, semantic_condition=label)
            
#             loss = F.mse_loss(predicted_noise, noise)
#             loss.backward()
#             torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0) # 梯度裁剪，增加稳定性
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
#                 for history, future_gt_std, label in tqdm(val_loader, desc="Validation"):
#                     history, future_gt_std, label = history.to(device), future_gt_std.to(device), label.to(device)
                    
#                     state_features = model.encode_scene_features(history)
                    
#                     # *** 核心修正：不再使用 standardizer ***
#                     # 模型直接生成标准化的物理轨迹
#                     generated_future_std = model.generate_trajectory(state_features, label)
                    
#                     # 直接在标准化的坐标系中计算指标和可视化
#                     pred_traj_3d = generated_future_std.reshape(-1, 16, 3)
#                     gt_traj_3d = future_gt_std.reshape(-1, 16, 3)
                    
#                     ade, fde = calculate_ade_fde(pred_traj_3d[:, :, :2], gt_traj_3d[:, :, :2])
#                     total_val_ade += ade.sum().item()
#                     total_val_fde += fde.sum().item()

#                     if is_first_batch:
#                         visualize_trajectories(history, future_gt_std, generated_future_std, label, epoch, VIS_DIR)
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
    
#     # --- 绘制并保存损失曲线 (修复版) ---
#     plt.figure(figsize=(12, 5))
    
#     # 训练损失
#     ax1 = plt.subplot(1, 2, 1)
#     ax1.plot(train_losses_history, label='Training Loss')
#     ax1.set_xlabel('Epoch')
#     ax1.set_ylabel('MSE Loss')
#     ax1.set_title('Training Loss Curve')
#     ax1.legend(); ax1.grid(True)
    
#     # 验证ADE
#     ax2 = plt.subplot(1, 2, 2)
#     val_epochs = range(VALIDATE_INTERVAL, NUM_EPOCHS + 1, VALIDATE_INTERVAL)
#     ax2.plot(list(val_epochs), val_ade_history, 'r-', label='Validation ADE')
#     ax2.set_xlabel('Epoch')
#     ax2.set_ylabel('ADE (m)')
#     ax2.set_title('Validation ADE Curve')
#     ax2.legend(); ax2.grid(True)
    
#     plt.tight_layout()
#     loss_curve_path = os.path.join(SAVE_DIR, "loss_curves.png")
#     plt.savefig(loss_curve_path)
#     print(f"Loss curves saved to {loss_curve_path}")


def train_conditional_diffusion_model():
    # --- 配置参数 (保持不变) ---
    BATCH_SIZE = 128
    LEARNING_RATE = 1e-4
    NUM_EPOCHS = 100
    NUM_SEMANTIC_CLASSES = 4
    PRETRAINED_CKPT_PATH = "ckpts/checkpoints/ig360_adv.ckpt"
    DATASET_PATH = "data/labeled_trajectory_dataset.pt"
    VALIDATE_INTERVAL = 5
    SAVE_DIR = "ckpts/cond_ckpts"
    os.makedirs(SAVE_DIR, exist_ok=True)
    VIS_DIR = os.path.join(SAVE_DIR, "visualizations")
    os.makedirs(VIS_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # --- 实例化模型和优化器 ---
    model = AdvKinematicDiffusionModel(
        use_semantic_embedding=True,
        num_semantic_classes=NUM_SEMANTIC_CLASSES,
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
        dataset_dict['histories_global'], # (输入) 全局历史
        dataset_dict['futures_std'],      # (验证用) 标准化的物理轨迹
        verlet_actions_gt,                # (训练用) Verlet动作
        dataset_dict['labels']            # (条件) 标签
    )
    
    # (数据集划分部分保持不变)
    indices = list(range(len(full_dataset)))
    train_indices, val_indices = train_test_split(indices, test_size=0.1, random_state=42, stratify=dataset_dict['labels'].numpy())
    train_dataset = torch.utils.data.Subset(full_dataset, train_indices)
    val_dataset = torch.utils.data.Subset(full_dataset, val_indices)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    print(f"Dataset: {len(train_dataset)} train, {len(val_dataset)} val samples.")

    # --- 训练与验证循环 ---
    best_val_ade = float('inf')
    train_losses_history, val_ade_history = [], []
    
    print("Starting training...")
    for epoch in range(NUM_EPOCHS):
        model.train()
        epoch_train_loss = 0.0
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{NUM_EPOCHS}", leave=False)
        # *** 核心修正：使用正确的训练目标 ***
        for history, _, future_actions_gt, label in progress_bar:
            history, future_actions_gt, label = history.to(device), future_actions_gt.to(device), label.to(device)
            
            optimizer.zero_grad()
            state_features = model.encode_scene_features(history)
            
            # 噪声的目标是Verlet动作
            noise = torch.randn_like(future_actions_gt)
            t = torch.randint(0, model.T, (future_actions_gt.shape[0],), device=device).long()
            
            noisy_actions = model.scheduler.add_noise(future_actions_gt, noise, t)
            predicted_noise = model.denoise(noisy_actions, t, state_features, semantic_condition=label)
            
            loss = F.mse_loss(predicted_noise, noise)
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
                for history, future_gt_std, future_actions_gt, label in tqdm(val_loader, desc="Validation"):
                    history, future_gt_std, label = history.to(device), future_gt_std.to(device), label.to(device)
                    
                    state_features = model.encode_scene_features(history)
                    
                    # 模型生成的是Verlet动作
                    generated_actions = model.generate_trajectory(state_features, label)
                    
                    # 将预测的动作逆变换回标准化的物理轨迹，用于计算指标和可视化
                    generated_future_std = model.standardizer.untransform_features(history, generated_actions)
                    
                    pred_traj_3d = generated_future_std.reshape(-1, 16, 3)
                    gt_traj_3d = future_gt_std.reshape(-1, 16, 3)
                    
                    ade, fde = calculate_ade_fde(pred_traj_3d[:, :, :2], gt_traj_3d[:, :, :2])
                    total_val_ade += ade.sum().item()
                    total_val_fde += fde.sum().item()

                    if is_first_batch:
                        visualize_trajectories(history, future_gt_std, generated_future_std, label, epoch, VIS_DIR)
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
    train_conditional_diffusion_model()