import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from advtg.dmodel import AdvKinematicDiffusionModel # 确保你的 dmodel.py 在可导入的路径

def generate_and_visualize_trajectories(
    ckpt_path: str,
    num_samples: int = 16,
    save_path: str = 'unconditional_trajectories.png'
):
    """
    加载预训练的无条件扩散模型，生成一批多样的轨迹并进行可视化。
    """
    # 1. 设备设置
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 2. 加载模型
    # 初始化模型时，确保参数与预训练时一致
    model = AdvKinematicDiffusionModel(ckpt_path=None) # 先不加载权重，避免重复加载
    state_dict = torch.load(ckpt_path, map_location=device)
    # 你的权重文件可能包含 'state_dict' 键，或者直接是模型权重
    if 'state_dict' in state_dict:
        state_dict = state_dict['state_dict']
    
    # 移除模型名称前缀，如果存在的话 (e.g., "model.")
    cleaned_state_dict = {k.replace("model.", ""): v for k, v in state_dict.items()}

    model.load_state_dict(cleaned_state_dict)
    model.to(device)
    model.eval() # 设置为评估模式
    print("Model loaded successfully.")

    # 3. 准备生成所需的输入
    # 因为是无条件模型，我们可以提供零输入作为历史
    batch_size = num_samples
    dummy_history = torch.zeros((batch_size, 5, 7), device=device) # [B, 5, 7]
    
    # 编码场景特征 (虽然是零输入，但需要走完流程)
    with torch.no_grad():
        state_features = model.encode_scene_features(dummy_history)

    # 4. 从纯噪声开始生成轨迹
    # a. 生成初始噪声
    initial_noise = torch.randn((batch_size, model.H * 3), device=device)
    generated_trajectory = initial_noise

    # b. 迭代去噪
    timesteps = model.scheduler.timesteps
    for t in timesteps:
        with torch.no_grad():
            # 调用 denoise 方法 (不带 semantic_condition)
            residual = model.denoise(generated_trajectory, t.to(device), state_features)
        
        # 使用 scheduler 进行一步去噪
        out = model.scheduler.step(residual, t, generated_trajectory, eta=0.0) # eta=0.0 表示确定性去噪
        generated_trajectory = out.prev_sample

    print("Generation complete.")
    
    # 5. 反标准化并可视化
    # 我们需要一个虚拟的 ego_agent_features 来进行反标准化
    dummy_ego_features = torch.zeros((batch_size, 5, 7), device=device)
    final_trajectories = model.standardizer.untransform_features(dummy_ego_features, generated_trajectory)
    final_trajectories = final_trajectories.reshape(batch_size, model.H, 3).cpu().numpy()

    # 6. 绘图
    plt.figure(figsize=(10, 10))
    plt.title(f"Unconditionally Generated Trajectories (n={num_samples})")
    
    for i in range(final_trajectories.shape[0]):
        # 轨迹坐标是 (x, y, heading)
        x = final_trajectories[i, :, 0]
        y = final_trajectories[i, :, 1]
        plt.plot(x, y, alpha=0.7, linewidth=1.5)
        # 在轨迹终点画一个箭头表示方向
        end_heading = final_trajectories[i, -1, 2]
        plt.arrow(
            x[-1], y[-1], 
            0.5 * np.cos(end_heading), 0.5 * np.sin(end_heading), 
            head_width=0.3, head_length=0.5, fc='black', ec='black', alpha=0.7
        )

    # 绘制起点
    plt.scatter(0, 0, color='red', s=100, zorder=5, label='Start Point')
    
    plt.xlabel("X position (m)")
    plt.ylabel("Y position (m)")
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.axis('equal')
    plt.legend()
    
    plt.savefig(save_path)
    print(f"Visualization saved to {save_path}")
    plt.show()


if __name__ == '__main__':
    # ===================== 使用方法 =====================
    # 将这里的路径替换为你的预训练权重文件路径
    PRETRAINED_CKPT_PATH = 'ckpts/checkpoints/ig360_adv.ckpt'
    num_samples = 512  # 你想一次生成多少条轨迹 
    
    atg_root = Path(__file__).resolve().parents[1]
    generate_and_visualize_trajectories(
        ckpt_path=PRETRAINED_CKPT_PATH,
        num_samples=num_samples,
        save_path=str(atg_root / f'outputs/unconditional_traj_vis_{num_samples}.png')
    )
