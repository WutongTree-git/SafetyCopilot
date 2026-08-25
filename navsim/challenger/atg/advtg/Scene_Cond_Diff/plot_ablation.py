import torch
import os
import matplotlib.pyplot as plt
from pathlib import Path

ATG_ROOT = Path(__file__).resolve().parents[2]

def plot_ablation_curves():
    # --- 配置 ---
    BASE_RESULTS_DIR = os.environ.get("CHALLENGER_ABLATION_DIR", str(ATG_ROOT / "ckpts/ablation/Hybrid_Loss_4"))
    SAVE_PATH = os.path.join(BASE_RESULTS_DIR, "ablation_comparison_curves.png")
    os.makedirs(os.path.dirname(SAVE_PATH), exist_ok=True)
    
    # experiments = {
    #     "Unconditional (Baseline)": "unconditional",
    #     "Semantic-Only": "semantic_only",
    #     "Context-Only": "context_only",
    #     "Combined (Full Model)": "combined"
    # }

    experiments = {
        # "Unconditional (Baseline)": "unconditional",
        "Combined (Full Model)": "combined"
    }
    
    # ==========================================================
    # (*** 核心修改：创建一个 1x2 的子图布局 ***)
    # ==========================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 7)) # 宽度加倍
    
    final_ades = {}
    final_losses = {}

    # --- 循环读取并绘制每个实验的结果 ---
    for label, dir_name in experiments.items():
        results_path = os.path.join(BASE_RESULTS_DIR, dir_name, "training_results.pt")
        
        if not os.path.exists(results_path):
            print(f"Warning: Results file not found for '{label}', skipping. Path: {results_path}")
            continue
            
        results = torch.load(results_path)
        
        # --- 提取数据 ---
        train_losses = results['train_losses']
        val_ade = results['val_ade']
        val_epochs = results['val_epochs']
        train_epochs = range(1, len(train_losses) + 1)
        
        # ==========================================================
        # (*** 核心修改：在不同的子图上绘制 ***)
        # ==========================================================
        
        # 1. 在左侧子图 (ax1) 绘制训练Loss
        ax1.plot(train_epochs, train_losses, 'o--', markersize=3, label=f'{label}')
        
        # 2. 在右侧子图 (ax2) 绘制验证ADE
        ax2.plot(val_epochs, val_ade, 'o--', markersize=4, label=f'{label} (Final: {val_ade[-1]:.3f})')
        
        final_losses[label] = train_losses[-1]
        final_ades[label] = val_ade[-1]

    # --- 设置左侧子图 (Training Loss) 的属性 ---
    ax1.set_title("Training Loss (MSE) Comparison", fontsize=16)
    ax1.set_xlabel("Epoch", fontsize=12)
    ax1.set_ylabel("Average MSE Loss", fontsize=12)
    ax1.legend(fontsize=10)
    ax1.grid(True, linestyle='--', alpha=0.6)
    ax1.set_yscale('log') # Loss通常范围很大，使用对数坐标轴看得更清楚

    # --- 设置右侧子图 (Validation ADE) 的属性 ---
    ax2.set_title("Validation ADE Comparison", fontsize=16)
    ax2.set_xlabel("Epoch", fontsize=12)
    ax2.set_ylabel("Average Displacement Error (ADE) in meters", fontsize=12)
    ax2.legend(fontsize=10)
    ax2.grid(True, linestyle='--', alpha=0.6)
    # if 'val_epochs' in locals() and val_epochs: # 确保 val_epochs 存在
    #     ax2.set_xticks(val_epochs)
    
    # 统一整个图的布局
    fig.suptitle("Ablation Study: Model Performance Comparison", fontsize=20)
    plt.tight_layout(rect=[0, 0, 1, 0.95]) # 为总标题留出空间
    
    # 保存图像
    plt.savefig(SAVE_PATH)
    print(f"\nComparison plot saved to: {SAVE_PATH}")

    # --- 打印最终结果表格 (现在包含Loss) ---
    print("\nFinal Metrics Summary:")
    print("| Model                    | Final Train Loss ↓ | Final Val ADE (m) ↓ |")
    print("| :----------------------- | :----------------: | :-----------------: |")
    # 按最终ADE排序
    for label, ade in sorted(final_ades.items(), key=lambda item: item[1]):
        loss = final_losses[label]
        print(f"| {label:<24} |      {loss:.4f}      |      **{ade:.3f}**      |")



def plot_Scene_ablation_curves():
    # --- 配置 ---
    BASE_RESULTS_DIR = os.environ.get(
        "CHALLENGER_FEATURE_ABLATION_DIR",
        str(ATG_ROOT / "ckpts/feature_ablation_cut_in/Hybrid_Loss_3"),
    )
    SAVE_PATH = os.path.join(BASE_RESULTS_DIR, "ablation_comparison_curves.png")
    os.makedirs(os.path.dirname(SAVE_PATH), exist_ok=True)
    
    #定义实验组
    experiments = { 
        "A: Baseline": "A_baseline",
        "B: + Position": "B_pos_only",
        "C: + Velocity": "C_pos_vel",
        "D: + Self Speed": "D_pos_vel_speed",
        "E: + Heading (Full)": "E_full_context"
    }
    
    # ==========================================================
    # (*** 核心修改：创建一个 1x2 的子图布局 ***)
    # ==========================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 7)) # 宽度加倍
    
    final_ades = {}
    final_losses = {}

    # --- 循环读取并绘制每个实验的结果 ---
    for label, dir_name in experiments.items():
        results_path = os.path.join(BASE_RESULTS_DIR, dir_name, "training_results.pt")
        
        if not os.path.exists(results_path):
            print(f"Warning: Results file not found for '{label}', skipping. Path: {results_path}")
            continue
            
        results = torch.load(results_path)
        
        # --- 提取数据 ---
        train_losses = results['train_losses']
        val_ade = results['val_ade']
        val_epochs = results['val_epochs']
        train_epochs = range(1, len(train_losses) + 1)
        
        # ==========================================================
        # (*** 核心修改：在不同的子图上绘制 ***)
        # ==========================================================
        
        # 1. 在左侧子图 (ax1) 绘制训练Loss
        ax1.plot(train_epochs, train_losses, 'o--', markersize=3, label=f'{label}')
        
        # 2. 在右侧子图 (ax2) 绘制验证ADE
        ax2.plot(val_epochs, val_ade, 'o--', markersize=4, label=f'{label} (Final: {val_ade[-1]:.3f})')
        
        final_losses[label] = train_losses[-1]
        final_ades[label] = val_ade[-1]

    # --- 设置左侧子图 (Training Loss) 的属性 ---
    ax1.set_title("Training Loss (MSE) Comparison", fontsize=16)
    ax1.set_xlabel("Epoch", fontsize=12)
    ax1.set_ylabel("Average MSE Loss", fontsize=12)
    ax1.legend(fontsize=10)
    ax1.grid(True, linestyle='--', alpha=0.6)
    ax1.set_yscale('log') # Loss通常范围很大，使用对数坐标轴看得更清楚

    # --- 设置右侧子图 (Validation ADE) 的属性 ---
    ax2.set_title("Validation ADE Comparison", fontsize=16)
    ax2.set_xlabel("Epoch", fontsize=12)
    ax2.set_ylabel("Average Displacement Error (ADE) in meters", fontsize=12)
    ax2.legend(fontsize=10)
    ax2.grid(True, linestyle='--', alpha=0.6)
    # if 'val_epochs' in locals() and val_epochs: # 确保 val_epochs 存在
    #     ax2.set_xticks(val_epochs)
    
    # 统一整个图的布局
    fig.suptitle("Ablation Study: Model Performance Comparison", fontsize=20)
    plt.tight_layout(rect=[0, 0, 1, 0.95]) # 为总标题留出空间
    
    # 保存图像
    plt.savefig(SAVE_PATH)
    print(f"\nComparison plot saved to: {SAVE_PATH}")

    # --- 打印最终结果表格 (现在包含Loss) ---
    print("\nFinal Metrics Summary:")
    print("| Model                    | Final Train Loss ↓ | Final Val ADE (m) ↓ |")
    print("| :----------------------- | :----------------: | :-----------------: |")
    # 按最终ADE排序
    for label, ade in sorted(final_ades.items(), key=lambda item: item[1]):
        loss = final_losses[label]
        print(f"| {label:<24} |      {loss:.4f}      |      **{ade:.3f}**      |")


if __name__ == '__main__':
    plot_ablation_curves()
    # plot_Scene_ablation_curves()
