# SafetyCopilot/navsim/challenger/atg/run_challenger_service.py
import pickle
import torch
import argparse
import os
import numpy as np
import warnings
import traceback
from pathlib import Path
from typing import Dict, Optional, List
from advtg.Scene_Cond_Diff.con_dmodel import AdvKinematicDiffusionModel
from advtg.Scene_Cond_Diff.con_dmodel import VerletStandardizer
from advtg.utils import global_to_standard_local

warnings.filterwarnings("ignore")

# 语义标签映射
LABEL_TO_ID = {'lane_following': 0, 'cut_in': 1, 'sudden_brake': 2}

def parse_description(description: str, label_to_id: Dict[str, int]) -> int:
    if "切入" in description: return label_to_id['cut_in']
    if "直行" in description: return label_to_id['lane_following']
    if "急刹" in description: return label_to_id['sudden_brake']
    print(f"[SERVICE WARN] Unknown description '{description}'.")
    return None

def local_to_global(local_poses: np.ndarray, origin_state: np.ndarray) -> np.ndarray:
    origin_pos = origin_state[:2]
    origin_heading = origin_state[2]  # FIXED: index 2 of [3]
    cos_h = np.cos(origin_heading)
    sin_h = np.sin(origin_heading)
    
    global_x = origin_pos[0] + local_poses[:, 0] * cos_h - local_poses[:, 1] * sin_h
    global_y = origin_pos[1] + local_poses[:, 0] * sin_h + local_poses[:, 1] * cos_h
    global_heading = local_poses[:, 2] + origin_heading
    global_heading = np.arctan2(np.sin(global_heading), np.cos(global_heading))
    
    return np.stack([global_x, global_y, global_heading], axis=1)


def standard_local_to_global(future_std_local_3d: np.ndarray, origin_state_global_7d: np.ndarray) -> np.ndarray:
    """
    将一个标准局部坐标系下的轨迹，转换回全局坐标系。
    这是 `global_to_standard_local` 函数的逆操作。
    """
    origin_pos = origin_state_global_7d[:2]
    origin_heading = origin_state_global_7d[6]
    
    # 正向旋转是 (pi/2 - origin_heading)。
    # 逆向旋转就是 -(pi/2 - origin_heading) = origin_heading - pi/2。
    rot = origin_heading - np.pi/2
    cos_r, sin_r = np.cos(rot), np.sin(rot)
    
    ################ x与y对换 ##############
    # local_x = future_std_local_3d[:, 0]
    # local_y = future_std_local_3d[:, 1]
    local_y = future_std_local_3d[:, 0]
    local_x = future_std_local_3d[:, 1]
    ########################################
    
    # 步骤 1: 应用逆向旋转
    global_translated_x = local_x * cos_r - local_y * sin_r
    global_translated_y = local_x * sin_r + local_y * cos_r
    
    # 步骤 2: 应用逆向平移
    global_x = global_translated_x + origin_pos[0]
    global_y = global_translated_y + origin_pos[1]
    
    # 步骤 3: 应用逆向朝向角旋转
    # 正向朝向角变换是 `local_heading = global_heading[:, 6] + rot`
    # 逆向变换是 `global_heading = local_heading - rot`
    global_heading = future_std_local_3d[:, 2] - rot
    
    # 将朝向角归一化到 [-pi, pi] 区间，以修复大于360度的问题
    global_heading = np.arctan2(np.sin(global_heading), np.cos(global_heading))

    return np.stack([global_x, global_y, global_heading], axis=1)


def main(args):
    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # 1. 从 bridge 加载数据
        # print(f"[SERVICE] Loading data from {args.input_scene_path}")
        with open(args.input_scene_path, 'rb') as f: data = pickle.load(f)
        
        history_global_7d = data['history_global_7d']
        dynamic_conditions = data['dynamic_conditions']
        description = data['description']
        # print(f"[SERVICE] Loaded global history shape: {history_global_7d.shape}")

        # === DEBUG: 打印输入的全局历史轨迹 ===
        print("\n[SERVICE DEBUG] Input Global History (Last 5 frames):")
        for i, pose in enumerate(history_global_7d):
            print(f"  H{i}: x={pose[0]:.2f}, y={pose[1]:.2f}, heading={np.rad2deg(pose[6]):.1f}°")

        # 2. 加载 Challenger 模型
        # print(f"[SERVICE] Loading model from {args.ckpt_path}")
        model = AdvKinematicDiffusionModel(
            use_semantic_embedding=True, num_semantic_classes=3,
            use_dynamic_conditions=True, condition_vector_dim=6
        ).to(device)
        model.load_state_dict(torch.load(args.ckpt_path, map_location=device))
        model.eval()

        # 3. 准备模型输入
        label_id = parse_description(description, LABEL_TO_ID)
        if label_id is None: raise ValueError("Invalid description")

        history_torch = torch.from_numpy(history_global_7d).unsqueeze(0).float().to(device)
        dyn_cond_torch = torch.from_numpy(dynamic_conditions).unsqueeze(0).float().to(device)
        sem_label_torch = torch.tensor([[label_id]], dtype=torch.long, device=device)

        # 4. 使用正确的流程生成轨迹
        print(f"[SERVICE] Generating trajectory for '{description}'...")
        
        # 步骤 4.1: 从全局历史编码场景特征 (与训练时一致)
        state_features = model.encode_scene_features(history_torch)
        
        # 步骤 4.2: 生成 Verlet "动作"
        generated_actions = model.generate_trajectory(state_features, sem_label_torch, dyn_cond_torch)
        
        # 步骤 4.3: 将动作解码为“标准化局部”轨迹
        # 我们必须为 Verlet 积分器提供一个已经是标准局部坐标系下的“虚拟”历史。
        # 一个标准局部历史的最后两个点是已知的。
        dummy_local_history = torch.zeros(1, 2, 7, device=device)
        # standardizer 只使用这个历史的前3个维度 (x,y,h)。
        # t-1 时刻的位置由于运动不完全是0，但用0是一个合理的近似。
        # 最后一个点 (规划时刻) 根据定义就是 (0,0,0)。
        
        future_std_local_3d_torch = model.standardizer.untransform_features(dummy_local_history, generated_actions)
        future_std_local_3d = future_std_local_3d_torch.squeeze(0).reshape(-1, 3).cpu().numpy()
        
        print("[SERVICE DEBUG] Generated STANDARD LOCAL trajectory, range x[{:.2f},{:.2f}] y[{:.2f},{:.2f}]".format(
            future_std_local_3d[:,0].min(), future_std_local_3d[:,0].max(),
            future_std_local_3d[:,1].min(), future_std_local_3d[:,1].max()))
        
        # 标准局部系下，左右镜像：x' = -x；heading' = -heading（以 +Y 为 0 的定义）
        future_std_local_3d[:, 0] *= -1.0
        future_std_local_3d[:, 2] *= -1.0

        print("[SERVICE DEBUG] future_std_local (first 6):")
        for i, p in enumerate(future_std_local_3d[:6]):
            print(f"  t={i+1}: x={p[0]:.3f}, y={p[1]:.3f}, heading={p[2]:.3f}")
            
        # 步骤 4.4: 将标准局部轨迹转换回全局坐标
        origin_state_global_7d = history_global_7d[-1] # 历史的最后一帧是原点
        future_global_3d = standard_local_to_global(future_std_local_3d, origin_state_global_7d)
        
        print("[SERVICE DEBUG] Converted to GLOBAL trajectory, range x[{:.2f},{:.2f}] y[{:.2f},{:.2f}]".format(
            future_global_3d[:,0].min(), future_global_3d[:,0].max(),
            future_global_3d[:,1].min(), future_global_3d[:,1].max()))
        
        # 紧接着，转换成 global_traj 之后也打印前 6：
        print("[SERVICE DEBUG] future_global (first 6):")
        for i, p in enumerate(future_global_3d[:6]):
            print(f"  t={i+1}: x={p[0]:.3f}, y={p[1]:.3f}, heading={p[2]:.3f}")

        # 5. 取前10个点给 NavSim 并保存
        final_global_trajectory = future_global_3d[:10]
        
        with open(args.output_traj_path, 'wb') as f:
            pickle.dump(final_global_trajectory, f)
        # print(f"[SERVICE] Saved final global trajectory to {args.output_traj_path}")

    except Exception as e:
        print("[SERVICE FATAL ERROR]:")
        traceback.print_exc()
        exit(1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--input_scene_path', type=str, required=True)
    parser.add_argument('--output_traj_path', type=str, required=True)
    parser.add_argument('--ckpt_path', type=str, required=True)
    args = parser.parse_args()
    main(args)
