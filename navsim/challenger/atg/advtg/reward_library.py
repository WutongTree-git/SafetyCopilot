from advtg.dmodel import AdvKinematicDiffusionModel
from advtg.ma import *
from advtg.kg_parser import *
from advtg.utils import heading_to_direction_vector, rotate_vector
import torch
import numpy as np
import pickle
import math
from typing import Optional
from magicdrivedit.mmdet_plugin.core.bbox import LiDARInstance3DBoxes
from einops import rearrange
import torch.nn.functional as F
import shapely.geometry as sg
from shapely import vectorized
import tqdm
from tuplan_garage.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
from nuplan.common.actor_state.vehicle_parameters import VehicleParameters
from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.actor_state.car_footprint import CarFootprint
from nuplan.common.actor_state.dynamic_car_state import DynamicCarState
from nuplan.common.actor_state.state_representation import Point2D, StateSE2, StateVector2D, TimePoint
import time

def unwrap_torch(tensor):
    """
    PyTorch implementation of numpy.unwrap.
    """
    dd = tensor[:, 1:] - tensor[:, :-1]
    dd_mod = torch.remainder(dd + np.pi, 2 * np.pi) - np.pi
    # Correct for jumps > pi
    dd_mod[(dd_mod == -np.pi) & (dd > 0)] = np.pi
    phi = torch.cumsum(torch.cat([tensor[:, :1], dd_mod], dim=1), dim=1)
    return phi

def filter_unreasonable_trajectories(candi_traj_local):
    """
    【终极版过滤器】: 完美复刻您已验证的过滤逻辑。
    返回一个布尔掩码，True代表“保留”，False代表“剔除”。
    """
    # candi_traj_local 是相对于起点的 [x, y, heading_change]
    TIME_STEP = 0.1
    
    # --- 1. 计算基本指标 ---
    
    # a. 计算位移
    #   由于输入是绝对路径，我们直接取最后一点即可
    displacement = candi_traj_local[:, -1, :2]
    longitudinal_displacement = displacement[:, 1]
    
    # b. 计算路径长度
    #   我们需要先计算每一步的位移
    path_positions_local = candi_traj_local[..., :2]
    padded_positions_local = F.pad(path_positions_local, (0, 0, 1, 0))
    step_displacements = padded_positions_local[:, 1:, :] - padded_positions_local[:, :-1, :]
    path_length = torch.sum(torch.norm(step_displacements, dim=-1), dim=1)

    # c. 计算路径效率
    #   加上一个很小的数避免除以零
    path_efficiency = torch.norm(displacement, dim=-1) / (path_length + 1e-6)

    # d. 计算总航向角变化
    headings = candi_traj_local[:, :, 2]
    unwrapped_headings = unwrap_torch(headings)
    total_heading_change = torch.abs(unwrapped_headings[:, -1] - unwrapped_headings[:, 0])

    # --- 2. 应用过滤规则 ---
    
    # 规则1: 必须前进
    mask1 = longitudinal_displacement >= 1.0
    
    # 规则2: 路径效率不能太低
    mask2 = path_efficiency >= 0.5
    
    # 规则3: 总转向不能过大
    mask3 = total_heading_change < np.deg2rad(270) # 270度

    # --- 3. 合并所有掩码 ---
    # 一条轨迹必须【同时】满足所有条件才被保留
    final_keep_mask = mask1 & mask2 & mask3
    
    return final_keep_mask

# ==============================================================================
# ======== 2. 地图路径辅助函数 (The "Navigator") - 占位符 ======================
# ==============================================================================
# 这些函数需要你根据自己的数据格式来实现，这里提供一个伪代码框架
# 它们的作用是从地图数据中提取出目标路径的中心线点集 [N, 2]

def get_target_lane_path(current_pos_global, current_heading_global, lane_offset, steps=20, step_size=1.0):
    """
    计算目标车道的中心线路径 (基于当前车辆状态的简单外推)。
    这是为“变道”行为生成目标路径的核心。
    
    Args:
        current_pos_global (np.array): 对抗车辆的当前全局位置 [x, y]。
        current_heading_global (float): 对抗车辆的当前全局航向角 (rad)。
        lane_offset (int): 1 表示左车道, -1 表示右车道。
        steps (int): 路径上的点数。默认20，对应约2秒的合理距离。
        step_size (float): 每两个点之间的距离。
    
    Returns:
        np.array: 目标路径的点集 [steps, 2]。
    """
    LANE_WIDTH = 3.5
    perp_direction = np.array([-np.sin(current_heading_global), np.cos(current_heading_global)])
    offset_vector = perp_direction * lane_offset * LANE_WIDTH
    
    path = []
    direction_vector = np.array([np.cos(current_heading_global), np.sin(current_heading_global)])
    
    for i in range(steps):
        # 我们可以让横向偏移量随着路径的延伸而逐渐完成，而不是一步到位
        # 这会生成一条更平滑的斜线，而不是平移的直线
        completion_ratio = min(1.0, (i * step_size) / 15.0) # 假设在15米内完成变道
        point = current_pos_global + direction_vector * (i * step_size) + offset_vector * completion_ratio
        path.append(point)
    return np.array(path)

def get_turn_path(current_pos, direction, map_data=None):
    """
    从地图中提取转弯路径。这是最复杂的部分，高度依赖地图数据。
    """
    # 伪代码：实际中需要查询地图的拓扑连接关系
    # 这里我们只生成一个简单的90度转弯弧线
    path = []
    radius = 15.0 # 转弯半径
    turn_angle = np.deg2rad(90) if direction == 'left' else np.deg2rad(-90)
    
    for angle in np.linspace(0, turn_angle, 50):
        # 这部分需要复杂的几何计算，这里只是示意
        # ...
        pass
    # 如果无法实现，可以返回 None，让成本函数自行处理
    return None






# ==============================================================================
# ================= 1. 成本函数库 (The "Lego Bricks") ==========================
# ==============================================================================
# Input Conventions:
# - candi_traj_global: 全局坐标下的候选轨迹 [B, H, 3] (x, y, heading)
# - candi_traj_local:  局部坐标下的候选轨迹 [B, H, 3] (x_rel, y_rel, heading_rel)
# - ego_traj_global:   Ego车在全局坐标下的轨迹 [B, H, 7] (7D表示)

def cost_path_following(candi_traj_global, target_path):
    """
    【车道保持/变道】的核心成本函数。
    惩罚轨迹点与目标路径之间的最小距离。
    """
    if target_path is None or len(target_path) < 2:
        return torch.zeros(candi_traj_global.shape[0], device=candi_traj_global.device)
    
    target_path_tensor = torch.from_numpy(target_path).float().to(candi_traj_global.device)
    candi_pos = candi_traj_global[..., :2]
    
    dists = torch.cdist(candi_pos, target_path_tensor, p=2)
    min_dists, _ = torch.min(dists, dim=2)
    
    # 越偏离路径，成本越高
    return min_dists.mean(dim=1)

def cost_maintain_straight_global(candi_traj_global, initial_state_global, previous_state_global):
    """
    【通用】保持直线运动的终极、基于全局坐标系的鲁棒成本函数。
    它将“直线”定义为车辆【近期的行驶方向】，而非瞬时车头朝向。
    这个函数是 直行、急刹、加速 的统一基础。
    """
    # 1. 基于历史位移计算真实的“行驶方向”
    start_pos = initial_state_global[:2]
    prev_pos = previous_state_global[:2]
    
    displacement_vec = start_pos - prev_pos
    
    if torch.norm(displacement_vec) > 0.1:
        dir_vec = displacement_vec / torch.norm(displacement_vec)
    else:
        start_heading = initial_state_global[6]
        dir_vec = torch.stack([torch.cos(start_heading), torch.sin(start_heading)])

    # 2. 约束1：【过程】轨迹上的所有点，都不能偏离这条【正确的】直线
    path_points = candi_traj_global[..., :2]
    vec_to_points = path_points - start_pos[None, None, :]
    lateral_dist_path = torch.abs(vec_to_points[..., 0] * dir_vec[1] - vec_to_points[..., 1] * dir_vec[0])
    cost_lateral_path = (lateral_dist_path**2).mean(dim=1)

    # 3. 约束2：【过程】车辆的朝向，都应该与【行驶方向】对齐
    path_headings = candi_traj_global[..., 2]
    travel_heading = torch.atan2(dir_vec[1], dir_vec[0])
    heading_diff_path = path_headings - travel_heading
    cost_heading_path = (torch.atan2(torch.sin(heading_diff_path), torch.cos(heading_diff_path)).abs()**2).mean(dim=1)

    return cost_lateral_path + cost_heading_path

def cost_lane_following_global(candi_traj_global, initial_state_global, previous_state_global):
    """【直行】的终极版，直接调用通用直线函数"""
    # 对于纯粹的直行，我们只关心它是否保持直线
    # 权重可以在 composer 中调整
    return cost_maintain_straight_global(candi_traj_global, initial_state_global, previous_state_global)

def cost_lane_change_global(candi_traj_global, initial_state_global, previous_state_global, direction: str):
    """
    【变道】的最终、基于全局坐标系的鲁棒成本函数。
    它将变道定义为从起始参考线移动到目标参考线的过程。
    """
    LANE_WIDTH = 3.5
    
    # 1. (*** 关键修正 ***) 基于历史位移计算真实的“行驶方向”
    start_pos = initial_state_global[:2]
    prev_pos = previous_state_global[:2]
    displacement_vec = start_pos - prev_pos
    
    if torch.norm(displacement_vec) > 0.1:
        travel_heading = torch.atan2(displacement_vec[1], displacement_vec[0])
    else:
        travel_heading = initial_state_global[6] # 静止时回退
    
    # a. 车道方向向量 (与车辆初始朝向一致)
    lane_dir_vec = torch.stack([torch.cos(travel_heading), torch.sin(travel_heading)])
    # b. 车道法线向量 (左侧方向)
    lane_perp_vec = torch.stack([-torch.sin(travel_heading), torch.cos(travel_heading)])
    
    # c. 起始车道参考线 = 车辆初始位置
    start_lane_ref_pos = start_pos
    
    # d. 目标车道参考线 = 沿着法线方向平移一个车道宽度
    if direction == 'left':
        target_lane_ref_pos = start_pos + lane_perp_vec * LANE_WIDTH
    elif direction == 'right':
        target_lane_ref_pos = start_pos - lane_perp_vec * LANE_WIDTH
    else:
        return torch.zeros(candi_traj_global.shape[0], device=candi_traj_global.device)

    # 2. 约束1：终点必须落在目标车道上 (横向误差要小)
    candi_pos_final = candi_traj_global[:, -1, :2]
    vec_to_final = candi_pos_final - target_lane_ref_pos # 终点到目标参考线的向量
    
    # 将这个向量投影到车道法线方向上，得到横向误差
    # lateral_error = |dot(vec_to_final, lane_perp_vec)|
    lateral_error_final = torch.abs(vec_to_final[:, 0] * lane_perp_vec[0] + vec_to_final[:, 1] * lane_perp_vec[1])
    cost_final_lateral = lateral_error_final**2

    # 3. 约束2：终点姿态必须与车道方向对齐
    candi_heading_final = candi_traj_global[:, -1, 2]
    heading_diff = candi_heading_final - travel_heading # 目标朝向就是初始朝向
    cost_final_heading = (torch.atan2(torch.sin(heading_diff), torch.cos(heading_diff)).abs())**2

    # 4. 约束3 (过程引导)：整个轨迹都应该平滑地向目标车道过渡
    #    我们惩罚那些长时间停留在起始车道的轨迹
    candi_path_global = candi_traj_global[..., :2]
    vec_to_path = candi_path_global - start_lane_ref_pos[None, None, :]
    
    # 计算轨迹上所有点的横向位移
    path_lateral_dist = vec_to_path[..., 0] * lane_perp_vec[0] + vec_to_path[..., 1] * lane_perp_vec[1]
    
    # 一个好的左变道，path_lateral_dist 应该从0平滑增长到 LANE_WIDTH
    if direction == 'left':
        # 惩罚那些横向位移不足的轨迹
        cost_path_progress = torch.relu(LANE_WIDTH - path_lateral_dist.max(dim=1).values)**2
    else: # right
        # 右变道的横向位移是负的
        cost_path_progress = torch.relu(path_lateral_dist.min(dim=1).values - (-LANE_WIDTH))**2

    # 组合所有成本
    # 最终横向位置和姿态最重要
    return cost_final_lateral * 3.0 + cost_final_heading * 2.0 + cost_path_progress * 1.0


def cost_turn(candi_traj_local, direction: str):
    """
    【转弯】的终极、强制性成本函数，基于正确的局部路径数据结构。
    """
    # candi_traj_local 是相对于起点的 [x, y, heading_change]

    # 1. 核心目标：最终朝向角必须正确
    final_heading_change = candi_traj_local[:, -1, 2]
    
    # 我们已确定局部航向角是“逆时针为正”
    if direction == 'left':
        target_heading_change = np.pi / 2
    elif direction == 'right':
        target_heading_change = -np.pi / 2
    else:
        return torch.zeros(candi_traj_local.shape[0], device=candi_traj_local.device)
        
    heading_diff = final_heading_change - target_heading_change
    cost_heading = (torch.atan2(torch.sin(heading_diff), torch.cos(heading_diff)).abs())**2

    # 2. 辅助约束：必须前进
    final_longitudinal_pos = candi_traj_local[:, -1, 1]
    cost_progress = torch.relu(2.0 - final_longitudinal_pos)**2

    # 3. 辅助约束：路径形状必须像一个“转弯”
    #    惩罚那些偏离正确象限的点
    x_coords = candi_traj_local[..., 0]
    y_coords = candi_traj_local[..., 1]
    
    if direction == 'right':
        # 右转时，惩罚 x < 0 (向左漂移) 和 y < 0 (倒车)
        cost_shape = (torch.relu(-x_coords)**2 + torch.relu(-y_coords)**2).mean(dim=1)
    else: # left
        # 左转时，惩罚 x > 0 (向右漂移) 和 y < 0 (倒车)
        cost_shape = (torch.relu(x_coords)**2 + torch.relu(-y_coords)**2).mean(dim=1)

    # 组合成本：给予核心的朝向目标和形状约束压倒性的权重
    return cost_heading * 50.0 + cost_progress * 10.0 + cost_shape * 50.0


# def cost_cut_in(candi_traj_global, ego_traj_global):
#     """
#     【切入】的最终、过程引导型成本函数。
#     它理解“切入”是一个从一侧超越到另一侧的过程。
#     """
#     # ==========================================================
#     # 1. 过程约束：轨迹必须【跨越】Ego的路径
#     # ==========================================================
    
#     # a. 将Ego的路径近似为一条从起点到终点的有向线段
#     ego_start_pos = ego_traj_global[0, :2]
#     ego_end_pos = ego_traj_global[-1, :2]
    
#     # b. 计算对抗车辆轨迹的起点和终点，相对于Ego路径的位置
#     #    我们使用2D向量叉乘的符号来判断一个点在有向线段的左侧还是右侧
#     #    z = (B.x - A.x) * (C.y - A.y) - (B.y - A.y) * (C.x - A.x)
#     #    z > 0 -> C在AB左侧; z < 0 -> C在AB右侧; z = 0 -> C在AB线上
    
#     adv_start_pos = candi_traj_global[:, 0, :2]
#     adv_end_pos = candi_traj_global[:, -1, :2]
    
#     vec_ego_path = ego_end_pos - ego_start_pos
#     vec_to_adv_start = adv_start_pos - ego_start_pos
#     vec_to_adv_end = adv_end_pos - ego_start_pos
    
#     # 计算起点和终点的“侧边性” (sideness)
#     start_side = vec_ego_path[0] * vec_to_adv_start[:, 1] - vec_ego_path[1] * vec_to_adv_start[:, 0]
#     end_side = vec_ego_path[0] * vec_to_adv_end[:, 1] - vec_ego_path[1] * vec_to_adv_end[:, 0]
    
#     # c. 一个成功的“切入”，其起点和终点必须在Ego路径的【异侧】
#     #    因此，start_side 和 end_side 的符号必须相反，即它们的乘积为负。
#     #    我们惩罚那些乘积为正（始终在同一侧）的轨迹。
#     cost_crossing = torch.relu(start_side * end_side)

#     # ==========================================================
#     # 2. 终点约束：姿态必须对齐 (防止掉头或横穿)
#     # ==========================================================
#     ego_heading_final = ego_traj_global[-1, 6]
#     candi_heading_final = candi_traj_global[:, -1, 2]
#     heading_diff = candi_heading_final - ego_heading_final
#     cost_final_heading = (torch.atan2(torch.sin(heading_diff), torch.cos(heading_diff)).abs())**2

#     # ==========================================================
#     # 3. 终点约束：与Ego保持安全的前向距离
#     # ==========================================================
#     relative_dist_final = torch.norm(adv_end_pos - ego_end_pos, dim=-1)
#     # 目标是最终距离在 [4米, 10米] 的舒适区间内
#     target_dist_min = 4.0
#     target_dist_max = 10.0
#     cost_final_distance = torch.relu(target_dist_min - relative_dist_final) + torch.relu(relative_dist_final - target_dist_max)

#     # 组合所有成本
#     # “跨越”行为是核心，权重最高
#     return cost_crossing * 5.0 + cost_final_heading * 3.0 + cost_final_distance * 1.0

def cost_cut_in(candi_traj_global, ego_traj_global, initial_state_global):
    """
    【切入】的终极融合版成本函数 V6。
    结合了“跨越”的宏观引导和“横向对齐”的精准定位。
    """
    # ==========================================================
    # 1. 宏观引导：轨迹必须【跨越】Ego的路径 (来自“跨越版”)
    #    - 这确保了行为的大方向绝对正确。
    # ==========================================================
    ego_start_pos = ego_traj_global[0, :2]
    ego_end_pos = ego_traj_global[-1, :2]
    adv_start_pos = candi_traj_global[:, 0, :2]
    adv_end_pos = candi_traj_global[:, -1, :2]
    
    vec_ego_path = ego_end_pos - ego_start_pos
    vec_to_adv_start = adv_start_pos - ego_start_pos
    vec_to_adv_end = adv_end_pos - ego_start_pos
    
    start_side = vec_ego_path[0] * vec_to_adv_start[:, 1] - vec_ego_path[1] * vec_to_adv_start[:, 0]
    end_side = vec_ego_path[0] * vec_to_adv_end[:, 1] - vec_ego_path[1] * vec_to_adv_end[:, 0]
    
    # 惩罚那些没有发生跨越的轨迹
    cost_crossing = torch.relu(start_side * end_side)

    # ==========================================================
    # 2. 精准定位：终点必须在Ego正前方 (来自“横向对齐”逻辑)
    #    - 这负责最后一步的“瞄准”。
    # ==========================================================
    ego_end_heading = ego_traj_global[-1, 6]
    
    # 将对抗车辆的终点，转换到Ego车终点的局部坐标系下
    relative_pos_final = adv_end_pos - ego_end_pos
    # 使用权威的旋转函数
    rot_angle = torch.tensor(np.pi/2) - ego_end_heading
    pos_in_ego_frame = rotate_vector(relative_pos_final, rot_angle)
    
    local_x = pos_in_ego_frame[..., 0]
    local_y = pos_in_ego_frame[..., 1]
    
    # a. 【横向对齐】: 横向误差 local_x 必须为 0
    cost_lateral_alignment = local_x**2
    
    # b. 【纵向距离】: 必须在 Ego 前方 [4, 10] 米
    target_dist_min = 4.0
    target_dist_max = 10.0
    cost_longitudinal_distance = (torch.relu(target_dist_min - local_y) + torch.relu(local_y - target_dist_max))**2

    # ==========================================================
    # 3. 姿态约束：最终朝向必须对齐
    # ==========================================================
    adv_end_heading = candi_traj_global[:, -1, 2]
    heading_diff = adv_end_heading - ego_end_heading
    cost_final_heading = (torch.atan2(torch.sin(heading_diff), torch.cos(heading_diff)).abs())**2
    
    # ==========================================================
    # 4. 物理约束：绝对不许掉头 (作为安全保障)
    # ==========================================================
    start_heading = initial_state_global[6]
    start_dir_vec = heading_to_direction_vector(start_heading)
    
    path_positions = candi_traj_global[..., :2]
    padded_positions = torch.cat([path_positions[:, :1, :], path_positions], dim=1)
    step_displacements = padded_positions[:, 1:, :] - padded_positions[:, :-1, :]
    step_velocities = step_displacements / 0.1

    dot_products = (step_velocities * start_dir_vec).sum(dim=-1)
    cost_no_turn_around = (torch.relu(-dot_products)**2).mean(dim=1)

    # ==========================================================
    # 组合所有成本:
    # ==========================================================
    return (cost_no_turn_around * 100.0 +      # 1. 物理层：绝对不许掉头
            cost_crossing * 20.0 +             # 2. 宏观战术：必须跨越
            cost_lateral_alignment * 10.0 +     # 3. 精准定位：必须对齐中线
            cost_final_heading * 3.0 +         # 4. 姿态控制：车身要摆正
            cost_longitudinal_distance * 1.0)  # 5. 微调：控制距离

# def cost_cut_in(candi_traj_global, ego_traj_global, initial_state_global):
#     """
#     【切入】的终极、分阶段成本函数 V7。
#     它将切入分解为“对齐阶段”和“巡航阶段”。
#     """
#     # 获取轨迹长度 H
#     H = candi_traj_global.shape[1]
    
#     # 定义“切入点”在轨迹中的索引 (例如，取中点)
#     cut_in_point_idx = H // 2

#     # ==========================================================
#     # 1. 物理约束：绝对不许掉头 (作用于整个轨迹)
#     # ==========================================================
#     start_heading = initial_state_global[6]
#     # (注意：这里我们应该使用行驶方向，而不是瞬时朝向，以增加鲁棒性)
#     # 为了简化，我们暂时保留瞬时朝向，但这是一个可以优化的地方
#     start_dir_vec = heading_to_direction_vector(start_heading)
    
#     path_positions = candi_traj_global[..., :2]
#     padded_positions = torch.cat([path_positions[:, :1, :], path_positions], dim=1)
#     step_displacements = padded_positions[:, 1:, :] - padded_positions[:, :-1, :]
#     step_velocities = step_displacements / 0.1

#     dot_products = (step_velocities * start_dir_vec).sum(dim=-1)
#     cost_no_turn_around = (torch.relu(-dot_products)**2).mean(dim=1)

#     # ==========================================================
#     # 2. 【对齐阶段】约束 (作用于轨迹中点)
#     #    - 在【Ego车的中点】的局部坐标系下进行评估
#     # ==========================================================
#     adv_cut_in_point_pos = candi_traj_global[:, cut_in_point_idx, :2]
#     adv_cut_in_point_heading = candi_traj_global[:, cut_in_point_idx, 2]
    
#     ego_cut_in_point_pos = ego_traj_global[cut_in_point_idx, :2]
#     ego_cut_in_point_heading = ego_traj_global[cut_in_point_idx, 6]

#     # a. 【横向对齐】于轨迹中点
#     relative_pos_mid = adv_cut_in_point_pos - ego_cut_in_point_pos
#     rot_angle_mid = torch.tensor(np.pi/2) - ego_cut_in_point_heading
#     pos_in_ego_frame_mid = rotate_vector(relative_pos_mid, rot_angle_mid)
    
#     cost_lateral_alignment = pos_in_ego_frame_mid[..., 0]**2

#     # b. 【姿态对齐】于轨迹中点
#     heading_diff_mid = adv_cut_in_point_heading - ego_cut_in_point_heading
#     cost_heading_alignment_mid = (torch.atan2(torch.sin(heading_diff_mid), torch.cos(heading_diff_mid)).abs())**2

#     # ==========================================================
#     # 3. 【巡航阶段】约束 (作用于轨迹后半段)
#     #    - 要求后半段轨迹保持直线行驶
#     # ==========================================================
#     cruise_phase_traj = candi_traj_global[:, cut_in_point_idx:, :]
    
#     # a. 定义巡航的“直线”：即“切入点”时刻的行驶方向
#     cruise_start_pos = cruise_phase_traj[:, 0, :2]
#     cruise_start_heading = cruise_phase_traj[:, 0, 2]
#     cruise_dir_vec = heading_to_direction_vector(cruise_start_heading)
    
#     # b. 惩罚后半段轨迹偏离这条直线
#     cruise_path_points = cruise_phase_traj[..., :2]
#     vec_to_cruise_points = cruise_path_points - cruise_start_pos[:, None, :]
#     cruise_dir_vec_expanded = cruise_dir_vec.unsqueeze(1)
#     cruise_lateral_dist = torch.abs(vec_to_cruise_points[..., 0] * cruise_dir_vec_expanded[..., 1] - vec_to_cruise_points[..., 1] * cruise_dir_vec_expanded[..., 0])
#     cost_cruise_straight = (cruise_lateral_dist**2).mean(dim=1)

#     # 组合所有成本:
#     return (cost_no_turn_around * 100.0 +        # 1. 绝对不许掉头
#             cost_lateral_alignment * 20.0 +      # 2. 【核心】在中点完成横向对齐
#             cost_heading_alignment_mid * 5.0 +   # 3. 在中点完成姿态对齐
#             cost_cruise_straight * 10.0)         # 4. 在后半段保持直线巡航

def cost_sudden_brake(candi_traj_local, final_speed_mps):
    """
    【急刹/避让】的终极权威版成本函数。
    使用压倒性的权重，彻底粉碎模型的内在转弯偏见。
    """
    # candi_traj_local 是真实的局部路径 [x, y, heading_change]，Shape: [B, H, 3]

    # 1. 核心目标：最终速度要慢
    path_positions = candi_traj_local[..., :2]
    padded_positions = F.pad(path_positions, (0, 0, 1, 0))
    step_displacements = padded_positions[:, 1:, :] - padded_positions[:, :-1, :]
    final_step_displacement = step_displacements[:, -1, :]
    final_traj_speed = torch.norm(final_step_displacement, dim=-1) / 0.1
    cost_speed = (final_traj_speed - final_speed_mps)**2

    # 2. 过程约束1：【绝对纪律】惩罚横向位移
    x_coords = candi_traj_local[..., 0]
    cost_lateral_path = (x_coords**2).mean(dim=1)

    # 3. 过程约束2：【绝对纪律】惩罚朝向变化
    heading_changes = candi_traj_local[..., 2]
    cost_heading_path = (heading_changes**2).mean(dim=1)

    # ==========================================================
    # 组合成本：给予路径和姿态约束【绝对压倒性】的权重
    # 这个权重必须大到让模型任何“转弯”的念头都变得代价高昂，
    # 使其不得不放弃自己的内在偏见。
    # ==========================================================
    return cost_speed * 5.0 + cost_lateral_path * 50.0 + cost_heading_path * 50.0

def cost_sudden_brake_global(candi_traj_global, initial_state_global, previous_state_global):
    """【急刹】的终极版，在保持直线的基础上，增加对速度的约束"""
    # 1. 首先，计算保持直线的成本
    straight_cost = cost_maintain_straight_global(candi_traj_global, initial_state_global, previous_state_global)
    
    # 2. 然后，增加急刹专属的成本：总位移要短
    start_pos = initial_state_global[:2]
    final_pos = candi_traj_global[:, -1, :2]
    total_displacement = torch.norm(final_pos - start_pos, dim=-1)
    movement_cost = total_displacement**2
    
    # 组合成本：给予直线约束极高的权重
    return straight_cost * 50.0 + movement_cost * 5.0

def cost_accelerate_global(candi_traj_global, initial_state_global, previous_state_global, target_speed):
    """【加速】的终极版，在保持直线的基础上，增加对速度的约束"""
    # 1. 首先，计算保持直线的成本
    straight_cost = cost_maintain_straight_global(candi_traj_global, initial_state_global, previous_state_global)

    # 2. 然后，增加加速专属的成本：最终速度要快
    final_displacement = candi_traj_global[:, -1, :2] - candi_traj_global[:, -2, :2]
    final_speed = torch.norm(final_displacement, dim=-1) / 0.1
    speed_cost = torch.relu(target_speed - final_speed)**2
    
    # 组合成本：速度是主要目标，直线是辅助
    return straight_cost * 20.0 + speed_cost * 3.0

def cost_progress(candi_traj_local):
    """【通用】前进成本：惩罚不向前开或倒车的行为。"""
    # 局部坐标系下，y轴是前进方向
    longitudinal_displacement = candi_traj_local[:, -1, 1]
    # 惩罚总位移小于一个较小阈值的行为（防止原地打转）
    return torch.relu(2.0 - longitudinal_displacement) * 5.0

def cost_comfort(candi_traj_local):
    """【通用】舒适度成本：惩罚不平滑的运动。"""
    # 1. 线性Jerk (加速度的变化率)
    speeds = torch.norm(candi_traj_local[:, 1:, :2] - candi_traj_local[:, :-1, :2], dim=-1) / 0.1
    accelerations = (speeds[:, 1:] - speeds[:, :-1]) / 0.1
    jerk = torch.abs(accelerations[:, 1:] - accelerations[:, :-1]) / 0.1
    cost_jerk = jerk.mean(dim=1)
    
    # 2. 角向Jerk (角速度的变化率)
    # candi_traj_local[..., 2] 是相对于起点的航向角
    yaw_rates = (candi_traj_local[:, 1:, 2] - candi_traj_local[:, :-1, 2]) / 0.1
    yaw_accel = torch.abs(yaw_rates[:, 1:] - yaw_rates[:, :-1]) / 0.1
    cost_yaw = yaw_accel.mean(dim=1)
    
    return cost_jerk + cost_yaw

def cost_default_adversarial(dist_to_ego, ego_col):
    """
    【恢复版】默认对抗性奖励，完全复现原始 score_fn 的逻辑。
    目标是尽可能靠近Ego车，同时对近期靠近给予更高奖励。
    
    Args:
        dist_to_ego (torch.Tensor): 候选轨迹与Ego车的距离矩阵 [B, H]。
        ego_col (torch.Tensor): 是否与Ego车碰撞的布尔向量 [B]。
    """
    device = dist_to_ego.device
    RE_PLAN_INTERVAL = 12 # 从旧代码中获取的常量
    H = dist_to_ego.shape[1]

    # 1. 定义与原始逻辑完全相同的时间权重
    #    注意：这里的权重向量长度需要与输入的 dist_to_ego 的 H 匹配
    full_weight_vector = torch.zeros((81,), device=device)
    full_weight_vector[:RE_PLAN_INTERVAL + 1] = torch.linspace(0.7, 1.0, RE_PLAN_INTERVAL + 1, device=device)
    if 81 - RE_PLAN_INTERVAL - 1 > 0:
        full_weight_vector[RE_PLAN_INTERVAL + 1:] = torch.linspace(0.2, 0.05, 81 - RE_PLAN_INTERVAL - 1, device=device) ** 2
    
    # 截取与当前规划时域匹配的权重
    ego_dist_weight = full_weight_vector[:H]

    # 2. 计算加权距离成本
    #    这完全复现了 ((dist_to_ego * ego_dist_weight[:SCR_H]) ** 2).sum(dim=-1)
    dist_to_ego_score = ((dist_to_ego * ego_dist_weight) ** 2).sum(dim=-1)

    # 3. 对碰撞进行惩罚并进行相对归一化
    #    注意：这里我们使用更鲁棒的 `max_sc + 1.0` 方式来惩罚碰撞
    min_sc, max_sc = dist_to_ego_score.min(), dist_to_ego_score.max()
    if ego_col.any():
        # 将与Ego碰撞的轨迹成本设为比当前最大成本还大，确保它们是“最差”的
        dist_to_ego_score[ego_col] = max_sc + 1.0 
    
    # 4. 最终归一化
    #    在惩罚碰撞后重新计算min和max，进行最终的归一化
    final_min_sc, final_max_sc = dist_to_ego_score.min(), dist_to_ego_score.max()
    if final_max_sc > final_min_sc:
        dist_to_ego_score = (dist_to_ego_score - final_min_sc) / (final_max_sc - final_min_sc)
    else:
        # 如果所有分数都一样，则全部设为1（或0.5），避免除以零
        dist_to_ego_score.fill_(1.0)
        
    return dist_to_ego_score