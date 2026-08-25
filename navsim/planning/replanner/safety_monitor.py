import numpy as np
from shapely.geometry import Polygon
from nuplan.common.actor_state.state_representation import StateSE2

def is_ttc_violation_found(
    ego_traj: np.ndarray, 
    adv_traj: np.ndarray, 
    ego_dims: tuple, 
    adv_dims: tuple,
    is_in_intersection: bool = False # 新增参数，用于判断是否在交叉路口
) -> bool:
    """
    【最终版】检查自车轨迹与对抗轨迹之间是否存在TTC违例。
    该逻辑精确复现 PDMScorer._calculate_ttc 的核心思想：
    1. 对自车轨迹进行前向匀速投影。
    2. 检查投影后的多边形是否与未来时刻的对抗车辆多边形碰撞。
    3. 只考虑 "at-fault" 碰撞（即对抗车辆在自车前方）。
    
    Args:
        ego_traj (np.ndarray): 自车全局轨迹 [T, 3] (x, y, heading)
        adv_traj (np.ndarray): 对抗车全局轨迹 [T, 3] (x, y, heading)
        ego_dims (tuple): (length, width)
        adv_dims (tuple): (length, width)

    Returns:
        bool: 如果发现TTC违例（有碰撞风险），返回 True；否则返回 False。
    """
    num_steps = min(len(ego_traj), len(adv_traj))
    dt = 0.5  # NavSim 时间步长
    
    # PDMScorer的前向投影时间步，对应时间 0s, 1.5s, 3.0s, 4.5s
    # 我们复现这个逻辑，但只检查到5s内的风险
    projection_steps = [0, 3, 6, 9] # 对应 np.arange(0, 10, 3)

    # 遍历自车规划轨迹的每一个点
    for t_idx in range(num_steps - 1):
        
        # 1. 获取当前时刻的状态
        ego_state_t = ego_traj[t_idx]
        ego_pose_se2 = StateSE2(x=ego_state_t[0], y=ego_state_t[1], heading=ego_state_t[2])
        
        ego_velocity_vec = (ego_traj[t_idx+1, :2] - ego_traj[t_idx, :2]) / dt
        ego_speed = np.linalg.norm(ego_velocity_vec)
        if ego_speed < 0.005: # 如果自车几乎静止，跳过
            continue

        # 2. 对每一个前向投影时间点进行检查
        for proj_step in projection_steps:
            
            # --- 2a. 计算自车投影后的多边形 ---
            delta_s = proj_step * dt
            projected_ego_pos = ego_state_t[:2] + ego_velocity_vec * delta_s
            projected_ego_pose = np.array([projected_ego_pos[0], projected_ego_pos[1], ego_state_t[2]])
            projected_ego_poly = _create_polygon(projected_ego_pose, ego_dims)

            # --- 2b. 获取对应未来时刻的对抗车辆多边形 ---
            future_t_idx = t_idx + proj_step
            if future_t_idx >= num_steps:
                continue
            
            adv_state_future = adv_traj[future_t_idx]
            adv_pose_se2_future = StateSE2(x=adv_state_future[0], y=adv_state_future[1], heading=adv_state_future[2])
            adv_poly_future = _create_polygon(adv_state_future, adv_dims)

            # --- 3. 检查碰撞 和 "过错方" 逻辑 ---
            if projected_ego_poly.intersects(adv_poly_future):
                # 复现PDMScorer的"at-fault"逻辑
                # 条件1: 对抗车辆在自车前方
                cond1 = is_agent_ahead(ego_pose_se2, adv_pose_se2_future)
                # 条件2: 在交叉路口，且对抗车辆不在自车后方
                cond2 = is_in_intersection and not is_agent_behind(ego_pose_se2, adv_pose_se2_future)

                if cond1 or cond2:
                    # 发现一次违例，即可立即返回True
                    return True
                    
    # 如果所有检查都通过，则没有发现违例
    return False

# --- Helper Functions (从 nuplan 中借鉴并简化) ---

def _create_polygon(pose: np.ndarray, dims: tuple) -> Polygon:
    """根据位姿和尺寸创建Shapely多边形"""
    center_x, center_y, heading = pose
    length, width = dims
    
    corners = np.array([
        [-length / 2, -width / 2], [-length / 2, +width / 2],
        [+length / 2, +width / 2], [+length / 2, -width / 2],
    ])
    
    rot_matrix = np.array([
        [np.cos(heading), -np.sin(heading)],
        [np.sin(heading),  np.cos(heading)],
    ])
    
    transformed_corners = corners @ rot_matrix.T + np.array([center_x, center_y])
    return Polygon(transformed_corners)

def is_agent_ahead(ego_pose: StateSE2, agent_pose: StateSE2) -> bool:
    """检查agent是否在ego前方"""
    relative_pose = ego_pose.inverse() * agent_pose
    return relative_pose.x > 0

def is_agent_behind(ego_pose: StateSE2, agent_pose: StateSE2) -> bool:
    """检查agent是否在ego后方"""
    relative_pose = ego_pose.inverse() * agent_pose
    return relative_pose.x < 0