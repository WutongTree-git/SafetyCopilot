# import numpy as np
# import casadi as ca
# from navsim.common.dataclasses import Trajectory
# from nuplan.common.actor_state.ego_state import EgoState
# from nuplan.common.actor_state.state_representation import StateSE2
# from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

# class MPCReplanner:
#     """
#     【V4 防加速优化版】MPC轨迹重规划器
#     策略：非对称纵向约束 (The Leash Strategy)。
#     1. 同步轨迹长度为8帧。
#     2. 引入非对称代价：严厉惩罚"超前"，鼓励"滞后"(减速)。
#     3. 施加速度上限约束，禁止比原始轨迹跑得快。
#     """
#     def __init__(self, N=8, dt=0.5): # <--- 修改1: N改为8
#         self.N = N
#         self.dt = dt
#         self.L = 2.8 # 轴距
        
#         # --- 权重配置 (V4调整) ---
#         # 1. 轨迹追踪
#         self.w_lat_error = 200.0      # 横向：像磁铁一样吸在参考线上
#         self.w_heading_error = 100.0  # 航向：严禁车头乱扭
        
#         # [V4 核心] 非对称纵向权重
#         self.w_lon_ahead = 5000.0     # 超前惩罚：极高！绝对不允许比原轨迹跑得远
#         self.w_lon_behind = 0.1       # 滞后惩罚：极低。鼓励减速/停车
        
#         # 2. 舒适性与动作
#         self.w_accel = 0.1         
#         self.w_jerk = 0.1          
#         self.w_steer = 500.0          # 转向惩罚极高
#         self.w_steer_rate = 200.0     # 锁死转向变化
        
#         # 3. 安全
#         self.w_collision = 10000.0    # 碰撞惩罚：最高优先级

#         # 车辆几何
#         self.ego_width = 2.0
#         self.ego_length = 4.5
#         # 安全缓冲距离 (米)
#         self.safety_margin = 1.0 

#     def _vehicle_model(self, state, control):
#         """运动学自行车模型"""
#         x, y, v, theta = state[0], state[1], state[2], state[3]
#         a, delta = control[0], control[1]
        
#         x_next = x + v * ca.cos(theta) * self.dt
#         y_next = y + v * ca.sin(theta) * self.dt
#         v_next = v + a * self.dt
#         theta_next = theta + v / self.L * ca.tan(delta) * self.dt
#         return ca.vertcat(x_next, y_next, v_next, theta_next)

#     def plan(self, initial_ego_state: EgoState, adv_traj_global: np.ndarray, reference_traj_global: np.ndarray) -> Trajectory:
#         opti = ca.Opti()
        
#         # 状态变量: [x, y, v, theta]
#         X = opti.variable(4, self.N + 1)
#         # 控制变量: [accel, steer_angle]
#         U = opti.variable(2, self.N)
        
#         cost = 0
        
#         # 1. 初始状态约束
#         init_v = np.hypot(
#             initial_ego_state.dynamic_car_state.center_velocity_2d.x,
#             initial_ego_state.dynamic_car_state.center_velocity_2d.y
#         )
#         init_pose = initial_ego_state.rear_axle
#         opti.subject_to(X[:, 0] == ca.vertcat(init_pose.x, init_pose.y, init_v, init_pose.heading))
        
#         # 2. 参考轨迹处理 (Warm Start & Padding)
#         # 确保参考轨迹长度足够
#         if len(reference_traj_global) < self.N + 1:
#             padding = np.repeat(reference_traj_global[-1:], self.N + 1 - len(reference_traj_global), axis=0)
#             ref_traj_padded = np.vstack([reference_traj_global, padding])
#         else:
#             ref_traj_padded = reference_traj_global[:self.N+1]
        
#         # 计算参考轨迹的速度 profile (用于限制最大速度)
#         ref_vels = np.linalg.norm(np.diff(ref_traj_padded[:, :2], axis=0), axis=1) / self.dt
#         ref_vels = np.append(ref_vels, ref_vels[-1]) # 补齐长度

#         # Warm Start
#         opti.set_initial(X[0, :], ref_traj_padded[:, 0])
#         opti.set_initial(X[1, :], ref_traj_padded[:, 1])
#         opti.set_initial(X[2, :], init_v) 
#         opti.set_initial(X[3, :], ref_traj_padded[:, 2])
#         opti.set_initial(U, 0)

#         # 3. 循环构建 Cost 和 Constraints
#         for k in range(self.N):
#             # 动力学约束
#             opti.subject_to(X[:, k+1] == self._vehicle_model(X[:, k], U[:, k]))
            
#             # --- [V4 核心] 非对称误差惩罚 ---
#             # 参考点
#             x_ref, y_ref = ref_traj_padded[k+1, 0], ref_traj_padded[k+1, 1]
#             theta_ref = ref_traj_padded[k+1, 2]
            
#             # 误差向量
#             dx = X[0, k+1] - x_ref
#             dy = X[1, k+1] - y_ref
            
#             # 投影误差
#             # err_lon > 0 表示比参考点跑得远（超前）
#             # err_lon < 0 表示比参考点跑得近（滞后/减速）
#             err_lon = dx * ca.cos(theta_ref) + dy * ca.sin(theta_ref)
#             err_lat = -dx * ca.sin(theta_ref) + dy * ca.cos(theta_ref)
#             err_head = X[3, k+1] - theta_ref
            
#             # Cost 1: 强横向约束 + 强航向约束
#             cost += self.w_lat_error * ca.sumsqr(err_lat)
#             cost += self.w_heading_error * ca.sumsqr(err_head)
            
#             # Cost 2: [关键] 非对称纵向约束
#             # 如果 err_lon > 0 (超前)，惩罚极大 (w_lon_ahead)
#             # 如果 err_lon < 0 (滞后)，惩罚极小 (w_lon_behind)
#             # 使用 ReLU 逻辑: fmax(0, x)
#             cost += self.w_lon_ahead * ca.sumsqr(ca.fmax(0, err_lon)) 
#             cost += self.w_lon_behind * ca.sumsqr(ca.fmax(0, -err_lon))

#             # [V4 新增] 速度硬约束：任何时刻规划速度不得明显超过参考速度
#             # 允许 1.0 m/s 的浮动，防止无解，但总体禁止加速超越
#             opti.subject_to(X[2, k+1] <= ref_vels[k+1] + 1.0)
            
#             # Cost 3: 避障
#             if k < len(adv_traj_global):
#                 adv_x, adv_y = adv_traj_global[k, 0], adv_traj_global[k, 1]
#                 ego_x, ego_y = X[0, k+1], X[1, k+1]
                
#                 dist_sq = (ego_x - adv_x)**2 + (ego_y - adv_y)**2
#                 safe_threshold_sq = (4.0 + self.safety_margin)**2 
                
#                 violation = ca.fmax(0, safe_threshold_sq - dist_sq)
#                 cost += self.w_collision * violation

#         # Cost 4: 动作正则化
#         cost += self.w_accel * ca.sumsqr(U[0, :])       
#         cost += self.w_steer * ca.sumsqr(U[1, :])       
#         cost += self.w_steer_rate * ca.sumsqr(ca.diff(U[1, :]))
        
#         # 4. 控制量边界约束
#         # 紧急刹车允许 -6.0
#         opti.subject_to(opti.bounded(-6.0, U[0, :], 2.0)) 
#         # 限制转向角
#         opti.subject_to(opti.bounded(-0.5, U[1, :], 0.5))
#         # 锁死转向变化率，禁止抖动
#         opti.subject_to(opti.bounded(-0.05, ca.diff(U[1, :]), 0.05))

#         # 速度非负
#         opti.subject_to(X[2, :] >= 0)

#         # 5. 求解
#         solver_opts = {
#             'ipopt.print_level': 0, 
#             'print_time': 0, 
#             'ipopt.max_iter': 500,
#             'ipopt.acceptable_tol': 1e-4,
#         }
#         opti.solver('ipopt', solver_opts)

#         try:
#             sol = opti.solve()
#             planned_states_global = sol.value(X)
            
#             local_poses = convert_absolute_to_relative_se2_array(
#                 init_pose,
#                 planned_states_global[[0,1,3], 1:].T
#             )
#             return Trajectory(
#                 poses=local_poses,
#                 trajectory_sampling=TrajectorySampling(
#                     num_poses=self.N, 
#                     time_horizon=self.N*self.dt, 
#                     interval_length=self.dt
#                 )
#             )
#         except RuntimeError:
#             print(f"MPC Replanner failed! Collision likely unavoidable.")
#             return self._generate_emergency_brake_trajectory(initial_ego_state)

#     def _generate_emergency_brake_trajectory(self, initial_ego_state: EgoState) -> Trajectory:
#         """简单的备用策略：全力刹车"""
#         poses = []
#         v = initial_ego_state.dynamic_car_state.center_velocity_2d.x 
#         x, y, h = 0, 0, 0 
#         dt = self.dt
        
#         for _ in range(self.N):
#             dist = v * dt - 0.5 * 6.0 * dt**2 # -6m/s^2 刹车
#             if dist < 0: dist = 0
#             v = max(0, v - 6.0 * dt)
#             x += dist
#             poses.append([x, y, h])
            
#         return Trajectory(
#             poses=np.array(poses),
#             trajectory_sampling=TrajectorySampling(num_poses=self.N, time_horizon=self.N*dt, interval_length=dt)
#         )

# # --- 辅助函数：纯 NumPy 实现，无 StateSE2 依赖 ---
# def convert_absolute_to_relative_se2_array(origin: StateSE2, poses: np.ndarray) -> np.ndarray:
#     """
#     将全局坐标 (poses) 转换为相对于 origin 的局部坐标。
#     """
#     ox, oy, o_theta = origin.x, origin.y, origin.heading
    
#     relative_poses = np.zeros_like(poses)
    
#     dx = poses[:, 0] - ox
#     dy = poses[:, 1] - oy
    
#     c = np.cos(-o_theta)
#     s = np.sin(-o_theta)
    
#     relative_poses[:, 0] = dx * c - dy * s
#     relative_poses[:, 1] = dx * s + dy * c
    
#     relative_poses[:, 2] = poses[:, 2] - o_theta
#     relative_poses[:, 2] = np.arctan2(np.sin(relative_poses[:, 2]), np.cos(relative_poses[:, 2]))
    
#     return relative_poses

# import numpy as np
# import casadi as ca
# from navsim.common.dataclasses import Trajectory
# from nuplan.common.actor_state.ego_state import EgoState
# from nuplan.common.actor_state.state_representation import StateSE2
# from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

# class MPCReplanner:
#     """
#     【V5 影子模式优化版】MPC轨迹重规划器
#     策略：
#     1. 紧致跟随：大幅提高滞后惩罚，解决"停车不走"问题。
#     2. 严格限速：规划速度绝不超过原始端到端轨迹速度，解决"冲出去"问题。
#     3. 安全底线：利用极高的碰撞权重作为最后一道墙。
#     """
#     def __init__(self, N=8, dt=0.5):
#         self.N = N
#         self.dt = dt
#         self.L = 2.8 # 轴距
        
#         # --- 权重配置 (V5 调整) ---
        
#         # 1. 轨迹追踪 (横向与航向：死死咬住原轨迹形状)
#         self.w_lat_error = 200.0      
#         self.w_heading_error = 100.0  
        
#         # 2. 纵向追踪 (关键修改)
#         # 允许滞后(减速)，但不允许"躺平"。
#         self.w_lon_ahead = 2000.0     # 超前惩罚：依然很高，禁止瞎加速
#         self.w_lon_behind = 20.0      # [核心修改] 滞后惩罚：大幅提高 (原0.1)。
#                                       # 作用：迫使车辆只要没撞，就得往前挪，尽可能接近原轨迹终点。
        
#         # 3. 舒适性 (稍微降低，紧急避险时舒适性次要)
#         self.w_accel = 0.5         
#         self.w_jerk = 0.1          
#         self.w_steer = 500.0          # 依然锁死转向，只做纵向博弈
#         self.w_steer_rate = 200.0     
        
#         # 4. 安全 (绝对统治地位)
#         self.w_collision = 50000.0    # [核心修改] 提高碰撞惩罚，确保它是"硬墙"

#         # 车辆几何
#         self.ego_width = 2.0
#         self.ego_length = 4.5
#         # 安全缓冲距离 (米)
#         self.safety_margin = 1.5 # 稍微增大一点安全余量

#     def _vehicle_model(self, state, control):
#         """运动学自行车模型"""
#         x, y, v, theta = state[0], state[1], state[2], state[3]
#         a, delta = control[0], control[1]
        
#         x_next = x + v * ca.cos(theta) * self.dt
#         y_next = y + v * ca.sin(theta) * self.dt
#         v_next = v + a * self.dt
#         theta_next = theta + v / self.L * ca.tan(delta) * self.dt
#         return ca.vertcat(x_next, y_next, v_next, theta_next)

#     def plan(self, initial_ego_state: EgoState, adv_traj_global: np.ndarray, reference_traj_global: np.ndarray) -> Trajectory:
#         opti = ca.Opti()
        
#         # 状态变量: [x, y, v, theta]
#         X = opti.variable(4, self.N + 1)
#         # 控制变量: [accel, steer_angle]
#         U = opti.variable(2, self.N)
        
#         cost = 0
        
#         # 1. 初始状态约束
#         init_v = np.hypot(
#             initial_ego_state.dynamic_car_state.center_velocity_2d.x,
#             initial_ego_state.dynamic_car_state.center_velocity_2d.y
#         )
#         init_pose = initial_ego_state.rear_axle
#         opti.subject_to(X[:, 0] == ca.vertcat(init_pose.x, init_pose.y, init_v, init_pose.heading))
        
#         # 2. 参考轨迹处理 (Warm Start & Padding)
#         if len(reference_traj_global) < self.N + 1:
#             padding = np.repeat(reference_traj_global[-1:], self.N + 1 - len(reference_traj_global), axis=0)
#             ref_traj_padded = np.vstack([reference_traj_global, padding])
#         else:
#             ref_traj_padded = reference_traj_global[:self.N+1]
        
#         # 计算参考轨迹的速度 profile
#         # 注意：这里计算的是参考轨迹各点的瞬时速度
#         d_pos = np.diff(ref_traj_padded[:, :2], axis=0)
#         ref_vels = np.linalg.norm(d_pos, axis=1) / self.dt
#         ref_vels = np.append(ref_vels, ref_vels[-1]) # 补齐长度

#         # Warm Start
#         opti.set_initial(X[0, :], ref_traj_padded[:, 0])
#         opti.set_initial(X[1, :], ref_traj_padded[:, 1])
#         opti.set_initial(X[2, :], init_v) 
#         opti.set_initial(X[3, :], ref_traj_padded[:, 2])
#         opti.set_initial(U, 0)

#         # 3. 循环构建 Cost 和 Constraints
#         for k in range(self.N):
#             # 动力学约束
#             opti.subject_to(X[:, k+1] == self._vehicle_model(X[:, k], U[:, k]))
            
#             # --- 误差计算 ---
#             x_ref, y_ref = ref_traj_padded[k+1, 0], ref_traj_padded[k+1, 1]
#             theta_ref = ref_traj_padded[k+1, 2]
            
#             dx = X[0, k+1] - x_ref
#             dy = X[1, k+1] - y_ref
            
#             # 投影误差
#             err_lon = dx * ca.cos(theta_ref) + dy * ca.sin(theta_ref) # 纵向：>0超前，<0滞后
#             err_lat = -dx * ca.sin(theta_ref) + dy * ca.cos(theta_ref)
#             err_head = X[3, k+1] - theta_ref
            
#             # Cost 1: 轨迹形状维持 (不许乱打方向)
#             cost += self.w_lat_error * ca.sumsqr(err_lat)
#             cost += self.w_heading_error * ca.sumsqr(err_head)
            
#             # Cost 2: 纵向进度博弈
#             # 这里的逻辑是：
#             # 如果超前(err_lon>0)，罚 2000分 -> 绝对禁止
#             # 如果滞后(err_lon<0)，罚 20分   -> 鼓励跟上，但如果遇到障碍物(罚50000)，20分就算了，认罚停车
#             cost += self.w_lon_ahead * ca.sumsqr(ca.fmax(0, err_lon)) 
#             cost += self.w_lon_behind * ca.sumsqr(ca.fmax(0, -err_lon))

#             # [V5 核心约束] 严格限速
#             # 重规划的速度 必须 <= 原规划速度。
#             # 删除了之前的 +1.0 缓冲，防止图一那种"借道加速"导致碰撞的情况
#             opti.subject_to(X[2, k+1] <= ref_vels[k+1])
            
#             # Cost 3: 避障
#             if k < len(adv_traj_global):
#                 adv_x, adv_y = adv_traj_global[k, 0], adv_traj_global[k, 1]
#                 ego_x, ego_y = X[0, k+1], X[1, k+1]
                
#                 dist_sq = (ego_x - adv_x)**2 + (ego_y - adv_y)**2
#                 # 安全半径 = (车长/2 + 缓冲)^2。车长4.5，半车2.25。加缓冲1.5 -> 3.75
#                 # 简化为圆模型，半径取 4.0m 左右比较安全
#                 safe_threshold_sq = (3.5 + self.safety_margin)**2 
                
#                 # 软约束：一旦进入安全半径，Cost 爆炸
#                 violation = ca.fmax(0, safe_threshold_sq - dist_sq)
#                 cost += self.w_collision * violation

#         # Cost 4: 动作平滑
#         cost += self.w_accel * ca.sumsqr(U[0, :])       
#         cost += self.w_steer * ca.sumsqr(U[1, :])       
#         cost += self.w_steer_rate * ca.sumsqr(ca.diff(U[1, :]))
        
#         # 4. 边界约束
#         opti.subject_to(opti.bounded(-6.0, U[0, :], 2.0)) # 允许急刹
#         opti.subject_to(opti.bounded(-0.5, U[1, :], 0.5))
#         opti.subject_to(opti.bounded(-0.05, ca.diff(U[1, :]), 0.05)) # 锁死转向率
#         opti.subject_to(X[2, :] >= 0)

#         # 5. 求解
#         solver_opts = {
#             'ipopt.print_level': 0, 
#             'print_time': 0, 
#             'ipopt.max_iter': 500,
#             'ipopt.acceptable_tol': 1e-4,
#         }
#         opti.solver('ipopt', solver_opts)

#         try:
#             sol = opti.solve()
#             planned_states_global = sol.value(X)
            
#             local_poses = convert_absolute_to_relative_se2_array(
#                 init_pose,
#                 planned_states_global[[0,1,3], 1:].T
#             )
#             return Trajectory(
#                 poses=local_poses,
#                 trajectory_sampling=TrajectorySampling(
#                     num_poses=self.N, 
#                     time_horizon=self.N*self.dt, 
#                     interval_length=self.dt
#                 )
#             )
#         except RuntimeError:
#             print(f"MPC Replanner failed! Collision likely unavoidable.")
#             return self._generate_emergency_brake_trajectory(initial_ego_state)

#     def _generate_emergency_brake_trajectory(self, initial_ego_state: EgoState) -> Trajectory:
#         """兜底策略：抱死刹车"""
#         poses = []
#         v = initial_ego_state.dynamic_car_state.center_velocity_2d.x 
#         x, y, h = 0, 0, 0 
#         dt = self.dt
        
#         for _ in range(self.N):
#             # 最大制动 -8 m/s^2
#             dist = v * dt - 0.5 * 8.0 * dt**2 
#             if dist < 0: dist = 0
#             v = max(0, v - 8.0 * dt)
#             x += dist
#             poses.append([x, y, h])
            
#         return Trajectory(
#             poses=np.array(poses),
#             trajectory_sampling=TrajectorySampling(num_poses=self.N, time_horizon=self.N*dt, interval_length=dt)
#         )

# def convert_absolute_to_relative_se2_array(origin: StateSE2, poses: np.ndarray) -> np.ndarray:
#     ox, oy, o_theta = origin.x, origin.y, origin.heading
#     relative_poses = np.zeros_like(poses)
#     dx = poses[:, 0] - ox
#     dy = poses[:, 1] - oy
#     c = np.cos(-o_theta)
#     s = np.sin(-o_theta)
#     relative_poses[:, 0] = dx * c - dy * s
#     relative_poses[:, 1] = dx * s + dy * c
#     relative_poses[:, 2] = poses[:, 2] - o_theta
#     relative_poses[:, 2] = np.arctan2(np.sin(relative_poses[:, 2]), np.cos(relative_poses[:, 2]))
#     return relative_poses

import numpy as np
import casadi as ca
from navsim.common.dataclasses import Trajectory
from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.actor_state.state_representation import StateSE2
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

class MPCReplanner:
    """
    【V9 最终解脱版】MPC轨迹重规划器
    策略修正：
    1. 解除时间锁：删除 v[t] <= ref_v[t] 的硬约束，允许滞后时加速追赶。
    2. 位置围栏：利用不对称权重（超前罚分 >> 滞后罚分）来防止 Overshoot。
    3. 极限逼近：安全余量设为 0，允许紧贴前车。
    """
    def __init__(self, N=8, dt=0.5):
        self.N = N
        self.dt = dt
        self.L = 2.8 
        
        # 1. 轨迹追踪 (横向是绝对底线)
        # 只要偏离参考线超过几厘米，Cost 就要爆炸
        # [调整] 200.0 -> 20000.0 (提升100倍)
        self.w_lat_error = 20000.0      
        
        # [调整] 100.0 -> 5000.0 (提升50倍)
        self.w_heading_error = 5000.0  
        
        # 2. 纵向策略 (保持推进力)
        self.w_lon_ahead = 5000.0     # 超前惩罚
        self.w_lon_behind = 500.0     # 滞后惩罚
        
        # 3. 动作策略
        self.w_accel = 0.1            
        self.w_jerk = 0.1          
        self.w_steer = 1000.0         # [调整] 进一步锁死转向，禁止打方向盘
        self.w_steer_rate = 500.0     
        
        # 4. 安全策略
        self.w_collision = 1000000.0  
        self.safety_margin = 0.5       

    def _vehicle_model(self, state, control):
        x, y, v, theta = state[0], state[1], state[2], state[3]
        a, delta = control[0], control[1]
        x_next = x + v * ca.cos(theta) * self.dt
        y_next = y + v * ca.sin(theta) * self.dt
        v_next = v + a * self.dt
        theta_next = theta + v / self.L * ca.tan(delta) * self.dt
        return ca.vertcat(x_next, y_next, v_next, theta_next)

    def plan(self, initial_ego_state: EgoState, adv_traj_global: np.ndarray, reference_traj_global: np.ndarray) -> Trajectory:
        opti = ca.Opti()
        
        X = opti.variable(4, self.N + 1)
        U = opti.variable(2, self.N)
        
        # [FIXED] 确保 cost 在最外层初始化
        cost = 0
        
        # 1. 初始状态
        init_v = np.hypot(
            initial_ego_state.dynamic_car_state.center_velocity_2d.x,
            initial_ego_state.dynamic_car_state.center_velocity_2d.y
        )
        init_pose = initial_ego_state.rear_axle
        opti.subject_to(X[:, 0] == ca.vertcat(init_pose.x, init_pose.y, init_v, init_pose.heading))
        
        # 2. 参考轨迹
        if len(reference_traj_global) < self.N + 1:
            padding = np.repeat(reference_traj_global[-1:], self.N + 1 - len(reference_traj_global), axis=0)
            ref_traj_padded = np.vstack([reference_traj_global, padding])
        else:
            ref_traj_padded = reference_traj_global[:self.N+1]
        
        # 计算参考速度
        d_pos = np.diff(ref_traj_padded[:, :2], axis=0)
        ref_vels = np.linalg.norm(d_pos, axis=1) / self.dt
        ref_vels = np.append(ref_vels, ref_vels[-1])

        # Warm Start
        opti.set_initial(X[0, :], ref_traj_padded[:, 0])
        opti.set_initial(X[1, :], ref_traj_padded[:, 1])
        opti.set_initial(X[2, :], ref_vels) 
        opti.set_initial(X[3, :], ref_traj_padded[:, 2])
        opti.set_initial(U, 0)

        # 3. 循环构建
        for k in range(self.N):
            opti.subject_to(X[:, k+1] == self._vehicle_model(X[:, k], U[:, k]))
            
            x_ref, y_ref = ref_traj_padded[k+1, 0], ref_traj_padded[k+1, 1]
            theta_ref = ref_traj_padded[k+1, 2]
            
            dx = X[0, k+1] - x_ref
            dy = X[1, k+1] - y_ref
            
            err_lon = dx * ca.cos(theta_ref) + dy * ca.sin(theta_ref)
            err_lat = -dx * ca.sin(theta_ref) + dy * ca.cos(theta_ref)
            err_head = X[3, k+1] - theta_ref
            
            # A. 追踪惩罚 (cost 累加)
            cost += self.w_lat_error * ca.sumsqr(err_lat)
            cost += self.w_heading_error * ca.sumsqr(err_head)
            
            # B. 纵向策略
            cost += self.w_lon_behind * ca.sumsqr(ca.fmax(0, -err_lon))
            cost += self.w_lon_ahead * ca.sumsqr(ca.fmax(0, err_lon)) 

            # C. 避障
            adv_idx = min(k, len(adv_traj_global) - 1)
            adv_x, adv_y = adv_traj_global[adv_idx, 0], adv_traj_global[adv_idx, 1]
            ego_x, ego_y = X[0, k+1], X[1, k+1]
            
            dist_sq = (ego_x - adv_x)**2 + (ego_y - adv_y)**2
            safe_threshold_sq = (3.5 + self.safety_margin)**2 
            
            violation = ca.fmax(0, safe_threshold_sq - dist_sq)
            cost += self.w_collision * violation

        # D. 动作成本
        cost += self.w_accel * ca.sumsqr(U[0, :])       
        cost += self.w_steer * ca.sumsqr(U[1, :])       
        cost += self.w_steer_rate * ca.sumsqr(ca.diff(U[1, :]))
        
        # 4. 边界 & 求解
        opti.minimize(cost) # [FIXED] 确保 minimize 被调用
        
        opti.subject_to(opti.bounded(-6.0, U[0, :], 2.0)) 
        opti.subject_to(opti.bounded(-0.5, U[1, :], 0.5))
        opti.subject_to(opti.bounded(-0.05, ca.diff(U[1, :]), 0.05))
        opti.subject_to(X[2, :] >= 0)

        solver_opts = {'ipopt.print_level': 0, 'print_time': 0, 'ipopt.max_iter': 500, 'ipopt.acceptable_tol': 1e-4}
        opti.solver('ipopt', solver_opts)

        try:
            sol = opti.solve()
            planned_states_global = sol.value(X)
            local_poses = convert_absolute_to_relative_se2_array(init_pose, planned_states_global[[0,1,3], 1:].T)
            return Trajectory(poses=local_poses, trajectory_sampling=TrajectorySampling(num_poses=self.N, time_horizon=self.N*self.dt, interval_length=self.dt))
        except RuntimeError:
            print(f"MPC Replanner failed! Collision likely unavoidable.")
            return self._generate_emergency_brake_trajectory(initial_ego_state)

    def _generate_emergency_brake_trajectory(self, initial_ego_state: EgoState) -> Trajectory:
        poses = []
        v = initial_ego_state.dynamic_car_state.center_velocity_2d.x 
        x, y, h = 0, 0, 0 
        dt = self.dt
        for _ in range(self.N):
            dist = v * dt - 0.5 * 8.0 * dt**2 
            if dist < 0: dist = 0
            v = max(0, v - 8.0 * dt)
            x += dist
            poses.append([x, y, h])
        return Trajectory(poses=np.array(poses), trajectory_sampling=TrajectorySampling(num_poses=self.N, time_horizon=self.N*dt, interval_length=dt))

def convert_absolute_to_relative_se2_array(origin: StateSE2, poses: np.ndarray) -> np.ndarray:
    ox, oy, o_theta = origin.x, origin.y, origin.heading
    relative_poses = np.zeros_like(poses)
    dx = poses[:, 0] - ox
    dy = poses[:, 1] - oy
    c = np.cos(-o_theta)
    s = np.sin(-o_theta)
    relative_poses[:, 0] = dx * c - dy * s
    relative_poses[:, 1] = dx * s + dy * c
    relative_poses[:, 2] = poses[:, 2] - o_theta
    relative_poses[:, 2] = np.arctan2(np.sin(relative_poses[:, 2]), np.cos(relative_poses[:, 2]))
    return relative_poses