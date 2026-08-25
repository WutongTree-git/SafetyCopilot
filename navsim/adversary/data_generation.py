import torch
import numpy as np
import shapely.geometry as sg
from shapely.affinity import rotate, translate
from typing import List, Dict, Optional, Tuple
from tqdm import tqdm
import copy
import sys
import os
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d

# 假设文件在 navsim/adversary/ 目录下
current_dir = os.path.dirname(os.path.abspath(__file__))
# 计算 atg 根目录: .../SafetyCopilot/navsim/challenger/atg
atg_root = os.path.abspath(os.path.join(current_dir, "../challenger/atg"))
if atg_root not in sys.path:
    sys.path.insert(0, atg_root)

project_root = os.path.abspath(os.path.join(current_dir, "../.."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from navsim.challenger.atg.advtg.dmodel import AdvKinematicDiffusionModel 
from navsim.challenger.atg.advtg.Scene_Cond_Diff.con_dmodel import VerletStandardizer
from navsim.adversary.reward_library import (
    cost_cut_in,
    cost_sudden_brake_global,
    cost_lane_following_global,
)
from navsim.common.dataclasses import Scene
from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
from nuplan.common.actor_state.state_representation import StateSE2
from nuplan.common.actor_state.vehicle_parameters import VehicleParameters
from nuplan.common.actor_state.car_footprint import CarFootprint
from nuplan.common.actor_state.dynamic_car_state import DynamicCarState
from nuplan.common.actor_state.state_representation import StateVector2D, TimePoint
from nuplan.common.actor_state.ego_state import EgoState

class DataExtractionGenerator:
    def __init__(self, ckpt_path: str, device: str = "cuda"):
        self.device = torch.device(device)
        print(f"[DataGen] Loading Unconditional Model (Teacher) from {ckpt_path}...")
        
        # 【修正2】使用 dmodel.py 的参数 (无条件)
        self.model = AdvKinematicDiffusionModel(
            feature_dim=256,
            T=100,
            predictions_per_sample=16, 
            ckpt_path=None 
        ).to(self.device)
        
        ckpt = torch.load(ckpt_path, map_location=self.device)
        if 'state_dict' in ckpt:
            ckpt = ckpt['state_dict']
        self.model.load_state_dict(ckpt, strict=False)
        self.model.eval()
        
        self.standardizer = VerletStandardizer()
        
        # CEM 参数 (严格对齐 gen.py)
        self.H_MODEL = 16   
        self.H_SIM = 81     
        self.POP_SIZE = 256 
        self.CEM_ITERS = 5
        self.TOP_N = 20
        self.RE_PLAN_INTERVAL = 12 # 1.2s 用于权重衰减分割点


    def run_cem_one_shot(
        self, 
        scene: Scene, 
        token: str,
        target_agent_id: str, 
        start_time_idx: int, 
        label_config: Dict
    ) -> Optional[Dict]:
        """
        核心流程：
        1. 提取历史 (NavSim 4帧 -> 补全为 5帧 -> Global 7D)
        2. 提取条件 (用于保存训练数据)
        3. CEM 循环 (生成 -> 评分 -> 优选 -> 变异)
        4. 返回 Top-N 数据包
        """
        
        # 1. 提取历史 (5帧)
        history_global_7d = self._extract_history_5_frames(scene, target_agent_id, start_time_idx)
        # 需要获取 initial_state_global
        if history_global_7d is None:
            print(f"[DataGen] History not found for agent {target_agent_id} at time {start_time_idx} in scene {scene.scene_metadata.scene_token}")
            return None
        origin_state_global = history_global_7d[-1]
        print(f"[DEBUG] history_global_7d shape: {history_global_7d.shape}") # 必须是 (5, 7)
        print(f"[DEBUG] history[0]: {history_global_7d[0]}")
        print(f"[DEBUG] history[-1]: {history_global_7d[-1]}")

        # 2. 提取条件
        dynamic_conditions = self._extract_dynamic_conditions(scene, target_agent_id, start_time_idx)
        if dynamic_conditions is None:
            return None

        # 3. Ego 未来轨迹 (用于评分，插值)
        ego_future_global_dense = self._get_interpolated_ego_future(scene, start_time_idx)

        # 4. 背景车
        neighbors_polygons = self._get_neighbor_polygons(scene, start_time_idx, target_agent_id)

        # 5. 仿真器初始化
        obj_state_for_sim, obj_simulator = self._setup_simulator(scene, target_agent_id, start_time_idx)

        # 6. 模型输入准备
        # 原始 Global History (numpy) -> Torch
        history_torch_global = torch.from_numpy(history_global_7d).float().to(self.device).unsqueeze(0) # (1, 5, 7)
        
        # 转换为模型需要的 Local 7D History
        # 模型期望输入是相对于当前时刻(t=-1)的局部坐标
        history_torch_local_7d = self._to_model_local_frame_7d(history_torch_global) # (1, 5, 7) 
        with torch.no_grad():
            state_features_1 = self.model.encode_scene_features(history_torch_local_7d) 
        
        # 扩展到 Batch Size
        state_features = (
            state_features_1[0].repeat_interleave(self.POP_SIZE, dim=0),
            state_features_1[1].repeat_interleave(self.POP_SIZE, dim=0)
        )
        # 用于 Verlet 积分的 History 也必须是 Local 的，并扩展 Batch
        history_batch_local = history_torch_local_7d.repeat_interleave(self.POP_SIZE, dim=0)


        # ================= CEM 主循环 =================
        noise_shape = (self.POP_SIZE, self.H_MODEL * 3)
        scores = None
        
        # 临时变量用于存每一轮的输出
        population_trajectories = None 
        
        # 用于保存最终结果的变量
        final_best_trajs_16_local = None
        final_best_trajs_81_global = None
        final_best_scores = None

        # 温度参数，gen.py 默认为 0.1
        temperature = 0.1 

        # 创建调试目录
        debug_dir = f"cem_debug_viz/{token}"

        for i in range(self.CEM_ITERS):
            # --- A. 采样 / 变异 ---
            if i == 0:
                noise = torch.randn(noise_shape, device=self.device)
            else:

                # 这里的 history_batch_local 就是 obj_history
                population_trajectories = self.model.standardizer.transform_features(history_batch_local, population_trajectories)

                # 【回归 gen.py 原始逻辑】: Softmax 加权重采样
                # 1. 计算概率：分数越低，概率越大
                probs = torch.nn.functional.softmax(-scores * temperature, dim=0)
                
                # 2. 处理 NaN (抄自 gen.py)
                if torch.isnan(probs).any():
                    probs = torch.ones_like(scores) / scores.numel()
                else:
                    probs = probs / probs.sum()
                
                # 3. 重采样：直接抽满 POP_SIZE (256) 个，这就保证了维度永远是 256
                indices = torch.multinomial(probs, self.POP_SIZE, replacement=True)
                population_trajectories = population_trajectories[indices]
                
                # 4. 变异 (Renoise)
                n_trunc_steps = int(np.linspace(5, 1, self.CEM_ITERS)[i])
                noise = self.model.renoise(population_trajectories, n_trunc_steps)

            # --- B. 生成 (Rollout 16点) ---
            population_trajectories, _, _ = self.model.rollout(
                state_features=state_features,
                ego_trajectory=noise,
                ego_agent_features=history_batch_local,
                scorer_fn=lambda x: (torch.zeros(x.shape[0]), {}),
                initial_rollout=(i==0),
                deterministic=False,
                n_trunc_steps=int(np.linspace(5, 1, self.CEM_ITERS)[i]) if i > 0 else 5
            )
            
            #================================================================================================#
            if i == 0 and label_config.get('label') == 'sudden_brake':
                # 1. 获取初始速度 (从 Local History 推断)
                # history_batch_local: (B, 5, 7) -> [0, -1, :2] 是原点(0,0), [0, -2, :2] 是上一帧
                hist_last = history_batch_local[0, -1, :2] # (0,0)
                hist_prev = history_batch_local[0, -2, :2]
                v0 = torch.norm(hist_last - hist_prev) / 0.5 # m/s
                
                # 2. 构造减速轨迹
                # NavSim 模型输出的时间点 (H_MODEL=16, 间隔 0.5s)
                time_steps = torch.linspace(0.5, 8.0, self.H_MODEL, device=self.device)
                a_brake = 3.0 # 减速度 5 m/s^2
                t_stop = v0 / a_brake
                
                # 计算位移 s(t)
                s_stop = v0 * t_stop - 0.5 * a_brake * t_stop**2
                dist_y = torch.where(
                    time_steps < t_stop,
                    v0 * time_steps - 0.5 * a_brake * time_steps**2,
                    s_stop
                )
                
                # 构造轨迹
                perfect_brake_traj = torch.zeros((self.H_MODEL, 3), device=self.device)
                perfect_brake_traj[:, 1] = dist_y
                
                # 【关键修复】展平并赋值
                population_trajectories[-20:] = perfect_brake_traj.reshape(-1)
            #==========================================================================================#

            # --- C. 转换与仿真 (16 Local -> 81 Global Sim) ---
            traj_16_local = population_trajectories.reshape(self.POP_SIZE, self.H_MODEL, 3)
            
            # 将 Local 轨迹转回 Global 用于评分
            # 需要用到 Global History 的最后一帧作为原点
            origin_state_global = history_global_7d[-1] 
            traj_16_global = self._batch_standard_local_to_global(traj_16_local, origin_state_global)
            
            # 插值到 81 点
            traj_81_global_initial = self._interpolate_to_81_points(traj_16_global, origin_state_global)
            
            # 准备仿真输入 (11维)
            traj_81_padded = np.zeros((self.POP_SIZE, self.H_SIM, 11))
            traj_81_padded[..., :3] = traj_81_global_initial.cpu().numpy()

            # 填充动力学参数 (防止 LQR 报错)
            traj_81_padded = self._populate_kinematics(traj_81_padded, dt=0.1)
            
            # 物理仿真
            try:
                simulated_states = obj_simulator.simulate_proposals(traj_81_padded, obj_state_for_sim)
                # 只需要取回 (x, y, heading) 用于评分
                traj_81_global_sim = torch.from_numpy(simulated_states[..., :3]).float().to(self.device)
            except Exception as e:
                print(f"[DataGen] Simulation failed: {e}")
                # 如果仿真失败，回退到使用运动学计算的轨迹（未仿真）
                traj_81_global_sim = traj_81_global_initial.float()
            print(f"  Simulated Traj (Global) Mean X: {traj_81_global_sim[...,0].mean():.4f}")
            # 【修复结束】

            # --- D. 评分 ---
            scores = self._calculate_scores( 
                traj_81_global_sim, 
                ego_future_global_dense, 
                neighbors_polygons,
                label_config=label_config, # 传入配置
                initial_state_global=origin_state_global, # 传入初始状态
                previous_state_global=history_global_7d[-2],
            )

            self._debug_plot_cem_iter(scene, traj_81_global_sim, scores, i, save_dir=debug_dir)
            print(f"[CEM Iter {i}] Score Min: {scores.min().item():.4f}, Max: {scores.max().item():.4f}, Mean: {scores.mean().item():.4f}")

        # ================= 提取 Top-N =================
        final_top_n = min(self.TOP_N, self.POP_SIZE)
        final_best_scores, top_indices = torch.topk(scores, k=final_top_n, largest=False)
        
        # 训练用: 16点 Standard Local (这是模型直接输出的，最纯净的数据)
        final_best_trajs_16_local = population_trajectories[top_indices].cpu().numpy()
        # 可视化用: 81点 Global Sim
        final_best_trajs_81_global = traj_81_global_sim[top_indices].cpu().numpy()
        final_best_scores = final_best_scores.cpu().numpy()

        generated_trajectories_info = []
        for k in range(final_top_n):
            generated_trajectories_info.append({
                'plan_timestamp': start_time_idx,
                'rank': k,
                'score': float(final_best_scores[k]),
                'dynamic_conditions': dynamic_conditions, 
                'future_trajectory_local_physical': final_best_trajs_16_local[k], # (48,)
                'future_trajectory_global_sim': final_best_trajs_81_global[k]
            })

        return {
            'scene_token': scene.scene_metadata.scene_token,
            'target_obj_idx': target_agent_id, 
            'attack_st_ts': start_time_idx,
            'semantic_label': label_config.get('label', 'default_adversarial'),
            'history_trajectory': history_global_7d,
            'final_full_trajectory_global': final_best_trajs_81_global[0],
            'generated_trajectories_info': generated_trajectories_info
        }

    def _calculate_scores(
        self, 
        traj_81_global, 
        ego_traj_dense, 
        neighbors_polygons, 
        label_config: Dict,  # 新增参数
        initial_state_global, # 新增参数: 对抗车初始状态 (numpy array 7D)
        previous_state_global,
    ):
        """
        Composer: 根据 label_config 动态组装 Cost。
        """
        score_device = traj_81_global.device
        score_dtype = traj_81_global.dtype
        initial_state_global = torch.as_tensor(
            initial_state_global, device=score_device, dtype=score_dtype
        )
        previous_state_global = torch.as_tensor(
            previous_state_global, device=score_device, dtype=score_dtype
        )
        total_scores = torch.zeros(traj_81_global.shape[0], device=score_device, dtype=score_dtype)
        label = label_config.get('label', 'lane_following')
        
        # 1. 行为特异性 Cost
        if label == 'cut_in':
            total_scores += cost_cut_in(traj_81_global, ego_traj_dense, self.device)
        elif label == 'sudden_brake':
            total_scores += cost_sudden_brake_global(
                traj_81_global, initial_state_global, previous_state_global
            )
        elif label == 'lane_following':
            total_scores += cost_lane_following_global(
                traj_81_global, initial_state_global, previous_state_global
            )
        else:
            # 默认直行
            total_scores += cost_lane_following_global(
                traj_81_global, initial_state_global, previous_state_global
            )
            
        return total_scores
    
    
    def _setup_simulator(self, scene: Scene, target_id: str, time_idx: int):
        """配置用于运动学检查的 PDM Simulator"""
        # 获取目标车尺寸
        frame = scene.frames[time_idx]
        idx = frame.annotations.track_tokens.index(target_id)
        box = frame.annotations.boxes[idx]
        # box: [x, y, z, l, w, h, yaw]
        l, w, h = box[3], box[4], box[5]
        
        # 1. VehicleParameters (包含 wheel_base 修复)
        param = VehicleParameters(
            width=w, 
            front_length=l * 0.5, 
            rear_length=l * 0.5,
            cog_position_from_rear_axle=l * 0.5, 
            wheel_base=l * 0.6,
            vehicle_name='adv', 
            vehicle_type='car', 
            height=h
        )
        
        # 2. 构建 Dummy EgoState
        ego_pose = frame.ego_status.ego_pose
        gx, gy, gh = self._navsim_local_to_global(box, ego_pose)
        
        state_se2 = StateSE2(gx, gy, gh)
        car_footprint = CarFootprint(state_se2, param)
        
        # 3. Dynamic State (使用位置参数修复)
        vel = frame.annotations.velocity_3d[idx] 
        speed = np.linalg.norm(vel[:2])
        
        dyn_state = DynamicCarState(
            0.0,                           # rear_axle_to_center_of_gravity
            StateVector2D(speed, 0.0),     # center_velocity_2d
            StateVector2D(0.0, 0.0)        # center_acceleration_2d
        )
        
        time_point = TimePoint(int(frame.timestamp))
        
        dummy_ego_state = EgoState(
            car_footprint=car_footprint,
            dynamic_car_state=dyn_state,
            tire_steering_angle=0.0,
            is_in_auto_mode=True,
            time_point=time_point
        )
        
        # 4. 初始化 Simulator (proposal_sampling 修复)
        # NavSim 的 TrajectorySampling 初始化通常需要 time_horizon
        sampling = TrajectorySampling(
            num_poses=81, 
            interval_length=0.1, 
            time_horizon=8.1
        )
        simulator = PDMSimulator(proposal_sampling=sampling)
        
        return dummy_ego_state, simulator
    

    def _extract_history_5_frames(self, scene: Scene, agent_id: str, time_idx: int) -> Optional[np.ndarray]:
        # <<< FINAL ROBUST HISTORY EXTRACTION (V5) >>>
        num_required_frames = 5
        
        print("\n" + "="*50)
        print(f"BRIDGE: V5 Extracting history for agent {agent_id} at t={time_idx}")

        raw_global_history = []
        # Look back a bit further to ensure we find a continuous track
        for i in range(num_required_frames * 2): 
            hist_idx = time_idx - i
            if hist_idx < 0: break
            
            frame = scene.frames[hist_idx]
            try:
                agent_idx_in_frame = frame.annotations.track_tokens.index(agent_id)
                
                box_ego_local_7d = frame.annotations.boxes[agent_idx_in_frame]
                ego_global_3d = frame.ego_status.ego_pose
                
                ego_heading = ego_global_3d[2]
                cos_h, sin_h = np.cos(ego_heading), np.sin(ego_heading)
                
                dx_global = box_ego_local_7d[0] * cos_h - box_ego_local_7d[1] * sin_h
                dy_global = box_ego_local_7d[0] * sin_h + box_ego_local_7d[1] * cos_h
                
                global_x = ego_global_3d[0] + dx_global
                global_y = ego_global_3d[1] + dy_global
                global_heading = ego_global_3d[2] + box_ego_local_7d[6]
                global_heading = np.arctan2(np.sin(global_heading), np.cos(global_heading))
                
                global_pose_7d = np.array([
                    global_x, global_y, box_ego_local_7d[2],
                    box_ego_local_7d[3], box_ego_local_7d[4], box_ego_local_7d[5],
                    global_heading
                ])
                raw_global_history.insert(0, global_pose_7d)

            except (ValueError, IndexError):
                if raw_global_history: break
                
        if len(raw_global_history) < 2:
            print("BRIDGE ERROR: Found less than 2 continuous history frames.")
            return None
        
        raw_global_history = np.array(raw_global_history)
        num_found_frames = len(raw_global_history)
        print(f"BRIDGE: Found {num_found_frames} continuous global historical frames.")

        challenger_history_7d = np.zeros((num_required_frames, 7), dtype=np.float64)
        
        if num_found_frames >= num_required_frames:
            challenger_history_7d = raw_global_history[-num_required_frames:]
        else:
            print(f"BRIDGE: Padding with constant velocity for the first {num_required_frames - num_found_frames} slots.")
            challenger_history_7d[num_required_frames - num_found_frames:] = raw_global_history
            
            # <<< CORE FIX for Extrapolation Logic >>>
            oldest_pose = raw_global_history[0]
            second_oldest_pose = raw_global_history[1]
            dt = 0.5 # NavSim frame interval
            # Velocity should be (new - old)
            velocity_vector = (second_oldest_pose - oldest_pose) / dt

            # Extrapolate backwards from the oldest point
            for i in range(num_required_frames - num_found_frames):
                # How many steps back from the oldest_pose are we?
                steps_back = (num_required_frames - num_found_frames) - i
                challenger_history_7d[i] = oldest_pose - velocity_vector * steps_back * dt
            # <<< END OF FIX >>>

        # print("BRIDGE: --- Final GLOBAL History to be sent to Service ---")
        # for i, pose in enumerate(challenger_history_7d):
        #     print(f"  t={i - (num_required_frames-1)}: x={pose[0]:.2f}, y={pose[1]:.2f}, heading={np.rad2deg(pose[6]):.1f}°")
        
        displacement = np.linalg.norm(challenger_history_7d[-1, :2] - challenger_history_7d[0, :2])
        print(f"BRIDGE: Total displacement in history: {displacement:.2f}m")
        print("="*50 + "\n")
        return challenger_history_7d

    def _extract_dynamic_conditions(self, scene: Scene, agent_id: str, time_idx: int) -> Optional[np.ndarray]:
        try:
            frame_curr = scene.frames[time_idx]
            adv_idx_curr = frame_curr.annotations.track_tokens.index(agent_id)
            
            # 提取在NavSim自车局部坐标系下的状态 (x-前向, y-左向)
            adv_state_local_navsim = frame_curr.annotations.boxes[adv_idx_curr]
            adv_vel_local_navsim = frame_curr.annotations.velocity_3d[adv_idx_curr][:2]
            
            adv_speed = np.linalg.norm(adv_vel_local_navsim)
            
            # NavSim 局部坐标 (x_fwd, y_left)
            navsim_x_fwd = adv_state_local_navsim[0]
            navsim_y_left = adv_state_local_navsim[1]
            
            navsim_vx_fwd = adv_vel_local_navsim[0]
            navsim_vy_left = adv_vel_local_navsim[1]

            # 相对位置(*** 核心修正：统一模型的“视角” ***)
            rel_pos_challenger_y_fwd = navsim_x_fwd
            rel_pos_challenger_x_right = -navsim_y_left
            
            # 相对速度:
            # 纵向速度保持不变
            rel_vel_challenger_y_fwd = navsim_vx_fwd
            rel_vel_challenger_x_right = -navsim_vy_left
            
            # 2) 关键：航向也要改基准（NavSim: 0 在 +X；模型期望：0 在 +Y）
            #    把零度从 +X 旋到 +Y，相当于减 π/2
            # rel_heading_std = adv_state_local_navsim[6] - np.pi/2
            # rel_heading_std = np.arctan2(np.sin(rel_heading_std), np.cos(rel_heading_std))  # 归一化到 [-pi, pi]
            rel_heading_std = adv_state_local_navsim[6] 
            rel_heading_std = np.arctan2(np.sin(rel_heading_std), np.cos(rel_heading_std))
            
            # 向量顺序必须与 data_prep.py 中一致:
            # adv_speed (1), rel_pos (2), rel_vel (2), rel_heading (1)
            print(f"COND xR={rel_pos_challenger_x_right:.2f}, yF={rel_pos_challenger_y_fwd:.2f}, "
                f"vxR={rel_vel_challenger_x_right:.2f}, vyF={rel_vel_challenger_y_fwd:.2f}, "
                f"dpsi={rel_heading_std:.2f}")
            

            # ==========================================================
            #               --- 消融实验控制区 ---
            # 通过注释/取消注释下面的行来选择要使用的条件
            # ==========================================================
            
            USE_SPEED   = True  # 是否使用对抗车自身速度
            USE_POS     = True  # 是否使用相对位置
            USE_VEL     = True  # 是否使用相对速度
            USE_HEADING = True  # 是否使用相对朝向

            # --- 2. 根据开关决定最终要输入模型的条件 ---
            cond_adv_speed   = adv_speed if USE_SPEED else 0.0
            cond_rel_pos_x   = rel_pos_challenger_x_right if USE_POS else 0.0
            cond_rel_pos_y   = rel_pos_challenger_y_fwd if USE_POS else 0.0
            cond_rel_vel_x   = rel_vel_challenger_x_right if USE_VEL else 0.0
            cond_rel_vel_y   = rel_vel_challenger_y_fwd if USE_VEL else 0.0
            cond_rel_heading = rel_heading_std if USE_HEADING else 0.0


            return np.array([
                cond_adv_speed, 
                cond_rel_pos_x, cond_rel_pos_y,
                cond_rel_vel_x, cond_rel_vel_y,
                cond_rel_heading
            ])

        except (ValueError, IndexError) as e:
            print(f"BRIDGE WARN: Failed to extract dynamic conditions. {e}")
            return None
        
    
    def _populate_kinematics(self, traj_11d: np.ndarray, dt: float = 0.1):
        """
        鲁棒的运动学计算，防止 LQR 崩溃。
        """
        # 0: x, 1: y, 2: heading
        # 3: velocity, 4: acceleration, 5: curvature
        
        # 1. 平滑位置 (简单的移动平均，减少噪声导致的剧烈导数)
        # 这一步可选，如果发现轨迹抖动厉害可以打开
        # traj_11d[..., :2] = self._smooth_trajectory(traj_11d[..., :2])

        # 2. 计算位移
        d_pos = np.diff(traj_11d[..., :2], axis=1) # (B, 80, 2)
        # 补全最后一个点
        d_pos = np.concatenate([d_pos, d_pos[:, -1:, :]], axis=1) 
        
        # 3. 计算距离和速度
        ds = np.linalg.norm(d_pos, axis=-1)
        # 【关键】限制最小速度，防止 LQR 除以零。NavSim场景车是动的，给一个微小底数
        velocity = ds / dt
        velocity = np.maximum(velocity, 0.1) # 最小速度 0.1 m/s
        
        # 4. 计算加速度
        d_vel = np.diff(velocity, axis=1)
        d_vel = np.concatenate([d_vel, d_vel[:, -1:]], axis=1)
        acceleration = d_vel / dt
        # 【关键】限制加速度范围，防止物理模拟崩溃 (-6 ~ +4 m/s^2)
        acceleration = np.clip(acceleration, -6.0, 4.0)

        # 5. 计算曲率
        headings = traj_11d[..., 2]
        d_theta = np.diff(headings, axis=1)
        # 解卷绕，处理 -pi/pi 跳变
        d_theta = np.arctan2(np.sin(d_theta), np.cos(d_theta))
        d_theta = np.concatenate([d_theta, d_theta[:, -1:]], axis=1)
        
        # Curvature = d_theta / ds
        curvature = np.zeros_like(d_theta)
        # 只有当位移足够大时才计算曲率，否则为0
        valid_mask = ds > 0.1 
        curvature[valid_mask] = d_theta[valid_mask] / ds[valid_mask]
        # 【关键】限制曲率范围 (对应最小转弯半径)
        curvature = np.clip(curvature, -0.5, 0.5)

        # 6. 填充
        traj_11d[..., 3] = velocity
        traj_11d[..., 4] = acceleration
        traj_11d[..., 5] = curvature
        
        return traj_11d

    def _to_standard_local_torch(self, history_global_torch):
        # 将 (B, T, 7) 的全局历史转换为 Standard Local 坐标 (B, T, 3)。
        origin_pos = history_global_torch[:, -1, :2] # (B, 2)
        origin_heading = history_global_torch[:, -1, 6] # (B, )
        # 旋转矩阵: rot = pi/2 - heading
        rot = torch.tensor(np.pi/2, device=self.device) - origin_heading
        cos_r = torch.cos(rot)
        sin_r = torch.sin(rot)

        # 1. 平移
        pos_trans = history_global_torch[..., :2] - origin_pos.unsqueeze(1)
        
        # 2. 旋转
        local_x = pos_trans[..., 0] * cos_r.unsqueeze(1) - pos_trans[..., 1] * sin_r.unsqueeze(1)
        local_y = pos_trans[..., 0] * sin_r.unsqueeze(1) + pos_trans[..., 1] * cos_r.unsqueeze(1)
        
        # 3. Heading 旋转
        local_h = history_global_torch[..., 6] + rot.unsqueeze(1)
        local_h = torch.atan2(torch.sin(local_h), torch.cos(local_h))

        return torch.stack([local_x, local_y, local_h], dim=-1)
    
    def _to_model_local_frame_7d(self, history_global_torch):
        """
        【新增核心函数】
        将 Global 7D History 转换为 Model 期望的 Local 7D History。
        Input: (B, T, 7) [x, y, z, l, w, h, yaw]
        Output: (B, T, 7)
        Transformation:
          1. Origin = Frame at T-1 (Current Time).
          2. Translate pos relative to Origin.
          3. Rotate pos and yaw such that Origin Yaw becomes +Y axis (90 deg).
             (Assuming data_prep logic: rot = pi/2 - origin_heading)
        """
        B, T, _ = history_global_torch.shape
        # Origin is the last frame
        origin_pos = history_global_torch[:, -1, :2] # (B, 2)
        origin_heading = history_global_torch[:, -1, 6] # (B, )
        
        # Rotation Matrix
        # logic: we want origin_heading to align with +Y (pi/2)
        # rot_angle = pi/2 - origin_heading
        rot_angle = torch.tensor(np.pi/2, device=self.device) - origin_heading
        c = torch.cos(rot_angle)
        s = torch.sin(rot_angle)
        
        # 1. Translate
        # pos: (B, T, 2)
        diff = history_global_torch[..., :2] - origin_pos.unsqueeze(1)
        
        # 2. Rotate Position
        # x' = x*c - y*s
        # y' = x*s + y*c
        local_x = diff[..., 0] * c.unsqueeze(1) - diff[..., 1] * s.unsqueeze(1)
        local_y = diff[..., 0] * s.unsqueeze(1) + diff[..., 1] * c.unsqueeze(1)
        
        # 3. Rotate Heading
        local_h = history_global_torch[..., 6] + rot_angle.unsqueeze(1)
        # Wrap angle
        local_h = torch.atan2(torch.sin(local_h), torch.cos(local_h))
        
        # 4. Reconstruct 7D
        # Keep dimensions 2,3,4,5 (z, l, w, h) unchanged
        history_local = history_global_torch.clone()
        history_local[..., 0] = local_x
        history_local[..., 1] = local_y
        history_local[..., 6] = local_h
        
        return history_local
    
    def _get_interpolated_ego_future(self, scene, start_idx, num_steps_required=81):
        """
        获取 Ego 未来轨迹，并插值为 0.1s 间隔。
        NavSim 只有 5s 数据 (10帧)。
        策略：只插值真实存在的 5s 数据，返回 (50, 3)。
        调用方需注意：返回的长度可能小于 num_steps_required。
        """
        frames = scene.frames[start_idx:]
        if len(frames) < 1: return np.zeros((0, 3))
        
        timestamps = np.array([f.timestamp for f in frames])
        timestamps = (timestamps - timestamps[0]) * 1e-6 # 0, 0.5, ... 5.0
        
        poses = np.array([f.ego_status.ego_pose for f in frames])
        poses[:, 2] = np.unwrap(poses[:, 2])
        
        # NavSim 只有 5s 数据。我们生成 0.1s 间隔的密集点
        # max_time = timestamps[-1] # 通常是 5.0s
        # num_points = int(max_time / 0.1) + 1 # 约 51 个点
        
        # 强制生成 0~5s 的 51 个点 (包含起点)
        # 或者为了对齐，我们生成尽可能多的点，直到数据结束
        duration = timestamps[-1]
        num_interp = int(duration / 0.1) + 1
        
        query_times = np.linspace(0, duration, num_interp)
        
        f_x = interp1d(timestamps, poses[:, 0], kind='linear', fill_value="extrapolate")
        f_y = interp1d(timestamps, poses[:, 1], kind='linear', fill_value="extrapolate")
        f_h = interp1d(timestamps, poses[:, 2], kind='linear', fill_value="extrapolate")
        
        ix = f_x(query_times)
        iy = f_y(query_times)
        ih = f_h(query_times)
        
        return np.stack([ix, iy, ih], axis=1)
        
    def _navsim_local_to_global(self, box_local, ego_pose):
        c, s = np.cos(ego_pose[2]), np.sin(ego_pose[2])
        gx = ego_pose[0] + box_local[0] * c - box_local[1] * s
        gy = ego_pose[1] + box_local[0] * s + box_local[1] * c
        gh = ego_pose[2] + box_local[6]
        return gx, gy, gh

    def _batch_standard_local_to_global(self, local_trajs, origin_state_global):
        """
        【修正后的逆变换】
        将 Local Trajectory (B, T, 3) 转回 Global。
        Inverse of _to_model_local_frame_7d.
        """
        origin_pos = origin_state_global[:2]
        origin_heading = origin_state_global[6]
        
        # Inverse rotation angle
        # Forward: angle = pi/2 - heading
        # Inverse: we need to rotate by -angle = heading - pi/2
        # Or simply constructs the inverse matrix.
        
        # Let's use the same angle definition:
        rot_angle = torch.tensor(np.pi/2, device=self.device) - origin_heading
        c = torch.cos(rot_angle)
        s = torch.sin(rot_angle)
        
        # local inputs
        lx = local_trajs[..., 0]
        ly = local_trajs[..., 1]
        lh = local_trajs[..., 2]
        
        # Inverse Rotation of Position
        # If [x'] = [c -s] [x]
        #    [y']   [s  c] [y]
        # Then [x] = [c  s] [x']
        #      [y]   [-s c] [y']
        
        gx_rel = lx * c + ly * s
        gy_rel = lx * (-s) + ly * c
        
        # Translate back
        global_x = gx_rel + origin_pos[0]
        global_y = gy_rel + origin_pos[1]
        
        # Inverse Rotation of Heading
        # h' = h + rot => h = h' - rot
        global_h = lh - rot_angle
        global_h = torch.atan2(torch.sin(global_h), torch.cos(global_h))
        
        return torch.stack([global_x, global_y, global_h], dim=-1)
    
    def _interpolate_to_81_points(self, traj_16_global, origin_state):
        """插值：起点(origin) -> 16关键点 -> 81点(10Hz)"""
        B, _, _ = traj_16_global.shape
        traj_cpu = traj_16_global.cpu().numpy()
        
        # 16点对应时间 (假设模型输出 0.5, 1.0 ... 8.0s)
        # 0.5s 间隔
        t_16 = np.linspace(0.5, 8.0, 16)
        
        # 目标时间轴 (0.1s 间隔, 共8.0s -> 81个点)
        t_81 = np.linspace(0, 8.0, 81)
        
        traj_81 = np.zeros((B, 81, 3))
        origin_pos = origin_state[:2]
        origin_h = origin_state[6]
        
        for b in range(B):
            # 在最前面插入起点 (t=0)
            full_x = np.concatenate(([origin_pos[0]], traj_cpu[b, :, 0]))
            full_y = np.concatenate(([origin_pos[1]], traj_cpu[b, :, 1]))
            full_h = np.concatenate(([origin_h], traj_cpu[b, :, 2]))
            full_t = np.concatenate(([0], t_16))
            
            f_x = interp1d(full_t, full_x, kind='linear', fill_value="extrapolate")
            f_y = interp1d(full_t, full_y, kind='linear', fill_value="extrapolate")
            
            # 角度解卷绕插值
            h_unwrapped = np.unwrap(full_h)
            f_h = interp1d(full_t, h_unwrapped, kind='linear', fill_value="extrapolate")
            
            traj_81[b, :, 0] = f_x(t_81)
            traj_81[b, :, 1] = f_y(t_81)
            traj_81[b, :, 2] = f_h(t_81)
            
        return torch.from_numpy(traj_81).float().to(self.device)
    
    def _get_neighbor_polygons(self, scene, time_idx, target_id):
        """获取当前帧除了 Ego 和 Target 之外的所有车辆多边形"""
        frame = scene.frames[time_idx]
        polys = []
        for i, token in enumerate(frame.annotations.track_tokens):
            if token == target_id: continue # 跳过自己
            if 'vehicle' not in frame.annotations.names[i]: continue
            
            box = frame.annotations.boxes[i] # [x, y, z, l, w, h, yaw]
            # 构造 Shapely Polygon
            # NavSim box 是中心点
            l, w, yaw = box[3], box[4], box[6]
            poly = sg.box(-l/2, -w/2, l/2, w/2)
            poly = rotate(poly, yaw, use_radians=True)
            poly = translate(poly, box[0], box[1])
            polys.append(poly)
        return polys

    def _debug_plot_cem_iter(self, scene, traj_global, scores, iter_idx, save_dir="cem_debug"):
        """
        绘制某一轮 CEM 的所有候选轨迹。
        traj_global: (B, T, 3) tensor
        scores: (B,) tensor
        """
        if not os.path.exists(save_dir):
            os.makedirs(save_dir, exist_ok=True)
            
        fig, ax = plt.subplots(figsize=(10, 10))
        
        # 1. 绘制地图和 Ground Truth (复用现有的绘图逻辑可能会循环导入，这里简单画一下)
        # 获取 Ego GT
        start_idx = scene.scene_metadata.num_history_frames - 1
        human_traj = scene.get_future_trajectory()
        ego_poses = human_traj.poses
        
        # 转换 Ego GT 到全局 (如果它不是全局的话，NavSim Trajectory 好像是相对的)
        # 为了简单，我们只画对抗轨迹的相对分布
        
        trajs_np = traj_global.cpu().numpy()
        scores_np = scores.cpu().numpy()
        
        # 归一化分数用于颜色映射 (分数越低越好 -> 颜色越红)
        min_s, max_s = scores_np.min(), scores_np.max()
        norm_scores = (scores_np - min_s) / (max_s - min_s + 1e-6)
        
        # 绘制所有轨迹
        # 我们只画前 50 条以避免太乱，或者画所有
        for i in range(len(trajs_np)):
            # 颜色：分数低的(好)用红色，分数高的(差)用蓝色/透明
            # cmap: 'coolwarm' (blue=low, red=high). We want low score -> red.
            # So we use 1 - norm_score
            color = plt.cm.jet(1.0 - norm_scores[i])
            alpha = 0.5 if norm_scores[i] < 0.2 else 0.1
            
            # 画 X-Y 平面
            ax.plot(trajs_np[i, :, 0], trajs_np[i, :, 1], color=color, alpha=alpha)
            
        # 标记起点
        start_x = trajs_np[0, 0, 0]
        start_y = trajs_np[0, 0, 1]
        ax.plot(start_x, start_y, 'ko', markersize=5, label="Start")
        
        ax.set_title(f"CEM Iter {iter_idx} - Min Score: {min_s:.1f}")
        ax.set_aspect('equal')
        
        # 保存
        token = scene.scene_metadata.scene_token
        fname = f"{save_dir}/{token}_iter_{iter_idx:02d}.png"
        plt.savefig(fname)
        plt.close()
