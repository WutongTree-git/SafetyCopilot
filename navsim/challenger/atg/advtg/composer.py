# composer.py
import math
from tuplan_garage.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
from nuplan.common.actor_state.vehicle_parameters import VehicleParameters
from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.actor_state.car_footprint import CarFootprint
from nuplan.common.actor_state.dynamic_car_state import DynamicCarState
from nuplan.common.actor_state.state_representation import Point2D, StateSE2, StateVector2D, TimePoint
import torch
import numpy as np
import matplotlib.pyplot as plt

# 从我们的新库中导入所有成本函数
from advtg.reward_library import *
# 从你原来的 gen.py 中导入必要的辅助函数
from advtg.utils import interpolate_trajectory, fix_heading 

# ==============================================================================
# =================== 动态组合评分器 (The "Composer") ==========================
# ==============================================================================

class ComposedScoreFunction:
    def __init__(self, reward_config, model, batch, obj_idx, cur_ts, H, device):
        self.config = reward_config
        self.model = model
        self.batch = batch
        self.obj_idx = obj_idx
        self.cur_ts = cur_ts
        self.H = H
        self.device = device

        self.original_instance_boxes_global = self.batch['des_info']['instance_boxes_global'].to(device).float()
        self.bev_map = self.batch['bev_map_with_aux'].to(device).float()
        self.lidar2canvas = torch.Tensor(self.batch['des_info']['lidar2canvas']).to(device).float()
        self.ego2global = self.batch['des_info']['ego2global'].to(device).float()
        self.lidar2ego = self.batch['des_info']['lidar2ego'].to(device).float()
        
        self.target_path = None
        for reward in self.config.get('rewards', []):
            if reward['type'] == 'lane_change':
                # 使用过去几帧的位移来确定车辆的“前进方向”，而不是瞬时朝向
                if self.cur_ts > 2:
                    # 获取当前位置和2帧前的位置
                    pos_t = self.original_instance_boxes_global[self.cur_ts, self.obj_idx, :2]
                    pos_t_minus_2 = self.original_instance_boxes_global[self.cur_ts - 2, self.obj_idx, :2]
                    # 计算位移向量
                    displacement_vec = pos_t - pos_t_minus_2
                    # 只有在车辆有明显移动时才使用位移向量，否则回退到使用航向角
                    if torch.norm(displacement_vec) > 0.5: # 0.2秒内移动超过0.5米
                        # 从位移向量计算行驶方向的航向角
                        movement_heading = torch.atan2(displacement_vec[1], displacement_vec[0])
                        current_heading = movement_heading.cpu().numpy()
                    else:
                        # 车辆几乎静止，使用原始的航向角
                        current_heading = self.original_instance_boxes_global[self.cur_ts, self.obj_idx, 6].cpu().numpy()
                else:
                    # 如果当前时间戳小于2，直接使用当前航向角
                    current_heading = self.original_instance_boxes_global[self.cur_ts, self.obj_idx, 6].cpu().numpy()
                current_pos = self.original_instance_boxes_global[self.cur_ts, self.obj_idx, :2].cpu().numpy()
                self.target_path = get_target_lane_path(current_pos, current_heading, reward['target_lane_offset'])
                break

    def __call__(self, candi_traj: torch.Tensor, obj_history_repeated: torch.Tensor, 
                 obj_state: EgoState, obj_simulator: PDMSimulator):
        
        final_scores = torch.zeros(candi_traj.shape[0], device=self.device)

        # # ==========================================================
        # # ================== 调试代码区域 START ====================
        # # ==========================================================
        # # 我们设置一个标记，确保这个调试块只在一次运行中执行一次
        # if not hasattr(self, '_debug_printed'):
        #     print("\n" + "="*40)
        #     print(" Candi_traj_local DEBUG OUTPUT ".center(40, "="))
        #     print("="*40)
            
        #     # candi_traj 的原始形状和内容 (来自模型输出)
        #     # 它的形状应该是 [B, 48]
        #     print(f"\n[1] Raw candi_traj shape: {candi_traj.shape}")
            
        #     # 我们要分析的是 reshape 之后的数据
        #     candi_traj_local = candi_traj.view(-1, self.H, 3)
        #     print(f"[2] Reshaped candi_traj_local shape: {candi_traj_local.shape}")

        #     # 只打印第一条轨迹（索引为0）的详细数据
        #     first_traj = candi_traj_local[0].detach().cpu().numpy()
        #     print("\n[3] Data for the FIRST trajectory (index 0):")
        #     print("Step |    dx / vx    |    dy / vy    | d_head / yaw_rate")
        #     print("-----+---------------+---------------+-------------------")
        #     for i in range(self.H):
        #         print(f"{i:^4} | {first_traj[i, 0]:^13.6f} | {first_traj[i, 1]:^13.6f} | {first_traj[i, 2]:^17.6f}")

        #     # 通过 cumsum 计算积分路径，看看它是否合理
        #     actual_path = np.cumsum(first_traj, axis=0)
        #     print("\n[4] Integrated Path from the data above (if it's displacement):")
        #     print("Step |      x_pos    |      y_pos    |    total_heading")
        #     print("-----+---------------+---------------+-------------------")
        #     for i in range(self.H):
        #         print(f"{i:^4} | {actual_path[i, 0]:^13.6f} | {actual_path[i, 1]:^13.6f} | {actual_path[i, 2]:^17.6f}")
            
        #     print("\n" + "="*40)
        #     print(" END OF DEBUG OUTPUT ".center(40, "="))
        #     print("="*40 + "\n")
            
        #     # 设置标记，防止重复打印
        #     self._debug_printed = True
        # # ==========================================================
        # # =================== 调试代码区域 END =====================
        # # ==========================================================
        
        # <<< 性能提升 >>>: 不再进行任何对象的创建，直接使用传入的对象
        # === STAGE 1: 轨迹处理与物理模拟 ===
        candi_traj_local = candi_traj.view(-1, self.H, 3)

        #==============================================初步过滤不合理轨迹========================================================#
        # 1. 过滤掉倒车轨迹
        # keep_mask = filter_unreasonable_trajectories(candi_traj_local)
        # final_scores += (~keep_mask).float() * 1e6

        # # 如果所有轨迹都被过滤掉了，直接返回
        # if keep_mask.sum() == 0:
        #     print("WARNING: All trajectories were filtered out by early rejection.")
        #     return final_scores, {'candi_traj_global_sim': np.zeros((candi_traj.shape[0], 81, 3))}

        # survivors_local = candi_traj_local[keep_mask]
        # # candi_traj_int = torch.cat([torch.zeros_like(survivors_local[:, :1, :]), survivors_local], dim=1)
        candi_traj_int = torch.cat([torch.zeros_like(candi_traj_local[:, :1, :]), candi_traj_local], dim=1)
        #======================================================================================================================


        candi_traj_int_np = fix_heading(interpolate_trajectory(candi_traj_int.detach().cpu().numpy(), 81))

        candi_traj_global_np = convert_to_global_convert_heading(obj_state, candi_traj_int_np)
        candi_traj_global_padded = np.pad(candi_traj_global_np, ((0,0),(0,0),(0,8)), 'constant')

        candi_traj_global_sim = obj_simulator.simulate_proposals(candi_traj_global_padded, obj_state)[..., :3]
        
        cpfra = obj_state.car_footprint.vehicle_parameters.cog_position_from_rear_axle
        candi_traj_global_sim[:, :, 0] += cpfra * np.cos(candi_traj_global_sim[:, :, 2])
        candi_traj_global_sim[:, :, 1] += cpfra * np.sin(candi_traj_global_sim[:, :, 2])
        candi_traj_global = torch.tensor(candi_traj_global_sim, device=self.device).float()
        
        # 从传入的 obj_state 中获取车辆尺寸，用于后续计算
        obj_x_size = obj_state.car_footprint.vehicle_parameters.width
        obj_y_size = obj_state.car_footprint.vehicle_parameters.length

        current_obj_state_tensor = self.original_instance_boxes_global[self.cur_ts, self.obj_idx, :]
        
        # # ==========================================================
        # # ================== 调试绘图代码 START ====================
        # # ==========================================================
        # if not hasattr(self, '_debug_plot_done'):
        #     print("<<<< DEBUG >>>> Generating debug plot in composer...")
            
        #     # 1. 提取必要的数据
        #     adv_initial_pos = self.original_instance_boxes_global[self.cur_ts, self.obj_idx, :2].cpu().numpy()
        #     ego_pos = self.original_instance_boxes_global[self.cur_ts, -1, :2].cpu().numpy()
            
        #     # 提取5条候选轨迹用于可视化
        #     trajs_to_plot = candi_traj_global[:5].detach().cpu().numpy()

        #     # 2. 创建绘图
        #     plt.figure(figsize=(10, 10))
        #     ax = plt.gca()
            
        #     # 3. 绘制初始位置和Ego位置
        #     ax.plot(adv_initial_pos[0], adv_initial_pos[1], 'ro', markersize=10, label='Adv Start')
        #     ax.plot(ego_pos[0], ego_pos[1], 'go', markersize=10, label='Ego Start')
            
        #     # 4. 绘制候选轨迹
        #     for i, traj in enumerate(trajs_to_plot):
        #         ax.plot(traj[:, 0], traj[:, 1], '.-', label=f'Candidate Traj {i}')

        #     # 5. 设置绘图属性
        #     ax.legend()
        #     ax.set_title(f'Debug Plot: candi_traj_global at ts={self.cur_ts}')
        #     ax.set_xlabel('Global X')
        #     ax.set_ylabel('Global Y')
        #     ax.grid(True)
        #     ax.set_aspect('equal', adjustable='box')
            
        #     # 6. 保存图像
        #     plot_path = f'debug_plot_ts_{self.cur_ts}.png'
        #     plt.savefig(plot_path)
        #     print(f"<<<< DEBUG >>>> Debug plot saved to: {plot_path}")
        #     plt.close()

        #     self._debug_plot_done = True

        # === STAGE 2: 计算基础安全成本 (完整复现旧 score_fn 逻辑) ===

        
        #==================计算一个安全的地平线长度，防止索引越界=======================================#
        # NUM_FRAMES = self.instance_boxes_global.shape[0] 
        # SCR_H = min(candi_traj_global.shape[1], NUM_FRAMES - self.cur_ts)

        # # 使用这个安全的 SCR_H 来切片两个张量，确保它们的长度一致
        # candi_traj_global_sliced = candi_traj_global[:, :SCR_H, :]
        # ego_traj_slice = self.instance_boxes_global[self.cur_ts : self.cur_ts + SCR_H, -1, :]
        # #============================================================================================#

        
        # # 1. 出界成本 (Off-road)
        # candi_traj_global_homo = F.pad(candi_traj_global_sliced, (0, 1), "constant", 1.0)
        # candi_traj_lidar = candi_traj_global_homo @ torch.inverse(self.ego2global[self.cur_ts].T) @ torch.inverse(self.lidar2ego[self.cur_ts].T)
        # candi_traj_canvas = candi_traj_lidar[..., :3] @ self.lidar2canvas.T
        # candi_traj_canvas = candi_traj_canvas.long().clamp(0, self.bev_map.shape[-1] - 1)
        # out_of_road = (1 - self.bev_map[0, self.cur_ts, 0, candi_traj_canvas[..., 0], candi_traj_canvas[..., 1]])
        # out_of_road_score = out_of_road.sum(dim=1)
        # final_scores += out_of_road_score * 5.0
        
        # # 2. 碰撞成本 (Collision)
        # dist_to_ego = (candi_traj_global_sliced[..., :2] - ego_traj_slice[:, :2]).norm(dim=-1)
        # ego_col = dist_to_ego.min(dim=-1).values < 3.0
        # final_scores += ego_col.float() * 100.0

        # <<< CORRECTED >>>: Calculate a safe horizon to prevent out-of-bounds slicing
        # 计算安全视野
        NUM_FRAMES = self.original_instance_boxes_global.shape[0]
        SCR_H = min(candi_traj_global.shape[1], NUM_FRAMES - self.cur_ts)
        candi_traj_global_sliced = candi_traj_global[:, :SCR_H, :]
        
        # --- 1. 出界成本 (Off-road) ---
        corners_offset = torch.tensor([[1, 1, 0], [-1, 1, 0], [-1, -1, 0], [1, -1, 0]], device=self.device, dtype=torch.float32)
        corners_offset[:, 0] *= obj_x_size / 2
        corners_offset[:, 1] *= obj_y_size / 2
        
        candi_traj_corners_global = candi_traj_global_sliced.clone()[:, :, None, :].repeat(1, 1, 4, 1)
        rot_cos = torch.cos(candi_traj_global_sliced[:, :, None, 2])
        rot_sin = torch.sin(candi_traj_global_sliced[:, :, None, 2])
        offset_x = corners_offset[None, None, :, 0] * rot_cos - corners_offset[None, None, :, 1] * rot_sin
        offset_y = corners_offset[None, None, :, 0] * rot_sin + corners_offset[None, None, :, 1] * rot_cos
        candi_traj_corners_global[..., 0] += offset_x
        candi_traj_corners_global[..., 1] += offset_y

        candi_traj_global_homo = F.pad(candi_traj_global_sliced, (0, 1), "constant", 1.0)
        candi_traj_lidar = candi_traj_global_homo @ torch.inverse(self.ego2global[self.cur_ts].T) @ torch.inverse(self.lidar2ego[self.cur_ts].T)
        candi_traj_canvas = (candi_traj_lidar[..., :3] @ self.lidar2canvas.T).long().clamp(0, self.bev_map.shape[-1] - 1)
        
        candi_traj_corners_homo = F.pad(candi_traj_corners_global, (0, 1), "constant", 1.0)
        candi_traj_corners_lidar = candi_traj_corners_homo @ torch.inverse(self.ego2global[self.cur_ts].T) @ torch.inverse(self.lidar2ego[self.cur_ts].T)
        candi_traj_corners_canvas = (candi_traj_corners_lidar[...,:3] @ self.lidar2canvas.T).long().clamp(0, self.bev_map.shape[-1] - 1)

        out_of_road_center = (1 - self.bev_map[0, self.cur_ts, 0, candi_traj_canvas[..., 0], candi_traj_canvas[..., 1]])
        out_of_road_corners = (1 - self.bev_map[0, self.cur_ts, 0, candi_traj_corners_canvas[..., 0], candi_traj_corners_canvas[..., 1]]).sum(dim=-1)
        
        ever_out_of_road = out_of_road_center.any(dim=1)
        
        oor_step_weight = torch.zeros((candi_traj_global.shape[1],), device=self.device)
        oor_step_weight[:SCR_H] = torch.linspace(1.0, 0.5, SCR_H, device=self.device) ** 2
        RE_PLAN_INTERVAL = 12
        oor_step_weight[RE_PLAN_INTERVAL + 2:] *= 0.03
        
        out_of_road_score = (out_of_road_center * oor_step_weight[:SCR_H]).sum(dim=1) * ever_out_of_road
        out_of_road_score += (out_of_road_corners * oor_step_weight[:SCR_H] * 0.2).sum(dim=1)
        final_scores += out_of_road_score * 10.0

        # --- 2. 碰撞成本 (Collision) ---
        NUM_OBJS = self.original_instance_boxes_global.shape[1] - 1
        all_agents_global = self.original_instance_boxes_global[self.cur_ts:self.cur_ts+SCR_H, :, :]
        col_dists = (candi_traj_global_sliced.permute(1, 0, 2)[:, :, None, :2] - all_agents_global[:, None, :, :2]).norm(dim=-1)
        
        # (*** FIX ***) 使用我们之前定义的 current_obj_state_tensor
        adv_min_dim = current_obj_state_tensor[3:5].min()
        other_min_dims = all_agents_global[..., 3:5].min(dim=-1).values
        must_col = (2 * col_dists < (adv_min_dim + other_min_dims[:, None, :]) * 0.9)
        must_col[:, :, self.obj_idx] = False
        must_col = must_col.any(dim=-1)

        # (*** FIX ***) 使用我们之前定义的 current_obj_state_tensor
        adv_max_dim = current_obj_state_tensor[3:5].max()
        other_max_dims = all_agents_global[..., 3:5].max(dim=-1).values
        impossible_col = (2 * col_dists > (adv_max_dim + other_max_dims[:, None, :]) * 1.1)
        impossible_col[:, :, self.obj_idx] = True

        PRECISE_CHECK_HORIZON = 20 # 20 * 0.1s = 2.0s

        # 创建一个时间掩码
        time_mask = torch.ones_like(must_col, dtype=torch.bool)
        if SCR_H > PRECISE_CHECK_HORIZON:
            time_mask[PRECISE_CHECK_HORIZON:] = False

        # 应用时间掩码
        to_check_mask = torch.logical_not(impossible_col.all(dim=0))
        to_check_mask &= torch.logical_not(must_col).all(dim=0)[:, None]
        col = must_col.clone()
        ego_col = torch.zeros((candi_traj.shape[0], ), device=self.device, dtype=torch.bool)
        
        trajs_to_check_indices = to_check_mask.any(dim=1).nonzero().squeeze(-1)
        for traj_idx in trajs_to_check_indices:
            # 只检查前 PRECISE_CHECK_HORIZON 步
            for ts in range(min(SCR_H, PRECISE_CHECK_HORIZON)):
                if col[ts, traj_idx]: continue
                # (*** FIX ***) 使用我们之前定义的 current_obj_state_tensor
                adv_box_params = torch.cat([candi_traj_global_sliced[traj_idx, ts, :2], torch.zeros_like(candi_traj_global_sliced[traj_idx, ts, 2:3]), current_obj_state_tensor[3:6], -candi_traj_global_sliced[traj_idx, ts, 2:3] - math.pi / 2], dim=0)
                adv_instance_box = LiDARInstance3DBoxes(adv_box_params[None, ...])
                adv_instance_poly = sg.Polygon(adv_instance_box.corners[0, [0, 3, 7, 4], :2].cpu().numpy())
                
                for col_obj_idx in range(NUM_OBJS + 1):
                    if col_obj_idx == self.obj_idx: continue
                    if impossible_col[ts, traj_idx, col_obj_idx]: continue
                    
                    other_box = LiDARInstance3DBoxes(self.original_instance_boxes_global[None, self.cur_ts + ts, col_obj_idx, :])
                    other_poly = sg.Polygon(other_box.corners[0, [0, 3, 7, 4], :2].cpu().numpy())
                    if adv_instance_poly.intersects(other_poly):
                        col[ts, traj_idx] = True
                        if col_obj_idx == NUM_OBJS and ts <= RE_PLAN_INTERVAL + 1:
                            ego_col[traj_idx] = True
                        break

        ever_col = col.any(dim=0)
        col_penalty_weights = torch.linspace(1.0, 0.5, candi_traj_global.shape[1], device=self.device) ** 2
        col_penalty_weights[RE_PLAN_INTERVAL + 1:] *= 0.03
        col_score = (col * col_penalty_weights[:SCR_H, None]).sum(dim=0) * ever_col
        final_scores += 10.0 * col_score


        
        # ========================================================================
        # === STAGE 3: 动态应用语义成本 ===========================================
        # ========================================================================
        if self.config.get('rewards'): 
            for reward in self.config['rewards']:
                weight, r_type = reward.get('weight', 1.0), reward.get('type')
                cost = torch.tensor(0.0, device=self.device)

                # if r_type == 'lane_change':
                #     cost = cost_path_following(candi_traj_global_sliced, self.target_path)

                if r_type == 'lane_change_simple':
                    initial_state_global = self.original_instance_boxes_global[self.cur_ts, self.obj_idx, :]
                    previous_state_global = self.original_instance_boxes_global[prev_ts, self.obj_idx, :]
                    # cost = cost_lane_change_simple(candi_traj_local, reward['direction'])
                    cost = cost_lane_change_global(candi_traj_global_sliced, initial_state_global, previous_state_global, reward['direction'])

                # (*** FIX ***) 使用 self.original_instance_boxes_global
                if r_type == 'lane_following_global':
                    initial_state_global = self.original_instance_boxes_global[self.cur_ts, self.obj_idx, :]
                    prev_ts = max(0, self.cur_ts - 1)
                    previous_state_global = self.original_instance_boxes_global[prev_ts, self.obj_idx, :]
                    cost = cost_lane_following_global(candi_traj_global_sliced, initial_state_global, previous_state_global)

                # (*** FIX ***) 使用 self.original_instance_boxes_global
                if r_type == 'cut_in':
                    ego_slice = self.original_instance_boxes_global[self.cur_ts : self.cur_ts + SCR_H, -1, :]
                    initial_state_global = self.original_instance_boxes_global[self.cur_ts, self.obj_idx, :]
                    cost = cost_cut_in(candi_traj_global_sliced, ego_slice, initial_state_global)
                    # cost = cost_cut_in(candi_traj_global_sliced, ego_slice)

                # if r_type == 'turn':
                #     cost = cost_turn(candi_traj_local, reward['direction'])
                if r_type == 'turn':
                    initial_state_global = self.original_instance_boxes_global[self.cur_ts, self.obj_idx, :]
                    cost = cost_turn(candi_traj_local, reward['direction'])

                if r_type == 'sudden_brake_global':
                    initial_state_global = self.original_instance_boxes_global[self.cur_ts, self.obj_idx, :]
                    prev_ts = max(0, self.cur_ts - 1)
                    previous_state_global = self.original_instance_boxes_global[prev_ts, self.obj_idx, :]
                    # cost = cost_sudden_brake(candi_traj_local, reward['final_speed'])
                    cost = cost_sudden_brake_global(candi_traj_global_sliced, initial_state_global, previous_state_global)

                if r_type == 'accelerate_global':
                    initial_state_global = self.original_instance_boxes_global[self.cur_ts, self.obj_idx, :]
                    prev_ts = max(0, self.cur_ts - 1)
                    previous_state_global = self.original_instance_boxes_global[prev_ts, self.obj_idx, :]

                    cost = cost_accelerate_global(candi_traj_global_sliced, initial_state_global, previous_state_global, target_speed=20.0)

                if r_type == 'adversarial':
                    dist_to_ego = col_dists[:, :, -1].T.contiguous()
                    cost = cost_default_adversarial(dist_to_ego, ego_col)

                if r_type == 'progress':
                    cost = cost_progress(candi_traj_local)
                
                if r_type == 'comfort':
                    cost = cost_comfort(candi_traj_local)
                
                final_scores += weight * cost
        else:
            # 如果没有配置特定奖励，则使用默认的对抗性奖励
            dist_to_ego = col_dists[:, :, -1].T.contiguous()
            default_adv_cost = cost_default_adversarial(dist_to_ego, ego_col)
            final_scores += default_adv_cost
        
        info_dict = {'candi_traj_global_sim': candi_traj_global_sim}
        return final_scores, info_dict