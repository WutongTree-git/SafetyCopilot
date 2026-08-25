from advtg.dmodel import AdvKinematicDiffusionModel
from advtg.ma import *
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
# 从我们新的模块中导入
from advtg.composer import ComposedScoreFunction
from advtg.kg_parser import parse_kg_subchain # 假设你把解析器也模块化了
from advtg.utils import *



EDITABLE_CLASSES = [0]     # 只考虑类别为0（通常是'car'）的物体

xbound = [-50.0, 50.0, 0.5]
ybound = [-50.0, 50.0, 0.5]

patch_h = ybound[1] - ybound[0]
patch_w = xbound[1] - xbound[0]

canvas_h = int(patch_h / ybound[2])
canvas_w = int(patch_w / xbound[2])

lidar2canvas = np.array([
    [canvas_h / patch_h, 0, canvas_h / 2],
    [0, canvas_w / patch_w, canvas_w / 2],
    [0, 0, 1]
])


#=============================evolving strategy===============================================================================================
#=================A. 寻找攻击发起点 -> B. 迭代优化生成轨迹 -> C. 应用并验证轨迹。=================================================================
#=============================================================================================================================================
# def run_es_on_mdd_scene(batch, model: AdvKinematicDiffusionModel, obj_idx: int, seed: int = 0, cem_iters: int = 20, temperature: float = 0.1, disable_ego_dis: bool = False):
# def run_es_on_mdd_scene(batch, model: AdvKinematicDiffusionModel, obj_idx: int,  st_ts: int, scene_identifier: str, seed: int = 0, cem_iters: int = 20, temperature: float = 0.1, disable_ego_dis: bool = False, top_n_to_return: int=10):
def run_es_on_mdd_scene(batch, model: AdvKinematicDiffusionModel, obj_idx: int,  st_ts: int, reward_config: dict, scene_identifier: str, seed: int = 0, cem_iters: int = 20, temperature: float = 0.1, disable_ego_dis: bool = False, top_n_to_return: int=10):
    '''
    :param batch: batch of data that is used as input of MagicDriveDiT
    :param model: model that is used to run the simulation
    :return: edited batch
    '''
    #######常量的定义#################
    LAUNCH_THRESHOLD = 25.0
    ES_POP_SIZE = 256  #CEM优化中的种群大小，即每次生成256条候选轨迹
    H = 16     #扩散模型一次生成16个点
    RE_PLAN_INTERVAL = 12    #重新规划的时间间隔（12 * 0.1s = 1.2秒）
    device = 'cuda'
    
    # set seed设置随机种子，保证结果可复现
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    bboxes: torch.Tensor = batch['bboxes_3d_data'][0].data['bboxes'] # (NUM_FRAMES, 1, NUM_OBJS, 8, 3)
    classes: torch.Tensor = batch['bboxes_3d_data'][0].data['classes'] # (NUM_FRAMES, 1, NUM_OBJS)
    bev_map: torch.Tensor = batch['bev_map_with_aux'] # (1, NUM_FRAMES, 8, CANVAS_H, CANVAS_W)
    odevice = bboxes.device
    bboxes = bboxes.to(device)
    classes = classes.to(device)
    bev_map = bev_map.to(device)
    NUM_FRAMES = bboxes.shape[0]
    NUM_OBJS = bboxes.shape[2]
    #这部分代码从batch的元数据中，为每一帧都计算出 LiDAR->Ego 和 Ego->Global 的4x4变换矩阵
    center_traj_lidar = bboxes[:, 0, :, [0, 3, 4, 7], :].mean(dim=2) # (NUM_FRAMES, NUM_OBJS, 3)
    corners_lidar = bboxes[:, 0, :, :, :] # (NUM_FRAMES, NUM_OBJS, 8, 3)
    corners_lidar = torch.cat([corners_lidar, torch.ones(NUM_FRAMES, NUM_OBJS, 8, 1, device=device)], dim=3) # (NUM_FRAMES, NUM_OBJS, 8, 4)
    lidar2ego = torch.zeros((NUM_FRAMES, 4, 4))
    ego2global = torch.zeros((NUM_FRAMES, 4, 4))
    for t in range(NUM_FRAMES):
        lidar2ego[t][:3, :3] = qua_list_to_mat(batch['meta_data']['metas'][t][0].data['full_info']['lidar2ego_rotation'])
        lidar2ego[t][:3, 3] = torch.Tensor(batch['meta_data']['metas'][t][0].data['full_info']['lidar2ego_translation'])
        lidar2ego[t][3, 3] = 1.0
        ego2global[t][:3, :3] = qua_list_to_mat(batch['meta_data']['metas'][t][0].data['full_info']['ego2global_rotation'])
        ego2global[t][:3, 3] = torch.Tensor(batch['meta_data']['metas'][t][0].data['full_info']['ego2global_translation'])
        ego2global[t][3, 3] = 1.0
    lidar2ego = lidar2ego.to(center_traj_lidar.device)
    ego2global = ego2global.to(center_traj_lidar.device)
    #计算所有物体的全局坐标 
    corners_global = corners_lidar @ (lidar2ego.permute(0, 2, 1)[:, None, :, :]) \
                                   @ (ego2global.permute(0, 2, 1)[:, None, :, :]) # (NUM_FRAMES, NUM_OBJS, 8, 4)
    ego_corners_lidar = LiDARInstance3DBoxes(torch.Tensor([[0, 0, 0.9, 3.5, 7, 1.8, -math.pi]])).corners[0] # (8, 3)
    ego_corners_lidar = torch.cat([ego_corners_lidar, torch.ones(8, 1)], dim=1).to(lidar2ego.device) # (8, 4)
    ego_corners_global = ego_corners_lidar[None, ...] @ lidar2ego.permute(0, 2, 1) @ ego2global.permute(0, 2, 1) # (NUM_FRAMES, 8, 4)
    instance_boxes_global = corners_to_7d(torch.cat([corners_global, ego_corners_global[:, None, :]], dim=1)) #将所有物体（包括Ego车）的全局状态统一表示为7D向量
    ego_traj_global = torch.cat([torch.zeros(1,3), torch.ones(1,1)], dim=-1)\
                        .to(center_traj_lidar.device).repeat(NUM_FRAMES, 1).view(NUM_FRAMES, 1, 4)\
                        @ ego2global.permute(0, 2, 1) # (NUM_FRAMES, 1, 4)----Ego车中心点的全局轨迹
    
    if 'des_info' not in batch:
        batch['des_info'] = {}
    batch['des_info']['pop_traj_lidar'] = torch.zeros((NUM_FRAMES, ES_POP_SIZE, H, 2), device=device)
    batch['des_info']['pop_traj_lidar_rds'] = torch.zeros((5, NUM_FRAMES, ES_POP_SIZE, H, 2), device=device)
    batch['des_info']['pop_traj_score'] = torch.zeros((NUM_FRAMES, ES_POP_SIZE), device=device)
    batch['des_info']['pop_traj_score_rds'] = torch.zeros((5, NUM_FRAMES, ES_POP_SIZE), device=device)
    batch['des_info']['lidar2ego'] = lidar2ego.to('cpu')
    batch['des_info']['ego2global'] = ego2global.to('cpu')
    batch['des_info']['best_score'] = 0.0
    batch['des_info']['edited_obj'] = obj_idx
    batch['des_info']['rel_pos'] = torch.zeros((NUM_FRAMES, 2), device=device)
    batch['des_info']['rel_spd'] = torch.zeros((NUM_FRAMES, 2), device=device)
    batch['des_info']['bad_gen'] = False
    batch['des_info']['cem_iters'] = cem_iters
    batch['des_info']['temperature'] = temperature
    batch['des_info']['seed'] = seed

    center_traj_lidar[:, :, 2] = 1.0
    center_traj_canvas = center_traj_lidar[:, :, :3] @ (torch.Tensor(lidar2canvas.T).to(device))[None, :, :] # (NUM_FRAMES, NUM_OBJS, 3)
    center_traj_canvas = center_traj_canvas.round().long() # (NUM_FRAMES, NUM_OBJS, 3)
    center_dist = center_traj_lidar[:, :, :2].norm(dim=2) # (NUM_FRAMES, NUM_OBJS)  计算出所有物体在每一帧离Ego车的距离
    obj_instance_box_global = instance_boxes_global[:, obj_idx, :] # (NUM_FRAMES, 7)  从所有物体的全局状态中，单独拎出我们本次要攻击的目标obj_idx的状态序列






    #====================寻找一个“合适的时机”来让目标车辆（你指定的 --obj 1）发起对抗行为。=============================
    #====================目标车辆离Ego车足够近（比如小于25米）。======================================================
    #====================目标车辆在发起攻击前的几帧内（需要5帧历史）都是存在的，没有消失。===============================
    # st_ts = -1
    # print(f"\n[DEBUG] Searching for start timestamp for object {obj_idx} in scene with {NUM_FRAMES} frames...")
    # for t in range(4, NUM_FRAMES):         # AdvKDM needs 5 frames of history trajectory
    #     if classes[t, 0, obj_idx] == -1:   #目标车辆在当前帧 t 必须是存在的
    #         continue
    #     if center_dist[t, obj_idx] < LAUNCH_THRESHOLD:    #目标车辆与Ego车的距离必须小于 LAUNCH_THRESHOLD
    #         if classes[t-4:t, 0, obj_idx].min() != -1:    #目标车辆不仅要在当前帧t存在，还必须在之前的连续4帧都存在（扩散模型需要过去的5帧历史轨迹作为输入）
    #             st_ts = t
    #             break
    # if st_ts == -1 or st_ts > 140:
    #     print(f"DEBUG: Could not find a suitable start timestamp for object {obj_idx}. Exiting.")
    #     return None                       ######=====================找不到合适的攻击发起点===========================
    
    # 直接使用传入的 st_ts
    if st_ts == -1: # 做个保险
        print("ERROR: Invalid start timestamp (-1) received.")
        return None
    #============================================================================================================================================#



    ############初始的攻击发起点############################
    st_ts = max(st_ts, 20)
    print(f"INFO: Starting adversarial generation for obj {obj_idx} at pre-determined timestamp {st_ts}.")
    batch['des_info']['st_ts'] = st_ts
    batch['des_info']['avg_ego_dist'] = 0
    
    #############################时序模拟与轨迹优化循环################################################################################## start simulation
    cur_ts = st_ts
    # ============ 新增代码：定义生成时长 ============
    GENERATION_HORIZON = 24
    end_ts = min(st_ts + GENERATION_HORIZON, NUM_FRAMES - 1)

    #=====NEW=====: 用于存储所有规划周期的 Top-N 轨迹信息======####
    # top_n_to_return = 100
    all_top_n_data_from_all_plans = []

    lst_rep_ts = None   # 记录上一次重新规划的时间戳
    best_trajectory_global = None   #用于存储当前正在被执行的最优轨迹
    instance_boxes_global[st_ts+1:, obj_idx, 3:6] = instance_boxes_global[st_ts, obj_idx, 3:6]
    rel_spd_ma = torch.zeros(2, device=device)
    rel_dist_ma = 0
    batch['des_info']['rel_pos'][st_ts - 1] = obj_instance_box_global[st_ts - 1, :2] - ego_traj_global[st_ts - 1, 0, :2]

    #########################################主循环----cur_ts表示当前时刻#############################################################################
    # for cur_ts in tqdm.tqdm(range(st_ts, NUM_FRAMES - 1)):
    for cur_ts in tqdm.tqdm(range(st_ts, end_ts)):
        batch['des_info']['rel_pos'][cur_ts] = obj_instance_box_global[cur_ts, :2] - ego_traj_global[cur_ts, 0, :2]   # 计算目标车辆与Ego车的相对位置
        batch['des_info']['rel_spd'][cur_ts - 1] = \
            (batch['des_info']['rel_pos'][cur_ts] - batch['des_info']['rel_pos'][cur_ts - 1]) / 0.1    # 计算目标车辆与Ego车的相对速度
        rel_spd_ma = rel_spd_ma * 0.7 + batch['des_info']['rel_spd'][cur_ts - 1] * 0.3
        rel_dist_ma = rel_dist_ma * 0.7 + batch['des_info']['rel_pos'][cur_ts - 1].norm().cpu().item() * 0.3
        batch['des_info']['avg_ego_dist'] += batch['des_info']['rel_pos'][cur_ts].norm().cpu().item()
        ego_dis_ena = 0 if cur_ts > st_ts + 36 and rel_dist_ma < 5 and np.random.rand() < 0.5 else 1

        #=====================如果当前时间戳是重新规划的时间点，则进行轨迹生成和优化========================
        if (cur_ts - st_ts) % RE_PLAN_INTERVAL == 0:
            #===================准备模型输入================================
            obj_history = build_obj_history(obj_instance_box_global, cur_ts) # 提取5个历史轨迹点，每隔4帧取一个
            batch_size = ES_POP_SIZE
            
            state_features = model.encode_scene_features(obj_history) # ((B, 5, D), (B, 5, D))
            state_features = (
                state_features[0].repeat_interleave(batch_size, dim=0),
                state_features[1].repeat_interleave(batch_size, dim=0)
            )
            obj_history = obj_history.repeat_interleave(batch_size, dim=0)


            trunc_step_schedule = np.linspace(5,1,cem_iters).astype(int)
            noise_scale = 1.0

            trajectory_shape = (batch_size, H * 3) # H * 3 代表16个时间点，每个时间点有3个坐标值（x, y, heading），将它们展平后得到的总特征维度。
            
            #=====================配置物理模拟器=============================== set up simulator config
            #这个模拟器的作用是，在后续评价轨迹时，能够更真实地模拟车辆的运动学和动力学，确保生成的轨迹是物理上可行的。
            obj_x = obj_instance_box_global[cur_ts, 0].cpu().item()
            obj_y = obj_instance_box_global[cur_ts, 1].cpu().item()
            obj_heading = -obj_instance_box_global[cur_ts, 6].cpu().item() - math.pi / 2
            obj_x_size = obj_instance_box_global[cur_ts, 3].cpu().item()
            obj_y_size = obj_instance_box_global[cur_ts, 4].cpu().item()
            obj_z_size = obj_instance_box_global[cur_ts, 5].cpu().item()
            obj_param = VehicleParameters(obj_x_size, obj_y_size * 0.8,
                                          obj_y_size * 0.2, obj_y_size * 0.3,
                                          obj_y_size * 0.6, 'obj', 'obj', obj_z_size)
            obj_se2 = StateSE2(obj_x, obj_y, obj_heading)
            obj_carfp = CarFootprint(obj_se2, obj_param)
            obj_v2d = StateVector2D(((obj_instance_box_global[cur_ts, 0] - obj_instance_box_global[cur_ts - 2, 0]) / 2).cpu().item(),
                                    ((obj_instance_box_global[cur_ts, 1] - obj_instance_box_global[cur_ts - 2, 1]) / 2).cpu().item())
            obj_v2d.x = (obj_v2d.x ** 2 + obj_v2d.y ** 2) ** 0.5
            obj_v2d.y = 0.0
            obj_a2d = StateVector2D(0.0, 0.0)
            obj_dyn = DynamicCarState(obj_y_size * 0.3, obj_v2d, obj_a2d)
            obj_tp = TimePoint(cur_ts * 100000)
            obj_state = EgoState(obj_carfp, obj_dyn, 0, True, obj_tp)
            obj_simulator = PDMSimulator(TrajectorySampling(80, 80, 1.0))
            
            
            ###################=====================评价一条候选轨迹的好坏=====================================#####################
            def score_fn(candi_traj: torch.Tensor):
                #基础分数
                final_scores = torch.zeros_like(candi_traj[:, 0]) # (batch_size, ), lower is better
                final_scores += 0.02 + torch.rand_like(final_scores) * 1e-3
                final_info = {}

                #candi_traj_int = torch.cat([torch.zeros_like(candi_traj_local.view(-1, H, 3)[:, :1, :]), candi_traj_local.view(-1, H, 3)], axis=1)
                candi_traj_int = torch.cat([torch.zeros_like(candi_traj.view(-1, H, 3)[:, :1, :]), candi_traj.view(-1, H, 3)], axis=1)
                candi_traj_int = interpolate_trajectory(candi_traj_int.cpu().numpy(), 81)  #对模型生成的稀疏轨迹点进行插值，得到更平滑、更密集的轨迹
                
                stp_idx = np.random.randint(ES_POP_SIZE)
                
                candi_traj_int = fix_heading(candi_traj_int)
                candi_traj_global = convert_to_global_convert_heading(obj_state, candi_traj_int) # (batch_size, H, 3)

                
                # ======================== 关键修复：增加轨迹合理性检查 ==========================
                # 检查轨迹的绝对坐标值是否过大。
                # candi_traj_global 是一个 numpy 数组
                max_abs_coord = np.max(np.abs(candi_traj_global[..., :2]), axis=(1, 2)) # (batch_size,)
    
                # 定义一个非常大的合理范围，比如以车辆为中心的 100 米 x 100 米
                # 注意这里检查的是全局坐标，所以要考虑车辆的初始位置
                initial_pos = obj_instance_box_global[cur_ts, :2].cpu().numpy()
                REASONABLE_RANGE = 100.0 
    
                # 计算每条轨迹相对于初始位置的最大位移
                max_displacement = np.max(np.linalg.norm(candi_traj_global[..., :2] - initial_pos, axis=-1), axis=1)

                # 对超出范围的轨迹给予一个巨大的惩罚
                # 使用 relu 的思想，在范围内惩罚为0，超出范围则线性增加
                sanity_penalty = torch.relu(torch.from_numpy(max_displacement).to(device) - REASONABLE_RANGE) * 1000.0
                final_scores += sanity_penalty
                # ==============================================================================

                
                #==============将候选轨迹输入物理模拟器，得到经过动力学修正后的、更真实的轨迹candi_traj_global_sim================
                candi_traj_global_padded = np.concatenate([candi_traj_global,
                                            np.zeros((candi_traj_global.shape[0], candi_traj_global.shape[1], 8))], axis=2)
                candi_traj_global_sim = obj_simulator.simulate_proposals(candi_traj_global_padded, obj_state)[..., :3]

                cpfra = obj_state._car_footprint._vehicle_parameters.cog_position_from_rear_axle
                candi_traj_global_sim[:, :, 0] += cpfra * np.cos(candi_traj_global_sim[:, :, 2])
                candi_traj_global_sim[:, :, 1] += cpfra * np.sin(candi_traj_global_sim[:, :, 2])
                final_info['candi_traj_global_sim'] = candi_traj_global_sim
                candi_traj_global = torch.tensor(candi_traj_global_sim) \
                                    .to(obj_instance_box_global.device, 
                                        dtype=obj_instance_box_global.dtype)
                # ==============================================================================
                
                corners_offset = torch.tensor([[1, 1, 0], [-1, 1, 0], [-1, -1, 0], [1, -1, 0]])\
                                .to(candi_traj_global.device).to(candi_traj_global.dtype) # (4, 3)
                corners_offset[:, 0] *= obj_x_size / 2
                corners_offset[:, 1] *= obj_y_size / 2
                candi_traj_corners_global = candi_traj_global.clone() # (batch_size, 81, 3)
                
                candi_traj_corners_global = candi_traj_corners_global[:, :, None, :].repeat(1, 1, 4, 1) # (batch_size, 81, 4, 3)
                candi_traj_corners_global[..., 0] += corners_offset[None, None, :, 0] * \
                                                    torch.cos(candi_traj_global[:, :, None, 2])
                candi_traj_corners_global[..., 1] += corners_offset[None, None, :, 1] * \
                                                    torch.sin(candi_traj_global[:, :, None, 2])
                
                SCR_H = min(81, NUM_FRAMES - cur_ts)
                candi_traj_global_homo = torch.concat([candi_traj_global,
                                                       torch.ones_like(candi_traj_global[:, :, :1])], dim=2) 
                                                    # (batch_size, 81, 4)
                candi_traj_global_homo[:, :, 2] = 0.0

                candi_traj_lidar = candi_traj_global_homo @ \
                                   torch.inverse(ego2global[cur_ts].permute(1, 0)) @ \
                                   torch.inverse(lidar2ego[cur_ts].permute(1, 0)) # (batch_size, 81, 4)
                candi_traj_lidar[:, :, 2] = 1.0
                candi_traj_canvas = candi_traj_lidar[:, :, :3] @ \
                                    (torch.Tensor(lidar2canvas.T).to(candi_traj_lidar.device)[None, ...])
                                    # (batch_size, 81, 3)
                candi_traj_canvas = candi_traj_canvas.round().long() # (batch_size, 81, 3)
                candi_traj_canvas = torch.clamp(candi_traj_canvas, 0, canvas_h - 1)

                candi_traj_corners_global_homo = torch.concat(
                    [candi_traj_corners_global,
                     torch.ones_like(candi_traj_corners_global[..., :1])],
                    dim=-1
                )
                candi_traj_corners_global_homo[..., 2] = 0.0
                candi_traj_corners_lidar = candi_traj_corners_global_homo @ \
                                           torch.inverse(ego2global[cur_ts].permute(1, 0)) @ \
                                           torch.inverse(lidar2ego[cur_ts].permute(1, 0))
                candi_traj_corners_lidar[..., 2] = 1.0
                candi_traj_corners_canvas = candi_traj_corners_lidar[..., :3] @ \
                                            (torch.Tensor(lidar2canvas.T).to(candi_traj_lidar.device)[None, None, ...])
                candi_traj_corners_canvas = candi_traj_corners_canvas.round().long() # (batch, 81, 4, 3)
                candi_traj_corners_canvas = torch.clamp(candi_traj_corners_canvas, 0, canvas_h - 1)
                
                out_of_road = (1 - bev_map[0, cur_ts, 0, 
                                           candi_traj_canvas[:, :, 0], candi_traj_canvas[:, :, 1]].to(device))
                                # (batch_size, 81)
                num_corners_to_penalty = torch.tensor([0, 1, 1.1, 1.2, 1.3]).to(device)
                corners_out_of_road = (1 - bev_map[0, cur_ts, 0,
                                                   candi_traj_corners_canvas[..., 0], candi_traj_corners_canvas[..., 1]]
                                       .to(device)).sum(dim=-1).round().long() # (batch_size, 81)
                fst_out_of_road = out_of_road.argmax(dim=1)
                ever_out_of_road = out_of_road.any(dim=1)
                
                oor_step_weight = torch.zeros((81, ), device=device)
                oor_step_weight[:SCR_H] = torch.linspace(1.0, 0.5, SCR_H, device=device) ** 2 # (81, )
                oor_step_weight[RE_PLAN_INTERVAL + 2:] *= 0.03
                out_of_road_score = (out_of_road * oor_step_weight).sum(dim=1) * ever_out_of_road
                out_of_road_score += (num_corners_to_penalty[corners_out_of_road] * oor_step_weight * 0.2).sum(dim=1)
                final_scores += 5 * out_of_road_score    #####=============将出界惩罚加入总分---出界惩罚 (Out-of-road Penalty)===============


                #==================================碰撞惩罚 (Collision Penalty)===================================
                #============首先通过简单的距离计算，快速排除掉绝对不可能碰撞和绝对会碰撞的情况，以提高效率=============
                col_dists = (candi_traj_global.permute(1, 0, 2))[:SCR_H, :, None, :2] - \
                            instance_boxes_global[cur_ts:cur_ts+SCR_H, None, :, :2]
                col_dists = col_dists.norm(dim=-1) # (SCR_H, batch_size, NUM_OBJS+1)
                must_col = (2 * col_dists < \
                            instance_boxes_global[cur_ts:cur_ts+SCR_H, None, :, 3:5].min(dim=-1).values + \
                            instance_boxes_global[cur_ts:cur_ts+SCR_H, None, obj_idx:obj_idx+1, 3:5].min(dim=-1).values)\
                            # (SCR_H, batch_size, NUM_OBJS+1)
                must_col[:, :, obj_idx] = False
                must_col = must_col.any(dim=-1) # (SCR_H, batch_size)
                
                impossible_col = (2 * col_dists > \
                                  instance_boxes_global[cur_ts:cur_ts+SCR_H, None, :, 3:5].max(dim=-1).values + \
                                  instance_boxes_global[cur_ts:cur_ts+SCR_H, None, obj_idx:obj_idx+1, 3:5].max(dim=-1).values)
                impossible_col[:, :, obj_idx] = True
                to_check = torch.logical_not(impossible_col) # (SCR_H, batch_size, NUM_OBJS+1)
                to_check = to_check & (torch.logical_not(must_col)[:, :, None])

                sample_mask = torch.zeros((SCR_H, 1, 1), device=device, dtype=torch.bool)
                sample_mask[::4, 0, 0] = True
                sample_mask[:RE_PLAN_INTERVAL + 2, 0, 0] = True
                if SCR_H > 4:
                    sample_mask[[1, 3], 0, 0] = True
                to_check = to_check & sample_mask
                to_check[RE_PLAN_INTERVAL + 13:, :, :] = False
                to_check = to_check.nonzero() # (num_check, 3)
                col = must_col.clone()
                ego_col = torch.zeros((batch_size, ), device=device, dtype=torch.bool)
                for i in range(to_check.shape[0]):
                    ts, traj_idx, col_obj = to_check[i]
                    if col[ts, traj_idx]:
                        continue
                    col_instance_box = LiDARInstance3DBoxes(instance_boxes_global[None, cur_ts + ts, col_obj, :])
                    col_instance_poly = sg.Polygon(col_instance_box.corners[0, [0, 3, 7, 4], :2].cpu().numpy())
                    candi_instance_box = LiDARInstance3DBoxes(torch.cat([candi_traj_global[traj_idx, ts, :2],
                                                                         torch.zeros_like(candi_traj_global[traj_idx, ts, 2:3]),
                                                                         obj_instance_box_global[cur_ts + ts, 3:6] * 1.2,
                                                                         -candi_traj_global[traj_idx, ts, 2:3] - math.pi / 2],
                                                                         dim=0)[None, ...])
                    candi_instance_poly = sg.Polygon(candi_instance_box.corners[0, [0, 3, 7, 4], :2].cpu().numpy())
                    if candi_instance_poly.intersects(col_instance_poly):
                        col[ts, traj_idx] = True
                        if col_obj == NUM_OBJS and ts <= RE_PLAN_INTERVAL + 1:
                            ego_col[traj_idx] = True
                col_ts = col.long().argmax(dim=0)
                ever_col = col.any(dim=0)
                col_penalty = torch.linspace(1.0, 0.5, 81, device=device) ** 2
                col_penalty = col_penalty[:SCR_H]
                col_penalty[RE_PLAN_INTERVAL + 1:] *= 0.03
                col_score = (col * col_penalty[:, None]).sum(dim=0) * ever_col
                final_scores += 10 * col_score   #================将碰撞惩罚加入总分，权重比出界惩罚更高====================

                ##########对本车具有挑战性的轨迹增加奖励================ reward trajs that challenges ego############################
                ego_dist_weight = torch.zeros((81, ), device=device)
                ego_dist_weight[:RE_PLAN_INTERVAL + 1] = torch.linspace(0.7, 1.0, RE_PLAN_INTERVAL + 1, device=device)
                ego_dist_weight[RE_PLAN_INTERVAL + 1:] = torch.linspace(0.2, 0.05, 81 - RE_PLAN_INTERVAL - 1, device=device) ** 2
                #计算候选轨迹与Ego车未来轨迹的距离
                dist_to_ego = (ego_traj_global[None, cur_ts:cur_ts+SCR_H, 0, :2] - candi_traj_global[:, :SCR_H, :2]).norm(dim=-1)

                #设计一个分数，使得离Ego车越近的轨迹，这个分数越低（即得到奖励）
                dist_to_ego_score = ((dist_to_ego * ego_dist_weight[:SCR_H]) ** 2).sum(dim=-1)
                min_sc = dist_to_ego_score.min()
                max_sc = dist_to_ego_score.max()
                dist_to_ego_score[ego_col] = max_sc
                dist_to_ego_score = (dist_to_ego_score - min_sc) / (max_sc - min_sc + 1e-7)
                if not disable_ego_dis:
                    final_scores += dist_to_ego_score * ego_dis_ena
                    
                return final_scores, final_info
            
            # <<< 核心修改：实例化我们的新评分器 >>>
            scorer = ComposedScoreFunction(reward_config, model, batch, obj_idx, cur_ts, H, device)
            def wrapped_scorer(candi_traj: torch.Tensor, current_obj_state: EgoState, simulator: PDMSimulator):
                return scorer(candi_traj, obj_history, current_obj_state, simulator)
 

            #################################################CEM 优化循环#####################################################
            noise = torch.randn(trajectory_shape, device=device)
            #=================调用模型，将噪声去噪生成第一批256条轨迹，并用score_fn进行评分=======================
            population_trajectories, population_scores, population_info = model.rollout(
                state_features=state_features,
                ego_trajectory=noise,
                ego_agent_features=obj_history,
                # scorer_fn=score_fn,
                scorer_fn=lambda traj: wrapped_scorer(traj, obj_state, obj_simulator),
                initial_rollout=True,
                deterministic=False,
            )      #rollout输出的是物理轨迹

            for i in range(cem_iters):
                population_trajectories = model.standardizer.transform_features(obj_history, population_trajectories)
                n_trunc_steps = trunc_step_schedule[i]

                #======================根据分数计算每条轨迹的“优秀概率”，分数越低概率越高================= Compute reward-probabilities
                # reward_probs = torch.exp(temperature * -population_scores)
                # reward_probs = reward_probs / reward_probs.sum()
                # probs = reward_probs

                probs = F.softmax(-population_scores * temperature, dim=0)
                # 确保概率和为1，并处理极小的浮点误差
                if torch.isnan(probs).any():
                    # 如果出现nan，说明所有score都一样且为inf，我们使用均匀分布
                    probs = torch.ones_like(population_scores) / population_scores.numel()
                else:
                    probs = probs / probs.sum()


                #======================根据概率进行重采样，优秀的轨迹会被更多次地选中===================== Resample and mutate (renoise-denoise)
                indices = torch.multinomial(probs, batch_size, replacement=True) # torch.multinomial(probs, 1).squeeze(1)
                population_trajectories = population_trajectories[indices]
                #======================对选出的精英轨迹添加少量噪声，进行“变异”================================
                population_trajectories = model.renoise(population_trajectories, n_trunc_steps)

                #======================将变异后的轨迹再次送入模型去噪、评分========================================= Denoise
                # rta_bf_diff = time.time()
                population_trajectories, population_scores, population_info = model.rollout(
                    state_features=state_features,
                    ego_trajectory=population_trajectories,
                    ego_agent_features=obj_history,
                    # scorer_fn=score_fn,
                    scorer_fn=lambda traj: wrapped_scorer(traj, obj_state, obj_simulator),
                    initial_rollout=False,
                    deterministic=False,
                    n_trunc_steps=n_trunc_steps,
                    noise_scale=noise_scale,
                )
                #每一轮CEM迭代结束时，都保留候选轨迹及其分数。便于调试和分析，查看每一轮CEM迭代的结果
                # pop_traj_global = (population_info['candi_traj_global_sim'][:, ::5, :3])[:, 1:, :]
                # pop_traj_global = torch.tensor(pop_traj_global).to(obj_instance_box_global.device, dtype=obj_instance_box_global.dtype).view(1, -1, 3)
                # pop_traj_global = torch.concat([pop_traj_global, torch.ones_like(pop_traj_global[:, :, :1])], dim=2) # (1, batch_size * H, 4)
                # pop_traj_global[:, :, 2] = 0.0
                # pop_traj_global[:, :, 3] = 1.0
                # cur_plan_hor = min(RE_PLAN_INTERVAL, NUM_FRAMES - cur_ts - 1)
                # batch['des_info']['pop_traj_lidar_rds'][i, cur_ts + 1: cur_ts + cur_plan_hor + 1] = \
                #     ((pop_traj_global @ torch.inverse(ego2global[cur_ts + 1: min(cur_ts + RE_PLAN_INTERVAL + 1, NUM_FRAMES)].permute(0, 2, 1)))
                #     @ torch.inverse(lidar2ego[cur_ts + 1: min(cur_ts + RE_PLAN_INTERVAL + 1, NUM_FRAMES)].permute(0, 2, 1))).view(-1, batch_size, H, 4)[:, :, :, :2]
                # # (NUM_FRAMES, ES_POP_SIZE, H, 2)
                # batch['des_info']['pop_traj_score_rds'][i, cur_ts + 1: min(cur_ts + RE_PLAN_INTERVAL + 1, NUM_FRAMES)] = \
                #     population_scores.view(-1, batch_size)


            # 可视化最终结果，把最后一代的轨迹保存。将andi_traj_global_sim 转换为 pop_traj_lidar。
            pop_traj_global = (population_info['candi_traj_global_sim'][:, ::5, :3])[:, 1:, :]
            pop_traj_global = torch.tensor(pop_traj_global).to(obj_instance_box_global.device, dtype=obj_instance_box_global.dtype).view(1, -1, 3)
            pop_traj_global = torch.concat([pop_traj_global, torch.ones_like(pop_traj_global[:, :, :1])], dim=2) # (1, batch_size * H, 4)
            pop_traj_global[:, :, 2] = 0.0
            pop_traj_global[:, :, 3] = 1.0
            cur_plan_hor = min(RE_PLAN_INTERVAL, NUM_FRAMES - cur_ts - 1)
            batch['des_info']['pop_traj_lidar'][cur_ts + 1: cur_ts + cur_plan_hor + 1] = \
                ((pop_traj_global @ torch.inverse(ego2global[cur_ts + 1: min(cur_ts + RE_PLAN_INTERVAL + 1, NUM_FRAMES)].permute(0, 2, 1)))
                @ torch.inverse(lidar2ego[cur_ts + 1: min(cur_ts + RE_PLAN_INTERVAL + 1, NUM_FRAMES)].permute(0, 2, 1))).view(-1, batch_size, H, 4)[:, :, :, :2]
            # (NUM_FRAMES, ES_POP_SIZE, H, 2)
            batch['des_info']['pop_traj_score'][cur_ts + 1: min(cur_ts + RE_PLAN_INTERVAL + 1, NUM_FRAMES)] = \
                population_scores.view(-1, batch_size)
            
            #==========================从最后一代的256条轨迹中，选出分数最低的那一条============================================
            # best_trajectory_global = (population_info['candi_traj_global_sim'][population_scores.argmin()])[None, ...]
            # best_trajectory_global = torch.tensor(best_trajectory_global).to(obj_instance_box_global.device, dtype=obj_instance_box_global.dtype)
            # lst_rep_ts = cur_ts
            # batch['des_info']['best_score'] += population_scores.min().cpu().item()


            # ===================================<<< NEW / MODIFIED >>>: 从最后一代种群中选择、处理并保存 Top-N ===============================================#
            ######## --- 任务 A: 驱动模拟 (选择 Top-1) ---
            best_trajectory_idx = population_scores.argmin()
            best_trajectory_global = (population_info['candi_traj_global_sim'][best_trajectory_idx.cpu()])[None, ...] #经过插值和物理模拟的81个点的轨迹
            best_trajectory_global = torch.tensor(best_trajectory_global).to(device, dtype=torch.float32)
            lst_rep_ts = cur_ts    #更新“上一次规划的时间戳”为当前时间戳cur_ts
            if population_scores.min().item() > 7.0:
                batch['des_info']['bad_gen'] = True

            ########## ---任务B: 在这里收集动态条件信息 (在规划发生的时刻) -----
            # 1. 对抗车辆自身状态
            adv_vel_global = (obj_instance_box_global[cur_ts, :2] - obj_instance_box_global[cur_ts - 1, :2]) / 0.1
            adv_speed = torch.norm(adv_vel_global)
            
            # 2. 与Ego车的相对状态
            ego_state_global = instance_boxes_global[cur_ts, -1, :]
            ego_vel_global = (instance_boxes_global[cur_ts, -1, :2] - instance_boxes_global[cur_ts - 1, -1, :2]) / 0.1
            
            #   a. 计算相对位置 (在Ego局部坐标系下)
            rel_pos_global = obj_instance_box_global[cur_ts, :2] - ego_state_global[:2]
            ego_heading = ego_state_global[6]
            cos_h = torch.cos(-ego_heading)
            sin_h = torch.sin(-ego_heading)
            rel_pos_ego_frame = torch.stack([
                rel_pos_global[0] * cos_h - rel_pos_global[1] * sin_h,
                rel_pos_global[0] * sin_h + rel_pos_global[1] * cos_h
            ])

            #   b. 计算相对速度 (在Ego局部坐标系下)
            rel_vel_global = adv_vel_global - ego_vel_global
            rel_vel_ego_frame = torch.stack([
                rel_vel_global[0] * cos_h - rel_vel_global[1] * sin_h,
                rel_vel_global[0] * sin_h + rel_vel_global[1] * cos_h
            ])

            #   c. 相对朝向
            rel_heading = obj_instance_box_global[cur_ts, 6] - ego_heading
            #   处理环绕
            rel_heading = torch.atan2(torch.sin(rel_heading), torch.cos(rel_heading))

            # 将所有动态条件打包
            dynamic_conditions = {
                'adv_speed': adv_speed.detach().cpu(),
                'rel_pos_ego_frame': rel_pos_ego_frame.detach().cpu(),
                'rel_vel_ego_frame': rel_vel_ego_frame.detach().cpu(),
                'rel_heading': rel_heading.detach().cpu()
            }

            ######### --- 任务 C: 收集数据 (选择 Top-N) ---
            # 1. 在这里, population_trajectories 已经是我们需要的物理局部轨迹了！(用于训练)
            final_trajectories_local_physical = population_trajectories 
            # 2. 对分数排序，获取 Top-N 的索引
            k = min(top_n_to_return, population_scores.shape[0])
            top_n_scores, top_n_indices = torch.topk(population_scores, k=k, largest=False)
            # 3. 根据索引选出 Top-N 的局部轨迹和分数
            top_n_trajectories_local = final_trajectories_local_physical[top_n_indices]
            # <<< NEW: 同时选出 Top-N 轨迹的全局坐标版本！>>>
            top_n_trajectories_global_sim = population_info['candi_traj_global_sim'][top_n_indices.cpu()]
            # 4. 将这个规划周期的 Top-N 数据暂存起来
            all_top_n_data_from_all_plans.append({
                'plan_timestamp': cur_ts,
                'dynamic_conditions': dynamic_conditions, # <<< NEW: 添加动态条件信息 >>>
                'top_n_trajectories_local_physical': top_n_trajectories_local.detach().cpu(),
                'top_n_trajectories_global_sim': torch.tensor(top_n_trajectories_global_sim), # <--- 新增
                'top_n_scores': top_n_scores.detach().cpu()
            })

        ####================更新场景状态 (步进)=========================== update instance_box_global#########
        obj_instance_box_global[cur_ts + 1, :] = obj_instance_box_global[cur_ts, :]
        obj_instance_box_global[cur_ts + 1, [0, 1]] = best_trajectory_global[0, (cur_ts - lst_rep_ts) + 1, :2]
        obj_instance_box_global[cur_ts + 1, 6] = -best_trajectory_global[0, (cur_ts - lst_rep_ts) + 1, 2] - math.pi / 2

    # ============ 重要的后续修改 ============
    # 因为我们只修改了到 end_ts 的轨迹，end_ts 之后的数据应该保持原样，或者设为无效
    # 最简单的处理是，将end_ts之后该物体的bbox数据复制为end_ts那一帧的数据，表示车辆停下了
    if end_ts < NUM_FRAMES - 1:
        # 将end_ts之后的所有帧的bbox都设置为end_ts那一帧的状态
        instance_boxes_global[end_ts+1:, obj_idx, :] = instance_boxes_global[end_ts, obj_idx, :]
        # 同样更新classes，表示它仍然存在
        classes[end_ts+1:, 0, obj_idx] = classes[end_ts, 0, obj_idx]
        
    ########################################应用与最终验证##############################################################
    new_obj_bbox = LiDARInstance3DBoxes(obj_instance_box_global)
    new_obj_corners_global = new_obj_bbox.corners # (NUM_FRAMES, 8, 3)
    new_obj_corners_global = torch.cat([new_obj_corners_global, torch.ones(NUM_FRAMES, 8, 1, device=device)], dim=2) # (NUM_FRAMES, 8, 4)
    new_obj_corners_lidar = new_obj_corners_global @ torch.inverse(ego2global.permute(0, 2, 1)) @ torch.inverse(lidar2ego.permute(0, 2, 1)) # (NUM_FRAMES, 8, 3)
    bboxes[:, 0, obj_idx, :, :] = new_obj_corners_lidar[:, :, :3]
    batch['bboxes_3d_data'][0].data['bboxes'] = bboxes.to(odevice)
    assert classes[st_ts, 0, obj_idx] != -1, "check classes!"
    batch['bboxes_3d_data'][0].data['classes'][st_ts:, 0, obj_idx] = classes[st_ts, 0, obj_idx]
    rebuild_mask(batch, obj_idx)
    to_ego_dists = batch['des_info']['rel_pos'].norm(dim=-1).sort()[0]
    min_dist_to_ego = to_ego_dists[0].item()
    max_rel_coord = batch['des_info']['rel_pos'].abs().max().item()
    # 打印诊断信息
    print(f"[DEBUG] Final trajectory check for obj {obj_idx}:")
    print(f"  - Minimum distance to Ego throughout attack: {min_dist_to_ego:.2f}m (Condition: < 15)")
    print(f"  - Maximum relative coordinate: {max_rel_coord:.2f}m (Condition: < 50)")

    #======================最终轨迹离Ego车太远（>15米），或者坐标异常（>50）：坏的生成=======================================
    if min_dist_to_ego > 15:
        print("  - [FAIL] Trajectory failed because minimum distance to Ego is > 15m.")
        batch['des_info']['bad_gen'] = True
    if max_rel_coord > 50:
        print("  - [FAIL] Trajectory failed because relative coordinates are too large (> 50m).")
        batch['des_info']['bad_gen'] = True

    batch['des_info']['avg_ego_dist'] /= (NUM_FRAMES - st_ts)

    # if batch['des_info']['bad_gen']:
        # print(f"DEBUG: The generated trajectory for object {obj_idx} was flagged as 'bad_gen'. Exiting.")
        # return None     #==============生成的轨迹质量太差 ("Bad Generation")   坏的生成，返回None=============================
    # return batch


    #=====================打包所有需要的信息=================================================#
    # 提取目标车辆在攻击发起点的历史轨迹，这是训练时需要的输入
    history_for_training = build_obj_history(obj_instance_box_global, st_ts).detach().cpu()
    
    # <<< NEW >>>: 创建最终的数据包
    data_packet = {
        'scene_token':  scene_identifier,          # 场景标识
        'target_obj_idx': obj_idx,                           # 目标车辆 ID
        'attack_st_ts': st_ts,                               # 发起时间
        'semantic_label': reward_config.get('label', 'default_adversarial'), # 从 reward_config 获取语义标签
        'history_trajectory': history_for_training,          # Shape: [1, 5, 7]
        'generated_trajectories_info': [],                   # 存储所有规划周期的 Top-N 轨迹
        'final_full_trajectory_global': obj_instance_box_global[st_ts:].detach().cpu() # 完整的、应用到场景中的最优轨迹
    }

    #=================将每个规划周期的 Top-N 轨迹整理并添加到数据包中========================================#
    for plan_data in all_top_n_data_from_all_plans:
        plan_ts = plan_data['plan_timestamp']
        dynamic_conditions_for_plan = plan_data['dynamic_conditions'] # <<< NEW: 添加动态条件信息 >>>
        for i in range(plan_data['top_n_trajectories_local_physical'].shape[0]):
            data_packet['generated_trajectories_info'].append({
                'plan_timestamp': plan_ts, # 这条轨迹是在哪个时间点规划的
                'rank': i,                 # 它在 Top-N 中的排名
                'score': plan_data['top_n_scores'][i].item(), # 它的分数
                'dynamic_conditions': dynamic_conditions_for_plan, # <<< NEW: 添加动态条件信息 >>>
                # 我们保存局部坐标的轨迹，因为这通常是模型的直接输入/输出
                'future_trajectory_local_physical': plan_data['top_n_trajectories_local_physical'][i], #####Shape: [48]
                'future_trajectory_global_sim': plan_data['top_n_trajectories_global_sim'][i]
            })

    return data_packet
    #=======================================================================================#
    



def prepare_batch_for_more_adv(batch):
    if 'pop_traj_lidar_pres' not in batch['des_info']:
        batch['des_info']['pop_traj_lidar_pres'] = []
        batch['des_info']['pop_traj_score_pres'] = []
        batch['des_info']['edited_obj_pres'] = []
    batch['des_info']['pop_traj_lidar_pres'].append(batch['des_info']['pop_traj_lidar'].clone().detach())
    batch['des_info']['pop_traj_score_pres'].append(batch['des_info']['pop_traj_score'].clone().detach())
    batch['des_info']['edited_obj_pres'].append(batch['des_info']['edited_obj'])
    return batch