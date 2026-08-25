import warnings
# 忽略所有UserWarning类型的警告
# warnings.filterwarnings("ignore", category=UserWarning)

# 或者，更精确地只忽略包含特定文本的警告
warnings.filterwarnings("ignore", message="On January 1, 2023, MMCV will release v2.0.0")

import pickle
import torch
import torch.nn.functional as F
from advtg.deb import frame_vis
from advtg.gen import run_es_on_mdd_scene
from advtg.dmodel import AdvKinematicDiffusionModel
from advtg.utils import *
from advtg.kg_parser import *
from advtg.ma import qua_list_to_mat # 确保导入这个函数
from tqdm import tqdm
import argparse
import copy

from advtg.Scene_analyzer.extractor import SceneAnalyzer  # <-- 导入场景分析器
from advtg.Knowledge_Graph.retriever import KnowledgeGraphRetriever # <-- 导入KG检索器


#######################################图谱引导选择背景车####################################################################
arg = argparse.ArgumentParser(description="Generate adversarial trajectory based on semantic description.")
arg.add_argument('--batch_in', type=str)
arg.add_argument('--batch_out', type=str)
arg.add_argument('--ckpt', type=str)
# arg.add_argument('--obj', type=int)     #=========================指定某个obj，进一步判断它是否符合条件，再生成对抗轨迹===========================
# arg.add_argument('--objs', type=str, default=None)
# 新增参数：从知识图谱获取的目标描述
arg.add_argument('--target_description', type=str, default="左前方", help="从知识图谱获取的目标描述, e.g., '左前方', '右侧车辆'")
arg.add_argument('--temperature', type=float)
arg.add_argument('--cem_iters', type=int)
arg.add_argument('--seed', type=int, default=0)
# 新增参数，用于控制可视化输出
arg.add_argument('--vis_out_dir', type=str, default="outputs/bev_visualizations", help="Directory to save BEV visualization images.")


# 主函数部分
if __name__ == '__main__':
    arg = arg.parse_args()

    # 1. 加载数据和模型
    print("--- Step 1: Loading data, model, and preparing batch ---")
    original_batch = pickle.load(open(arg.batch_in, 'rb'))
    akd = AdvKinematicDiffusionModel(ckpt_path=arg.ckpt)
    akd.cuda()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # # ================= 关键修复点 =================
    # # 在所有操作之前，先准备好 des_info
    # batch = prepare_des_info(copy.deepcopy(original_batch)) # 先准备一次，后续可以复用
    # # ============================================

    # # =============================== 新增：提前计算全局坐标 =====================================================#
    # # print("INFO: Pre-calculating global coordinates for all objects...")
    # # 这部分逻辑是从 gen.py 的开头复制并适配的
    # NUM_FRAMES = batch['bboxes_3d_data'][0].data['bboxes'].shape[0]
    # NUM_OBJS = batch['bboxes_3d_data'][0].data['bboxes'].shape[2]
    # # 将需要的数据移动到GPU计算，如果它们在CPU上的话
    # corners_lidar = batch['bboxes_3d_data'][0].data['bboxes'].to(device).squeeze(1)  # [NUM_FRAMES, NUM_OBJS, 8, 3]
    # lidar2ego = batch['des_info']['lidar2ego'].to(device)
    # ego2global = batch['des_info']['ego2global'].to(device)
    
    # corners_lidar_homo = torch.cat([corners_lidar, torch.ones(NUM_FRAMES, NUM_OBJS, 8, 1, device=device)], dim=3)
    # corners_global = corners_lidar_homo @ (lidar2ego.permute(0, 2, 1)[:, None, :, :]) \
    #                                  @ (ego2global.permute(0, 2, 1)[:, None, :, :])
    # # 计算Ego车自身的全局坐标
    # ego_corners_lidar = LiDARInstance3DBoxes(torch.Tensor([[0, 0, 0.9, 4.5, 2.0, 1.8, -np.pi/2]])).corners[0].to(device) # 标准尺寸
    # ego_corners_lidar_homo = torch.cat([ego_corners_lidar, torch.ones(8, 1, device=device)], dim=1)
    # ego_corners_global = ego_corners_lidar_homo[None, ...] @ lidar2ego.permute(0, 2, 1) @ ego2global.permute(0, 2, 1)
    # # 将所有车辆的全局坐标转换为7D表示（包含航向角）
    # from advtg.gen import corners_to_7d # 确保导入这个函数
    # instance_boxes_global = corners_to_7d(torch.cat([corners_global, ego_corners_global[:, None, ...]], dim=1))
    # # 将计算结果存回 batch，传递给后续函数
    # batch['des_info']['instance_boxes_global'] = instance_boxes_global.cpu() # 移回CPU
    # # print("INFO: Global coordinates pre-calculation complete.")
    # # ==========================================================================================================================##

    # --- 核心修改：一步完成所有预处理 ---
    # print("\n--- Step 2: Preprocessing batch data ---")
    batch = preprocess_batch_for_analysis(copy.deepcopy(original_batch))




    ########################### <<< 新增代码: 步骤 2 - [可视化] 场景概览 >>>########################################################
    # print("\n--- Step 2: [Visualization] Generating scene overview BEV images ---")
    # 定义输出子目录
    base_filename = os.path.splitext(os.path.basename(arg.batch_in))[0]
    overview_dir = os.path.join(arg.vis_out_dir, "overview_train", base_filename)
    os.makedirs(overview_dir, exist_ok=True)
    # print(f"Saving overview images to: {overview_dir}")
    # 定义可视化范围
    start_frame = 20
    end_frame = 160
    step = 20
    num_frames_in_batch = batch['bboxes_3d_data'][0].data['bboxes'].shape[0]
    # tqdm用于显示进度条
    for frame_idx in tqdm(range(start_frame, min(end_frame + 1, num_frames_in_batch), step), desc="Generating overview frames"):
        # 定义每一帧图像的保存路径
        overview_img_path = os.path.join(overview_dir, f"frame_{frame_idx:04d}.png")
        # 注意：在这一步我们还没有选择目标，所以不传递 edited_obj 参数
        frame_vis(batch, frame_idx, ego_mode=True, render_bev=True, rich_bev=True, save_pth=overview_img_path)
    # print("Scene overview generation complete.")
    #########################################################################################################################


    # # 3. 动态选择目标车辆
    # print("\n--- Step 3: Finding all potential attack opportunities ---")
    # # target_obj_idx = select_target_vehicle(batch, arg.target_description)
    # candidate_list = find_all_attack_opportunities(batch, arg.target_description)
    # if not candidate_list:
    #     print("\nWARNING: No suitable candidates found in this scene. Exiting.")
    #     exit(0)



    # # print(f"\n--- Step 4: Batch Data Generation for {len(candidate_list)} candidates ---")
    # TOP_N_TRAJECTORIES = 10
    # all_generated_data_packets = []

    # batch_for_this_run = copy.deepcopy(batch)
    # ###################################################################################################
    # target_obj_idx = 72
    # attack_st_ts = 40
    # ###################################################################################################
        



    # print(f"\n{'='*20} Processing obj {target_obj_idx} at frame {attack_st_ts} {'='*20}") 

    # ######################计算奖励配置#########################
    # kg_subchain_description = arg.target_description
    # core_config = parse_kg_subchain(kg_subchain_description)

    # final_reward_config = {}

    # # 定义对抗性奖励的基础配置和权重
    # ADVERSARIAL_WEIGHT = 5.0 # 您可以根据需要调整这个全局对抗性权重
    # adversarial_reward = {'type': 'adversarial', 'weight': ADVERSARIAL_WEIGHT}
    
    # if core_config['rewards']:
    #     # 如果解析到了核心行为:
    #     # 1. 复制核心行为奖励
    #     final_reward_config['rewards'] = core_config['rewards']

    #     BEHAVIORS_WITH_INTRINSIC_ADVERSARY = ['sudden_brake', 'cut_in','lane_following', 'turn_left', 'turn_right']

    #     if core_config['label'] not in BEHAVIORS_WITH_INTRINSIC_ADVERSARY:
    #         # 如果行为不是“急刹”，则注入通用的对抗性奖励
    #         print("INFO: Injecting default adversarial reward.")
    #         adversarial_reward = {'type': 'adversarial', 'weight': ADVERSARIAL_WEIGHT}
    #         final_reward_config['rewards'].append(adversarial_reward)
    #     else:
    #         # 如果行为是“急刹”，则不注入任何对抗性奖励
    #         # print("INFO: 'sudden_brake' behavior detected. Skipping adversarial reward injection.")
    #         pass
    #     # 2. 【在这里】添加通用的驾驶质量奖励

    #     BEHAVIORS_THAT_ARE_NOT_COMFORTABLE = ['sudden_brake','turn']

    #     if core_config['label'] not in BEHAVIORS_THAT_ARE_NOT_COMFORTABLE:
    #         final_reward_config['rewards'].append({'type': 'comfort', 'weight': 1.0})
    #     else:
    #         pass
    #     # final_reward_config['rewards'].append({'type': 'progress', 'weight': 0.5}) # 也可以在这里加回来
    #     # 3. 设置最终的标签
    #     final_reward_config['label'] = core_config['label']
    #     # print("INFO: Core behavior found. Applying specific rewards + comfort.")
    # else:
    #     # 如果没有解析到核心行为:
    #     # 1. 保持 rewards 列表为空！
    #     final_reward_config['rewards'] = []
    #     final_reward_config['rewards'].append({'type': 'comfort', 'weight': 1.0})
    #     # 2. 设置一个默认的标签
    #     final_reward_config['label'] = 'default_adversarial'
    #     # print("INFO: No core behavior. Will fall back to default adversarial rewards in the scorer.")

    # behavior_label = final_reward_config.get('label', 'unknown')
    # #########################################################

    # # 调用生成器核心函数
    # # <<< MODIFIED >>>: run_es_on_mdd_scene 现在返回一个 data_packet 或 None
    # generated_data_packet = run_es_on_mdd_scene(
    #     batch_for_this_run, 
    #     akd, 
    #     target_obj_idx, 
    #     attack_st_ts, 
    #     final_reward_config,
    #     scene_identifier=base_filename,
    #     seed=arg.seed, 
    #     cem_iters=arg.cem_iters, 
    #     temperature=arg.temperature,
    #     top_n_to_return=TOP_N_TRAJECTORIES
    # )


    # # <<< NEW >>>: 对每次成功的生成进行可视化
    # if generated_data_packet:
    #     # print(f"  - SUCCESS: Generated a data packet for obj {target_obj_idx}.")
    #     all_generated_data_packets.append(generated_data_packet)
            
    #     batch_for_this_run['des_info']['edited_obj'] = target_obj_idx
    #     # # 这里的 final_full_trajectory_global 记录了最优轨迹在场景中的完整运动
    #     # final_traj_len = generated_data_packet['final_full_trajectory_global'].shape[0]
    #     # batch_for_this_run['des_info']['instance_boxes_global'][attack_st_ts : attack_st_ts + final_traj_len, target_obj_idx, :] = \
    #     #     generated_data_packet['final_full_trajectory_global']

    #     # 提取全局轨迹和分数
    #     trajs_to_vis_global = [
    #         info['future_trajectory_global_sim'] 
    #         for info in generated_data_packet['generated_trajectories_info']
    #         if info['plan_timestamp'] == attack_st_ts
    #     ]
    #     scores_to_vis = [
    #         info['score']
    #         for info in generated_data_packet['generated_trajectories_info']
    #         if info['plan_timestamp'] == attack_st_ts
    #     ]
    #     if trajs_to_vis_global:
                
    #         # 将轨迹列表堆叠成一个张量
    #         pop_traj_global = torch.stack(trajs_to_vis_global).to(device).float() # Shape: [N, 81, 3]
                
    #         # --- 进行坐标变换: Global -> LiDAR ---
    #         # 注意：变换矩阵要用规划发生那一帧 (plan_ts_to_vis) 的
    #         ego2global_inv = torch.inverse(batch_for_this_run['des_info']['ego2global'][attack_st_ts].to(device)).float()
    #         lidar2ego_inv = torch.inverse(batch_for_this_run['des_info']['lidar2ego'][attack_st_ts].to(device)).float()
    #         pop_traj_global_homo = F.pad(pop_traj_global, (0, 1), "constant", 1.0)
    #         pop_traj_lidar = pop_traj_global_homo @ ego2global_inv.T @ lidar2ego_inv.T
    #         pop_traj_lidar = pop_traj_lidar[..., :2]
    #         pop_traj_lidar = pop_traj_lidar[:, 1::5, :]   #==============降采样到 16 帧=========================#

    #         # --- 将转换好的轨迹填充到 batch_for_this_run 中 ---
    #         # 你的 frame_vis 函数已经有了处理 pop_traj_lidar 的逻辑
    #         NUM_FRAMES = batch_for_this_run['bboxes_3d_data'][0].data['bboxes'].shape[0]
    #         batch_for_this_run['des_info']['pop_traj_lidar'] = torch.zeros(NUM_FRAMES, TOP_N_TRAJECTORIES, 16, 2)
    #         batch_for_this_run['des_info']['pop_traj_score'] = torch.zeros(NUM_FRAMES, TOP_N_TRAJECTORIES)
                
    #         data_slot_index = attack_st_ts + 1
    #         if data_slot_index < NUM_FRAMES:
    #             num_trajs_to_vis = pop_traj_lidar.shape[0]
    #             batch_for_this_run['des_info']['pop_traj_lidar'][data_slot_index, :num_trajs_to_vis, :, :] = pop_traj_lidar.cpu()
    #             batch_for_this_run['des_info']['pop_traj_score'][data_slot_index, :len(scores_to_vis)] = torch.tensor(scores_to_vis)

    #     # vis_dir = os.path.join(arg.vis_out_dir, f"{base_filename}__{reward_config['label']}")
    #     vis_dir = os.path.join(arg.vis_out_dir, "attack_train", base_filename)
    #     os.makedirs(vis_dir, exist_ok=True)
    #     vis_filename = f"obj_{target_obj_idx}_at_{attack_st_ts}_{behavior_label}.png"
    #     vis_path = os.path.join(vis_dir, vis_filename)
            
    #     # 在攻击开始时进行可视化
    #     frame_vis(batch_for_this_run, attack_st_ts, ego_mode=True, render_bev=True, rich_bev=True, save_pth=vis_path)
    #     print(f"  - Saved visualization to: {vis_path}")

    # else:
    #     print(f"  - FAILURE: Failed to generate a valid data packet for obj {target_obj_idx}.")

    # # --- 5. 统一保存所有收集到的数据 ---
    # # <<< MODIFIED >>>: 保存包含所有数据包的列表
    # if all_generated_data_packets:
    #     # 创建一个结构化的输出文件名
    #     # output_filename = f"{base_filename}__{reward_config['label']}__data_collection.pkl"
    #     output_filename = f"{base_filename}_obj{target_obj_idx}_{behavior_label}.pkl"
    #     # arg.batch_out 现在应该是一个目录
    #     output_dir = os.path.dirname(arg.batch_out) if '.' in os.path.basename(arg.batch_out) else arg.batch_out
    #     os.makedirs(output_dir, exist_ok=True)
    #     output_path = os.path.join(output_dir, output_filename)
        
    #     print(f"\n--- Step 5: Saving {len(all_generated_data_packets)} data packet(s) to {output_path} ---")
    #     with open(output_path, 'wb') as f:
    #         pickle.dump(all_generated_data_packets, f)
    #     print("Save complete.")
    # else:
    #     print("\n--- Step 5: No data was successfully generated. Nothing to save. ---")

    


























#迭代优化生成轨迹 (gen.py - run_es_on_mdd_scene)
#这是一个从 st_ts 开始到场景结束的时间步进循环。在每个规划周期（由 RE_PLAN_INTERVAL 控制，比如每12帧/1.2秒重新规划一次）内，执行以下操作：
#===================a. 建立历史轨迹: 从目标车辆过去的运动中，构建出输入给扩散模型所需的历史轨迹特征 (obj_history)。
#===================b. CEM优化循环: 这是寻找“最优”对抗轨迹的核心。
#初始化种群：生成一大批（ES_POP_SIZE=256）随机的噪声，作为扩散模型的初始输入。
# 生成候选轨迹：使用扩散模型 model.rollout 将这些噪声去噪，生成256条候选的未来轨迹。
#===================c. 评价函数 score_fn: 这是整个算法的“大脑”。它会对每一条候选轨迹进行打分，分数越低越好。score_fn 会考虑多个因素：
# 出界惩罚 (Out-of-road)：轨迹是否跑出了可行驶区域？如果跑出去了，给予很高的惩罚。
# 碰撞惩罚 (Collision)：轨迹是否会与其他背景车辆或Ego车发生碰撞？使用 shapely 库进行精确的多边形碰撞检测。如果碰撞，给予极高的惩罚。
# 对抗性奖励 (Challenge Ego)：这是“对抗性”的来源。轨迹是否离Ego车足够近？代码会奖励那些能“挑战”Ego车的轨迹，即靠近Ego车但又不直接碰撞的轨迹。disable_ego_dis 参数可以控制是否启用这一项。
#===================d. 选择与变异: 根据 score_fn 的打分，CEM算法会选出得分高的“精英”轨迹（在我们的最小化问题中是得分低的）。然后基于这些精英轨迹，生成下一代的候选轨迹（通过添加噪声并再次去噪）。
# 重复迭代: 重复 cem_iters 次（你设置为5次），每一代都期望找到更好的轨迹。
#===================e. 选择最优轨迹: 在CEM优化结束后，选择得分最低的那条轨迹作为当前规划周期的最终轨迹 (best_trajectory_global)。
#===================f. 更新场景状态: 将选择出的最优轨迹应用到目标车辆上，更新其在下一帧的位置和姿态。然后时间步进，进入下一个循环。