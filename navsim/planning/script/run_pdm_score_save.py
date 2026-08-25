import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from tqdm import tqdm
import traceback
import hydra
from hydra.utils import instantiate
from omegaconf import DictConfig
from pathlib import Path
from typing import Any, Dict, List, Union,Tuple
from dataclasses import asdict
from datetime import datetime
import logging
import lzma
import pickle
import os
import uuid
import ray
import torch
import copy
from types import SimpleNamespace

# --- 导入 nuplan 和 navsim 的核心类 ---
from nuplan.planning.script.builders.logging_builder import build_logger
from nuplan.planning.utils.multithreading.worker_utils import worker_map
from nuplan.common.actor_state.state_representation import StateSE2
from nuplan.common.actor_state.tracked_objects import TrackedObject
from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
from nuplan.common.actor_state.oriented_box import OrientedBox
from nuplan.planning.scenario_builder.abstract_scenario import AbstractScenario
from nuplan.planning.simulation.observation.observation_type import DetectionsTracks
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

from navsim.planning.script.builders.worker_pool_builder import build_worker
from navsim.common.dataloader import MetricCacheLoader
from navsim.agents.abstract_agent import AbstractAgent
from navsim.evaluate.pdm_score import pdm_score, transform_trajectory, get_trajectory_as_array
from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator
from navsim.planning.simulation.planner.pdm_planner.observation.pdm_observation import PDMObservation
from navsim.planning.simulation.planner.pdm_planner.observation.pdm_occupancy_map import PDMOccupancyMap
from navsim.planning.scenario_builder.navsim_scenario import NavSimScenario
from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer
from navsim.common.dataloader import SceneLoader, SceneFilter
from navsim.common.dataclasses import PDMResults
from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import MultiMetricIndex, WeightedMetricIndex
from navsim.planning.metric_caching.metric_cache import MetricCache
from navsim.common.dataclasses import SensorConfig
from navsim.visualization.plots import plot_adversarial_evaluation_bev
from navsim.common.dataclasses import Scene
from navsim.planning.replanner.mpc_replanner import MPCReplanner
from navsim.planning.replanner.safety_monitor import calculate_min_ttc

#定义日志记录器，用于输出运行信息。
#指定 Hydra 配置文件路径（config/pdm_scoring/default_run_pdm_score.yaml）。
logger = logging.getLogger(__name__)
CONFIG_PATH = "config/pdm_scoring"
CONFIG_NAME = "default_run_pdm_score"


# 运行 pdm_score 的主函数
# 功能：程序入口，使用 Hydra 加载配置文件并初始化日志和 worker 池（支持多线程或分布式计算）。
# 参数：cfg：Hydra 加载的配置对象，包含所有参数（如数据路径、代理配置等）。
# @ray.remote(num_gpus=1)  # 分配 1 个 GPU
@hydra.main(config_path=CONFIG_PATH, config_name=CONFIG_NAME)
def main(cfg: DictConfig) -> None:
    build_logger(cfg)
    worker = build_worker(cfg)

    # Initialize Ray
    ray.init(num_gpus=torch.cuda.device_count(), ignore_reinit_error=True)
    logger.info(f"Ray initialized with {torch.cuda.device_count()} GPUs")

    # SceneLoader：加载场景数据（如导航日志），使用 scene_filter 过滤特定场景（例如 navtest）。
    # MetricCacheLoader：加载预计算的缓存数据（MetricCache），用于加速评估。
    # ==============================(*** 核心修改：将对抗配置传递给 SceneLoader ***)==================================
    scene_loader = SceneLoader(
        sensor_blobs_path=None,
        data_path=Path(cfg.navsim_log_path),
        scene_filter=instantiate(cfg.scene_filter),
        sensor_config=SensorConfig.build_no_sensors(),
        adversary_cfg=cfg.get('adversary', None) # <--- 将对抗配置传进去
    )
    metric_cache_loader = MetricCacheLoader(Path(cfg.metric_cache_path))
    # ==============================================================================================================
 

    # 功能：确定需要评估的场景（tokens）
    # tokens 是场景的唯一标识符。
    # 计算场景和缓存的交集（tokens_to_evaluate），只评估同时存在于两者中的场景。
    # 输出警告，提示缺少缓存或未使用的缓存。
    tokens_to_evaluate = list(set(scene_loader.tokens) & set(metric_cache_loader.tokens))
    num_missing_metric_cache_tokens = len(set(scene_loader.tokens) - set(metric_cache_loader.tokens))
    num_unused_metric_cache_tokens = len(set(metric_cache_loader.tokens) - set(scene_loader.tokens))
    if num_missing_metric_cache_tokens > 0:
        logger.warning(f"Missing metric cache for {num_missing_metric_cache_tokens} tokens. Skipping these tokens.")
    if num_unused_metric_cache_tokens > 0:
        logger.warning(f"Unused metric cache for {num_unused_metric_cache_tokens} tokens. Skipping these tokens.")
    logger.info("Starting pdm scoring of %s scenarios...", str(len(tokens_to_evaluate)))


    # 功能：按日志文件（log_file）组织场景数据，生成任务列表（data_points）供 worker 处理。
    data_points = [
        {
            "cfg": cfg,
            "log_file": log_file,
            "tokens": tokens_list,
        }
        for log_file, tokens_list in scene_loader.get_tokens_list_per_log().items()
    ]


    # 功能：根据配置选择单线程或多线程运行。
    single_eval = getattr(cfg, 'single_eval', False)
    # single-threaded worker_map
    if single_eval:
        print("Running single-threaded worker_map")
        score_rows = run_pdm_score(data_points)
    else:
    # mutli-threaded worker_map
        score_rows: List[Tuple[Dict[str, Any], int, int]] = worker_map(worker, run_pdm_score, data_points)
    

    # 汇总评估结果。
    pdm_score_df = pd.DataFrame(score_rows)
    num_sucessful_scenarios = pdm_score_df["valid"].sum()
    num_failed_scenarios = len(pdm_score_df) - num_sucessful_scenarios
    
    # NEW: drop所有非数字列 before mean
    columns_to_drop = ["token", "valid", "injection_status"]  # UPDATED: 添加"injection_status"
    average_row = pdm_score_df.drop(columns=columns_to_drop).mean(skipna=True)
    average_row["token"] = "average"
    average_row["valid"] = pdm_score_df["valid"].all()
    average_row["injection_status"] = "N/A"  # NEW: 为平均行添加占位
    pdm_score_df.loc[len(pdm_score_df)] = average_row

    # 将结果保存为 CSV 文件，文件名包含时间戳。
    save_path = Path(cfg.output_dir)
    timestamp = datetime.now().strftime("%Y.%m.%d.%H.%M.%S")
    pdm_score_df.to_csv(save_path / f"{timestamp}.csv")

    # 输出评估总结。
    logger.info(f"""
        Finished running evaluation using WoTEAgent.
            Number of successful scenarios: {num_sucessful_scenarios}. 
            Number of failed scenarios: {num_failed_scenarios}.
            Final average score of valid results: {pdm_score_df['score'].mean()}.
            Results are stored in: {save_path / f"{timestamp}.csv"}.
    """)



# def run_pdm_score(args: List[Dict[str, Union[List[str], DictConfig]]]) -> List[Dict[str, Any]]:
#     node_id = int(os.environ.get("NODE_RANK", 0))
#     thread_id = str(uuid.uuid4())
#     logger.info(f"Starting worker in thread_id={thread_id}, node_id={node_id}")

#     log_names = [a["log_file"] for a in args]
#     tokens = [t for a in args for t in a["tokens"]]
#     cfg: DictConfig = args[0]["cfg"]


#     default_simulator: PDMSimulator = instantiate(cfg.simulator)
#     default_scorer: PDMScorer = instantiate(cfg.scorer)
#     assert default_simulator.proposal_sampling == default_scorer.proposal_sampling, "Simulator and scorer proposal sampling has to be identical"
#     agent: AbstractAgent = instantiate(cfg.agent)
#     agent.initialize()
#     agent.is_eval = True


#     # 创建输出目录保存 BEV 图像
#     output_dir = Path(cfg.output_dir) / "bev_images"
#     output_dir.mkdir(parents=True, exist_ok=True)

#     metric_cache_loader = MetricCacheLoader(Path(cfg.metric_cache_path))
#     scene_filter: SceneFilter = instantiate(cfg.scene_filter)
#     scene_filter.log_names = log_names
#     scene_filter.tokens = tokens
#     scene_loader = SceneLoader(
#         sensor_blobs_path=Path(cfg.sensor_blobs_path),
#         data_path=Path(cfg.navsim_log_path),
#         scene_filter=scene_filter,
#         sensor_config=agent.get_sensor_config(),
#         adversary_cfg=cfg.get('adversary', None) # <--- 将对抗配置传进去
#     )

#     # tokens_to_evaluate = list(set(scene_loader.tokens) & set(metric_cache_loader.tokens))
#     tokens_to_evaluate = ['1fd4a838b258571f']
#     pdm_results: List[Dict[str, Any]] = []
#     for idx, (token) in enumerate(tokens_to_evaluate):
#         # logger.info(f"Processing scenario {idx + 1} / {len(tokens_to_evaluate)} in thread_id={thread_id}, node_id={node_id}")
#         score_row: Dict[str, Any] = {"token": token, "valid": True, "injection_status": "Unknown"}  # NEW: 添加injection_status
#         # original_scene = scene_loader.get_scene_from_token(token)  # NEW: 先获取原scene作为fallback
        
#         try:
#             metric_cache_path = metric_cache_loader.metric_cache_paths[token]
#             with lzma.open(metric_cache_path, "rb") as f:
#                 metric_cache: MetricCache = pickle.load(f)
            
#             use_future_frames = agent.config.use_fut_frames if hasattr(agent.config, 'use_fut_frames') else False
#             agent_input = scene_loader.get_agent_input_from_token(token, use_fut_frames=use_future_frames)
            
#             # 获取场景和轨迹
#             scene = scene_loader.get_scene_from_token(token)
#             score_row["injection_status"] = "Success" if hasattr(scene, 'injected_trajectory') and scene.injected_trajectory is not None else "Failed"  # NEW: 标记注入状态

#             if agent.requires_scene:
#                 agent_trajectory = agent.compute_trajectory(agent_input, scene)
#             else:
#                 agent_trajectory = agent.compute_trajectory(agent_input)

#             print(f"SCORE DEBUG: After get_scene, injected_id={scene.injected_agent_id}, traj len={len(scene.injected_trajectory.poses) if scene.injected_trajectory else 0}")
#             # 生成 BEV 图像（即使注入失败也生成）
#             fig, ax = plot_adversarial_evaluation_bev(scene, agent_trajectory)
#             bev_image_path = output_dir / f"{token}_adversarial_{score_row['injection_status']}.png"
#             fig.savefig(bev_image_path, format="png", bbox_inches="tight")
#             plt.close(fig)
#             logger.info(f"Saved evaluation BEV for {token} to {bev_image_path} (Injection: {score_row['injection_status']})")



#             # <<< --- CORE FIX: Real-time Simulation for Injected Scenes --- >>>
#             injected_agent_id = getattr(scene, 'injected_agent_id', None)
            
#             if injected_agent_id:
#                 # --- REAL-TIME ADVERSARIAL EVALUATION ---
#                 print(f"PDM_SCORE: Adversarial scene detected for token {token}. Running REAL-TIME scoring.")
#                 score_row["injection_status"] = "Success"

#                 # <<< --- THE FINAL, CORRECT FIX FOR ALL ERRORS --- >>>
#                 # 1. Define a new, short-horizon sampling that matches NavSim's 5-second future.
#                 # PDM operates at a higher frequency (e.g., 0.2s interval).
#                 navsim_time_horizon = scene.scene_metadata.num_future_frames * 0.5
#                 pdm_interval = default_simulator.proposal_sampling.interval_length
#                 navsim_num_poses = int(navsim_time_horizon / pdm_interval)
                
#                 navsim_compatible_sampling = TrajectorySampling(
#                     num_poses=navsim_num_poses,
#                     time_horizon=navsim_time_horizon,
#                     interval_length=pdm_interval
#                 )

#                 # 2. Re-instantiate the simulator and scorer with this SHORT-HORIZON config.
#                 adv_simulator = instantiate(cfg.simulator, proposal_sampling=navsim_compatible_sampling)
#                 adv_scorer = instantiate(cfg.scorer, proposal_sampling=navsim_compatible_sampling)
                
#                 # 3. Simulate EGO's plan using the new short-horizon simulator.
#                 initial_ego_state = metric_cache.ego_state
#                 pred_trajectory_nuplan = transform_trajectory(agent_trajectory, initial_ego_state)
#                 pred_states_array = get_trajectory_as_array(pred_trajectory_nuplan, adv_simulator.proposal_sampling, initial_ego_state.time_point)
#                 simulated_ego_states = adv_simulator.simulate_proposals(pred_states_array[np.newaxis, ...], initial_ego_state)

#                 # 4. Create the observation object. It will now expect a shorter horizon, matching our scene.
#                 temp_scenario = NavSimScenario(
#                     scene, 
#                     map_root=os.environ["NUPLAN_MAPS_ROOT"], 
#                     map_version="nuplan-maps-v1.0"
#                 )
                
#                 # We can now robustly get map_radius from the config file `cfg`.
#                 try:
#                     map_radius = cfg.simulator.map_radius
#                 except Exception:
#                     map_radius = 50.0 # Fallback
                
#                 adversarial_observation = PDMObservation(
#                     trajectory_sampling=adv_simulator.proposal_sampling,
#                     proposal_sampling=adv_simulator.proposal_sampling,
#                     map_radius=map_radius,
#                 )
#                 # This call will now succeed because the expected length matches the data length.
#                 # print("[DEBUG] frames=", len(temp_scenario._scene.frames),
#                 #     "initial=", temp_scenario._initial_frame_idx,
#                 #     "allowed iters=", temp_scenario.get_number_of_iterations(),
#                 #     "iter_idx=", 3,
#                 #     "obs_samples=", adversarial_observation._observation_samples,
#                 #     "interval=", adversarial_observation._sample_interval)
                
#                 adversarial_observation.update_replay(temp_scenario, iteration_index=3) # The simulation starts at the 4th frame (index 3)
                
#                 # 5. Score using the new short-horizon scorer.
#                 scores = adv_scorer.score_proposals(
#                     simulated_ego_states,
#                     adversarial_observation,
#                     metric_cache.centerline,
#                     metric_cache.route_lane_ids,
#                     metric_cache.drivable_area_map,
#                 )
                
#                 # 6. Extract scores
#                 pred_idx = 0 
#                 pdm_result = PDMResults(
#                     no_at_fault_collisions=adv_scorer._multi_metrics[MultiMetricIndex.NO_COLLISION, pred_idx],
#                     drivable_area_compliance=adv_scorer._multi_metrics[MultiMetricIndex.DRIVABLE_AREA, pred_idx],
#                     driving_direction_compliance=adv_scorer._multi_metrics[MultiMetricIndex.DRIVING_DIRECTION, pred_idx],
#                     ego_progress=adv_scorer._weighted_metrics[WeightedMetricIndex.PROGRESS, pred_idx],
#                     time_to_collision_within_bound=adv_scorer._weighted_metrics[WeightedMetricIndex.TTC, pred_idx],
#                     comfort=adv_scorer._weighted_metrics[WeightedMetricIndex.COMFORTABLE, pred_idx],
#                     score=scores[pred_idx]
#                 )
#                 # <<< --- END OF FIX --- >>>

#             else:
#                 # --- STANDARD CACHED EVALUATION ---
#                 print(f"PDM_SCORE: Normal scene detected for {token}. Using metric cache.")
#                 score_row["injection_status"] = "Failed" 
#                 pdm_result = pdm_score(
#                     metric_cache=metric_cache,
#                     model_trajectory=agent_trajectory,
#                     future_sampling=default_simulator.proposal_sampling,
#                     simulator=default_simulator,
#                     scorer=default_scorer,
#                 )
            
#             score_row.update(asdict(pdm_result))

#         except FileNotFoundError as e:
#             score_row["valid"] = False
#             score_row["injection_status"] = "Error"
#         except Exception as e:
#             # logger.warning(f"----------- Agent failed for token {token}:")
#             traceback.print_exc()
#             score_row["valid"] = False
#             score_row["injection_status"] = "Error"  # NEW

#         pdm_results.append(score_row)
#     return pdm_results

def run_pdm_score(args: List[Dict[str, Union[List[str], DictConfig]]]) -> List[Dict[str, Any]]:
    # --- 1. 初始化 ---
    node_id = int(os.environ.get("NODE_RANK", 0))
    thread_id = str(uuid.uuid4())
    logger.info(f"Starting worker in thread_id={thread_id}, node_id={node_id}")

    cfg: DictConfig = args[0]["cfg"]
    log_names_for_worker = [a["log_file"] for a in args]
    tokens_for_worker = [t for a in args for t in a["tokens"]]

    # --- 2. 实例化核心组件 ---
    # 组件在 worker 内部实例化，确保每个进程有自己的实例
    default_simulator: PDMSimulator = instantiate(cfg.simulator)
    default_scorer: PDMScorer = instantiate(cfg.scorer)
    agent: AbstractAgent = instantiate(cfg.agent)
    agent.initialize()
    agent.is_eval = True

    output_dir = Path(cfg.output_dir) / "bev_images"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # --- 3. 【核心修正】正确地创建 SceneLoader ---
    # a) 智能地找到 scene_filter 配置
    if "scene_filter" in cfg:
        scene_filter_config = cfg.scene_filter
    elif "train_test_split" in cfg and "scene_filter" in cfg.train_test_split:
        scene_filter_config = cfg.train_test_split.scene_filter
    else:
        raise KeyError("Config Error: Could not find 'scene_filter' config.")

    # b) 实例化 SceneFilter 并覆盖 log_names
    scene_filter: SceneFilter = instantiate(scene_filter_config)
    scene_filter.log_names = log_names_for_worker
    scene_filter.tokens = tokens_for_worker

    # c) 创建 SceneLoader
    scene_loader = SceneLoader(
        sensor_blobs_path=Path(cfg.sensor_blobs_path) if cfg.sensor_blobs_path else None,
        data_path=Path(cfg.navsim_log_path),
        scene_filter=scene_filter,
        sensor_config=agent.get_sensor_config(),
        adversary_cfg=cfg.get('adversary', None)
    )
    metric_cache_loader = MetricCacheLoader(Path(cfg.metric_cache_path))
    
    # 确定要评估的场景
    # tokens_to_evaluate = list(set(tokens_for_worker) & set(metric_cache_loader.tokens))
    tokens_to_evaluate = ['1fd4a838b258571f','0b57b00279885fd4','1ad96f74e72750db','1c9f36db867b50bf','1c5019f2bc6052d6','1c8804a52fc0553c','1e78181bb1c150e4'] # 调试时可以只跑一个

    # --- 4. 遍历场景进行评估 ---
    pdm_results: List[Dict[str, Any]] = []
    for token in tqdm(tokens_to_evaluate, desc=f"Worker {thread_id[:6]}"):
        score_row = {"token": token, "valid": True, "injection_status": "Not Attempted"}
        
        try:
            # --- a. 加载数据 ---
            with lzma.open(metric_cache_loader.metric_cache_paths[token], "rb") as f:
                metric_cache: MetricCache = pickle.load(f)
            
            # 【核心修正】在注入之前获取 agent_input
            original_scene_for_input = scene_loader.get_scene_from_token(token)

            # # --- 步骤 b: 【V10 - 最终平滑滤波版预筛选逻辑】 ---
            # run_adversarial_flow = False 
            # max_curvature_threshold = 0.08 
            
            # if cfg.get('adversary', {}).get('enable', False):
            #     print(f"\n--- PRE-SCREENING FOR SCENE {token} (MetricCache-based V10) ---")
            #     centerline = metric_cache.centerline
                
            #     if centerline is not None and len(centerline.discrete_path) > 1:
                    
            #         # ======================= (*** 引入平滑滤波的核心修复 ***) =======================
            #         path_poses = np.array([[p.x, p.y, p.heading] for p in centerline.discrete_path])
            #         num_points = len(path_poses)

            #         # 1. 对路径点进行高斯平滑，sigma=1 表示平滑窗口大约覆盖几个点
            #         # 这能消除微小的抖动和噪声
            #         smoothed_x = gaussian_filter1d(path_poses[:, 0], sigma=1)
            #         smoothed_y = gaussian_filter1d(path_poses[:, 1], sigma=1)
                    
            #         # 2. 从平滑后的坐标重新计算航向角，确保一致性
            #         # 我们不再使用原始的、可能带噪声的 heading
            #         smoothed_headings = np.arctan2(np.diff(smoothed_y), np.diff(smoothed_x))
            #         smoothed_headings = np.append(smoothed_headings, smoothed_headings[-1]) # 补齐最后一个点
                    
            #         # 将平滑后的数据重新组合
            #         smoothed_path_poses = np.stack([smoothed_x, smoothed_y, smoothed_headings], axis=1)

            #         # 3. 在平滑后的路径上，使用一个更长的步长来计算曲率
            #         displacements_between_points = np.linalg.norm(np.diff(smoothed_path_poses[:, :2], axis=0), axis=1)
            #         distances = np.zeros(num_points)
            #         distances[1:] = np.cumsum(displacements_between_points)

            #         if distances[-1] < 10.0: # 路径总长度小于10米，太短无法判断，直接通过
            #             print("PRE-SCREEN WARN: Centerline is too short (< 10m). Assuming suitable.")
            #             run_adversarial_flow = True
            #         else:
            #             curvatures = []
            #             step = 5.0 # 使用5米的步长，更好地反映宏观趋势
                        
            #             for i in range(num_points):
            #                 target_dist = distances[i] + step
            #                 next_idx = np.searchsorted(distances, target_dist, side='left')
                            
            #                 if next_idx >= num_points: break 
            #                 if next_idx <= i: continue

            #                 # 使用平滑后的数据进行计算
            #                 pos1, heading1 = smoothed_path_poses[i, :2], smoothed_path_poses[i, 2]
            #                 pos2, heading2 = smoothed_path_poses[next_idx, :2], smoothed_path_poses[next_idx, 2]
                            
            #                 displacement = np.linalg.norm(pos2 - pos1)
            #                 if displacement < 1.0: continue # 步长太小则跳过
                            
            #                 heading_diff = heading2 - heading1
            #                 heading_diff_normalized = np.arctan2(np.sin(heading_diff), np.cos(heading_diff))
                            
            #                 curvatures.append(np.abs(heading_diff_normalized / displacement))

            #             if not curvatures:
            #                 print("PRE-SCREEN WARN: Could not compute curvature. Assuming suitable.")
            #                 run_adversarial_flow = True
            #             else:
            #                 max_curvature = np.max(curvatures)
            #                 print(f"PRE-SCREEN: Ego's future centerline max curvature (smoothed): {max_curvature:.4f} (Threshold: {max_curvature_threshold})")
            #                 if max_curvature <= max_curvature_threshold:
            #                     print("PRE-SCREEN: Scene deemed SUITABLE for attack.")
            #                     run_adversarial_flow = True
            #                 else:
            #                     print("PRE-SCREEN: SCENE SKIPPED due to high curvature in centerline.")
            #         # =========================================================================

            #     else:
            #         print("PRE-SCREEN WARN: Centerline not available in cache. Skipping attack.")
            
            # # --- 步骤 c: 根据筛选结果，决定是获取注入场景还是原始场景 ---
            # if run_adversarial_flow:
            #     # 只有在适合攻击时，才调用注入逻辑
            #     scene = scene_loader.get_scene_from_token(token)
            # else:
            #     # 否则，从头加载一个干净的原始场景
            #     scene = Scene.from_scene_dict_list(
            #         scene_loader.scene_frames_dicts[token],
            #         Path(cfg.sensor_blobs_path) if cfg.sensor_blobs_path else None,
            #         num_history_frames=scene_loader._scene_filter.num_history_frames,
            #         num_future_frames=scene_loader._scene_filter.num_future_frames,
            #         sensor_config=scene_loader._sensor_config,
            #     )

            # # --- 步骤 d: 后续的 Agent 推理、评分、绘图逻辑 (保持不变) ---
            # injected_agent_id = getattr(scene, 'injected_agent_id', None)
            
            # use_future_frames = agent._config.use_fut_frames if hasattr(agent, '_config') and hasattr(agent._config, 'use_fut_frames') else False
            # agent_input = scene.get_agent_input(use_fut_frames=use_future_frames)
            
            scene = original_scene_for_input
            injected_agent_id = None
            if cfg.get('adversary', {}).get('enable', False):
                scene = scene_loader.get_scene_from_token(token) # 再次调用以触发注入
                injected_agent_id = getattr(scene, 'injected_agent_id', None)
            
            # 在原始场景下获取 Agent 输入
            use_future_frames = agent._config.use_fut_frames if hasattr(agent, '_config') and hasattr(agent._config, 'use_fut_frames') else False
            agent_input = original_scene_for_input.get_agent_input(use_fut_frames=use_future_frames)

            # --- b. 计算 Agent 轨迹 ---
            # Agent 在被修改的场景中进行规划
            if agent.requires_scene:
                agent_trajectory = agent.compute_trajectory(agent_input, scene)
            else:
                agent_trajectory = agent.compute_trajectory(agent_input)

            # --- c. 绘制 BEV 图 ---
            status = "Success" if injected_agent_id else "Failed"
            score_row["injection_status"] = status
            file_suffix = f"adversarial_{status}" # 默认文件后缀
            if status == "Success":
                # 优先从 scene 对象中获取动态生成的描述
                dynamic_description = getattr(scene, 'dynamic_adversary_description', None)
                
                if dynamic_description:
                    # 从动态描述中解析行为
                    if "切入" in dynamic_description:
                        behavior_label = "cut_in"
                    elif "急刹" in dynamic_description:
                        behavior_label = "brake"
                    elif "直行" in dynamic_description:
                        behavior_label = "lane_following"
                    else:
                        behavior_label = "unknown"
                    file_suffix = behavior_label
                else:
                    # 如果 scene 对象上没有，再回退到从全局配置读取 (作为兜底)
                    adv_description = cfg.get('adversary', {}).get('description', '')
                    if "切入" in adv_description:
                        file_suffix = "cut_in" # 保持之前的行为
            
            fig, ax = plot_adversarial_evaluation_bev(scene, agent_trajectory)
            bev_image_path = output_dir / f"{token}_{file_suffix}.png"
            fig.savefig(bev_image_path, format="png", bbox_inches="tight")
            plt.close(fig)
            
            # --- d. 【核心修正】区分评估模式 ---
            if injected_agent_id:
                # --- 实时对抗评估 ---
                logger.info(f"PDM_SCORE: Adversarial scene for {token}. Running REAL-TIME scoring.\n{'='*40}")
                
                # 创建匹配场景长度的仿真器和评分器
                navsim_time_horizon = scene.scene_metadata.num_future_frames * 0.5
                pdm_interval = default_simulator.proposal_sampling.interval_length
                navsim_num_poses = int(navsim_time_horizon / pdm_interval)
                navsim_compatible_sampling = TrajectorySampling(num_poses=navsim_num_poses, time_horizon=navsim_time_horizon, interval_length=pdm_interval)
                
                adv_simulator = instantiate(cfg.simulator, proposal_sampling=navsim_compatible_sampling)
                adv_scorer = instantiate(cfg.scorer, proposal_sampling=navsim_compatible_sampling)
                
                # 模拟 Agent 轨迹
                initial_ego_state = metric_cache.ego_state
                pred_trajectory_nuplan = transform_trajectory(agent_trajectory, initial_ego_state)
                pred_states_array = get_trajectory_as_array(pred_trajectory_nuplan, adv_simulator.proposal_sampling, initial_ego_state.time_point)
                simulated_ego_states = adv_simulator.simulate_proposals(pred_states_array[np.newaxis, ...], initial_ego_state)

                # --- 3. 【最终修正】手动构建一个功能完整的 Observation 对象 ---
                map_radius = cfg.simulator.get('map_radius', 50.0)
                adversarial_observation = PDMObservation(
                    trajectory_sampling=adv_simulator.proposal_sampling,
                    proposal_sampling=adv_simulator.proposal_sampling,
                    map_radius=map_radius
                )
                
                # --- 手动执行 update_replay 的正确逻辑 ---
                temp_scenario = NavSimScenario(scene, map_root=os.environ["NUPLAN_MAPS_ROOT"], map_version="nuplan-maps-v1.0")
                
                # (这段逻辑是从我上一轮回复的 build_correct_observation 函数中提取并整合进来的)
                detection_tracks = []
                unique_objects = {}
                iteration_idx = scene.scene_metadata.num_history_frames - 1

                for i in range(adversarial_observation._observation_samples + 1):
                    frame_idx = iteration_idx + i
                    if frame_idx >= len(scene.frames): break
                    
                    current_frame = scene.frames[frame_idx]
                    tracked_objects_list = []
                    for agent_idx, track_token in enumerate(current_frame.annotations.track_tokens):
                        box_7d = current_frame.annotations.boxes[agent_idx]
                        velocity_3d = current_frame.annotations.velocity_3d[agent_idx]
                        object_type_str = current_frame.annotations.names[agent_idx]
                        
                        center_pose = StateSE2(x=box_7d[0], y=box_7d[1], heading=box_7d[6])
                        oriented_box = OrientedBox(center=center_pose, length=box_7d[3], width=box_7d[4], height=box_7d[5])

                        try:
                            object_type = next(t for t in TrackedObjectType if t.name.lower() in object_type_str.lower())
                        except StopIteration:
                            object_type = TrackedObjectType.UNKNOWN
                        
                        mock_tracked_object = SimpleNamespace(
                            tracked_object_type=object_type,
                            box=oriented_box,
                            velocity=velocity_3d,
                            track_token=track_token
                        )
                        tracked_objects_list.append(mock_tracked_object)

                        if track_token not in unique_objects:
                            unique_objects[track_token] = mock_tracked_object
                    
                    detection_tracks.append(DetectionsTracks(tracked_objects=tracked_objects_list))

                occupancy_maps = []
                for dt in detection_tracks:
                    tokens = [obj.track_token for obj in dt.tracked_objects]
                    polygons = [obj.box.geometry for obj in dt.tracked_objects]
                    occupancy_maps.append(PDMOccupancyMap(tokens, np.array(polygons, dtype=object)))
                
                expected_len = adversarial_observation._observation_samples + 1
                if len(occupancy_maps) < expected_len:
                    pad_len = expected_len - len(occupancy_maps)
                    last_map = occupancy_maps[-1] if occupancy_maps else PDMOccupancyMap([], np.array([], dtype=object))
                    occupancy_maps.extend([last_map] * pad_len)

                # 手动填充所有必需的属性
                adversarial_observation._occupancy_maps = occupancy_maps
                adversarial_observation._unique_objects = unique_objects
                adversarial_observation._collided_track_ids = []
                adversarial_observation._initialized = True
                # --- 手动构建结束 ---

                # 评分 (现在 adversarial_observation 是一个完整的对象，拥有 scorer 需要的所有属性)
                scores = adv_scorer.score_proposals(
                    simulated_ego_states,
                    adversarial_observation,  # <--- 使用我们自己构建的对象
                    metric_cache.centerline,
                    metric_cache.route_lane_ids,
                    metric_cache.drivable_area_map
                )
                
                # 提取分数
                pred_idx = 0 
                # 检查枚举是否存在，做兼容处理
                driving_direction_score = adv_scorer._multi_metrics[MultiMetricIndex.DRIVING_DIRECTION, pred_idx] if hasattr(MultiMetricIndex, 'DRIVING_DIRECTION') else 1.0
                
                pdm_result = PDMResults(
                    no_at_fault_collisions=adv_scorer._multi_metrics[MultiMetricIndex.NO_COLLISION, pred_idx],
                    drivable_area_compliance=adv_scorer._multi_metrics[MultiMetricIndex.DRIVABLE_AREA, pred_idx],
                    driving_direction_compliance=driving_direction_score,
                    ego_progress=adv_scorer._weighted_metrics[WeightedMetricIndex.PROGRESS, pred_idx],
                    time_to_collision_within_bound=adv_scorer._weighted_metrics[WeightedMetricIndex.TTC, pred_idx],
                    comfort=adv_scorer._weighted_metrics[WeightedMetricIndex.COMFORTABLE, pred_idx],
                    score=scores[pred_idx]
                )
            else:
                # --- 标准缓存评估 ---
                logger.info(f"PDM_SCORE: Normal scene for {token}. Using METRIC CACHE.")
                pdm_result = pdm_score(metric_cache, agent_trajectory, default_simulator.proposal_sampling, default_simulator, default_scorer)
            
            score_row.update(asdict(pdm_result))

        except Exception as e:
            logger.warning(f"----------- Worker failed for token {token}:")
            traceback.print_exc()
            score_row["valid"] = False
            score_row["injection_status"] = "Error"

        pdm_results.append(score_row)
        
    return pdm_results


# ###################################绘制BEV序列#########################################################
# from navsim.visualization.plots import plot_bev_frame
# def generate_bev_images_for_scene(scene, output_dir: Path):
#     output_dir.mkdir(parents=True, exist_ok=True)
#     for frame_idx in range(len(scene.frames)):
#         fig, ax = plot_bev_frame(scene, frame_idx)
#         bev_image_path = output_dir / f"frame_{frame_idx}_bev.png"
#         fig.savefig(bev_image_path, format="png", bbox_inches="tight")
#         plt.close(fig)
#         # logger.info(f"已保存第 {frame_idx} 帧的 BEV 图像到 {bev_image_path}")
#     logger.info(f"已保存 {len(scene.frames)} 帧 BEV 图像到 {output_dir}")


# def run_pdm_score(args: List[Dict[str, Union[List[str], DictConfig]]]) -> List[Dict[str, Any]]:
#     node_id = int(os.environ.get("NODE_RANK", 0))
#     thread_id = str(uuid.uuid4())
#     logger.info(f"Starting worker in thread_id={thread_id}, node_id={node_id}")

#     log_names = [a["log_file"] for a in args]
#     tokens = [t for a in args for t in a["tokens"]]
#     cfg: DictConfig = args[0]["cfg"]

#     simulator: PDMSimulator = instantiate(cfg.simulator)
#     scorer: PDMScorer = instantiate(cfg.scorer)
#     assert simulator.proposal_sampling == scorer.proposal_sampling, "Simulator and scorer proposal sampling has to be identical"
#     agent: AbstractAgent = instantiate(cfg.agent)
#     agent.initialize()
#     agent.is_eval = True

#     # 创建输出目录保存 BEV 图像
#     output_dir = Path(cfg.output_dir) / "bev_images"
#     output_dir.mkdir(parents=True, exist_ok=True)

#     metric_cache_loader = MetricCacheLoader(Path(cfg.metric_cache_path))
#     scene_filter: SceneFilter = instantiate(cfg.scene_filter)
#     scene_filter.log_names = log_names
#     scene_filter.tokens = tokens
#     scene_loader = SceneLoader(
#         sensor_blobs_path=Path(cfg.sensor_blobs_path),
#         data_path=Path(cfg.navsim_log_path),
#         scene_filter=scene_filter,
#         sensor_config=agent.get_sensor_config(),
#     )

#     # tokens_to_evaluate = list(set(scene_loader.tokens) & set(metric_cache_loader.tokens))
#     tokens_to_evaluate = ['1fd4a838b258571f']
#     pdm_results: List[Dict[str, Any]] = []
#     for idx, (token) in enumerate(tokens_to_evaluate):
#         logger.info(f"Processing scenario {idx + 1} / {len(tokens_to_evaluate)} ...")
#         score_row: Dict[str, Any] = {"token": token, "valid": True}
#         try:
#             # 加载缓存和输入
#             metric_cache_path = metric_cache_loader.metric_cache_paths[token]
#             with lzma.open(metric_cache_path, "rb") as f:
#                 metric_cache: MetricCache = pickle.load(f)

#             use_future_frames = agent.config.use_fut_frames if hasattr(agent.config, 'use_fut_frames') else False
#             agent_input = scene_loader.get_agent_input_from_token(token, use_fut_frames=use_future_frames)
            
#             # 获取场景并生成 BEV 图像序列
#             scene = scene_loader.get_scene_from_token(token)

#             # #=============================新增： 可选对抗注入（条件模型优先）==================
#             # enable_adversary = bool(getattr(cfg, 'enable_adversary', False))
#             # if enable_adversary:
#             #     adv_desc = getattr(cfg, 'adversary_description', '')
#             #     adv_horizon = int(getattr(cfg, 'adversary_horizon', 10))
#             #     cond_ckpt = getattr(cfg, 'adversary_cond_ckpt', '')
#             #     if isinstance(cond_ckpt, str) and len(cond_ckpt) > 0:
#             #         adv_info = inject_adversary_with_conditional_model(scene, description=adv_desc, ckpt_path=cond_ckpt, horizon=adv_horizon)
#             #     else:
#             #         adv_info = inject_adversary_into_scene(scene, description=adv_desc, horizon=adv_horizon)
#             #     logger.info(f"Adversary injection: {adv_info}")
#             #=========================================================================================
#             scene_output_dir = output_dir / token
#             generate_bev_images_for_scene(scene, scene_output_dir)

#             # 计算轨迹和 PDM 分数
#             if agent.requires_scene:
#                 agent_trajectory = agent.compute_trajectory(agent_input, scene)
#             else:
#                 agent_trajectory = agent.compute_trajectory(agent_input)
#             pdm_result = pdm_score(
#                 metric_cache=metric_cache,
#                 model_trajectory=agent_trajectory,
#                 future_sampling=simulator.proposal_sampling,
#                 simulator=simulator,
#                 scorer=scorer,
#             )
#             score_row.update(asdict(pdm_result))
#         except Exception as e:
#             # logger.warning(f"----------- Agent failed for token {token}:")
#             # traceback.print_exc()
#             logger.warning(f"Agent failed for token {token}: {str(e)}")
#             score_row["valid"] = False

#         pdm_results.append(score_row)
#     return pdm_results




if __name__ == "__main__":
    main()
