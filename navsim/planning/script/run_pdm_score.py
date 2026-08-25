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
from shapely.geometry import Point
import sys

PROJECT_ROOT = Path(os.environ.get("NAVSIM_DEVKIT_ROOT", Path(__file__).resolve().parents[3]))
NUPLAN_DEVKIT_ROOT = str(PROJECT_ROOT / "nuplan-devkit")
if NUPLAN_DEVKIT_ROOT not in sys.path:
    # 插入到索引 0，强制覆盖所有旧的 Challenger 路径
    sys.path.insert(0, NUPLAN_DEVKIT_ROOT)

# --- 导入 nuplan 和 navsim 的核心类 ---
from nuplan.common.maps.maps_datatypes import SemanticMapLayer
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
from navsim.planning.replanner.safety_monitor import is_ttc_violation_found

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

    # +++ 新增：实例化重规划器 +++
    mpc_replanner = MPCReplanner()
    TTC_THRESHOLD = 2.0 # 安全TTC阈值（秒）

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
    # tokens_to_evaluate = ['1fd4a838b258571f','0b57b00279885fd4','1ad96f74e72750db','1c9f36db867b50bf','1c5019f2bc6052d6','1c8804a52fc0553c','1e78181bb1c150e4'] # 调试时可以只跑一个
    # tokens_to_evaluate = ['01d061d9a66451ea'] # 调试时可以只跑一个
    tokens_to_evaluate = ['1fd4a838b258571f']

    # --- 4. 遍历场景进行评估 ---
    pdm_results: List[Dict[str, Any]] = []
    for token in tqdm(tokens_to_evaluate, desc=f"Worker {thread_id[:6]}"):
        score_row = {"token": token, "valid": True, "injection_status": "Not Attempted", "replanned": False}
        
        try:
            # --- a. 加载数据 ---
            with lzma.open(metric_cache_loader.metric_cache_paths[token], "rb") as f:
                metric_cache: MetricCache = pickle.load(f)
            
            # 【核心修正】在注入之前获取 agent_input
            original_scene_for_input = scene_loader.get_scene_from_token(token)
            
            scene = original_scene_for_input
            injected_agent_id = None
            if cfg.get('adversary', {}).get('enable', False):
                scene = scene_loader.get_scene_from_token(token) # 再次调用以触发注入
                injected_agent_id = getattr(scene, 'injected_agent_id', None)
            
            # 在原始场景下获取 Agent 输入
            use_future_frames = agent._config.use_fut_frames if hasattr(agent, '_config') and hasattr(agent._config, 'use_fut_frames') else False
            agent_input = original_scene_for_input.get_agent_input(use_fut_frames=use_future_frames)

            # --- b. 计算 Agent算法 轨迹 ---
            # Agent 在被修改的场景中进行规划
            if agent.requires_scene:
                agent_trajectory = agent.compute_trajectory(agent_input, scene)
            else:
                agent_trajectory = agent.compute_trajectory(agent_input)

            # initial_ego_state = metric_cache.ego_state
            # agent_trajectory_nuplan = transform_trajectory(agent_trajectory, initial_ego_state)
            # agent_traj_global_planned = get_trajectory_as_array(
            #     agent_trajectory_nuplan,
            #     default_simulator.proposal_sampling,
            #     initial_ego_state.time_point
            # )
            # simulated_agent_traj_global = default_simulator.simulate_proposals(
            #     agent_traj_global_planned[np.newaxis, ...], initial_ego_state
            # ).squeeze(0)

            # # ==========================================================
            # #              +++ SafetyCopilot 干预逻辑 +++
            # # ==========================================================
            # final_agent_trajectory = agent_trajectory # 默认使用原始轨迹
            # injected_agent_id = getattr(scene, 'injected_agent_id', None)
            
            # if injected_agent_id:
            #     # 场景中有对抗轨迹，启动安全检查
            #     logger.info(f"SafetyCopilot: Adversary detected. Checking trajectory for token {token}.")

            #     # 2. 获取对抗车辆的全局轨迹
            #     adv_traj_global = scene.injected_trajectory_global
                
            #     # 3. 检查TTC违例
            #     ego_dims = (4.5, 2.0)  # (length, width)
            #     adv_dims = (4.5, 2.0)  # (length, width) - 实际应从场景数据中获取
            #     # +++ 新增：从metric_cache获取是否在交叉路口的信息 +++
            #     # PDMScorer的逻辑是检查自车是否在INTERSECTION图层上
            #     # metric_cache.drivable_area_map.is_in_layer() 可以实现此功能
            #     ego_point_at_planning = Point(initial_ego_state.rear_axle.x, initial_ego_state.rear_axle.y)
            #     is_ego_in_intersection = metric_cache.drivable_area_map.is_in_layer(
            #         ego_point_at_planning, layer=SemanticMapLayer.INTERSECTION
            #     )
            #     # 调用新的、与PDM评分一致的检查函数，并传入is_in_intersection
            #     has_ttc_violation = is_ttc_violation_found(
            #         simulated_agent_traj_global[:, :3], 
            #         adv_traj_global, 
            #         ego_dims, 
            #         adv_dims,
            #         is_in_intersection=is_ego_in_intersection # <--- 传入新参数
            #     )
            #     logger.info(f"SafetyCopilot: TTC violation check result: {has_ttc_violation}")

            #     # 4. 决策与重规划
            #     replanned_trajectory = None # 初始化重规划轨迹为None
            #     if has_ttc_violation:
            #         logger.warning("SafetyCopilot: POTENTIAL COLLISION! Triggering MPC re-planning...")
                    
            #         replanned_trajectory = mpc_replanner.plan(
            #             initial_ego_state,
            #             adv_traj_global,
            #             simulated_agent_traj_global[:, :3]  # <--- 使用WoTE的轨迹作为参考！
            #         )
                    
            #         if replanned_trajectory:
            #             logger.info("SafetyCopilot: Re-planning successful. Using new trajectory.")
            #             final_agent_trajectory = replanned_trajectory
            #             score_row["replanned"] = True
            #         else:
            #             logger.error("SafetyCopilot: Re-planning FAILED! Falling back to original trajectory.")
            #             # 在此可以添加额外的安全措施，如紧急刹车轨迹
            #     else:
            #         logger.info("SafetyCopilot: Original plan is safe. No intervention needed.")
            
            
            # --- d. 【核心修正】区分评估模式 ---
            # # 决定最终用于评分的轨迹
            # final_trajectory_for_scoring = replanned_trajectory if replanned_trajectory else agent_trajectory
            if injected_agent_id:

                # # 注意：这里也需要对重规划后的轨迹进行模拟
                # if replanned_trajectory:
                #     replanned_traj_nuplan = transform_trajectory(replanned_trajectory, initial_ego_state)
                #     replanned_traj_array = get_trajectory_as_array(replanned_traj_nuplan, adv_simulator.proposal_sampling, initial_ego_state.time_point)
                #     simulated_states_for_scoring = adv_simulator.simulate_proposals(replanned_traj_array[np.newaxis, ...], initial_ego_state)
                # else:
                #     # 如果没有重规划，直接使用我们之前模拟好的结果
                #     simulated_states_for_scoring = simulated_agent_traj_global[np.newaxis, ...]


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


            # ==========================================================
            #       +++ SafetyCopilot 干预逻辑 (基于评分结果) +++
            # ==========================================================
            replanned_trajectory = None
            if injected_agent_id and pdm_result.time_to_collision_within_bound == 0.0:
                logger.warning(f"SafetyCopilot: PDM score indicates TTC violation (score={pdm_result.time_to_collision_within_bound}). Triggering MPC re-planning...")
                
                # 将原始规划转换为全局轨迹以用作参考
                agent_traj_global_planned = get_trajectory_as_array(
                    transform_trajectory(agent_trajectory, metric_cache.ego_state),
                    default_simulator.proposal_sampling,
                    metric_cache.ego_state.time_point
                )
                
                replanned_trajectory = mpc_replanner.plan(
                    metric_cache.ego_state,
                    scene.injected_trajectory_global,
                    agent_traj_global_planned[:, :3] # 传入全局参考轨迹
                )
                
                if replanned_trajectory:
                    logger.info("SafetyCopilot: Re-planning successful.")
                    score_row["replanned"] = True
                else:
                    logger.error("SafetyCopilot: Re-planning FAILED!")
            elif injected_agent_id:
                logger.info("SafetyCopilot: PDM score indicates plan is safe. No intervention needed.")


            # --- 绘制 BEV 图 ---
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
            
            fig, ax = plot_adversarial_evaluation_bev(scene=scene, agent_trajectory=agent_trajectory, replanned_trajectory=replanned_trajectory)
            bev_image_path = output_dir / f"{token}_{file_suffix}.png"
            fig.savefig(bev_image_path, format="png", bbox_inches="tight")
            plt.close(fig)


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
