import pandas as pd
from tqdm import tqdm
import traceback
import hydra
from hydra.utils import instantiate
from omegaconf import DictConfig
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Any, Dict, List, Union, Tuple
from dataclasses import asdict
from datetime import datetime
import logging
import lzma
import pickle
import os
import uuid
import ray
import torch

from nuplan.planning.script.builders.logging_builder import build_logger
from nuplan.planning.utils.multithreading.worker_utils import worker_map
from navsim.planning.script.builders.worker_pool_builder import build_worker
from navsim.common.dataloader import MetricCacheLoader
from navsim.agents.abstract_agent import AbstractAgent
from navsim.evaluate.pdm_score import pdm_score
from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator
from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer
from navsim.common.dataloader import SceneLoader, SceneFilter
from navsim.planning.metric_caching.metric_cache import MetricCache
from navsim.common.dataclasses import SensorConfig
from navsim.visualization.plots import plot_bev_with_agent_and_traj_candidates
from navsim.visualization.plots import plot_bev_with_agent
from navsim.common.dataclasses import Scene, Trajectory

logger = logging.getLogger(__name__)

CONFIG_PATH = "config/pdm_scoring"
CONFIG_NAME = "default_run_pdm_score"

# @hydra.main(config_path=CONFIG_PATH, config_name=CONFIG_NAME)
# def main(cfg: DictConfig) -> None:
#     build_logger(cfg)
#     worker = build_worker(cfg)

#     # Determine the device (GPU if available, else CPU)
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     logger.info(f"Using device: {device}")


#     # Extract scenes based on scene-loader to know which tokens to distribute across workers
#     # TODO: infer the tokens per log from metadata, to not have to load metric cache and scenes here
#     scene_loader = SceneLoader(
#         sensor_blobs_path=None,
#         data_path=Path(cfg.navsim_log_path),
#         scene_filter=instantiate(cfg.scene_filter),
#         sensor_config=SensorConfig.build_no_sensors(),
#     )
#     metric_cache_loader = MetricCacheLoader(Path(cfg.metric_cache_path))

#     tokens_to_evaluate = list(set(scene_loader.tokens) & set(metric_cache_loader.tokens))
#     num_missing_metric_cache_tokens = len(set(scene_loader.tokens) - set(metric_cache_loader.tokens))
#     num_unused_metric_cache_tokens = len(set(metric_cache_loader.tokens) - set(scene_loader.tokens))
#     if num_missing_metric_cache_tokens > 0:
#         logger.warning(f"Missing metric cache for {num_missing_metric_cache_tokens} tokens. Skipping these tokens.")
#     if num_unused_metric_cache_tokens > 0:
#         logger.warning(f"Unused metric cache for {num_unused_metric_cache_tokens} tokens. Skipping these tokens.")
#     logger.info("Starting pdm scoring of %s scenarios...", str(len(tokens_to_evaluate)))
#     data_points = [
#         {
#             "cfg": cfg,
#             "log_file": log_file,
#             "tokens": tokens_list,
#         }
#         for log_file, tokens_list in scene_loader.get_tokens_list_per_log().items()
#     ]

#     single_eval = getattr(cfg, 'single_eval', False)
#     # single-threaded worker_map
#     print("Running single-threaded worker_map")
#     score_rows = run_pdm_score(data_points, device)

#     pdm_score_df = pd.DataFrame(score_rows)
#     num_sucessful_scenarios = pdm_score_df["valid"].sum()
#     num_failed_scenarios = len(pdm_score_df) - num_sucessful_scenarios
#     average_row = pdm_score_df.drop(columns=["token", "valid"]).mean(skipna=True)
#     average_row["token"] = "average"
#     average_row["valid"] = pdm_score_df["valid"].all()
#     pdm_score_df.loc[len(pdm_score_df)] = average_row

#     save_path = Path(cfg.output_dir)
#     timestamp = datetime.now().strftime("%Y.%m.%d.%H.%M.%S")
#     pdm_score_df.to_csv(save_path / f"{timestamp}.csv")

#     logger.info(f"""
#         Finished running evaluation.
#             Number of successful scenarios: {num_sucessful_scenarios}. 
#             Number of failed scenarios: {num_failed_scenarios}.
#             Final average score of valid results: {pdm_score_df['score'].mean()}.
#             Results are stored in: {save_path / f"{timestamp}.csv"}.
#     """)

# def run_pdm_score(args: List[Dict[str, Union[List[str], DictConfig]]], device: torch.device) -> List[Dict[str, Any]]:
#     node_id = int(os.environ.get("NODE_RANK", 0))
#     thread_id = str(uuid.uuid4())
#     logger.info(f"Starting worker in thread_id={thread_id}, node_id={node_id}")

#     log_names = [a["log_file"] for a in args]
#     tokens = [t for a in args for t in a["tokens"]]
#     cfg: DictConfig = args[0]["cfg"]

#     # Move simulator, scorer, and agent to the specified device
#     simulator: PDMSimulator = instantiate(cfg.simulator)
#     scorer: PDMScorer = instantiate(cfg.scorer)
#     assert simulator.proposal_sampling == scorer.proposal_sampling, "Simulator and scorer proposal sampling has to be identical"
#     agent: AbstractAgent = instantiate(cfg.agent).to(device)
#     agent.initialize()
#     agent.is_eval = True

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

#     tokens_to_evaluate = list(set(scene_loader.tokens) & set(metric_cache_loader.tokens))
#     pdm_results: List[Dict[str, Any]] = []
#     for idx, token in enumerate(tokens_to_evaluate):
#         logger.info(
#             f"Processing scenario {idx + 1} / {len(tokens_to_evaluate)} in thread_id={thread_id}, node_id={node_id}"
#         )
#         score_row: Dict[str, Any] = {"token": token, "valid": True}
#         try:
#             metric_cache_path = metric_cache_loader.metric_cache_paths[token]
#             with lzma.open(metric_cache_path, "rb") as f:
#                 metric_cache: MetricCache = pickle.load(f)

#             agent_input = scene_loader.get_agent_input_from_token(token)
#             if agent.requires_scene:
#                 scene = scene_loader.get_scene_from_token(token)
#                 trajectory = agent.compute_trajectory_gpu(agent_input, scene)
#             else:
#                 trajectory = agent.compute_trajectory_gpu(agent_input)

#             # Ensure trajectory is on the correct device
#             if hasattr(trajectory, 'to'):
#                 trajectory = trajectory.to(device)

#             pdm_result = pdm_score(
#                 metric_cache=metric_cache,
#                 model_trajectory=trajectory,
#                 future_sampling=simulator.proposal_sampling,
#                 simulator=simulator,
#                 scorer=scorer,
#             )
#             # Move results back to CPU if necessary
#             pdm_result_dict = asdict(pdm_result)
#             for key, value in pdm_result_dict.items():
#                 if isinstance(value, torch.Tensor):
#                     pdm_result_dict[key] = value.cpu().item()
#             score_row.update(pdm_result_dict)
#         except Exception as e:
#             logger.warning(f"----------- Agent failed for token {token}:")
#             traceback.print_exc()
#             score_row["valid"] = False

#         pdm_results.append(score_row)
#     return pdm_results





@hydra.main(config_path=CONFIG_PATH, config_name=CONFIG_NAME)
def main(cfg: DictConfig) -> None:
    build_logger(cfg)
    worker = build_worker(cfg)

    # Load scene and metric cache
    scene_loader = SceneLoader(
        sensor_blobs_path=None,
        data_path=Path(cfg.navsim_log_path),
        scene_filter=instantiate(cfg.scene_filter),
        sensor_config=SensorConfig.build_no_sensors(),
    )
    metric_cache_loader = MetricCacheLoader(Path(cfg.metric_cache_path))

    # Determine tokens to evaluate
    tokens_to_evaluate = list(set(scene_loader.tokens) & set(metric_cache_loader.tokens))
    num_missing_metric_cache_tokens = len(set(scene_loader.tokens) - set(metric_cache_loader.tokens))
    num_unused_metric_cache_tokens = len(set(metric_cache_loader.tokens) - set(scene_loader.tokens))
    if num_missing_metric_cache_tokens > 0:
        logger.warning(f"Missing metric cache for {num_missing_metric_cache_tokens} tokens. Skipping these tokens.")
    if num_unused_metric_cache_tokens > 0:
        logger.warning(f"Unused metric cache for {num_unused_metric_cache_tokens} tokens. Skipping these tokens.")
    logger.info(f"Starting pdm scoring of {len(tokens_to_evaluate)} scenarios...")

    # Organize data points by log file
    data_points = [
        {
            "cfg": cfg,
            "log_file": log_file,
            "tokens": tokens_list,
        }
        for log_file, tokens_list in scene_loader.get_tokens_list_per_log().items()
    ]

    # Run evaluation (single-threaded or multi-threaded)
    single_eval = getattr(cfg, 'single_eval', False)
    if single_eval:
        logger.info("Running single-threaded worker_map")
        score_rows = run_pdm_score(data_points)
    else:
        logger.info("Running multi-threaded Ray tasks")
        # Dispatch Ray tasks, wrap each data_point in a list
        ray_tasks = [run_pdm_score.remote([data_point]) for data_point in data_points]
        score_rows = []
        for task in tqdm(ray_tasks, desc="Ray objects"):
            score_rows.extend(ray.get(task))

    # Summarize results
    pdm_score_df = pd.DataFrame(score_rows)
    logger.info(f"DataFrame columns: {pdm_score_df.columns.tolist()}")
    num_sucessful_scenarios = pdm_score_df["valid"].sum()
    num_failed_scenarios = len(pdm_score_df) - num_sucessful_scenarios
    logger.info(f"Valid results: {num_sucessful_scenarios}")

    # Compute average score for valid results
    if num_sucessful_scenarios > 0:
        average_score = pdm_score_df[pdm_score_df["valid"]]["score"].mean()
        logger.info(f"Final average score of valid results: {average_score}")
    else:
        logger.warning("No valid results to compute average score")
        average_score = 0.0

    # Compute average row
    average_row = pdm_score_df.drop(columns=["token", "valid"]).mean(skipna=True)
    average_row["token"] = "average"
    average_row["valid"] = pdm_score_df["valid"].all()
    pdm_score_df.loc[len(pdm_score_df)] = average_row

    # Save results to CSV
    save_path = Path(cfg.output_dir)
    timestamp = datetime.now().strftime("%Y.%m.%d.%H.%M.%S")
    pdm_score_df.to_csv(save_path / f"{timestamp}.csv")

    # Log summary
    logger.info(f"""
        Finished running evaluation.
            Number of successful scenarios: {num_sucessful_scenarios}. 
            Number of failed scenarios: {num_failed_scenarios}.
            Final average score of valid results: {average_score}.
            Results are stored in: {save_path / f"{timestamp}.csv"}.
    """)

@ray.remote(num_gpus=1)
def run_pdm_score(args: List[Dict[str, Union[List[str], DictConfig]]]) -> List[Dict[str, Any]]:
    node_id = int(os.environ.get("NODE_RANK", 0))
    thread_id = str(uuid.uuid4())
    logger.info(f"Starting worker in thread_id={thread_id}, node_id={node_id}")
    logger.info(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        logger.info(f"GPU device: {torch.cuda.get_device_name(0)}")

    # Validate args
    if not isinstance(args, list) or not all(isinstance(a, dict) for a in args):
        raise ValueError(f"Expected args to be List[Dict], got {type(args)}: {args}")

    log_names = [a["log_file"] for a in args]
    tokens = [t for a in args for t in a["tokens"]]
    cfg: DictConfig = args[0]["cfg"]

    simulator: PDMSimulator = instantiate(cfg.simulator)
    scorer: PDMScorer = instantiate(cfg.scorer)
    assert simulator.proposal_sampling == scorer.proposal_sampling
    agent: AbstractAgent = instantiate(cfg.agent)
    agent.initialize()
    if torch.cuda.is_available():
        agent.to('cuda')
        logger.info("Agent moved to GPU")
    agent.is_eval = True

    output_dir = Path(cfg.output_dir) / "bev_images"
    output_dir.mkdir(parents=True, exist_ok=True)

    metric_cache_loader = MetricCacheLoader(Path(cfg.metric_cache_path))
    scene_filter: SceneFilter = instantiate(cfg.scene_filter)
    scene_filter.log_names = log_names
    scene_filter.tokens = tokens
    scene_loader = SceneLoader(
        sensor_blobs_path=Path(cfg.sensor_blobs_path),
        data_path=Path(cfg.navsim_log_path),
        scene_filter=scene_filter,
        sensor_config=agent.get_sensor_config(),
    )

    tokens_to_evaluate = list(set(scene_loader.tokens) & set(metric_cache_loader.tokens))
    pdm_results: List[Dict[str, Any]] = []
    for idx, (token) in enumerate(tqdm(tokens_to_evaluate, desc="Processing scenarios")):
        logger.info(f"Processing scenario {idx + 1} / {len(tokens_to_evaluate)} in thread_id={thread_id}, node_id={node_id}")
        score_row: Dict[str, Any] = {"token": token, "valid": True}
        try:
            metric_cache_path = metric_cache_loader.metric_cache_paths[token]
            with lzma.open(metric_cache_path, "rb") as f:
                metric_cache: MetricCache = pickle.load(f)

            use_future_frames = agent.config.use_fut_frames if hasattr(agent.config, 'use_fut_frames') else False
            agent_input = scene_loader.get_agent_input_from_token(token, use_fut_frames=use_future_frames)

            scene = scene_loader.get_scene_from_token(token)
            logger.info(f"Agent input valid: {agent_input is not None}")
            logger.info(f"Scene valid: {scene is not None}")

            if agent.requires_scene:
                agent_trajectory, all_traj_candidates, final_scores, im_rewards = agent.compute_trajectory_with_vis_gpu(agent_input, scene)
                logger.info(f"Agent trajectory shape: {agent_trajectory.poses.shape}")
                logger.info(f"All traj candidates shape: {all_traj_candidates.shape}")
                logger.info(f"Final scores shape: {final_scores.shape}")
                logger.info(f"Im rewards shape: {im_rewards.shape}")
            else:
                agent_trajectory = agent.compute_trajectory_gpu(agent_input)
                all_traj_candidates, final_scores, im_rewards = None, None, None

            # Generate BEV image
            fig, ax = plot_bev_with_agent_and_traj_candidates(
                scene=scene,
                agent=agent,
                all_traj_candidates=all_traj_candidates,
                scores=im_rewards,
            )
            bev_image_path = output_dir / f"{token}_bev.png"
            fig.savefig(bev_image_path, format="png", bbox_inches="tight")
            plt.close(fig)
            logger.info(f"Saved BEV image for token {token} to {bev_image_path}")

            # Compute PDM score
            pdm_result = pdm_score(
                metric_cache=metric_cache,
                model_trajectory=agent_trajectory,
                future_sampling=simulator.proposal_sampling,
                simulator=simulator,
                scorer=scorer,
            )
            logger.info(f"PDM result: {asdict(pdm_result)}")
            score_row.update(asdict(pdm_result))
        except Exception as e:
            logger.warning(f"----------- Agent failed for token {token}:")
            logger.error(f"Exception: {str(e)}")
            traceback.print_exc()
            score_row["valid"] = False
            score_row["score"] = 0.0
        pdm_results.append(score_row)
        torch.cuda.empty_cache()
    return pdm_results



if __name__ == "__main__":
    main()
