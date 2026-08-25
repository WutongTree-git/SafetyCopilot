import hydra
from omegaconf import DictConfig
import os
import pickle
import numpy as np
from tqdm import tqdm
from pathlib import Path
import matplotlib.pyplot as plt
import torch
from typing import Optional, Dict, Set
import logging
import traceback

# 引入必要组件
from navsim.common.dataloader import Scene, SceneLoader, SceneFilter, SensorConfig, parse_chain_to_description
from navsim.challenger.atg.advtg.Scene_analyzer.extractor import SceneAnalyzer
from navsim.challenger.atg.advtg.Knowledge_Graph.retriever import KnowledgeGraphRetriever
from navsim.challenger.atg.advtg.kg_parser import get_relative_semantic_region
from navsim.visualization.plots import plot_data_extraction_bev


# 配置日志，用于详细输出
logging.basicConfig(level=logging.INFO, format='[%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)

def find_target_agent_no_model(scene, description, time_idx):
    frame = scene.frames[time_idx]
    target_region = get_semantic_region_from_description(description)
    if target_region is None: return None
    
    candidates = {}
    MAX_LATERAL_DISTANCE = 10.0

    for agent_idx, agent_track_id in enumerate(frame.annotations.track_tokens):
        if 'vehicle' not in frame.annotations.names[agent_idx]: continue
        
        # NavSim local: x longitudinal, y lateral left
        box = frame.annotations.boxes[agent_idx]
        long_dist = box[0]
        lat_dist = box[1]

        if abs(lat_dist) > MAX_LATERAL_DISTANCE: continue

        agent_region = get_relative_semantic_region(long_dist, lat_dist)
        if agent_region and target_region in agent_region:
            distance = np.hypot(long_dist, lat_dist)
            if distance < 50.0:
                # 检查历史 (前3帧)
                has_history = True
                for h in range(1, 4):
                    prev_idx = time_idx - h
                    if prev_idx >= 0:
                        if agent_track_id not in scene.frames[prev_idx].annotations.track_tokens:
                            has_history = False
                            break
                if has_history:
                    candidates[agent_track_id] = distance
    
    if not candidates: return None
    return min(candidates, key=candidates.get)

def get_semantic_region_from_description(description: str) -> Optional[str]:
    """从描述中提取出纯粹的地理位置关键词。"""
    regions = ["左前方", "右前方", "正前方", "左侧", "右侧", "左后方", "右后方", "正后方"]
    for region in regions:
        if region in description:
            return region
    return None # 如果没有找到，说明我们不关心具体位置

def parse_description_to_config(desc):
    """简单解析描述为 Label 配置"""
    config = {'label': 'unknown', 'rewards': []}
    if "切入" in desc:
        config['label'] = 'cut_in'
    elif "急刹" in desc:
        config['label'] = 'sudden_brake'
    elif "直行" in desc:
        config['label'] = 'lane_following'
    return config

def is_scene_suitable_for_attack(
    scene: Scene, 
    token_str: str,  # 【修改】显式传入 token 字符串，不再信任 scene.metadata
    total_time_s: float = 7.0, 
    heading_change_threshold_deg: float = 20.0
) -> bool:
    """
    【最终稳健版 V13 - 强制调试版】
    """
    try:
        print(f"\n>>>>>> CHECKING SCENE: {token_str} <<<<<<", flush=True)
        
        # 2. 提取历史轨迹
        history_frames = scene.frames[:scene.scene_metadata.num_history_frames]
        if not history_frames:
            print(f"WARN: Scene {token_str} has no history frames.", flush=True)
            return False
            
        history_headings = [f.ego_status.ego_pose[2] for f in history_frames]
        
        # 3. 提取未来轨迹
        future_frames = scene.frames[scene.scene_metadata.num_history_frames:]
        future_headings = [f.ego_status.ego_pose[2] for f in future_frames]

        # 4. 合并并解卷绕
        full_headings = np.array(history_headings + future_headings)
        headings_unwrapped = np.unwrap(full_headings)
        
        # 5. 截取前 7s (14帧)
        num_frames = len(headings_unwrapped)
        check_len = min(num_frames, int(total_time_s * 2)) # 2Hz
        
        if check_len < 2:
            return True 

        initial_h = headings_unwrapped[0]
        final_h = headings_unwrapped[check_len - 1]
        
        total_change_deg = np.rad2deg(abs(final_h - initial_h))
        
        print(f"  > Heading Change: {total_change_deg:.2f} deg", flush=True)
        
        if total_change_deg <= heading_change_threshold_deg:
            print(f"  > RESULT: SUITABLE", flush=True)
            return True
        else:
            print(f"  > RESULT: SKIPPED (Curved)", flush=True)
            return False

    except Exception as e:
        print(f"PRE-SCREEN ERROR for {scene.scene_metadata.scene_token}: {e}", flush=True)
        traceback.print_exc()
        return True





@hydra.main(config_path="config/pdm_scoring", config_name="default_run_data_extraction")
def main(cfg: DictConfig):
    navsim_log_path = Path(cfg.navsim_log_path)
    ckpt_path = Path(cfg.adversary_ckpt_path)
    data_save_dir = Path(cfg.extraction_output_dir)
    vis_save_dir = Path(cfg.visualization_output_dir)
    extraction_device = str(cfg.extraction_device)

    if not navsim_log_path.is_dir():
        raise FileNotFoundError(
            f"NAVSIM train logs are required for extraction but were not found: {navsim_log_path}. "
            "Set OPENSCENE_DATA_ROOT to a dataset containing navsim_logs/train."
        )
    if not ckpt_path.is_file():
        raise FileNotFoundError(
            f"CEM teacher checkpoint was not found: {ckpt_path}. "
            "Set adversary_ckpt_path to the unconditional ig360_adv.ckpt."
        )
    if extraction_device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            f"extraction_device={extraction_device!r} requires CUDA, but CUDA is unavailable. "
            "Run on a GPU host or override extraction_device=cpu for a small functional smoke test."
        )

    data_save_dir.mkdir(parents=True, exist_ok=True)
    vis_save_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"\n{'='*50}\nStarting NavSim Data Extraction (CEM Teacher)\n{'='*50}")
    
    # 1. 基础组件
    scene_loader = SceneLoader(
        sensor_blobs_path=None,
        data_path=navsim_log_path,
        scene_filter=hydra.utils.instantiate(cfg.scene_filter),
        sensor_config=SensorConfig.build_no_sensors()
    )
    # metric_cache_loader = MetricCacheLoader(Path(cfg.metric_cache_path))

    # tokens_to_process = list(set(scene_loader.tokens) & set(metric_cache_loader.tokens))
    # logger.info(f"Found {len(scene_loader.tokens)} logs, {len(metric_cache_loader.tokens)} caches.")
    # logger.info(f"Total valid scenes to process (intersection): {len(tokens_to_process)}")

    tokens_to_process = scene_loader.tokens
    logger.info(f"Found {len(scene_loader.tokens)} logs from SceneLoader.")

    if len(tokens_to_process) == 0:
        logger.error("ERROR: No valid train scenes found. Check navsim_log_path and scene_filter.")
        return
    
    # 2. 初始化 Challenger ATG 组件 (保持不变)
    kg_path = cfg.get('adversary', {}).get('kg_graph_path', None)

    analyzer = SceneAnalyzer()
    retriever = KnowledgeGraphRetriever(graph_path=kg_path)
    # Delay this import until after the actionable input preflight above.  The
    # generator has optional simulation dependencies that are not needed for
    # Hydra config inspection or for reporting a missing NAVSIM train mount.
    from navsim.adversary.data_generation import DataExtractionGenerator

    generator = DataExtractionGenerator(ckpt_path=str(ckpt_path), device=extraction_device)
    
    extracted_samples = []
    success_count = 0
    fail_counts = {"pre_screen": 0, "analysis": 0, "kg": 0, "target": 0, "cem": 0}
    print(f"[Main] Processing {len(scene_loader.tokens)} scenes...")

    # 计数器，用于统计处理了多少个场景（无论成功失败）
    processed_count = 0
    
    for token in tqdm(tokens_to_process, desc="Processing Scenes"):
        processed_count += 1
        scene = None # Reset scene var
        top_n_global = None # Reset trajectories
        desc_vis = "skipped" # Default description for vis
        
        try:
            scene = scene_loader.get_scene_from_token(token)
            key_frame_idx = 3
            
            # --- 流程控制 Flags ---
            skip_scene = False
            
            # A. 预筛选
            if not is_scene_suitable_for_attack(scene, token): 
                # print(f"[Main] Scene {token} is not suitable for attack.")
                fail_counts["pre_screen"] += 1
                desc_vis = "skipped_curved"
                skip_scene = True
            
            # B. 场景要素与KG检索 (如果未跳过)
            target_id = None
            label_config = None
            
            if not skip_scene:
                try:
                    key_elements = analyzer.analyze(scene, key_frame_idx=key_frame_idx)
                    if not key_elements:
                        fail_counts["analysis"] += 1
                        desc_vis = "no_elements"
                        skip_scene = True
                    else:
                        chains = retriever.retrieve_subchains(key_elements, top_k=1)
                        if not chains:
                            fail_counts["kg"] += 1
                            desc_vis = "no_chains"
                            skip_scene = True
                        else:
                            description = parse_chain_to_description(chains[0], key_elements)
                            label_config = parse_description_to_config(description)
                            desc_vis = label_config['label'] # e.g. "cut_in"
                            
                            if label_config['label'] == 'unknown':
                                fail_counts["kg"] += 1
                                desc_vis = "unknown_label"
                                skip_scene = True
                except Exception as e:
                    print(f"Analysis error: {e}")
                    fail_counts["analysis"] += 1
                    skip_scene = True

            # C. 寻找目标 (如果未跳过)
            if not skip_scene:
                target_id = find_target_agent_no_model(scene, description, key_frame_idx)
                if not target_id:
                    fail_counts["target"] += 1
                    desc_vis = f"{desc_vis}_no_target"
                    skip_scene = True
            
            # D. 生成 (One-shot) (如果未跳过)
            if not skip_scene:
                # 注入目标ID以便绘图函数高亮
                scene.injected_agent_id = target_id
                
                data_packet = generator.run_cem_one_shot(
                    scene=scene,
                    token=token,
                    target_agent_id=target_id,
                    start_time_idx=key_frame_idx,
                    label_config=label_config
                )

                if data_packet is None:
                    fail_counts["cem"] += 1
                    desc_vis = f"{desc_vis}_cem_fail"
                else:
                    # === 成功获取数据 ===
                    data_packet["navsim_token"] = token
                    extracted_samples.append(data_packet)
                    success_count += 1
                    
                    # 提取 Top-N 轨迹用于绘图 (N, 81, 3)
                    traj_info_list = data_packet['generated_trajectories_info']
                    # 注意：确保这里取的是 global_sim (81点)
                    top_n_global = np.array([t['future_trajectory_global_sim'] for t in traj_info_list])
                    
                    # 更新描述为包含分数的格式
                    best_score = traj_info_list[0]['score']
                    desc_vis = f"{desc_vis}_success_{best_score:.1f}"

            # === E. 全量绘图 (无论成功与否) ===
            # 文件名格式: {序号}_{Token}_{状态/标签}.png
            vis_filename = f"{processed_count:04d}_{token}_{desc_vis}.png"
            vis_path = vis_save_dir / vis_filename
            
            try:
                # 调用新的绘图函数
                plot_data_extraction_bev(
                    scene=scene,
                    top_n_trajectories_global=top_n_global, # 如果失败/跳过，这里是 None
                    save_path=vis_path
                )
            except Exception as e:
                logger.warning(f"Visualization failed for {token}: {e}")
                traceback.print_exc()

            # 每 200 个样本做一次中间保存
            if len(extracted_samples) > 0 and len(extracted_samples) % 200 == 0:
                intermediate_path = data_save_dir / f"navsim_data_intermediate_{len(extracted_samples)}.pkl"
                with open(intermediate_path, "wb") as f:
                    pickle.dump(extracted_samples, f)
                logger.info(f"Intermediate save: {len(extracted_samples)} samples.")

        except Exception as e:
            logger.error(f"FATAL ERROR Processing token {token}: {e}")
            traceback.print_exc()
            continue

    # 3. 保存最终结果
    final_path = data_save_dir / "navsim_atg_train_final.pkl"
    with open(final_path, "wb") as f:
        pickle.dump(extracted_samples, f)

    logger.info("\n" + "=" * 50)
    logger.info(f"Extraction Finished. Success Samples: {success_count}")
    logger.info(f"Failures breakdown: {fail_counts}")
    logger.info("=" * 50)
    print(f"[Main] Done. Saved {len(extracted_samples)} samples.")

if __name__ == "__main__":
    main()
