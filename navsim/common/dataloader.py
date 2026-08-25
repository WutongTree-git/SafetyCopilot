from __future__ import annotations

import lzma
import pickle
import os
import torch
import traceback

from pathlib import Path
from typing import Any, Dict, List, Set
from typing import Dict, Optional, List
from tqdm import tqdm
from omegaconf import DictConfig

from navsim.common.dataclasses import AgentInput, Scene, SceneFilter, SensorConfig
from navsim.planning.metric_caching.metric_cache import MetricCache
from navsim.adversary.challenger_bridge import AdversaryGenerator, inject_challenger_adversary, is_scene_suitable_for_attack
import numpy as np

# ======================= (*** 新增导入 ***) =======================
from navsim.challenger.atg.advtg.Scene_analyzer.extractor import SceneAnalyzer
from navsim.challenger.atg.advtg.Scene_analyzer.risk_utils import infer_interaction_intent
from navsim.challenger.atg.advtg.Knowledge_Graph.retriever import KnowledgeGraphRetriever
# ===============================================================

def filter_scenes(data_path: Path, scene_filter: SceneFilter) -> Dict[str, List[Dict[str, Any]]]:

    def split_list(input_list: List[Any], num_frames: int, frame_interval: int) -> List[List[Any]]:
        return [input_list[i : i + num_frames] for i in range(0, len(input_list), frame_interval)]

    filtered_scenes: Dict[str, Scene] = {}
    stop_loading: bool = False

    # filter logs
    log_files = list(data_path.iterdir())
    if scene_filter.log_names is not None:
        log_files = [
            log_file
            for log_file in log_files
            if log_file.name.replace(".pkl", "") in scene_filter.log_names
        ]

    if scene_filter.tokens is not None:
        filter_tokens = True
        tokens = set(scene_filter.tokens)
    else:
        filter_tokens = False

    for log_pickle_path in tqdm(log_files, desc="Loading logs"):

        scene_dict_list = pickle.load(open(log_pickle_path, "rb"))
        for frame_list in split_list(
            scene_dict_list, scene_filter.num_frames, scene_filter.frame_interval
        ):
            # Filter scenes which are too short
            if len(frame_list) < scene_filter.num_frames:
                continue

            # Filter scenes with no route
            if (
                scene_filter.has_route
                and len(frame_list[scene_filter.num_history_frames - 1]["roadblock_ids"]) == 0
            ):
                continue

            # Filter by token
            token = frame_list[scene_filter.num_history_frames - 1]["token"]
            if filter_tokens and token not in tokens:
                continue

            filtered_scenes[token] = frame_list

            if (scene_filter.max_scenes is not None) and (
                len(filtered_scenes) >= scene_filter.max_scenes
            ):
                stop_loading = True
                break

        if stop_loading:
            break

    return filtered_scenes

# ==============================================================================
# 修改后的 parse_chain_to_description (含门控逻辑)
# ==============================================================================
def parse_chain_to_description(chain_str: str, key_elements: Set[str]) -> Optional[str]:
    # 1. 检查是否提取到了交互对象
    has_interaction = False
    found_location = "正前方" 
    
    for elem in key_elements:
        if "交互对象位于" in elem:
            has_interaction = True
            found_location = elem.replace("交互对象位于", "")
            break
            
    if not has_interaction:
        return None

    # === [新增] 如果位置包含 "后方"，直接跳过 ===
    if "后方" in found_location:
        # 除非它是侧后方且被 Extractor 判定为有风险的（Extractor 会把 左后/右后 放行）
        # 但我们可以在这里把 "正后方" 彻底封死
        if "正后方" in found_location:
            return None

    # 2. 确定行为
    if found_location == "正前方":
        found_action = "急刹"
    else:
        # 左前方、右前方、左侧、右侧、左后方、右后方 -> 切入
        found_action = "切入"
    
    # [FIX] 移除强制覆盖逻辑，保留正确的位置信息。
    # 即使是行人，如果位于左前方，也应描述为"左前方，切入"，以便 Bridge 在正确区域寻找目标。
    # Bridge 内部会识别行人并应用相应的运动学模型。
    # if "前方有行人" in key_elements:
    #    return "正前方，急刹" 
    
    return f"{found_location}，{found_action}"


def description_from_interaction(interaction: Optional[Dict[str, Any]]) -> Optional[str]:
    """Build the bridge description from the analyzer's selected evidence."""
    if not interaction:
        return None
    region = interaction.get("region")
    dominant = interaction.get("dominant")
    intent = interaction.get("intent")
    if not region or not interaction.get("track_token"):
        return None
    if infer_interaction_intent(region, dominant) != intent:
        return None
    action_by_intent = {"cut_in": "切入", "sudden_brake": "急刹"}
    action = action_by_intent.get(intent)
    return f"{region}，{action}" if action else None


def record_adversary_injection_status(
    scene: Scene,
    bridge_status: str,
    stable_status: Optional[str] = None,
) -> None:
    """Attach a stable loader status while preserving the bridge's raw status."""
    status_map = {
        "Skipped": "skipped",
        "No target": "no_target",
        "Generation failed": "generation_error",
        "Injection error": "injection_error",
        "Success": "success",
    }
    scene.adversary_bridge_status = bridge_status
    scene.adversary_injection_status = stable_status or status_map.get(
        bridge_status, "injection_error"
    )

class SceneLoader:

    def __init__(
        self,
        data_path: Path,
        sensor_blobs_path: Path,
        scene_filter: SceneFilter,
        sensor_config: SensorConfig = SensorConfig.build_no_sensors(),
        train_debug: bool = False,
        adversary_cfg: Optional[DictConfig] = None
    ):
        if train_debug:
            print('begin loading scene_frames_dicts')
            project_root = Path(os.environ.get("NAVSIM_DEVKIT_ROOT", Path(__file__).resolve().parents[2]))
            debug_frames_path = project_root / "dataset/scene_frames_dicts_debug.npy"
            self.scene_frames_dicts = np.load(debug_frames_path, allow_pickle=True).item()
            print('finish loading scene_frames_dicts')
        else:
            print('Begin filtering scenes')
            self.scene_frames_dicts = filter_scenes(data_path, scene_filter)
            print('Finish filtering Scenes ')
        self._sensor_blobs_path = sensor_blobs_path
        self._scene_filter = scene_filter
        self._sensor_config = sensor_config



        #============================================= (*** 核心修改 ***)=======================================================
        # self.adversary_generator = None
        # self.adversary_description = None
        # self.modified_scenes_cache = {}  # NEW: 缓存注入后的scene
        # if adversary_cfg and adversary_cfg.enable:
        #     ckpt_path = adversary_cfg.get('ckpt_path', None) # 使用 .get 更安全
        #     if ckpt_path and os.path.exists(ckpt_path):
        #         self.adversary_generator = AdversaryGenerator(ckpt_path=ckpt_path) # 不再需要 device
        #         self.adversary_description = adversary_cfg.description
        #     else:
        #         print("DATALOADER WARN: Adversary enabled, but ckpt_path is invalid.")

        self.adversary_generator = None
        self.adversary_description = None # 我们不再使用这个固定的描述
        self.scene_analyzer = None
        self.kg_retriever = None
        self.modified_scenes_cache = {}

        if adversary_cfg and adversary_cfg.enable:
            ckpt_path = adversary_cfg.get('ckpt_path', None)
            kg_path = adversary_cfg.get('kg_graph_path', None) # 从配置中获取KG路径

            if ckpt_path and os.path.exists(ckpt_path):
                self.adversary_generator = AdversaryGenerator(ckpt_path=ckpt_path)
                print("DATALOADER INFO: Adversary Generator initialized.")
            else:
                print("DATALOADER WARN: Adversary enabled, but ckpt_path is invalid.")
            
            if kg_path and os.path.exists(kg_path):
                self.scene_analyzer = SceneAnalyzer()
                self.kg_retriever = KnowledgeGraphRetriever(graph_path=kg_path)
                print("DATALOADER INFO: Scene Analyzer and KG Retriever initialized.")
            else:
                print("DATALOADER WARN: Adversary enabled, but kg_graph_path is invalid or not provided.")
        #============================================= (*** 核心修改 ***)=======================================================

    @property
    def tokens(self) -> List[str]:
        return list(self.scene_frames_dicts.keys())

    def __len__(self):
        return len(self.tokens)

    def __getitem__(self, idx) -> str:
        return self.tokens[idx]

    def get_scene_from_token(self, token: str) -> Scene:
        assert token in self.tokens
        if token in self.modified_scenes_cache: return self.modified_scenes_cache[token]
        
        original_scene = Scene.from_scene_dict_list(
            self.scene_frames_dicts[token], self._sensor_blobs_path,
            num_history_frames=self._scene_filter.num_history_frames,
            num_future_frames=self._scene_filter.num_future_frames,
            sensor_config=self._sensor_config,
        )

        if self.adversary_generator and self.scene_analyzer and self.kg_retriever:
            print(f"\n\nDATALOADER: Analyzing scene {token}...")

            # 1. 弯道预筛
            if not is_scene_suitable_for_attack(original_scene):
                record_adversary_injection_status(original_scene, "Skipped")
                self.modified_scenes_cache[token] = original_scene
                return original_scene
            
            # 2. 场景分析 (Extractor)
            # 这里调用了 Extractor 的 update 逻辑，只有高风险才会返回 "交互对象位于..."
            try:
                key_elements = self.scene_analyzer.analyze(original_scene, key_frame_idx=3)
            except Exception as e:
                print(f"  [!] Analysis error: {e}")
                key_elements = set()

            selected_interaction = getattr(self.scene_analyzer, "last_interaction", None)

            # 3. 描述生成 (KG + Rule)
            dynamic_description = ""
            # 即使 key_elements 含有交互对象，也尝试检索一下 KG (虽然你说没啥用，但流程完整性)
            if any("交互对象" in k for k in key_elements):
                chains = self.kg_retriever.retrieve_subchains(key_elements, top_k=1)
                dynamic_description = chains[0] if chains else ""
            
            # 正式路径由 analyzer 的数值证据决定意图，并保留同一车辆 token。
            final_description = description_from_interaction(selected_interaction)

            # 4. [Copilot 触发决策]
            if final_description is None:
                # 没有任何风险对象被提取到 -> 跳过注入 -> 返回原始场景
                print(f"  [DATALOADER SKIP] No risky interaction target found. Returning original scene.")
                record_adversary_injection_status(original_scene, "No target")
                self.modified_scenes_cache[token] = original_scene
                return original_scene
            
            print(f"  [DATALOADER TRIGGER] Triggering Adversary Injection. Desc: '{final_description}'")

            # 5. 注入 (Bridge)
            try:
                injection_info = inject_challenger_adversary(
                    original_scene,
                    self.adversary_generator,
                    final_description,
                    target_agent_id=selected_interaction["track_token"],
                )
            except Exception:
                traceback.print_exc()
                record_adversary_injection_status(original_scene, "Injection error")
                self.modified_scenes_cache[token] = original_scene
                return original_scene

            bridge_status = injection_info.get("status", "Injection error")
            success_is_consistent = (
                bridge_status == "Success"
                and injection_info.get("injected_agent_id") == selected_interaction["track_token"]
                and injection_info.get("injected_trajectory_global") is not None
            )
            if not success_is_consistent:
                stable_status = "injection_error" if bridge_status == "Success" else None
                record_adversary_injection_status(
                    original_scene, bridge_status, stable_status=stable_status
                )
                print(
                    "  [DATALOADER SKIP] Adversary injection did not pass validation. "
                    "Returning original scene."
                )
                self.modified_scenes_cache[token] = original_scene
                return original_scene

            final_scene = injection_info["scene"]
            record_adversary_injection_status(final_scene, bridge_status)
            final_scene.injected_agent_id = injection_info["injected_agent_id"]
            final_scene.injected_trajectory_global = injection_info["injected_trajectory_global"]
            final_scene.injected_history_global = injection_info["injected_history_global"]
            setattr(final_scene, 'dynamic_adversary_description', final_description)
            
            self.modified_scenes_cache[token] = final_scene
            return final_scene
        else:
            return original_scene


    def get_agent_input_from_token(self, token: str, use_fut_frames=False) -> AgentInput:
        assert token in self.tokens
        return AgentInput.from_scene_dict_list(
            self.scene_frames_dicts[token],
            self._sensor_blobs_path,
            num_history_frames=self._scene_filter.num_history_frames,
            sensor_config=self._sensor_config,
            use_fut_frames=use_fut_frames,
        )

    def get_tokens_list_per_log(self) -> Dict[str, List[str]]:
        # generate a dict that contains a list of tokens for each log-name
        tokens_per_logs: Dict[str, List[str]] = {}
        for token, scene_dict_list in self.scene_frames_dicts.items():
            log_name = scene_dict_list[0]["log_name"]
            if tokens_per_logs.get(log_name):
                tokens_per_logs[log_name].append(token)
            else:
                tokens_per_logs.update({log_name: [token]})
        return tokens_per_logs
        
class MetricCacheLoader:

    def __init__(
        self,
        cache_path: Path,
        file_name: str = "metric_cache.pkl",
    ):

        self._file_name = file_name
        self.metric_cache_paths = self._load_metric_cache_paths(cache_path)

    def _load_metric_cache_paths(self, cache_path: Path) -> Dict[str, Path]:
        metadata_dir = cache_path / "metadata"
        metadata_file = [file for file in metadata_dir.iterdir() if ".csv" in str(file)][0]
        with open(str(metadata_file), "r") as f:
            cache_paths=f.read().splitlines()[1:]
        metric_cache_dict = {
            cache_path.split("/")[-2]: cache_path
            for cache_path in cache_paths
        }
        return metric_cache_dict

    @property
    def tokens(self) -> List[str]:
        return list(self.metric_cache_paths.keys())

    def __len__(self):
        return len(self.metric_cache_paths)

    def __getitem__(self, idx: int) -> MetricCache:
        return self.get_from_token(self.tokens[idx])

    def get_from_token(self, token: str) -> MetricCache:

        with lzma.open(self.metric_cache_paths[token], "rb") as f:
            metric_cache: MetricCache = pickle.load(f)

        return metric_cache

    def to_pickle(self, path: Path) -> None:
        full_metric_cache = {}
        for token in tqdm(self.tokens):
            full_metric_cache[token] = self.get_from_token(token)
        with open(path, "wb") as f:
            pickle.dump(full_metric_cache, f)
