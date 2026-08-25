# =========================
# CUT-IN v6: tighten "front" (正前方) forcing for moving vehicles
# - static/slow lead vehicles: keep the relaxed funnel gate (lane_half_width + lat_margin)
# - moving vehicles: use a stricter gate (lane_half_width + inside_margin) and also constrain by bearing angle
# This avoids mislabeling a moving adjacent-lane vehicle (often a cut-in candidate) as "正前方" and triggering hard brake.
# IMPORTANT: extractor.py and challenger_bridge.py MUST keep this logic identical.
# =========================
import math

# [PATCH-UTIL] Shared CUT-IN v6 + risk helpers moved to Scene_analyzer/risk_utils.py
from navsim.challenger.atg.advtg.Scene_analyzer.risk_utils import (
    CUTIN_V6_STATIC_SPEED_MPS,
    CUTIN_V6_FRONT_BEARING_DEG,
    cutin_v6_speed as _cutin_v6_speed,
    cutin_v6_is_static as _cutin_v6_is_static,
    cutin_v6_bearing_deg as _cutin_v6_bearing_deg,
    check_is_front_candidate as _check_is_front_candidate,
    CUTIN_FRONT_INNER_BAND_M,
    CUTIN_FRONT_VLAT_MIN_MPS,
    is_front_edge_cutin as _is_front_edge_cutin,

    # risk utils
    sigmoid as _ru_sigmoid,
    risk_from_margin as _ru_risk_from_margin,
    rss_min_lon_distance as _ru_rss_min_lon_distance,
    risk_lon_rss as _ru_risk_lon_rss,
    time_to_intrusion as _ru_time_to_intrusion,
    risk_lat_tti as _ru_risk_lat_tti,
    risk_rear_merge as _ru_risk_rear_merge,
    scale_risk,
    CUTIN_RISK_COEF,
)

######v4.1.3版本
import torch
import numpy as np
import copy
from scipy.interpolate import interp1d
from typing import Dict, Optional, List
import os
import subprocess
import pickle
import uuid
import traceback
import time
import sys
import contextlib

from navsim.common.dataclasses import Scene, Frame, Trajectory,SceneFilter, SensorConfig
from pathlib import Path
from nuplan.common.actor_state.state_representation import StateSE2
from navsim.planning.simulation.planner.pdm_planner.utils.pdm_geometry_utils import (
    convert_absolute_to_relative_se2_array,
)
from nuplan.common.actor_state.state_representation import Point2D
from shapely.geometry import Point as ShapelyPoint
# ==== 关键：把 SafetyCopilot 内嵌的 atg 目录加入 sys.path ====
THIS_DIR = os.path.dirname(__file__)
ATG_ROOT = os.path.realpath(os.path.join(THIS_DIR, "..", "challenger", "atg"))
# ATG_ROOT resolves to the embedded navsim/challenger/atg directory.
if ATG_ROOT not in sys.path:
    sys.path.insert(0, ATG_ROOT)
from navsim.challenger.atg.advtg.kg_parser import get_relative_semantic_region
from navsim.challenger.atg.advtg.Scene_Cond_Diff.con_dmodel import AdvKinematicDiffusionModel
from navsim.challenger.atg.run_challenger_service import (
    LABEL_TO_ID,
    parse_description
)

class AdversaryGenerator:
    def __init__(self, ckpt_path: str):
        self.ckpt_path = ckpt_path
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # Challenger 扩散模型：只在初始化时加载一次
        self.model = AdvKinematicDiffusionModel(
            use_semantic_embedding=True,
            num_semantic_classes=3,
            use_dynamic_conditions=True,
            condition_vector_dim=6,
        ).to(self.device)

        self.model.load_state_dict(torch.load(self.ckpt_path, map_location=self.device))
        self.model.eval()


        # ======================================================================
        # [REALTIME-A] Reduce diffusion sampling steps at *inference*.
        #   Recommended starting point: 20 (then try 10 if you need more speed).
        # ======================================================================
        self.ddim_inference_steps = 20
        try:
            self.model.scheduler.set_timesteps(int(self.ddim_inference_steps))
            # Some cached tensors depend on scheduler.timesteps; refresh if available.
            if hasattr(self.model, 'precompute_variances'):
                self.model.precompute_variances()
            print(f"[BRIDGE] DDIM inference steps = {self.ddim_inference_steps} (train timesteps T={getattr(self.model, 'T', 'NA')}).")
        except Exception as e:
            print(f"[BRIDGE WARN] Failed to set DDIM inference steps: {e}")

    @torch.no_grad()
    def generate_trajectory(
        self,
        history_global_7d: np.ndarray,
        scene: Scene,
        adversary_id: str,
        start_time_idx: int,
        description: str,
    ) -> Optional[np.ndarray]:
    
        # 1. 动态条件，与原 service 完全一致的接口
        dynamic_conditions = self._extract_dynamic_conditions(scene, adversary_id, start_time_idx)
        if dynamic_conditions is None:
            print("BRIDGE ERROR: Dynamic conditions extraction failed for", adversary_id)
            return None

        # 2. 解析语义标签，沿用服务脚本中的映射逻辑
        label_id = parse_description(description, LABEL_TO_ID)
        if label_id is None:
            print(f"BRIDGE ERROR: Invalid description '{description}', abort generation.")
            return None

        try:
            # === DEBUG: 打印输入的全局历史轨迹（最后几帧） ===
            # print("\n[BRIDGE DEBUG] Input Global History (Last 5 frames):")
            # for i, pose in enumerate(history_global_7d[-5:]):
            #     print(
            #         f"  H{-5 + i}: x={pose[0]:.2f}, y={pose[1]:.2f}, "
            #         f"heading={np.rad2deg(pose[6]):.1f}°"
            #     )

            # 3. 准备张量输入
            device = self.device
            history_torch_global = torch.from_numpy(history_global_7d).unsqueeze(0).float().to(device)
            # 【关键修正】：转换为 Standard Local 坐标系
            history_torch_local = self._global_to_standard_local_7d_torch(history_torch_global)

            dyn_cond_torch = torch.from_numpy(dynamic_conditions).unsqueeze(0).float().to(device)
            sem_label_torch = torch.tensor([[label_id]], dtype=torch.long, device=device)

            model = self.model

            # 4. 使用与 service 一致的推理流程
            print(f"[BRIDGE] Generating trajectory for '{description}'...")

            # 4.1 从全局历史编码场景特征
            state_features = model.encode_scene_features(history_torch_local)

            # 4.2 生成 Verlet "动作"
            generated_actions = model.generate_trajectory(
                state_features, sem_label_torch, dyn_cond_torch
            )

            # 4.3 将动作解码为“标准化局部”轨迹
            future_std_local_3d_torch = model.standardizer.untransform_features(
                history_torch_local, generated_actions
            )
            future_std_local_3d = (
                future_std_local_3d_torch.squeeze(0).reshape(-1, 3).cpu().numpy()
            )

            print(
                "[BRIDGE DEBUG] Generated STANDARD LOCAL trajectory, "
                "range x[{:.2f},{:.2f}] y[{:.2f},{:.2f}]".format(
                    future_std_local_3d[:, 0].min(),
                    future_std_local_3d[:, 0].max(),
                    future_std_local_3d[:, 1].min(),
                    future_std_local_3d[:, 1].max(),
                )
            )

            # print("[BRIDGE DEBUG] future_std_local (first 6):")
            # for i, p in enumerate(future_std_local_3d[:6]):
            #     print(f"  t={i+1}: x={p[0]:.3f}, y={p[1]:.3f}, heading={p[2]:.3f}")

            # 4.4 将标准局部轨迹转换回全局坐标
            origin_state_global = history_global_7d[-1] # 原点 (真实全局)  # 历史最后一帧是原点
            future_global_3d = self._standard_local_to_global_manual(future_std_local_3d, origin_state_global)

            # print("[BRIDGE DEBUG] future_global (first 6):")
            # for i, p in enumerate(future_global_3d[:6]):
            #     print(f"  t={i+1}: x={p[0]:.3f}, y={p[1]:.3f}, heading={p[2]:.3f}")

            # 只取前 10 个点给 NavSim
            final_global_trajectory = future_global_3d[:10]
            print("BRIDGE: Loaded output shape:", final_global_trajectory.shape)
            return final_global_trajectory

        except Exception as e:
            print("BRIDGE FATAL ERROR during in-process Challenger generation:", str(e))
            traceback.print_exc()
            return None




    def _extract_history(self, scene: Scene, agent_id: str, time_idx: int) -> Optional[np.ndarray]:
        # <<< 复刻 data_generation.py 的逻辑 >>>
        # 假设 scene.frames.annotations.boxes 是 Local 坐标
        num_required_frames = 5
        
        raw_global_history = []
        for i in range(num_required_frames * 2): 
            hist_idx = time_idx - i
            if hist_idx < 0: break
            
            frame = scene.frames[hist_idx]
            try:
                agent_idx_in_frame = frame.annotations.track_tokens.index(agent_id)
                
                # 1. 获取 Local Box [x, y, z, l, w, h, yaw]
                box_ego_local_7d = frame.annotations.boxes[agent_idx_in_frame]
                ego_global_3d = frame.ego_status.ego_pose
                
                # 2. Local -> Global 变换 (完全复制 data_generation.py)
                ego_heading = ego_global_3d[2]
                cos_h, sin_h = np.cos(ego_heading), np.sin(ego_heading)
                
                dx_global = box_ego_local_7d[0] * cos_h - box_ego_local_7d[1] * sin_h
                dy_global = box_ego_local_7d[0] * sin_h + box_ego_local_7d[1] * cos_h
                
                global_x = ego_global_3d[0] + dx_global
                global_y = ego_global_3d[1] + dy_global
                
                # Heading 变换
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

        challenger_history_7d = np.zeros((num_required_frames, 7), dtype=np.float64)
        
        if num_found_frames >= num_required_frames:
            challenger_history_7d = raw_global_history[-num_required_frames:]
        else:
            # 补全逻辑
            challenger_history_7d[num_required_frames - num_found_frames:] = raw_global_history
            
            oldest_pose = raw_global_history[0]
            second_oldest_pose = raw_global_history[1]
            dt = 0.5 
            velocity_vector = (second_oldest_pose - oldest_pose) / dt

            for i in range(num_required_frames - num_found_frames):
                steps_back = (num_required_frames - num_found_frames) - i
                challenger_history_7d[i] = oldest_pose - velocity_vector * steps_back * dt

        return challenger_history_7d


    def _extract_dynamic_conditions(self, scene: Scene, agent_id: str, time_idx: int) -> Optional[np.ndarray]:
        # <<< 复刻 data_generation.py 的逻辑 >>>
        try:
            frame_curr = scene.frames[time_idx]
            adv_idx_curr = frame_curr.annotations.track_tokens.index(agent_id)
            
            # 1. 直接获取 Local 状态 (x-前向, y-左向)
            adv_state_local_navsim = frame_curr.annotations.boxes[adv_idx_curr]
            adv_vel_local_navsim = frame_curr.annotations.velocity_3d[adv_idx_curr][:2]
            
            adv_speed = np.linalg.norm(adv_vel_local_navsim)
            
            # 2. 映射逻辑 (完全复制 data_generation.py)
            navsim_x_fwd = adv_state_local_navsim[0]
            navsim_y_left = adv_state_local_navsim[1]
            
            navsim_vx_fwd = adv_vel_local_navsim[0]
            navsim_vy_left = adv_vel_local_navsim[1]

            # 相对位置映射
            rel_pos_challenger_y_fwd = navsim_x_fwd
            rel_pos_challenger_x_right = -navsim_y_left
            
            # 相对速度映射
            rel_vel_challenger_y_fwd = navsim_vx_fwd
            rel_vel_challenger_x_right = -navsim_vy_left
            
            # 相对航向映射
            rel_heading_std = adv_state_local_navsim[6]
            rel_heading_std = np.arctan2(np.sin(rel_heading_std), np.cos(rel_heading_std))
            
            print(f"COND xR={rel_pos_challenger_x_right:.2f}, yF={rel_pos_challenger_y_fwd:.2f}, "
                f"dpsi={rel_heading_std:.2f}")

            # 3. 组装
            USE_SPEED   = True  
            USE_POS     = True  
            USE_VEL     = True  
            USE_HEADING = True  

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
        


    # ==============================================================================
    # 核心修改区：复刻 Extractor 的风险计算逻辑
    # ==============================================================================

    # =========================
    # [MOD-RSS/SSM-UNIFY] 统一风险指标（用于交互对象选择 & Copilot触发）
    # 说明：
    # - 纵向：RSS safe distance -> 距离裕度 margin (m)
    # - 横向：TLC/TTI(Time-to-(Lane/Line) Crossing/Intrusion) -> 时间裕度 margin (s)
    # 最终都映射到 [0,1]：risk = sigmoid(-margin/scale)，因此 risk=0.5 <=> margin=0（刚越过安全边界）
    # =========================

    # ---- RSS 纵向参数（可在论文中说明来源，并在实验中做敏感性分析）----
    RSS_RHO = 1.0          # 响应时间 ρ (s)
    RSS_A_MAX = 2.0        # 响应时间内最大加速度 (m/s^2)
    RSS_B_MIN = 4.0        # 本车最小可保证制动 (m/s^2)
    RSS_B_MAX = 6.0        # 前车最大制动 (m/s^2)

    # ---- 统一映射尺度（只负责“平滑”，不改变安全边界）----
    LON_MARGIN_SCALE_M = 2.0     # 纵向距离裕度 -> sigmoid 的尺度 (m)
    TIME_MARGIN_SCALE_S = 0.8    # 时间裕度 -> sigmoid 的尺度 (s)

    # [PATCH-V4] ====== Interaction target gating / BEV visibility ======
    MAX_FORWARD_DIST_M = 40.0           # 最远交互对象距离（对齐 BEV 前向可视 40m）
    FRONT_STATIC_SPEED_MPS = 3.0        # 前车“静止/缓行”判定阈值
    FRONT_STATIC_DIST_M = 25.0          # 静止/缓行前车在该距离内认为具有显著交互影响
    FRONT_STATIC_SCALE_M = 5.0          # 距离映射到风险的平滑尺度
    FRONT_TTC_SOFT_S = 8.0              # 早预警 TTC 阈值（秒）
    FRONT_TTC_SCALE_S = 1.5             # TTC 映射平滑尺度
    FRONT_BRAKE_ACC_MPS2 = 1.5          # 前车急减速阈值（m/s^2）
    FRONT_BRAKE_SCALE = 0.5             # 急减速映射平滑尺度

    LANE_INTRUDE_Y0 = 1.8        # 车道带半宽（m），定义“进入自车车道”
    LAT_SAFE_TIME_S = 3.0        # 横向侵入的安全时间阈值 (s)
    REAR_MERGE_SAFE_TIME_S = 4.0 # 后方切入的安全时间阈值 (s)


    def _sigmoid(self, z: float) -> float:
        # [PATCH-UTIL] delegated to Scene_analyzer/risk_utils.py
        return float(_ru_sigmoid(z))

    def _risk_from_margin(self, margin: float, scale: float) -> float:
        # [PATCH-UTIL] delegated to Scene_analyzer/risk_utils.py
        return float(_ru_risk_from_margin(margin, scale))

    def _rss_min_lon_distance(self, v_rear: float, v_front: float) -> float:
        """[PATCH-UTIL] RSS longitudinal minimum safe distance d_min (m)."""
        return float(_ru_rss_min_lon_distance(
            v_rear, v_front,
            rho=float(self.RSS_RHO),
            a_max=float(self.RSS_A_MAX),
            b_min=float(self.RSS_B_MIN),
            b_max=float(self.RSS_B_MAX),
        ))

    def _risk_lon_rss(self, rel_x: float, ego_v: float, front_v: float) -> dict:
        """[PATCH-UTIL] Longitudinal: distance margin -> risk."""
        return _ru_risk_lon_rss(
            rel_x, ego_v, front_v,
            rho=float(self.RSS_RHO),
            a_max=float(self.RSS_A_MAX),
            b_min=float(self.RSS_B_MIN),
            b_max=float(self.RSS_B_MAX),
            lon_margin_scale_m=float(self.LON_MARGIN_SCALE_M),
        )

    def _time_to_intrusion(self, rel_y: float, v_lat: float, heading_norm: float) -> float:
        """[PATCH-UTIL] Lateral intrusion time t_in (s)."""
        return float(_ru_time_to_intrusion(
            rel_y, v_lat, heading_norm,
            lane_intrude_y0=float(self.LANE_INTRUDE_Y0),
        ))

    def _risk_lat_tti(self, rel_x: float, rel_y: float, v_lat: float, heading_norm: float) -> dict:
        """[PATCH-UTIL] Lateral: time-to-intrusion -> risk."""
        return _ru_risk_lat_tti(
            rel_x, rel_y, v_lat, heading_norm,
            lane_intrude_y0=float(self.LANE_INTRUDE_Y0),
            lat_safe_time_s=float(self.LAT_SAFE_TIME_S),
            time_margin_scale_s=float(self.TIME_MARGIN_SCALE_S),
        )

    def _risk_rear_merge(self, rel_x: float, rel_y: float, v_lon: float, v_lat: float, ego_v: float, heading_norm: float) -> dict:
        """[PATCH-UTIL] Rear merge/cut-in risk."""
        return _ru_risk_rear_merge(
            rel_x, rel_y, v_lon, v_lat, ego_v, heading_norm,
            lane_intrude_y0=float(self.LANE_INTRUDE_Y0),
            rear_merge_safe_time_s=float(self.REAR_MERGE_SAFE_TIME_S),
            time_margin_scale_s=float(self.TIME_MARGIN_SCALE_S),
        )

    def _calculate_interaction_gradient(self, rel_x, rel_y, v_lat, heading_diff):
        """[侧方车辆] 横向侵入梯度"""
        gradient_score = 0.0
        W_LAT_VEL = 3.0
        W_HEADING = 1.5
        
        if rel_y > 0: # 左侧
            if v_lat < -0.2: gradient_score += abs(v_lat) * W_LAT_VEL
            if -1.0 < heading_diff < -0.05: gradient_score += abs(heading_diff) * W_HEADING
        else: # 右侧
            if v_lat > 0.2: gradient_score += abs(v_lat) * W_LAT_VEL
            if 0.05 < heading_diff < 1.0: gradient_score += abs(heading_diff) * W_HEADING
        return gradient_score

    def _assess_longitudinal_risk(self, rel_x, v_lon, ego_v_lon, target_acc_lon):
        """[前方车辆] 纵向风险"""
        score = 0.0
        if target_acc_lon < -1.0: score += abs(target_acc_lon) * 2.0
        
        rel_speed = ego_v_lon - v_lon 
        
        # [同步] v < 3.0 视为缓行
        if v_lon < 3.0: 
            score += 6.0 * np.exp(-max(0, rel_x - 5.0) / 10.0)
        elif rel_speed > 1.0: 
            ttc = rel_x / (rel_speed + 1e-5)
            if 0 < ttc < 4.0: score += (4.0 - ttc) * 1.5
        return score

    def _assess_rear_overtake_risk(self, rel_x, rel_y, v_lon, v_lat, ego_v_lon):
        """[后方车辆] 超车切入"""
        score = 0.0
        if not (-50 < rel_x < -2.0): return 0.0
        
        overtake_speed = v_lon - ego_v_lon
        if overtake_speed < 3.0: return 0.0
        
        base_score = overtake_speed * 0.2
        cut_in_gradient = 0.0
        if rel_y > 0 and v_lat < -0.2: cut_in_gradient = abs(v_lat) * 3.0
        elif rel_y < 0 and v_lat > 0.2: cut_in_gradient = abs(v_lat) * 3.0
            
        if cut_in_gradient > 0:
            dist_factor = np.exp(-abs(rel_x) / 20.0)
            score = (base_score + cut_in_gradient) * dist_factor
        return score

    def _calculate_comprehensive_risk(self, ego_velocity_mps, target_state_local, target_vel_local, target_acc_local, obj_type):
        """
        [更新] 综合风险计算器（仅车辆）
        输入全部为 Local 坐标数据
        """
        rel_x = target_state_local[0]
        rel_y = target_state_local[1]
        target_heading_local = target_state_local[6]

        heading_diff = (target_heading_local + np.pi) % (2 * np.pi) - np.pi

        v_lon = target_vel_local[0]
        v_lat = target_vel_local[1]
        acc_lon = target_acc_local[0]

        total_score = 0.0

        if abs(rel_y) < 2.0 and rel_x > 0:
            total_score = self._assess_longitudinal_risk(rel_x, v_lon, ego_velocity_mps, acc_lon)
        elif 2.0 <= abs(rel_y) < 6.0 and rel_x > -5.0:
            total_score = self._calculate_interaction_gradient(rel_x, rel_y, v_lat, heading_diff)
        elif rel_x < -5.0:
            total_score = self._assess_rear_overtake_risk(rel_x, rel_y, v_lon, v_lat, ego_velocity_mps)

        return total_score
    def find_target_agent_for_attack(self, scene: Scene, description: str, time_idx: int) -> Optional[str]:
        """[PATCH-VEH-ONLY] 仅在车辆候选中选择对抗交互对象。

        关键改动：
        - 车辆横向/后方 CUT-IN 风险增强仍然有效；
        - 修复 ego_v 未定义：统一使用 ego_velocity_mps。
        """
        frame = scene.frames[time_idx]
        prev_frame = scene.frames[time_idx - 1] if time_idx > 0 else None

        target_region = get_semantic_region_from_description(description)
        if target_region is None:
            return None

        MAX_DIST = float(self.MAX_FORWARD_DIST_M)
        MAX_LATERAL_DIST_VEH = 7.0

        ego_vel_3d = frame.ego_status.ego_velocity
        ego_velocity_mps = float(np.linalg.norm(ego_vel_3d[:2]))

        prev_vel_map = {}
        if prev_frame is not None:
            for j, token in enumerate(prev_frame.annotations.track_tokens):
                prev_vel_map[token] = prev_frame.annotations.velocity_3d[j]

        def region_key(region: str, rel_x: float, rel_y: float):
            ax, ay = abs(rel_x), abs(rel_y)
            if region in ("正前方", "左前方", "右前方"):
                return (max(rel_x, 0.0), ay)
            return (ax, ay)

        # Step-1：收集车辆候选 & 找最近“正前方”前车
        valid = []
        nearest_front_idx = -1
        min_front_x = 1e9

        for i, token in enumerate(frame.annotations.track_tokens):
            raw_name = frame.annotations.names[i]
            if isinstance(raw_name, (bytes, bytearray)):
                name = raw_name.decode("utf-8", errors="ignore").lower()
            else:
                name = str(raw_name).lower()

            if not any(k in name for k in ["vehicle", "car", "truck", "bus"]):
                continue

            box = frame.annotations.boxes[i]
            rel_x, rel_y = float(box[0]), float(box[1])
            vel = frame.annotations.velocity_3d[i]
            vx, vy = float(vel[0]), float(vel[1])

            # [PATCH-CUTIN-BACK] 后方过滤放宽：-5m -> -10m（切入车常从后侧出现，-5 太严格）
            if rel_x < -10.0:
                continue
            if abs(rel_y) > float(MAX_LATERAL_DIST_VEH):
                continue
            if rel_x > MAX_DIST:
                continue
            if float(np.hypot(rel_x, rel_y)) < 1.0:
                continue

            h = float(box[6])
            h_norm = (h + np.pi) % (2 * np.pi) - np.pi
            heading_deg_abs = abs(float(np.rad2deg(h_norm)))
            if heading_deg_abs > 150.0:
                continue

            # 车辆必须能从 prev_vel_map 找到，保证可注入（与 extractor.py 一致）
            if token not in prev_vel_map:
                continue

            valid.append(i)

            if _check_is_front_candidate(rel_x, rel_y, vx, vy, heading_deg_abs):
                if rel_x < min_front_x:
                    min_front_x = rel_x
                    nearest_front_idx = i

        if not valid:
            return None

        # Step-2：Eight-car（按语义方位聚合）
        region_lists = {}
        for i in valid:
            box = frame.annotations.boxes[i]
            rel_x, rel_y = float(box[0]), float(box[1])
            vel = frame.annotations.velocity_3d[i]
            vx, vy = float(vel[0]), float(vel[1])

            base_region = get_relative_semantic_region(rel_x, rel_y)
            if base_region is None:
                continue

            regions_to_add = []
            # [PATCH-CUTIN-FRONTLAT] 最近前车：默认归入“正前方”；若处于贴边切入态，同时归入左右前方
            if i == nearest_front_idx:
                regions_to_add.append("正前方")
                if _is_front_edge_cutin(rel_x, rel_y, vy, float(self.LANE_INTRUDE_Y0)):
                    side = "左前方" if rel_y > 0 else "右前方"
                    regions_to_add.append(side)
            else:
                if base_region == "正前方":
                    regions_to_add.append("左前方" if rel_y > 0 else "右前方")
                else:
                    regions_to_add.append(base_region)

            for region in regions_to_add:
                region_lists.setdefault(region, []).append((region_key(region, rel_x, rel_y), i))

        if target_region not in region_lists:
            return None

        region_lists[target_region].sort(key=lambda t: t[0])
        candidate_indices = [idx for _, idx in region_lists[target_region][:5]]

        # Step-3：统一风险评分（仅车辆）
        TRIGGER_TH = 0.5
        CUTIN_COEF = float(CUTIN_RISK_COEF)

        violation_scores_vehicle = {}

        for i in candidate_indices:
            token = frame.annotations.track_tokens[i]
            box = frame.annotations.boxes[i]
            vel = frame.annotations.velocity_3d[i]

            rel_x, rel_y = float(box[0]), float(box[1])

            # lon acc
            target_acc_lon = 0.0
            if token in prev_vel_map:
                v_prev_lon = float(prev_vel_map[token][0])
                target_acc_lon = (float(vel[0]) - v_prev_lon) / 0.5

            lon = {"risk": 0.0, "margin": float("inf"), "soft": False}
            # [PATCH-CONSISTENCY] 与 extractor.py 对齐：最近前车的纵向风险与 target_region 无关
            if i == nearest_front_idx and rel_x > 0.0:
                lon_rss = self._risk_lon_rss(rel_x, float(ego_velocity_mps), float(vel[0]))

                r_static = 0.0
                if float(vel[0]) <= float(self.FRONT_STATIC_SPEED_MPS) and rel_x > 0.0:
                    m_static = rel_x - float(self.FRONT_STATIC_DIST_M)
                    r_static = self._risk_from_margin(m_static, float(self.FRONT_STATIC_SCALE_M))

                r_brake = 0.0
                if target_acc_lon < -float(self.FRONT_BRAKE_ACC_MPS2) and rel_x > 0.0:
                    z = (abs(target_acc_lon) - float(self.FRONT_BRAKE_ACC_MPS2)) / max(1e-3, float(self.FRONT_BRAKE_SCALE))
                    r_brake = float(self._sigmoid(z)) * float(self._sigmoid((float(self.FRONT_STATIC_DIST_M) - rel_x) / 5.0))

                r_ttc = 0.0
                rel_speed = float(ego_velocity_mps) - float(vel[0])
                if rel_speed > 0.5:
                    ttc = rel_x / max(1e-3, rel_speed)
                    m_ttc = ttc - float(self.FRONT_TTC_SOFT_S)
                    r_ttc = self._risk_from_margin(m_ttc, float(self.FRONT_TTC_SCALE_S))

                lon = {
                    "risk": float(max(float(lon_rss["risk"]), float(r_static), float(r_brake), float(r_ttc))),
                    "margin": float(lon_rss["margin"]),
                    "soft": bool((r_static >= TRIGGER_TH) or (r_brake >= TRIGGER_TH) or (r_ttc >= TRIGGER_TH)),
                }

            # [PATCH-HEAD-IDX] boxes=[x,y,z,dx,dy,dz,yaw] -> yaw at idx=6
            h = float(box[6])
            h_norm = (h + np.pi) % (2 * np.pi) - np.pi

            # [PATCH-CUTIN-FRONTLAT] 横向风险：
            #   A) 传统 cut-in：|rel_y|>=y0 计算 time-to-intrusion
            #   B) 贴边切入：|rel_y|<y0 但接近边界 + 向中心运动 -> 计算 time-to-centerline
            if abs(rel_y) >= float(self.LANE_INTRUDE_Y0) and rel_x > -10.0:
                lat = self._risk_lat_tti(rel_x, rel_y, float(vel[1]), float(h_norm))
            elif _is_front_edge_cutin(rel_x, rel_y, float(vel[1]), float(self.LANE_INTRUDE_Y0)):
                v_lat_eff = float(vel[1]) * float(math.cos(float(h_norm)))
                if abs(v_lat_eff) > 1e-3 and (float(rel_y) * float(v_lat_eff)) < 0.0:
                    t_center = abs(float(rel_y)) / max(1e-3, abs(v_lat_eff))
                    m_center = float(t_center) - float(self.LAT_SAFE_TIME_S)
                    r_center = float(self._risk_from_margin(m_center, float(self.TIME_MARGIN_SCALE_S)))
                    lat = {"risk": r_center, "margin": m_center, "t_in": t_center}
                else:
                    lat = {"risk": 0.0, "margin": float("inf")}
            else:
                lat = {"risk": 0.0, "margin": float("inf")}

            if rel_x < -2.0 and abs(rel_y) >= float(self.LANE_INTRUDE_Y0):
                rear = self._risk_rear_merge(rel_x, rel_y, float(vel[0]), float(vel[1]), float(ego_velocity_mps), float(h_norm))
            else:
                rear = {"risk": 0.0, "margin": float("inf")}

            lon_risk = float(lon.get("risk", 0.0))
            lat_risk = float(scale_risk(float(lat.get("risk", 0.0)), CUTIN_COEF))
            rear_risk = float(scale_risk(float(rear.get("risk", 0.0)), CUTIN_COEF))

            dominant, risk_score = max(
                (("lon", lon_risk), ("lat", lat_risk), ("rear", rear_risk)),
                key=lambda x: x[1],
            )
            risk_score = float(risk_score)
            if risk_score <= 0.0:
                continue

            if dominant == "lon":
                dominant_margin = float(lon.get("margin", float("inf")))
                is_violation = (dominant_margin < 0.0) or bool(lon.get("soft", False))
                if bool(lon.get("soft", False)):
                    dominant_margin = min(float(dominant_margin), -1e-3)
            elif dominant == "lat":
                dominant_margin = float(lat.get("margin", float("inf")))
                is_violation = (dominant_margin < 0.0) or (risk_score >= TRIGGER_TH)
            else:
                dominant_margin = float(rear.get("margin", float("inf")))
                is_violation = (dominant_margin < 0.0) or (risk_score >= TRIGGER_TH)

            if is_violation:
                violation_scores_vehicle[token] = float(risk_score)

        if violation_scores_vehicle:
            best = max(violation_scores_vehicle, key=violation_scores_vehicle.get)
            print(f"INJECTOR INFO: Selected violation VEHICLE target {best} (risk={violation_scores_vehicle[best]:.2f})")
            return best

        print("INJECTOR INFO: No qualifying risk target; injection is skipped.")
        return None
    
    def _global_to_standard_local_7d_torch(self, global_traj_7d: torch.Tensor):
        """
        严格复刻 data_generation.py -> _to_model_local_frame_7d
        """
        # 取最后一帧作为原点
        origin_state = global_traj_7d[:, -1, :] 
        origin_pos = origin_state[:, :2] 
        origin_heading = origin_state[:, 6] 

        # 旋转角
        rot_angle = torch.tensor(np.pi/2, device=self.device) - origin_heading
        c = torch.cos(rot_angle)
        s = torch.sin(rot_angle)
        
        # 1. 平移
        diff = global_traj_7d[..., :2] - origin_pos.unsqueeze(1)
        
        # 2. 旋转 (与 data_generation.py 矩阵一致)
        # local_x = x*c - y*s
        # local_y = x*s + y*c
        local_x = diff[..., 0] * c.unsqueeze(1) - diff[..., 1] * s.unsqueeze(1)
        local_y = diff[..., 0] * s.unsqueeze(1) + diff[..., 1] * c.unsqueeze(1)
        
        # 3. 旋转航向
        local_h = global_traj_7d[..., 6] + rot_angle.unsqueeze(1)
        local_h = torch.atan2(torch.sin(local_h), torch.cos(local_h))
        
        # 4. 组装
        local_traj_7d = global_traj_7d.clone()
        local_traj_7d[..., 0] = local_x
        local_traj_7d[..., 1] = local_y
        local_traj_7d[..., 6] = local_h
        
        return local_traj_7d
    
    def _standard_local_to_global_manual(self, local_traj_3d, origin_state_7d):
        """
        严格复刻 data_generation.py -> _batch_standard_local_to_global 的数学逻辑
        """
        origin_pos = origin_state_7d[:2]
        origin_heading = origin_state_7d[6]
        
        # 旋转角定义
        rot_angle = np.pi/2 - origin_heading
        c = np.cos(rot_angle)
        s = np.sin(rot_angle)
        
        lx = local_traj_3d[:, 0]
        ly = local_traj_3d[:, 1]
        lh = local_traj_3d[:, 2]
        
        # 逆变换矩阵 (与 data_generation.py 一致)
        # gx_rel = lx * c + ly * s
        # gy_rel = lx * (-s) + ly * c
        global_x_rel = lx * c + ly * s
        global_y_rel = lx * (-s) + ly * c
        
        # 平移
        global_x = global_x_rel + origin_pos[0]
        global_y = global_y_rel + origin_pos[1]
        
        # 航向
        global_h = lh - rot_angle
        global_h = np.arctan2(np.sin(global_h), np.cos(global_h))
        
        return np.stack([global_x, global_y, global_h], axis=1)

def convert_global_box_to_ego_local(global_box_7d, ego_pose_3d):
    """
    将一个全局坐标下的7D box，转换到以Ego为中心（Y轴朝前）的局部坐标系下。
    """
    ego_pos = ego_pose_3d[:2]
    ego_heading = ego_pose_3d[2]
    
    # 平移
    translated_pos = global_box_7d[:2] - ego_pos
    
    # 旋转
    rot_angle = np.pi/2 - ego_heading
    cos_r, sin_r = np.cos(rot_angle), np.sin(rot_angle)
    
    local_x = translated_pos[0] * cos_r - translated_pos[1] * sin_r
    local_y = translated_pos[0] * sin_r + translated_pos[1] * cos_r
    
    return local_x, local_y
    
# ============================================== 场景注入器 ===============================================
def get_semantic_region_from_description(description: str) -> Optional[str]:
    """从描述中提取出纯粹的地理位置关键词。"""
    regions = ["左前方", "右前方", "正前方", "左侧", "右侧", "左后方", "右后方", "正后方"]
    for region in regions:
        if region in description:
            return region
    return None # 如果没有找到，说明我们不关心具体位置


def global_to_ego_relative(global_poses_3d: np.ndarray, ego_future_global_3d: np.ndarray) -> np.ndarray:
    ego_relative_poses = []
    num_steps = min(len(global_poses_3d), len(ego_future_global_3d))
    
    for i in range(num_steps):
        ego_pose = ego_future_global_3d[i]
        adv_pose = global_poses_3d[i]
        
        dx = adv_pose[0] - ego_pose[0]
        dy = adv_pose[1] - ego_pose[1]
        ego_heading = ego_pose[2]
        
        cos_h, sin_h = np.cos(-ego_heading), np.sin(-ego_heading)
        
        rel_x = dx * cos_h - dy * sin_h
        rel_y = dx * sin_h + dy * cos_h
        rel_heading = adv_pose[2] - ego_heading
        rel_heading = np.arctan2(np.sin(rel_heading), np.cos(rel_heading))
        
        ego_relative_poses.append([rel_x, rel_y, rel_heading])
        
    return np.array(ego_relative_poses)


def _wrap_angle(angle: float) -> float:
    return float(np.arctan2(np.sin(float(angle)), np.cos(float(angle))))


def _global_pose_to_frame_local(
    global_pose_xyh: np.ndarray, ego_pose_xyh: np.ndarray
) -> np.ndarray:
    """Convert a global SE(2) pose to a NAVSIM frame's ego-local coordinates."""
    dx = float(global_pose_xyh[0]) - float(ego_pose_xyh[0])
    dy = float(global_pose_xyh[1]) - float(ego_pose_xyh[1])
    ego_yaw = float(ego_pose_xyh[2])
    cos_h, sin_h = np.cos(ego_yaw), np.sin(ego_yaw)
    local_x = dx * cos_h + dy * sin_h
    local_y = -dx * sin_h + dy * cos_h
    local_yaw = _wrap_angle(float(global_pose_xyh[2]) - ego_yaw)
    return np.array([local_x, local_y, local_yaw], dtype=np.float64)


def _global_velocity_to_frame_local(
    global_velocity_xy: np.ndarray, ego_yaw: float
) -> np.ndarray:
    """Rotate a global velocity vector into a NAVSIM frame's ego-local axes."""
    cos_h, sin_h = np.cos(float(ego_yaw)), np.sin(float(ego_yaw))
    vx, vy = float(global_velocity_xy[0]), float(global_velocity_xy[1])
    return np.array([vx * cos_h + vy * sin_h, -vx * sin_h + vy * cos_h])


def _append_annotation_value(values, value):
    if isinstance(values, np.ndarray):
        return np.append(values, value)
    return list(values) + [value]


def _inject_global_trajectory_into_scene(
    scene: Scene,
    target_agent_id: str,
    start_time_idx: int,
    injected_poses_global: np.ndarray,
    initial_global_pose: np.ndarray,
    dt: float = 0.5,
) -> Optional[Scene]:
    """Copy a scene and write global poses as per-frame ego-local annotations."""
    try:
        modified_scene = scene.copy()
    except Exception:
        modified_scene = copy.deepcopy(scene)
    if modified_scene is scene:
        return None

    start_frame = modified_scene.frames[start_time_idx]
    if target_agent_id not in start_frame.annotations.track_tokens:
        return None
    start_idx = start_frame.annotations.track_tokens.index(target_agent_id)
    last_known_box_local = start_frame.annotations.boxes[start_idx].copy()

    available_steps = max(0, len(modified_scene.frames) - start_time_idx - 1)
    configured_steps = int(
        getattr(modified_scene.scene_metadata, "num_future_frames", available_steps)
    )
    steps_to_write = min(len(injected_poses_global), available_steps, configured_steps)
    previous_global_pose = np.asarray(initial_global_pose, dtype=np.float64)

    for offset in range(steps_to_write):
        frame = modified_scene.frames[start_time_idx + 1 + offset]
        annotations = frame.annotations
        if target_agent_id in annotations.track_tokens:
            target_idx = annotations.track_tokens.index(target_agent_id)
        else:
            annotations.track_tokens = _append_annotation_value(
                annotations.track_tokens, target_agent_id
            )
            annotations.instance_tokens = _append_annotation_value(
                annotations.instance_tokens, "injected"
            )
            annotations.names = _append_annotation_value(annotations.names, "vehicle")
            annotations.boxes = np.append(
                annotations.boxes, [last_known_box_local], axis=0
            )
            annotations.velocity_3d = np.append(
                annotations.velocity_3d, [np.zeros(3)], axis=0
            )
            target_idx = len(annotations.track_tokens) - 1

        global_pose = np.asarray(injected_poses_global[offset], dtype=np.float64)
        ego_pose = np.asarray(frame.ego_status.ego_pose, dtype=np.float64)
        local_pose = _global_pose_to_frame_local(global_pose, ego_pose)
        annotations.boxes[target_idx, [0, 1, 6]] = local_pose

        global_velocity = (global_pose[:2] - previous_global_pose[:2]) / float(dt)
        local_velocity = _global_velocity_to_frame_local(global_velocity, ego_pose[2])
        annotations.velocity_3d[target_idx] = [local_velocity[0], local_velocity[1], 0.0]

        last_known_box_local = annotations.boxes[target_idx].copy()
        previous_global_pose = global_pose

    modified_scene.injected_agent_id = target_agent_id
    return modified_scene


def _generate_manual_braking_trajectory(
    history_global: np.ndarray,
    decel_mps2: float = 4.0,
    dt: float = 0.5,
    future_steps: int = 10,
) -> np.ndarray:
    """Generate the deterministic braking trajectory used by the paper code."""
    history_global = np.asarray(history_global, dtype=np.float64)
    if history_global.ndim != 2 or history_global.shape[0] < 2 or history_global.shape[1] < 7:
        raise ValueError("history_global must contain at least two 7D states")

    curr_state = history_global[-1]
    prev_state = history_global[-2]
    x0, y0, heading = curr_state[0], curr_state[1], curr_state[6]
    speed = float(np.hypot(x0 - prev_state[0], y0 - prev_state[1]) / dt)

    poses = np.zeros((future_steps, 3), dtype=np.float64)
    distance = 0.0
    cos_h, sin_h = np.cos(heading), np.sin(heading)
    for step in range(future_steps):
        if speed <= 0.0:
            step_distance = 0.0
        else:
            step_distance = max(0.0, speed * dt - 0.5 * decel_mps2 * dt**2)
            speed = max(0.0, speed - decel_mps2 * dt)
        distance += step_distance
        poses[step] = [x0 + distance * cos_h, y0 + distance * sin_h, heading]
    return poses


def _is_explicit_target_eligible(scene: Scene, target_agent_id: str, time_idx: int) -> bool:
    """Validate an analyzer-selected vehicle without selecting a replacement."""
    if not target_agent_id or time_idx <= 0 or time_idx >= len(scene.frames):
        return False
    frame = scene.frames[time_idx]
    prev_frame = scene.frames[time_idx - 1]
    if target_agent_id not in frame.annotations.track_tokens:
        return False
    if target_agent_id not in prev_frame.annotations.track_tokens:
        return False
    idx = frame.annotations.track_tokens.index(target_agent_id)
    raw_name = frame.annotations.names[idx]
    if isinstance(raw_name, (bytes, bytearray)):
        name = raw_name.decode("utf-8", errors="ignore").lower()
    else:
        name = str(raw_name).lower()
    return any(kind in name for kind in ("vehicle", "car", "truck", "bus"))


def _validate_injected_scene(
    original_scene: Scene,
    modified_scene: Scene,
    target_agent_id: str,
    start_time_idx: int,
    injected_poses_global: np.ndarray,
    initial_global_pose: np.ndarray,
    dt: float = 0.5,
) -> bool:
    """Verify that the requested target poses are present in the returned future."""
    if modified_scene is original_scene:
        return False
    available_steps = max(0, len(modified_scene.frames) - start_time_idx - 1)
    configured_future_steps = getattr(
        getattr(modified_scene, "scene_metadata", None),
        "num_future_frames",
        available_steps,
    )
    steps_to_check = min(
        len(injected_poses_global), available_steps, int(configured_future_steps)
    )
    if steps_to_check <= 0:
        return False
    changed_from_original = False
    previous_global_pose = np.asarray(initial_global_pose, dtype=np.float64)
    for offset in range(steps_to_check):
        frame = modified_scene.frames[start_time_idx + 1 + offset]
        if target_agent_id not in frame.annotations.track_tokens:
            return False
        idx = frame.annotations.track_tokens.index(target_agent_id)
        actual_pose = frame.annotations.boxes[idx, [0, 1, 6]]
        global_pose = np.asarray(injected_poses_global[offset], dtype=np.float64)
        ego_pose = np.asarray(frame.ego_status.ego_pose, dtype=np.float64)
        expected_local_pose = _global_pose_to_frame_local(global_pose, ego_pose)
        if not np.allclose(actual_pose, expected_local_pose, rtol=1e-6, atol=1e-6):
            return False

        expected_global_velocity = (
            global_pose[:2] - previous_global_pose[:2]
        ) / float(dt)
        expected_local_velocity = _global_velocity_to_frame_local(
            expected_global_velocity, ego_pose[2]
        )
        actual_velocity = frame.annotations.velocity_3d[idx, :2]
        if not np.allclose(
            actual_velocity, expected_local_velocity, rtol=1e-6, atol=1e-6
        ):
            return False

        original_frame = original_scene.frames[start_time_idx + 1 + offset]
        if target_agent_id not in original_frame.annotations.track_tokens:
            changed_from_original = True
        else:
            original_idx = original_frame.annotations.track_tokens.index(target_agent_id)
            original_pose = original_frame.annotations.boxes[original_idx, [0, 1, 6]]
            xy_changed = not np.allclose(
                original_pose[:2], expected_local_pose[:2], rtol=1e-6, atol=1e-6
            )
            yaw_changed = abs(
                _wrap_angle(float(original_pose[2]) - float(expected_local_pose[2]))
            ) > 1e-6
            changed_from_original = changed_from_original or xy_changed or yaw_changed
        previous_global_pose = global_pose
    return changed_from_original


def inject_challenger_adversary(
    scene: Scene,
    adversary_generator: AdversaryGenerator,
    description: str,
    target_agent_id: Optional[str] = None,
) -> Dict:
    """注入 Challenger 对抗轨迹（仅车辆版本）"""
    start_time = time.time()

    attack_time_idx = 3

    result = {
        "status": "No target", "scene": scene, "injected_agent_id": None,
        "injected_trajectory_global": None, "injected_history_global": None
    }

    if target_agent_id is None:
        target_agent_id = adversary_generator.find_target_agent_for_attack(
            scene, description, attack_time_idx
        )
    elif not _is_explicit_target_eligible(scene, target_agent_id, attack_time_idx):
        print(f"INJECT WARN: Selected target {target_agent_id!r} is not eligible.")
        return result

    if not target_agent_id:
        print("INJECT WARN: No target found.")
        return result

    history_global = adversary_generator._extract_history(scene, target_agent_id, attack_time_idx)
    if history_global is None:
        print("INJECT WARN: History extraction failed.")
        return result

    result["injected_history_global"] = history_global
    injected_poses_global = None

    # === Case C: 急刹使用论文版本的固定减速模型，不调用扩散模型 ===
    if "急刹" in description:
        print(
            f"INJECT DEBUG: Target {target_agent_id} behavior is SUDDEN BRAKE. "
            "Using Manual Deceleration Model."
        )
        injected_poses_global = _generate_manual_braking_trajectory(history_global)

    # === Case B: 车辆 (条件扩散模型) ===
    else:
        print(f"INJECT DEBUG: Target {target_agent_id} is VEHICLE. Using Diffusion Model.")
        injected_poses_global = adversary_generator.generate_trajectory(
            history_global, scene, target_agent_id, attack_time_idx, description
        )

    total_time = time.time() - start_time
    print(f"\n--- Adversary Generation Time: {total_time:.4f} seconds ---\n")

    if injected_poses_global is None:
        result["status"] = "Generation failed"
        return result

    try:
        initial_global_pose = history_global[-1, [0, 1, 6]]
        modified_scene = _inject_global_trajectory_into_scene(
            scene,
            target_agent_id,
            attack_time_idx,
            injected_poses_global,
            initial_global_pose,
        )
        if modified_scene is None:
            result["status"] = "Injection error"
            return result
        if not _validate_injected_scene(
            scene,
            modified_scene,
            target_agent_id,
            attack_time_idx,
            injected_poses_global,
            initial_global_pose,
        ):
            print("INJECT ERROR: Injected future did not pass target-pose validation.")
            result["status"] = "Injection error"
            return result
        result["scene"] = modified_scene
        result["injected_agent_id"] = target_agent_id
        result["injected_trajectory_global"] = injected_poses_global
        result["status"] = "Success"
        return result
    except Exception:
        result["status"] = "Injection error"
        traceback.print_exc()
        return result

def is_scene_suitable_for_attack(
    scene: Scene, 
    total_time_s: float = 7.0, 
    heading_change_threshold_deg: float = 15.0
) -> bool:
    """
    【最终稳健版 V11 - 基于完整真值轨迹】
    通过检查自车在历史+未来真值轨迹上的总航向角变化来判断场景是否为弯道。
    此方法不依赖任何地图API或缓存，只使用场景内的轨迹数据，因此极其稳健。

    Args:
        scene (Scene): NavSim场景对象.
        total_time_s (float): 用于判断的总时长（历史+未来）。
        heading_change_threshold_deg (float): 航向角总变化阈值（单位：度）。

    Returns:
        bool: 如果场景是直道或缓弯，返回 True；如果是急弯，返回 False。
    """
    try:
        print(f"\n--- PRE-SCREENING FOR SCENE {scene.scene_metadata.scene_token} (Full Trajectory Method) ---")
        
        # 1. 提取历史轨迹的航向角
        history_frames = scene.frames[:scene.scene_metadata.num_history_frames]
        history_headings = [frame.ego_status.ego_pose[2] for frame in history_frames]
        
        # 2. 提取未来真值轨迹的航向角
        future_frames = scene.frames[scene.scene_metadata.num_history_frames:]
        future_headings = [frame.ego_status.ego_pose[2] for frame in future_frames]

        # 3. 拼接成一条完整的轨迹航向角序列
        full_headings = np.array(history_headings + future_headings)
        
        # 4. 确定我们要检查的时间窗口
        # NavSim 帧率为 2Hz (0.5s/frame)
        num_frames_to_check = int(total_time_s / 0.5)
        
        # 确保我们有足够的数据，并截取需要的长度
        if len(full_headings) < num_frames_to_check:
            print(f"PRE-SCREEN WARN: Scene has only {len(full_headings)} frames, less than required {num_frames_to_check}. Using all available frames.")
            frames_to_use = full_headings
        else:
            # 我们从历史的起点开始，检查总共7秒（14帧）的轨迹
            frames_to_use = full_headings[:num_frames_to_check]

        if len(frames_to_use) < 2:
            print("PRE-SCREEN WARN: Not enough frames to compute heading change. Assuming suitable.")
            return True

        # 5. 计算所选时间窗口内的总航向角变化
        initial_heading = frames_to_use[0]
        final_heading = frames_to_use[-1]
        
        heading_diff = final_heading - initial_heading
        total_heading_change_deg = np.rad2deg(abs(np.arctan2(np.sin(heading_diff), np.cos(heading_diff))))
        
        print(f"PRE-SCREEN: Total heading change over ~{len(frames_to_use)*0.5}s: {total_heading_change_deg:.2f}° (Threshold: {heading_change_threshold_deg}°)")
        
        if total_heading_change_deg <= heading_change_threshold_deg:
            print("PRE-SCREEN: Scene deemed SUITABLE for attack (straight enough).")
            return True
        else:
            print("PRE-SCREEN: SCENE SKIPPED due to high curvature in full ground truth trajectory.")
            return False

    except Exception as e:
        print(f"PRE-SCREEN FATAL: Error during full trajectory pre-screening: {e}.")
        traceback.print_exc()
        return True # 在未知错误下默认通过，避免筛选器本身崩溃导致所有场景被跳过
