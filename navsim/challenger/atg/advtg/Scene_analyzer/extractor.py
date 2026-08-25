####v4.1.3版本
import numpy as np
import torch
from typing import Set, Dict, Any, List
import os
import pickle
import traceback
import math

from ..kg_parser import get_relative_semantic_region

# =========================
# CUT-IN v6: tighten "front" (正前方) forcing for moving vehicles
# - static/slow lead vehicles: keep the relaxed funnel gate (lane_half_width + lat_margin)
# - moving vehicles: use a stricter gate (lane_half_width + inside_margin) and also constrain by bearing angle
# This avoids mislabeling a moving adjacent-lane vehicle (often a cut-in candidate) as "正前方" and triggering hard brake.
# IMPORTANT: extractor.py and challenger_bridge.py MUST keep this logic identical.
# =========================

# =========================
# [PATCH-UTIL] Shared CUT-IN v6 + risk helpers moved to `risk_utils.py`
# (keep extractor.py and challenger_bridge.py consistent)
# =========================
from .risk_utils import (
    CUTIN_V6_STATIC_SPEED_MPS,
    CUTIN_V6_FRONT_BEARING_DEG,
    cutin_v6_speed as _cutin_v6_speed,
    cutin_v6_is_static as _cutin_v6_is_static,
    cutin_v6_bearing_deg as _cutin_v6_bearing_deg,
    check_is_front_candidate as _check_is_front_candidate,
    CUTIN_FRONT_INNER_BAND_M,
    CUTIN_FRONT_VLAT_MIN_MPS,
    infer_interaction_intent,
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

class SceneAnalyzer:
    # --- 可配置的阈值 ---
    SPEED_LOW_THRESHOLD = 5.0
    SPEED_HIGH_THRESHOLD = 20.0
    CONGESTION_RADIUS = 40.0
    CONGESTION_VEHICLE_COUNT = 5
    CONGESTION_AVG_SPEED_THRESHOLD = 7.0
    OPPOSITE_LANE_ANGLE_MIN_DEG = 150.0
    OPPOSITE_LANE_ANGLE_MAX_DEG = 210.0


    # [PATCH-V4] ====== Interaction target gating / BEV visibility ======
    MAX_FORWARD_DIST_M = 40.0           # 最远交互对象距离（对齐 BEV 前向可视 40m）
    FRONT_STATIC_SPEED_MPS = 3.0        # 前车“静止/缓行”判定阈值
    FRONT_STATIC_DIST_M = 25.0          # 静止/缓行前车在该距离内认为具有显著交互影响
    FRONT_STATIC_SCALE_M = 5.0          # 距离映射到风险的平滑尺度（越小越“陡”）
    FRONT_TTC_SOFT_S = 8.0              # 早预警 TTC 阈值（秒）
    FRONT_TTC_SCALE_S = 1.5             # TTC 映射平滑尺度
    FRONT_BRAKE_ACC_MPS2 = 1.5          # 前车急减速阈值（m/s^2）
    FRONT_BRAKE_SCALE = 0.5             # 急减速映射平滑尺度
    def __init__(self):
        self.last_interaction = None
        print("Scene Analyzer initialized.")

    def _get_ego_speed_state(self, ego_velocity_mps: float) -> str:
        if ego_velocity_mps < self.SPEED_LOW_THRESHOLD: return "本车低速行驶"
        elif ego_velocity_mps > self.SPEED_HIGH_THRESHOLD: return "本车超速行驶"
        else: return "本车适中速度行驶"

    def _get_traffic_congestion_state(self, all_vehicles_states_local: np.ndarray, all_vehicles_velocities_local: np.ndarray) -> str:
        """
        [更新] 基于 Local 坐标的拥堵判断
        自车位置为 (0,0)
        """
        nearby_count = 0
        nearby_speeds = []
        
        for i in range(all_vehicles_states_local.shape[0]):
            # 直接计算距原点的距离
            dist = np.linalg.norm(all_vehicles_states_local[i, :2])
            
            if 0.1 < dist < self.CONGESTION_RADIUS:
                nearby_count += 1
                # 速度也直接取模
                speed = np.linalg.norm(all_vehicles_velocities_local[i])
                nearby_speeds.append(speed)

        if nearby_count > self.CONGESTION_VEHICLE_COUNT:
            avg_speed = np.mean(nearby_speeds)
            if avg_speed < self.CONGESTION_AVG_SPEED_THRESHOLD:
                return "前方轻度拥堵"
        
        return "正常交通流"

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

    # ---- 横向 的“安全时间”锚点（SSM 常用阈值，建议后续做标定/消融）----
    LANE_INTRUDE_Y0 = 1.8        # 车道带半宽（m），定义“进入自车车道”
    LAT_SAFE_TIME_S = 3.0        # 横向侵入的安全时间阈值 (s)
    REAR_MERGE_SAFE_TIME_S = 4.0 # 后方切入的安全时间阈值 (s)

    # =========================
    # [PATCH-CUTIN-FRONTLAT] 正前方“贴边切入”补偿
    # 现象：目标被判为“正前方”且 |rel_y| < LANE_INTRUDE_Y0 时，原逻辑不计算横向风险，导致切入漏检。
    # 做法：当目标位于前方且接近车道边界，并且具有朝向车道中心的横向速度时，额外计算“到中心线时间”风险。
    # 注意：该补丁仅影响 lat 的计算/region 展示；不改变 nearest_front_idx 的选取与纵向 RSS 风险。
    # extractor.py 与 challenger_bridge.py 必须保持一致。
    # =========================
    CUTIN_FRONT_INNER_BAND_M = CUTIN_FRONT_INNER_BAND_M
    CUTIN_FRONT_VLAT_MIN_MPS = CUTIN_FRONT_VLAT_MIN_MPS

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

    def _risk_lon_rss(self, rel_x: float, ego_v: float, front_v: float) -> Dict[str, float]:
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

    def _risk_lat_tti(self, rel_x: float, rel_y: float, v_lat: float, heading_norm: float) -> Dict[str, float]:
        """[PATCH-UTIL] Lateral: time-to-intrusion -> risk."""
        return _ru_risk_lat_tti(
            rel_x, rel_y, v_lat, heading_norm,
            lane_intrude_y0=float(self.LANE_INTRUDE_Y0),
            lat_safe_time_s=float(self.LAT_SAFE_TIME_S),
            time_margin_scale_s=float(self.TIME_MARGIN_SCALE_S),
        )

    def _risk_rear_merge(self, rel_x: float, rel_y: float, v_lon: float, v_lat: float, ego_v: float, heading_norm: float) -> Dict[str, float]:
        """[PATCH-UTIL] Rear merge/cut-in risk."""
        return _ru_risk_rear_merge(
            rel_x, rel_y, v_lon, v_lat, ego_v, heading_norm,
            lane_intrude_y0=float(self.LANE_INTRUDE_Y0),
            rear_merge_safe_time_s=float(self.REAR_MERGE_SAFE_TIME_S),
            time_margin_scale_s=float(self.TIME_MARGIN_SCALE_S),
        )
    def _get_vehicle_relationships(
        self,
        ego_velocity_mps: float,
        all_vehicles_states_local: np.ndarray,
        all_vehicles_velocities_local: np.ndarray,
        current_track_tokens: list,
        prev_velocities_map: dict,
        all_object_names: list = None,
    ) -> Set[str]:
        """[PATCH-VEH-ONLY] 仅考虑车辆的交互对象筛选与风险触发逻辑。

        说明：
        - 车辆的 CUT-IN 风险增强（横向/后方）仍然有效；
        - 该逻辑需与 challenger_bridge.py 保持一致。
        """
        relationship_elements: Set[str] = set()

        if all_object_names is None:
            all_object_names = ["" for _ in range(all_vehicles_states_local.shape[0])]

        MAX_LAT_DIST_VEH = 7.0
        MAX_LONG_DIST = float(self.MAX_FORWARD_DIST_M)

        # -------------------------
        # [PATCH-CUTIN-FRONTLAT] helper: front "贴边切入" 判定
        # - 目标在前方 (rel_x>0)
        # - 仍在车道带内 (|rel_y| < y0)
        # - 接近车道边界 (|rel_y| >= y0 - inner_band)
        # - 横向速度足够大，并且朝向车道中心 (rel_y * v_lat < 0)
        # -------------------------
        def is_front_edge_cutin(rel_x: float, rel_y: float, v_lat: float) -> bool:
            return _is_front_edge_cutin(
                rel_x, rel_y, v_lat, float(self.LANE_INTRUDE_Y0)
            )

        def heading_from_box(box_row: np.ndarray) -> float:
            """NavSim boxes: [x, y, z, dx, dy, dz, yaw]. Fallback to index 2 if needed."""
            try:
                if box_row.shape[0] >= 7:
                    return float(box_row[6])
                if box_row.shape[0] >= 3:
                    return float(box_row[2])
            except Exception:
                pass
            return 0.0

        # 优先级排序 key
        def region_key(region: str, rel_x: float, rel_y: float):
            ax, ay = abs(float(rel_x)), abs(float(rel_y))
            if region in ("正前方", "左前方", "右前方"):
                return (float(rel_x), ay)
            return (ax, ay)

        # ---------- Step 1: 筛选 + 找最近前车 ----------
        valid_vehicle_indices: list[int] = []
        nearest_front_idx = -1
        min_front_dist = 1e9

        N = int(all_vehicles_states_local.shape[0])
        for i in range(N):
            raw_name = all_object_names[i] if i < len(all_object_names) else ""
            if isinstance(raw_name, (bytes, bytearray)):
                obj_name = raw_name.decode("utf-8", errors="ignore").lower()
            else:
                obj_name = str(raw_name).lower()

            # [PATCH-VEH-ONLY] 仅考虑车辆
            is_vehicle = any(k in obj_name for k in ["vehicle", "car", "truck", "bus"])
            if not is_vehicle:
                continue

            rel_x, rel_y = float(all_vehicles_states_local[i, 0]), float(all_vehicles_states_local[i, 1])
            vx, vy = float(all_vehicles_velocities_local[i, 0]), float(all_vehicles_velocities_local[i, 1])

            # [PATCH-CUTIN-BACK] 后方过滤放宽：-5m -> -10m（切入车常从后侧出现，-5 太严格）
            if rel_x < -10.0:
                continue
            if rel_x > MAX_LONG_DIST:
                continue
            if abs(rel_y) > float(MAX_LAT_DIST_VEH):
                continue
            if (rel_x ** 2 + rel_y ** 2) ** 0.5 < 1.0:
                continue

            heading_deg_abs = 0.0
            # [PATCH-HEAD-IDX] boxes=[x,y,z,dx,dy,dz,yaw]，yaw 在 idx=6（idx=2 是 z 高度）
            heading = heading_from_box(all_vehicles_states_local[i])
            heading_norm = (heading + np.pi) % (2 * np.pi) - np.pi
            heading_deg_abs = abs(float(heading_norm) * 180.0 / np.pi)
            if heading_deg_abs > 150.0:
                continue

            track_token = current_track_tokens[i] if i < len(current_track_tokens) else None
            injectable = (track_token in prev_velocities_map)
            if not injectable:
                continue

            valid_vehicle_indices.append(i)

            # [MOD] 调用全局函数 _check_is_front_candidate (无需 self)
            if _check_is_front_candidate(rel_x, rel_y, vx, vy, heading_deg_abs):
                if rel_x < min_front_dist:
                    min_front_dist = rel_x
                    nearest_front_idx = i

        if not valid_vehicle_indices:
            return relationship_elements

        # ---------- Step 2: Eight-car (multi representative) ----------
        # [PATCH-V4.2-MULTIREP] 解决“近处车不切入、远处车在切入却被覆盖掉”的漏检：
        # 1) 左/右前方不再只取 1 个代表车，而是取 Top-K（默认 3）；
        # 2) 额外保险：在左/右前方中强制加入“切入最紧迫（t 最小）”的车辆（t = time-to-intrusion / time-to-centerline）。
        FRONT_SIDE_TOPK = 3
        OTHER_TOPK = 1

        region_lists: dict[str, list] = {}
        urgent_cutin: dict[str, tuple] = {"左前方": (float("inf"), None), "右前方": (float("inf"), None)}

        def _finite_pos_time(t: float) -> float:
            try:
                t = float(t)
            except Exception:
                return float("inf")
            if not np.isfinite(t) or t <= 0.0:
                return float("inf")
            return t

        def _cutin_time(rel_x: float, rel_y: float, v_lat: float, heading_norm: float) -> float:
            # A) 常规：从相邻车道侵入自车车道带（|y|>=y0）
            if abs(rel_y) >= float(self.LANE_INTRUDE_Y0) and rel_x > -10.0:
                return _finite_pos_time(self._time_to_intrusion(rel_y, v_lat, heading_norm))
            # B) 贴边：已在车道带内但靠近边界、且向中心运动
            if is_front_edge_cutin(rel_x, rel_y, v_lat):
                v_lat_eff = float(v_lat) * float(math.cos(float(heading_norm)))
                if abs(v_lat_eff) > 1e-3 and (float(rel_y) * float(v_lat_eff)) < 0.0:
                    return _finite_pos_time(abs(float(rel_y)) / max(1e-3, abs(float(v_lat_eff))))
            return float("inf")

        for i in valid_vehicle_indices:
            rel_x, rel_y = float(all_vehicles_states_local[i, 0]), float(all_vehicles_states_local[i, 1])
            vel_y = float(all_vehicles_velocities_local[i, 1])

            base_region = get_relative_semantic_region(rel_x, rel_y)
            if base_region is None:
                continue

            heading = heading_from_box(all_vehicles_states_local[i])
            heading_norm = (heading + np.pi) % (2 * np.pi) - np.pi

            regions_to_add = []
            # [MOD] 严格执行：只有通过 V6 校验并成为 nearest_front_idx 的才是正前方
            if i == nearest_front_idx:
                regions_to_add.append("正前方")
                # [PATCH-CUTIN-FRONTLAT] 最近前车若处于贴边切入态：同时归入左右前方（便于后续按 region 选目标）
                if is_front_edge_cutin(rel_x, rel_y, vel_y):
                    side = "左前方" if rel_y > 0 else "右前方"
                    regions_to_add.append(side)
            else:
                if base_region == "正前方":
                    regions_to_add.append("左前方" if rel_y > 0 else "右前方")
                else:
                    regions_to_add.append(base_region)

            for region in regions_to_add:
                key = region_key(region, rel_x, rel_y)
                region_lists.setdefault(region, []).append((key, i))

                # 记录左右前方“最紧迫切入”车辆（t 最小）
                if region in urgent_cutin:
                    t = _cutin_time(rel_x, rel_y, vel_y, heading_norm)
                    if t < urgent_cutin[region][0]:
                        urgent_cutin[region] = (t, i)

        # 选择代表车辆：左/右前方 Top-K，其余 Top-1
        representative_vehicle_indices = []
        _seen = set()

        for region, lst in region_lists.items():
            lst_sorted = sorted(lst, key=lambda x: x[0])
            k = FRONT_SIDE_TOPK if region in ("左前方", "右前方") else OTHER_TOPK
            for _, idx in lst_sorted[:k]:
                if idx not in _seen:
                    representative_vehicle_indices.append(idx)
                    _seen.add(idx)

        # 保险：强制加入“切入最紧迫（t 最小）”车辆
        for region in ("左前方", "右前方"):
            _, idx = urgent_cutin[region]
            if idx is not None and idx not in _seen:
                representative_vehicle_indices.append(idx)
                _seen.add(idx)


        # ---------- Step 3: 评分 (与 challenger_bridge.py 保持一致) ----------
        TRIGGER_TH = 0.5

        # [PATCH-CUTIN] Cut-in 风险系数：提高横向/后方切入风险的触发概率（可后续做敏感性分析）
        CUTIN_COEF = float(CUTIN_RISK_COEF)

        best_vehicle = None

        for i in representative_vehicle_indices:
            rel_x, rel_y = float(all_vehicles_states_local[i, 0]), float(all_vehicles_states_local[i, 1])
            vel_x, vel_y = float(all_vehicles_velocities_local[i, 0]), float(all_vehicles_velocities_local[i, 1])
            # [PATCH-HEAD-IDX] boxes=[x,y,z,dx,dy,dz,yaw]，yaw 在 idx=6
            heading = heading_from_box(all_vehicles_states_local[i])
            heading_norm = (heading + np.pi) % (2 * np.pi) - np.pi

            region = get_relative_semantic_region(rel_x, rel_y)
            if i == nearest_front_idx:
                # [PATCH-CUTIN-FRONTLAT] 打印/输出时：贴边切入优先显示为“左/右前方”
                if is_front_edge_cutin(rel_x, rel_y, vel_y):
                    region = "左前方" if rel_y > 0 else "右前方"
                else:
                    region = "正前方"
            elif region == "正前方":
                region = "左前方" if rel_y > 0 else "右前方"

            track_token = current_track_tokens[i] if i < len(current_track_tokens) else None
            target_acc_lon = 0.0
            if track_token in prev_velocities_map:
                v_prev_lon = float(prev_velocities_map[track_token][0])
                target_acc_lon = (vel_x - v_prev_lon) / 0.5

            # -----------------------
            # 车辆风险
            # -----------------------
            lon = {"risk": 0.0, "margin": float("inf"), "soft": False}
            if i == nearest_front_idx and rel_x > 0.0:
                lon_rss = self._risk_lon_rss(rel_x, float(ego_velocity_mps), vel_x)
                r_static = 0.0
                if vel_x <= float(self.FRONT_STATIC_SPEED_MPS) and rel_x > 0.0:
                    m_static = rel_x - float(self.FRONT_STATIC_DIST_M)
                    r_static = self._risk_from_margin(m_static, float(self.FRONT_STATIC_SCALE_M))
                r_brake = 0.0
                if target_acc_lon < -float(self.FRONT_BRAKE_ACC_MPS2) and rel_x > 0.0:
                    z = (abs(target_acc_lon) - float(self.FRONT_BRAKE_ACC_MPS2)) / max(1e-3, float(self.FRONT_BRAKE_SCALE))
                    r_brake = float(self._sigmoid(z)) * float(self._sigmoid((float(self.FRONT_STATIC_DIST_M) - rel_x) / 5.0))
                r_ttc = 0.0
                rel_speed = float(ego_velocity_mps) - vel_x
                if rel_speed > 0.5:
                    ttc = rel_x / max(1e-3, rel_speed)
                    m_ttc = ttc - float(self.FRONT_TTC_SOFT_S)
                    r_ttc = self._risk_from_margin(m_ttc, float(self.FRONT_TTC_SCALE_S))
                lon = {
                    "risk": float(max(float(lon_rss["risk"]), float(r_static), float(r_brake), float(r_ttc))),
                    "margin": float(lon_rss["margin"]),
                    "soft": bool((r_static >= TRIGGER_TH) or (r_brake >= TRIGGER_TH) or (r_ttc >= TRIGGER_TH)),
                }

            # -----------------------
            # [PATCH-CUTIN-FRONTLAT] 横向风险：
            #   A) 传统 cut-in：|rel_y|>=y0 计算 time-to-intrusion
            #   B) 贴边切入：|rel_y|<y0 但接近边界 + 向中心运动 -> 计算 time-to-centerline
            # -----------------------
            if abs(rel_y) >= float(self.LANE_INTRUDE_Y0) and rel_x > -10.0:
                lat = self._risk_lat_tti(rel_x, rel_y, vel_y, heading_norm)
            elif is_front_edge_cutin(rel_x, rel_y, vel_y):
                # 到中心线时间（避免 |rel_y|<y0 时 t_in=nan 导致风险=0）
                v_lat_eff = float(vel_y) * float(math.cos(float(heading_norm)))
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
                rear = self._risk_rear_merge(rel_x, rel_y, vel_x, vel_y, float(ego_velocity_mps), heading_norm)
            else:
                rear = {"risk": 0.0, "margin": float("inf")}

            # [PATCH-CUTIN] 横向/后方切入风险加权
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
                dom_margin = float(lon.get("margin", float("inf")))
                is_violation = (dom_margin < 0.0) or bool(lon.get("soft", False))
                if bool(lon.get("soft", False)):
                    dom_margin = min(float(dom_margin), -1e-3)
            elif dominant == "lat":
                dom_margin = float(lat.get("margin", float("inf")))
                # [PATCH-CUTIN] 允许“接近侵入”也触发（risk>=TRIGGER_TH）
                is_violation = (dom_margin < 0.0) or (risk_score >= TRIGGER_TH)
            else:  # rear
                dom_margin = float(rear.get("margin", float("inf")))
                # [PATCH-CUTIN] 允许“接近侵入”也触发（risk>=TRIGGER_TH）
                is_violation = (dom_margin < 0.0) or (risk_score >= TRIGGER_TH)

            cand = {
                "idx": i,
                "track_token": track_token,
                "region": region,
                "risk": risk_score,
                "dominant": dominant,
                "margin": dom_margin,
                "is_violation": bool(is_violation),
            }
            if best_vehicle is None or cand["risk"] > best_vehicle["risk"]:
                best_vehicle = cand

        # 触发：仅车辆
        if best_vehicle is not None and best_vehicle["risk"] >= TRIGGER_TH and best_vehicle["is_violation"]:
            relationship_elements.add("与邻车交互")
            relationship_elements.add(f"交互对象位于{best_vehicle['region']}")
            self.last_interaction = {
                "track_token": best_vehicle["track_token"],
                "region": best_vehicle["region"],
                "dominant": best_vehicle["dominant"],
                "risk": best_vehicle["risk"],
                "margin": best_vehicle["margin"],
                "intent": infer_interaction_intent(
                    best_vehicle["region"], best_vehicle["dominant"]
                ),
            }
            print(
                f"  [COPILOT TRIGGER] InteractionObj @ '{best_vehicle['region']}' idx={best_vehicle['idx']} | "
                f"Risk={best_vehicle['risk']:.2f}, Margin={best_vehicle['margin']:.2f}, Dominant={best_vehicle['dominant']}"
            )

        return relationship_elements

    def analyze(self, scene, key_frame_idx: int = 3) -> Set[str]:
        self.last_interaction = None
        if not (0 < key_frame_idx < len(scene.frames) - 1):
             key_frame_idx = min(3, len(scene.frames)-2) 
        
        frame_curr = scene.frames[key_frame_idx]
        frame_prev = scene.frames[key_frame_idx - 1]
        
        # 计算速度 (标量)
        dt = 0.5
        if hasattr(frame_curr, 'timestamp') and hasattr(frame_prev, 'timestamp'):
             dt = (frame_curr.timestamp - frame_prev.timestamp) * 1e-6
        if dt < 1e-3: dt = 0.1
        ego_velocity_vec = (frame_curr.ego_status.ego_pose[:2] - frame_prev.ego_status.ego_pose[:2]) / dt
        ego_velocity_mps = np.linalg.norm(ego_velocity_vec)

        # 提取 Local 数据
        all_vehicles_states_local = frame_curr.annotations.boxes
        all_vehicles_velocities_local = frame_curr.annotations.velocity_3d
        # [新增] 提取上一帧数据 (用于算加速度)
        # 注意：需要通过 track_token 匹配，不能直接假设 index 对应
        prev_velocities_map = {}
        for i, token in enumerate(frame_prev.annotations.track_tokens):
            prev_velocities_map[token] = frame_prev.annotations.velocity_3d[i]

        all_object_names = None
        if hasattr(frame_curr.annotations, 'names'):
            all_object_names = frame_curr.annotations.names

        key_elements = set()
        key_elements.add("城市路段")
        key_elements.add(self._get_ego_speed_state(ego_velocity_mps))
        # 传入 Local 数据
        key_elements.add(self._get_traffic_congestion_state(all_vehicles_states_local, all_vehicles_velocities_local[:, :2]))

        relationship_elements = self._get_vehicle_relationships(
            ego_velocity_mps, 
            all_vehicles_states_local, 
            all_vehicles_velocities_local,
            frame_curr.annotations.track_tokens, # [新增] 传入 ID 列表
            prev_velocities_map,                 # [新增] 传入上一帧速度字典
            all_object_names
        )
        key_elements.update(relationship_elements)
            
        print(f"Extracted key elements: {key_elements}")
        return key_elements
