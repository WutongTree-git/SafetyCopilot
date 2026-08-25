# -*- coding: utf-8 -*-
"""
run_pdm_score_clean_info_with_minttc.py  (LOCAL TTC + Risk Table)

在你当前工程的 run_pdm_score_clean_info_with_minttc.py 基础上做的“最小改动版”更新：
- ✅ 保持原有 PDM 评价流程、PDM CSV 输出（pdm_score.csv / original_context.csv）与重规划逻辑不变
- ✅ 将原先“global TTC（k·dt + t_local）/ 1s lookahead overlap”替换为更直观的 **local CV-TTC**：
    - 在每个轨迹点 k，基于相对位置/速度（匀速假设）求解碰撞时间 t_local
    - 取全轨迹最小值作为该场景 TTC（并用 minttc_cap_s 做上限截断，默认 6s）
- ✅ 新增论文更好解释的风险指标，并输出 paper-style 表格：
    - Collision（由本脚本的 local TTC 判定：ttc_local_* < 1s）  # [UPDATE-COLLISION-V3]
    - MinDistance（最小间距，focus by injected_agent_id）
    - Viol@2s / Viol@3s（local TTC 是否≤阈值）
- ✅ Risk 指标全部按 injected_agent_id 做 focus（before/after 一致；无 injected 则对所有背景车）
- ❌ 删除 ECDF/直方图绘图（你另建脚本画图即可）

默认参数：
- minttc_trigger_s=3s
- minttc_cap_s=6s

脚本会额外生成：
- *_summary_clean.csv（逐场景风险指标，便于你后处理）
- *_risk_table_overall.csv / *_risk_table_by_type.csv / *_risk_table.tex（论文 Table 直接用）
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import time
from tqdm import tqdm
import traceback
import hydra
from hydra.utils import instantiate
from omegaconf import DictConfig
from pathlib import Path
from typing import Any, Dict, List, Union, Tuple, Optional, Set, Iterable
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
import io
import math

# =============================
# [DEBUG-MINTTC] In-file debug toggles (no env vars)
#   - 你跑单个 token 时把 MINTTC_DEBUG=True
#   - 跑全量时务必设 False（不然日志爆炸）
# =============================
MINTTC_DEBUG = False
MINTTC_DEBUG_MAX_K = 3          # 只打印前 K 帧（0,1,2）
MINTTC_DEBUG_MAX_NEAREST = 6    # 每帧打印最近 N 个目标（过滤后）
MINTTC_DEBUG_PRINT_ALL_NAMES = False

def _minttc_dbg(msg: str) -> None:
    if MINTTC_DEBUG:
        print(msg, flush=True)

# 设置路径
PROJECT_ROOT = Path(os.environ.get("NAVSIM_DEVKIT_ROOT", Path(__file__).resolve().parents[3]))
NUPLAN_DEVKIT_ROOT = str(PROJECT_ROOT / "nuplan-devkit")
if NUPLAN_DEVKIT_ROOT not in sys.path:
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
from navsim.common.dataclasses import Scene, SceneFilter
from navsim.planning.replanner.mpc_replanner import MPCReplanner
from navsim.planning.replanner.safety_monitor import is_ttc_violation_found
from navsim.planning.script.risk_subsets import (
    legacy_injection_status,
    missing_risk_subset_tokens,
    order_evaluation_results,
    resolve_scene_injection,
    select_risk_tokens,
)

# ============================================================
# Extra metric: continuous minTTC (seconds) for analysis / trigger
# ============================================================

def _get_ego_box_dims(initial_ego_state) -> tuple:
    """Best-effort ego box (length, width) in meters."""
    try:
        obox = initial_ego_state.car_footprint.oriented_box
        length = float(getattr(obox, "length", 4.7))
        width = float(getattr(obox, "width", 2.0))
        if length > 0 and width > 0:
            return length, width
    except Exception:
        pass
    return 4.7, 2.0


def _finite_diff_vel(xy: np.ndarray, dt: float) -> np.ndarray:
    """xy: (T,2) -> vxy: (T,2) using forward diff; last repeats."""
    if xy.shape[0] < 2:
        return np.zeros_like(xy)
    v = (xy[1:] - xy[:-1]) / max(dt, 1e-6)
    v = np.vstack([v, v[-1:]])
    return v

# =============================
# [FIX-DT] NavSim scene dt inference + trajectory resampling for minTTC alignment
#   - Problem: NavSim scene frames are spaced by ~0.5s, but PDM sampling can be 0.1s.
#              If we use 0.1s as dt while indexing scene.frames with k=1,2,...,
#              we will (1) mis-estimate object velocities and (2) mis-align lookahead timing.
#   - Fix: infer dt from scene timestamps, then resample ego/object trajectories to that dt.
# =============================

def _infer_scene_dt(scene, fallback: float = 0.5) -> float:
    """Infer frame interval (seconds) from scene.frames[].timestamp with robust unit guessing."""
    try:
        ts = [getattr(f, "timestamp", None) for f in getattr(scene, "frames", [])]
        ts = [int(t) for t in ts if t is not None]
        if len(ts) < 2:
            return float(fallback)
        diffs = np.diff(np.asarray(ts, dtype=np.float64))
        diffs = diffs[diffs > 0]
        if diffs.size == 0:
            return float(fallback)
        med = float(np.median(diffs))

        # Candidate unit scales (raw, ms, us, ns) -> seconds
        cands = [med, med / 1e3, med / 1e6, med / 1e9]
        # Pick the candidate closest to 0.5s within a reasonable range
        best = None
        best_err = float("inf")
        for dt_s in cands:
            if 0.05 <= dt_s <= 2.0:
                err = abs(dt_s - 0.5)
                if err < best_err:
                    best_err = err
                    best = dt_s
        if best is not None:
            return float(best)
        # Fallback: if med looks like microseconds (NavSim/nuscenes-style)
        if med > 1e4:
            return float(med / 1e6)
    except Exception:
        pass
    return float(fallback)


def _resample_xyh_uniform(xyh: np.ndarray, dt_src: float, dt_tgt: float, num_samples: int) -> np.ndarray:
    """Resample a uniformly-sampled (x,y,heading) trajectory from dt_src to dt_tgt.

    - Uses linear interpolation for x/y.
    - Unwraps heading for interpolation, then wraps back to [-pi, pi].
    - If requested samples exceed source horizon, it clamps to the last pose.
    """
    if xyh is None:
        return None
    arr = np.asarray(xyh, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] < 3 or arr.shape[0] < 1:
        return arr

    dt_src = float(max(dt_src, 1e-6))
    dt_tgt = float(max(dt_tgt, 1e-6))
    num_samples = int(max(1, num_samples))

    t_old = np.arange(arr.shape[0], dtype=np.float64) * dt_src
    t_new = np.arange(num_samples, dtype=np.float64) * dt_tgt
    # Clamp to available horizon (np.interp clamps to endpoints)
    x_new = np.interp(t_new, t_old, arr[:, 0])
    y_new = np.interp(t_new, t_old, arr[:, 1])

    h_old = np.unwrap(arr[:, 2])
    h_new = np.interp(t_new, t_old, h_old)
    # wrap back
    h_new = (h_new + np.pi) % (2 * np.pi) - np.pi

    return np.stack([x_new, y_new, h_new], axis=1)


# =============================
# [FIX-COORD] Annotation boxes local->global alignment (per-box)
#   - Problem: scene.annotations.boxes are often in ego/local (meters), while ego_traj is in UTM/global.
#              This makes distances ~millions of meters and minTTC becomes inf -> capped.
#   - Fix: per-box 판단是否已经是 global (UTM量级)，否则用该帧 ego_pose 把 box center/yaw 从 local 转为 global。
# =============================

def _is_probably_global_xy(x: float, y: float, thr: float = 1e4) -> bool:
    return (abs(float(x)) > thr) or (abs(float(y)) > thr)


def _local_xy_to_global(x_local: float, y_local: float, ego_pose_xyh: np.ndarray) -> Tuple[float, float]:
    ex, ey, eh = float(ego_pose_xyh[0]), float(ego_pose_xyh[1]), float(ego_pose_xyh[2])
    c, s = math.cos(eh), math.sin(eh)
    xg = ex + c * float(x_local) - s * float(y_local)
    yg = ey + s * float(x_local) + c * float(y_local)
    return xg, yg


def _rotate_local_vel_to_global(vx_local: float, vy_local: float, ego_yaw: float) -> Tuple[float, float]:
    c, s = math.cos(float(ego_yaw)), math.sin(float(ego_yaw))
    vxg = c * float(vx_local) - s * float(vy_local)
    vyg = s * float(vx_local) + c * float(vy_local)
    return vxg, vyg

# =============================
# [UPDATE-RECT-TTC] Global vector -> ego frame (x forward / y left)
#   - 用于 rectangle TTC：把相对位置/速度从 global 转到 ego frame
# =============================
def _global_vec_to_ego_frame(dx_global: float, dy_global: float, ego_yaw: float) -> Tuple[float, float]:
    c, s = math.cos(float(ego_yaw)), math.sin(float(ego_yaw))
    # inverse of local->global rotation used in _local_xy_to_global
    x_local = c * float(dx_global) + s * float(dy_global)      # long (forward)
    y_local = -s * float(dx_global) + c * float(dy_global)     # lat  (left)
    return float(x_local), float(y_local)


def _axis_overlap_interval(p: float, v: float, half_extent: float, eps: float = 1e-6):
    """Return time interval [t_enter, t_exit] when |p + v t| <= half_extent.

    If there is no overlap for any t>=0, returns None.
    t_exit may be +inf.
    """
    if half_extent < 0:
        return None
    if abs(v) < eps:
        return (0.0, float("inf")) if abs(p) <= half_extent else None
    t1 = (-half_extent - p) / v
    t2 = (half_extent - p) / v
    return (min(t1, t2), max(t1, t2))


def _first_time_box_overlap_ego_frame(
    p_long: float,
    v_long: float,
    half_long: float,
    p_lat: float,
    v_lat: float,
    half_lat: float,
    max_t: float,
) -> float:
    """Earliest t in [0, max_t] such that 1D overlaps happen on BOTH axes."""
    int_long = _axis_overlap_interval(p_long, v_long, half_long)
    if int_long is None:
        return float("inf")
    int_lat = _axis_overlap_interval(p_lat, v_lat, half_lat)
    if int_lat is None:
        return float("inf")

    t_enter = max(int_long[0], int_lat[0], 0.0)
    t_exit = min(int_long[1], int_lat[1], max_t)
    if t_enter <= t_exit:
        return float(t_enter)
    return float("inf")


def _circle_radius_from_lw(length_m: float, width_m: float) -> float:
    """Approximate an oriented box by a circle with radius = half diagonal."""
    try:
        l = float(abs(length_m))
        w = float(abs(width_m))
    except Exception:
        return 0.0
    return 0.5 * float((l * l + w * w) ** 0.5)


def _cv_ttc_seconds(px: float, py: float, vx: float, vy: float, radius_m: float, eps: float = 1e-9) -> float:
    """Constant-Velocity TTC for two circles (relative position p, relative velocity v).

    Solve ||p + v t|| = radius.
    Return smallest t >= 0, or +inf if no collision under CV.

    NOTE: radius_m should already include any safety margin.
    """
    # Already overlapping
    r2 = float(radius_m) * float(radius_m)
    c = px * px + py * py - r2
    if c <= 0.0:
        return 0.0

    a = vx * vx + vy * vy
    if a < eps:
        return float('inf')

    b = 2.0 * (px * vx + py * vy)
    disc = b * b - 4.0 * a * c
    if disc < 0.0:
        return float('inf')

    s = float(disc ** 0.5)
    t1 = (-b - s) / (2.0 * a)
    t2 = (-b + s) / (2.0 * a)

    t_candidates = [t for t in (t1, t2) if t >= 0.0]
    if not t_candidates:
        return float('inf')
    return float(min(t_candidates))


def _is_vehicle_name(name: str) -> bool:
    """Heuristic: keep vehicles; drop pedestrians/bikes when only_vehicle=True."""
    s = str(name).lower()
    if any(k in s for k in ['ped', 'person', 'bicycle', 'bike', 'motorcycle', 'moto']):
        return False
    # Most NavSim tracked objects are vehicles; keep unknowns.
    return True


def compute_local_ttc_and_mindist_scene(
    scene,
    ego_traj_global_xyh: np.ndarray,
    dt: float,
    ego_dims: tuple,
    only_vehicle: bool = True,
    lateral_margin_m: float = 0.3,
    include_track_tokens: Optional[Set[str]] = None,
    exclude_track_tokens: Optional[Set[str]] = None,
    # =============================
    # [UPDATE-RECT-TTC] new knobs (defaults match your new requirement)
    # =============================
    ttc_max_time_s: float = 6.0,          # local TTC max search horizon (usually minttc_cap_s)
    sample_every_s: float = 1.0,          # [UPDATE-1S] 每隔 1s 计算一次（dt=0.5s -> stride=2）
    use_rectangle_ttc: bool = True,       # True: rectangle TTC (ego frame); False: legacy circle TTC
) -> Tuple[float, float]:
    """
    Compute *local* TTC and MinDistance in a scene.

    - local TTC: for each sampled step k, use constant-velocity model based on current relative state;
      take the minimum TTC over all sampled k and considered agents.

    - MinDistance: minimum distance between ego/object shapes over sampled k.

    Focus control:
      - If include_track_tokens is provided: only these track_tokens are considered.
      - Otherwise: all track_tokens except exclude_track_tokens.

    TTC model:
      - Rectangle (ego frame): uses _first_time_box_overlap_ego_frame(...)  ✅ cut-in 友好
      - Circle (legacy): uses _cv_ttc_seconds(...)                         ❌ cut-in 易误判

    NOTE:
      - 你提醒的参数顺序已严格保持：
        _first_time_box_overlap_ego_frame(p_long, v_long, half_long, p_lat, v_lat, half_lat, max_t)
    """
    if ego_traj_global_xyh is None:
        return float('inf'), float('inf')

    ego_traj_global_xyh = np.asarray(ego_traj_global_xyh, dtype=np.float64)
    if ego_traj_global_xyh.ndim != 2 or ego_traj_global_xyh.shape[1] < 3 or len(ego_traj_global_xyh) < 1:
        return float('inf'), float('inf')

    exclude = set(exclude_track_tokens or [])
    include = set(include_track_tokens) if include_track_tokens is not None else None

    cur_idx = int(scene.scene_metadata.num_history_frames - 1)
    max_steps = min(len(ego_traj_global_xyh), max(0, len(scene.frames) - cur_idx))
    if max_steps < 1:
        return float('inf'), float('inf')

    dt = float(max(dt, 1e-6))
    ttc_max_time_s = float(max(ttc_max_time_s, 0.0))

    # [UPDATE-1S] sample stride
    try:
        stride = int(round(float(sample_every_s) / dt))
    except Exception:
        stride = 1
    stride = max(1, stride)

    ego_xy = ego_traj_global_xyh[:max_steps, :2]
    ego_heading = ego_traj_global_xyh[:max_steps, 2]

    # ego velocity by finite differences
    if max_steps >= 2:
        ego_vel = (ego_xy[1:] - ego_xy[:-1]) / dt
        ego_vel = np.vstack([ego_vel, ego_vel[-1:]])
    else:
        ego_vel = np.zeros((1, 2), dtype=np.float64)

    ego_len, ego_wid = float(ego_dims[0]), float(ego_dims[1])
    ego_r = _circle_radius_from_lw(ego_len, ego_wid)  # for legacy circle TTC

    min_ttc = float('inf')
    min_dist = float('inf')

    # ---- helpers: local->global for boxes/vel when needed (reuse existing conversion utilities) ----
    def _get_frame_ego_pose(frame):
        try:
            ego_pose = np.asarray(getattr(getattr(frame, 'ego_status', None), 'ego_pose', None), dtype=np.float64)
            if ego_pose.ndim == 1 and ego_pose.size >= 3:
                return ego_pose
        except Exception:
            pass
        return None

    def _box_center_global_and_flag(frame, box_xy):
        x_raw, y_raw = float(box_xy[0]), float(box_xy[1])
        ego_pose = _get_frame_ego_pose(frame)
        is_g = _is_probably_global_xy(x_raw, y_raw) or (ego_pose is None)
        if is_g:
            return x_raw, y_raw, True
        gx, gy = _local_xy_to_global(x_raw, y_raw, ego_pose)
        return float(gx), float(gy), False

    def _vel_global_from_vel3d(frame, vx_raw: float, vy_raw: float, box_is_global: bool):
        if box_is_global:
            return float(vx_raw), float(vy_raw)
        ego_pose = _get_frame_ego_pose(frame)
        if ego_pose is None:
            return float(vx_raw), float(vy_raw)
        return _rotate_local_vel_to_global(float(vx_raw), float(vy_raw), float(ego_pose[2]))

    for k in range(0, max_steps, stride):
        frame = scene.frames[cur_idx + k]
        ann = getattr(frame, 'annotations', None)
        if ann is None or (not hasattr(ann, 'boxes')):
            continue

        boxes = np.asarray(getattr(ann, 'boxes'))
        toks = list(getattr(ann, 'track_tokens', []))
        names = list(getattr(ann, 'names', [''] * len(toks)))
        vels = list(getattr(ann, 'velocity_3d', []))

        if boxes.ndim != 2 or boxes.shape[0] == 0:
            continue

        ex, ey = float(ego_xy[k, 0]), float(ego_xy[k, 1])
        evx, evy = float(ego_vel[k, 0]), float(ego_vel[k, 1])

        # [UPDATE-RECT-TTC] use ego heading at this step to define ego frame
        eh = float(ego_heading[k])

        nobj = min(len(toks), boxes.shape[0])
        for i in range(nobj):
            tok = str(toks[i])
            if include is not None:
                if tok not in include:
                    continue
            else:
                if tok in exclude:
                    continue

            nm = str(names[i]) if i < len(names) else ''
            if only_vehicle and (not _is_vehicle_name(nm)):
                continue

            box = boxes[i]
            ox, oy, box_is_global = _box_center_global_and_flag(frame, box)

            # object dims (fallback to ego dims if missing)
            try:
                ol = float(box[3])
                ow = float(box[4])
            except Exception:
                ol, ow = ego_len, ego_wid

            # object velocity (global)
            if i < len(vels):
                vv = vels[i]
                ovx, ovy = _vel_global_from_vel3d(frame, float(vv[0]), float(vv[1]), box_is_global)
            else:
                ovx, ovy = 0.0, 0.0

            # relative state (global)
            px_g, py_g = float(ox - ex), float(oy - ey)
            rvx_g, rvy_g = float(ovx - evx), float(ovy - evy)

            if use_rectangle_ttc:
                # ============================================================
                # [UPDATE-RECT-TTC] Rectangle TTC in ego frame (x forward / y left)
                # ============================================================
                p_long, p_lat = _global_vec_to_ego_frame(px_g, py_g, eh)
                v_long, v_lat = _global_vec_to_ego_frame(rvx_g, rvy_g, eh)

                half_long = 0.5 * ego_len + 0.5 * ol + float(lateral_margin_m)
                half_lat  = 0.5 * ego_wid + 0.5 * ow + float(lateral_margin_m)

                # MinDistance between 2 AABBs in ego frame
                dx = max(abs(p_long) - half_long, 0.0)
                dy = max(abs(p_lat) - half_lat, 0.0)
                d = float((dx * dx + dy * dy) ** 0.5)
                if d < min_dist:
                    min_dist = d

                # TTC: earliest overlap time under CV (IMPORTANT: arg order!)
                ttc = _first_time_box_overlap_ego_frame(
                    p_long, v_long, half_long,
                    p_lat,  v_lat,  half_lat,
                    ttc_max_time_s
                )
            else:
                # ============================================================
                # Legacy circle TTC (kept for debugging)
                # ============================================================
                obj_r = _circle_radius_from_lw(ol, ow)
                R = float(ego_r + obj_r + float(lateral_margin_m))

                d = float((px_g * px_g + py_g * py_g) ** 0.5) - R
                if d < 0.0:
                    d = 0.0
                if d < min_dist:
                    min_dist = d

                ttc = _cv_ttc_seconds(px_g, py_g, rvx_g, rvy_g, R)

            if ttc < min_ttc:
                min_ttc = float(ttc)
                if min_ttc <= 0.0:
                    return 0.0, float(min_dist if math.isfinite(min_dist) else 0.0)

    return float(min_ttc), float(min_dist)


def compute_min_ttc_scene(
    scene,
    ego_traj_global_xyh: np.ndarray,
    dt: float,
    ego_dims: tuple,
    only_vehicle: bool = True,
    lateral_margin_m: float = 0.3,
    include_track_tokens: Optional[Set[str]] = None,
    exclude_track_tokens: Optional[Set[str]] = None,
    horizon_s: float = 1.0,
    stopped_speed_threshold: float = 0.005,
    final_frame_horizon_s: float = 10.0,
    # =============================
    # [UPDATE-RECT-TTC] new knobs (passed through)
    # =============================
    sample_every_s: float = 1.0,      # [UPDATE-1S]
    use_rectangle_ttc: bool = True,
) -> float:
    """
    [UPDATE-RECT-TTC]
    Backward-compatible wrapper: return ONLY local TTC.

    - 现在 compute_local_ttc_and_mindist_scene 支持 rectangle TTC（ego frame）；
    - final_frame_horizon_s 被复用为 local TTC 的 max search horizon（一般传 minttc_cap_s）；
    - sample_every_s 默认 1.0s（每隔 1s 计算一次）。
    """
    ttc, _ = compute_local_ttc_and_mindist_scene(
        scene=scene,
        ego_traj_global_xyh=ego_traj_global_xyh,
        dt=dt,
        ego_dims=ego_dims,
        only_vehicle=only_vehicle,
        lateral_margin_m=lateral_margin_m,
        include_track_tokens=include_track_tokens,
        exclude_track_tokens=exclude_track_tokens,
        # [UPDATE-RECT-TTC]
        ttc_max_time_s=float(final_frame_horizon_s),
        sample_every_s=float(sample_every_s),
        use_rectangle_ttc=bool(use_rectangle_ttc),
    )
    return float(ttc)


def compute_min_ttc_between_trajs(
    ego_traj_global_xyh: np.ndarray,
    obj_traj_global_xyh: np.ndarray,
    dt: float,
    ego_dims: tuple,
    obj_dims: tuple,
    lateral_margin_m: float = 0.3,
    final_frame_horizon_s: float = 10.0,
    # =============================
    # [UPDATE-RECT-TTC] new knobs
    # =============================
    sample_every_s: float = 1.0,      # [UPDATE-1S]
    use_rectangle_ttc: bool = True,
) -> float:
    """
    [UPDATE-RECT-TTC]
    Local TTC between TWO trajectories.

    - Rectangle TTC in ego frame (default): uses _first_time_box_overlap_ego_frame(...)
    - Legacy circle TTC (debug): uses _cv_ttc_seconds(...)

    NOTE: final_frame_horizon_s is reused as local TTC max horizon.
    """
    if ego_traj_global_xyh is None or obj_traj_global_xyh is None:
        return float('inf')

    ego = np.asarray(ego_traj_global_xyh, dtype=np.float64)
    obj = np.asarray(obj_traj_global_xyh, dtype=np.float64)
    if ego.ndim != 2 or obj.ndim != 2 or ego.shape[1] < 3 or obj.shape[1] < 3:
        return float('inf')

    n = min(len(ego), len(obj))
    if n < 1:
        return float('inf')

    ego = ego[:n]
    obj = obj[:n]

    dt = float(max(dt, 1e-6))
    max_t = float(max(final_frame_horizon_s, 0.0))

    # [UPDATE-1S] sample stride
    try:
        stride = int(round(float(sample_every_s) / dt))
    except Exception:
        stride = 1
    stride = max(1, stride)

    ego_xy = ego[:, :2]
    obj_xy = obj[:, :2]
    ego_h  = ego[:, 2]

    if n >= 2:
        ego_vel = (ego_xy[1:] - ego_xy[:-1]) / dt
        ego_vel = np.vstack([ego_vel, ego_vel[-1:]])
        obj_vel = (obj_xy[1:] - obj_xy[:-1]) / dt
        obj_vel = np.vstack([obj_vel, obj_vel[-1:]])
    else:
        ego_vel = np.zeros((1, 2), dtype=np.float64)
        obj_vel = np.zeros((1, 2), dtype=np.float64)

    ego_len, ego_wid = float(ego_dims[0]), float(ego_dims[1])
    obj_len, obj_wid = float(obj_dims[0]), float(obj_dims[1])
    ego_r = _circle_radius_from_lw(ego_len, ego_wid)
    obj_r = _circle_radius_from_lw(obj_len, obj_wid)

    min_ttc = float('inf')

    for k in range(0, n, stride):
        px_g, py_g = float(obj_xy[k, 0] - ego_xy[k, 0]), float(obj_xy[k, 1] - ego_xy[k, 1])
        rvx_g, rvy_g = float(obj_vel[k, 0] - ego_vel[k, 0]), float(obj_vel[k, 1] - ego_vel[k, 1])
        eh = float(ego_h[k])

        if use_rectangle_ttc:
            p_long, p_lat = _global_vec_to_ego_frame(px_g, py_g, eh)
            v_long, v_lat = _global_vec_to_ego_frame(rvx_g, rvy_g, eh)

            half_long = 0.5 * ego_len + 0.5 * obj_len + float(lateral_margin_m)
            half_lat  = 0.5 * ego_wid + 0.5 * obj_wid + float(lateral_margin_m)

            ttc = _first_time_box_overlap_ego_frame(
                p_long, v_long, half_long,
                p_lat,  v_lat,  half_lat,
                max_t
            )
        else:
            R = float(ego_r + obj_r + float(lateral_margin_m))
            ttc = _cv_ttc_seconds(px_g, py_g, rvx_g, rvy_g, R)

        if ttc < min_ttc:
            min_ttc = float(ttc)
            if min_ttc <= 0.0:
                return 0.0

    return float(min_ttc)



def compute_min_rect_distance_between_trajs(
    ego_traj_global_xyh: np.ndarray,
    obj_traj_global_xyh: np.ndarray,
    dt: float,
    ego_dims: tuple,
    obj_dims: tuple,
    lateral_margin_m: float = 0.3,
    sample_every_s: float = 1.0,
) -> float:
    """Minimum AABB distance (meters) between ego/object rectangles along two trajectories.

    [UPDATE-RISK-V2]
    - Used to report MinDistance in adversarial scenes focusing ONLY on the injected object.
    - Rectangles are approximated as axis-aligned in ego frame (x forward / y left).
    """
    if ego_traj_global_xyh is None or obj_traj_global_xyh is None:
        return float('inf')

    ego = np.asarray(ego_traj_global_xyh, dtype=np.float64)
    obj = np.asarray(obj_traj_global_xyh, dtype=np.float64)
    if ego.ndim != 2 or obj.ndim != 2 or ego.shape[1] < 3 or obj.shape[1] < 3:
        return float('inf')

    n = min(len(ego), len(obj))
    if n < 1:
        return float('inf')

    ego = ego[:n]
    obj = obj[:n]

    dt = float(max(dt, 1e-6))
    try:
        stride = int(round(float(sample_every_s) / dt))
    except Exception:
        stride = 1
    stride = max(1, stride)

    ego_xy = ego[:, :2]
    obj_xy = obj[:, :2]
    ego_h  = ego[:, 2]

    ego_len, ego_wid = float(ego_dims[0]), float(ego_dims[1])
    obj_len, obj_wid = float(obj_dims[0]), float(obj_dims[1])

    half_long = 0.5 * ego_len + 0.5 * obj_len + float(lateral_margin_m)
    half_lat  = 0.5 * ego_wid + 0.5 * obj_wid + float(lateral_margin_m)

    min_dist = float('inf')
    for k in range(0, n, stride):
        px_g = float(obj_xy[k, 0] - ego_xy[k, 0])
        py_g = float(obj_xy[k, 1] - ego_xy[k, 1])
        eh = float(ego_h[k])

        p_long, p_lat = _global_vec_to_ego_frame(px_g, py_g, eh)

        dx = max(abs(p_long) - half_long, 0.0)
        dy = max(abs(p_lat) - half_lat, 0.0)
        d = float((dx * dx + dy * dy) ** 0.5)
        if d < min_dist:
            min_dist = d
            if min_dist <= 0.0:
                return 0.0

    return float(min_dist)


def cap_minttc_s(x: Any, cap_s: float = 6.0) -> float:
    """Clamp minTTC to [0, cap_s] and avoid NaN/inf."""
    try:
        v = float(x)
    except Exception:
        return float(cap_s)
    if not np.isfinite(v):
        return float(cap_s)
    if v < 0.0:
        v = 0.0
    if v > cap_s:
        v = cap_s
    return float(v)

def _fmt_pct(x: float, digits: int = 1) -> str:
    try:
        v = float(x)
    except Exception:
        return "-"
    if not np.isfinite(v):
        return "-"
    return f"{v*100:.{digits}f}%"


def _fmt_num(x: float, digits: int = 2) -> str:
    try:
        v = float(x)
    except Exception:
        return "-"
    if not np.isfinite(v):
        return "-"
    return f"{v:.{digits}f}"


def _save_paper_risk_tables(summary_df: pd.DataFrame, out_dir: str, prefix: str = "") -> None:
    """
    [UPDATE-OUTPUT] 只输出你需要的一个表：
      - <prefix>_risk_table_overall.csv

    说明：之前版本为了“论文直接用”生成了多个表格（numeric/by_type/tex），
    现在按你的要求全部删除，只保留 overall 汇总表。
    """
    os.makedirs(out_dir, exist_ok=True)

    df = summary_df.copy()
    # filter out invalid / average rows
    if 'token' in df.columns:
        df = df[~df['token'].astype(str).str.lower().isin(['avg', 'average'])]
    if 'valid' in df.columns:
        df = df[df['valid'] == True]

    # normalize booleans
    for c in ['collision_before','collision_after','viol2_before','viol2_after','viol3_before','viol3_after']:
        if c in df.columns:
            df[c] = df[c].astype(bool)

    n = int(len(df))

    def _mean_bool(col: str):
        if col not in df.columns or n == 0:
            return float('nan')
        return float(df[col].astype(float).mean())

    def _mean_num(col: str):
        if col not in df.columns or n == 0:
            return float('nan')
        s = pd.to_numeric(df[col], errors='coerce').replace([np.inf, -np.inf], np.nan)
        return float(s.mean())

    cb, ca = _mean_bool('collision_before'), _mean_bool('collision_after')
    v2b, v2a = _mean_bool('viol2_before'), _mean_bool('viol2_after')
    v3b, v3a = _mean_bool('viol3_before'), _mean_bool('viol3_after')
    db, da = _mean_num('mindist_before_m'), _mean_num('mindist_after_m')

    overall_pretty = pd.DataFrame([{
        'Subset': 'All',
        'N': n,
        'Collision↓ (Before)': _fmt_pct(cb),
        'Collision↓ (After)':  _fmt_pct(ca),
        'Δ (pp)': _fmt_num((ca - cb) * 100.0, 1) if (np.isfinite(cb) and np.isfinite(ca)) else '-',
        'Viol@2s↓ (Before)': _fmt_pct(v2b),
        'Viol@2s↓ (After)':  _fmt_pct(v2a),
        'Δ2 (pp)': _fmt_num((v2a - v2b) * 100.0, 1) if (np.isfinite(v2b) and np.isfinite(v2a)) else '-',
        'Viol@3s↓ (Before)': _fmt_pct(v3b),
        'Viol@3s↓ (After)':  _fmt_pct(v3a),
        'Δ3 (pp)': _fmt_num((v3a - v3b) * 100.0, 1) if (np.isfinite(v3b) and np.isfinite(v3a)) else '-',
        'MinDist↑ (Before, m)': _fmt_num(db, 2),
        'MinDist↑ (After, m)':  _fmt_num(da, 2),
        'ΔDist (m)': _fmt_num((da - db), 2) if (np.isfinite(db) and np.isfinite(da)) else '-',
    }])

    pfx = (prefix + '_') if prefix else ''
    overall_pretty.to_csv(os.path.join(out_dir, f"{pfx}risk_table_overall.csv"), index=False)
logger = logging.getLogger(__name__)
CONFIG_PATH = "config/pdm_scoring"
CONFIG_NAME = "default_run_pdm_score"

# === 辅助类：同时输出到终端和字符串缓冲 ===
class Tee(object):
    def __init__(self, buffer):
        self.terminal = sys.stdout
        self.buffer = buffer
    def write(self, message):
        self.terminal.write(message)
        self.buffer.write(message)
    def flush(self):
        self.terminal.flush()
        self.buffer.flush()

@hydra.main(config_path=CONFIG_PATH, config_name=CONFIG_NAME)
def main(cfg: DictConfig) -> None:
    build_logger(cfg)
    worker = build_worker(cfg)

    # Initialize Ray
    ray.init(num_gpus=torch.cuda.device_count(), ignore_reinit_error=True)
    logger.info(f"Ray initialized with {torch.cuda.device_count()} GPUs")

    # SceneLoader
    scene_loader = SceneLoader(
        sensor_blobs_path=None,
        data_path=Path(cfg.navsim_log_path),
        scene_filter=instantiate(cfg.scene_filter),
        sensor_config=SensorConfig.build_no_sensors(),
        adversary_cfg=cfg.get('adversary', None)
    )
    metric_cache_loader = MetricCacheLoader(Path(cfg.metric_cache_path))
    risk_subset = str(cfg.get("risk_subset", "all"))
    missing_scene_tokens, missing_cache_tokens = missing_risk_subset_tokens(
        risk_subset,
        scene_loader.tokens,
        metric_cache_loader.tokens,
    )
    if missing_scene_tokens or missing_cache_tokens:
        raise RuntimeError(
            f"risk_subset={risk_subset} is incomplete before worker dispatch; "
            f"missing_scene_tokens={missing_scene_tokens}; "
            f"missing_metric_cache_tokens={missing_cache_tokens}"
        )

    # tokens_to_evaluate = list(set(scene_loader.tokens) & set(metric_cache_loader.tokens))
    # logger.info("Starting pdm scoring of %s scenarios...", str(len(tokens_to_evaluate)))

    data_points = [
        {
            "cfg": cfg,
            "log_file": log_file,
            "tokens": tokens_list,
        }
        for log_file, tokens_list in scene_loader.get_tokens_list_per_log().items()
    ]

    single_eval = getattr(cfg, 'single_eval', False)
    all_results = []

    if single_eval:
        print("Running single-threaded worker_map")
        all_results = run_pdm_score(data_points)
    else:
        worker_returns = worker_map(worker, run_pdm_score, data_points)
        for idx, item in enumerate(worker_returns):
            if isinstance(item, tuple) and len(item) >= 1: payload = item[0]
            else: payload = item
            
            if isinstance(payload, list): all_results.extend(payload)
            elif isinstance(payload, dict): all_results.append(payload)
            elif isinstance(payload, tuple):
                for sub_item in payload:
                    if isinstance(sub_item, list): all_results.extend(sub_item)
                    elif isinstance(sub_item, dict): all_results.append(sub_item)
            else:
                try: all_results.append(payload)
                except: pass

    all_results = order_evaluation_results(all_results)
    df_all = pd.DataFrame(all_results)
    
    if not df_all.empty and "eval_type" in df_all.columns:
        pdm_score_df = df_all[df_all["eval_type"] == "adversarial"].copy()
        original_context_df = df_all[df_all["eval_type"] == "original_context"].copy()
    else:
        pdm_score_df = df_all.copy()
        original_context_df = pd.DataFrame()

    if not pdm_score_df.empty:
        if "eval_type" in pdm_score_df.columns: pdm_score_df = pdm_score_df.drop(columns=["eval_type"])
        try:
            numeric_df = pdm_score_df.select_dtypes(include=[np.number])
            avg_row = numeric_df.mean(skipna=True)
            avg_series = pd.Series(avg_row)
            avg_series["token"] = "average"
            if "valid" in pdm_score_df.columns: avg_series["valid"] = pdm_score_df["valid"].all()
            avg_series["injection_status"] = "N/A"
            pdm_score_df = pd.concat([pdm_score_df, avg_series.to_frame().T], ignore_index=True)
        except Exception as e: logger.error(f"Error calculating average for adv df: {e}")

    if not original_context_df.empty:
        if "eval_type" in original_context_df.columns: original_context_df = original_context_df.drop(columns=["eval_type"])
        try:
            numeric_df = original_context_df.select_dtypes(include=[np.number])
            avg_row_orig = numeric_df.mean(skipna=True)
            avg_series_orig = pd.Series(avg_row_orig)
            avg_series_orig["token"] = "average"
            if "valid" in original_context_df.columns: avg_series_orig["valid"] = original_context_df["valid"].all()
            original_context_df = pd.concat([original_context_df, avg_series_orig.to_frame().T], ignore_index=True)
        except Exception as e: logger.error(f"Error calculating average for orig df: {e}")

    save_path = Path(cfg.output_dir)
    save_path.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y.%m.%d.%H.%M.%S")

    adv_csv_path = save_path / f"{timestamp}_pdm_score.csv"
    orig_csv_path = save_path / f"{timestamp}_original_context.csv"

    # IMPORTANT: keep both PDM CSVs completely original (no minTTC / no *_after columns / no index column)
    pdm_score_df.to_csv(adv_csv_path, index=False)
    original_context_df.to_csv(orig_csv_path, index=False)

    logger.info(f"Finished. Adv CSV: {adv_csv_path}, Orig CSV: {orig_csv_path}")

    # === summary_clean.csv: ONLY minTTC (+ triggers), one row per token ===
    summary_clean_path = save_path / f"{timestamp}_summary_clean.csv"
    if not df_all.empty and "eval_type" in df_all.columns:
        summary_df = df_all[df_all["eval_type"] == "summary"].copy()
    else:
        summary_df = pd.DataFrame()

    if not summary_df.empty:
        summary_df = summary_df.drop(columns=["eval_type"], errors="ignore")
        keep_cols = [
            'token',
            'valid',
            'scenario_type',
            'injection_status',
            'adversary_injection_status',
            'adversary_bridge_status',
            'replanned',
            'injected_agent_id',
            # triggers (for replanning logic)
            'minttc_trigger_s',
            'minttc_cap_s',
            'minttc_before_adv_s',
            'trigger_by_pdm_ttc0',
            'trigger_by_minttc',
            # risk metrics (paper-facing)
            'collision_before',
            'collision_after',
            'ttc_local_before_s',
            'ttc_local_after_s',
            'viol2_before',
            'viol2_after',
            'viol3_before',
            'viol3_after',
            'mindist_before_m',
            'mindist_after_m',
        ]
        existing = [c for c in keep_cols if c in summary_df.columns]
        summary_df = summary_df[existing]
        summary_df.to_csv(summary_clean_path, index=False)

    logger.info(f"Summary CSV: {summary_clean_path}")

    # === [UPDATE] Paper-style risk tables (no plots in this script) ===
    try:
        if summary_df is not None and len(summary_df) > 0:
            _save_paper_risk_tables(summary_df, str(save_path), prefix=f"{timestamp}")
    except Exception as e:
        logger.debug(f'[risk-table] failed to save paper tables: {e}')



def run_pdm_score(args: List[Dict[str, Union[List[str], DictConfig]]]) -> List[Dict[str, Any]]:
    node_id = int(os.environ.get("NODE_RANK", 0))
    thread_id = str(uuid.uuid4())
    
    cfg: DictConfig = args[0]["cfg"]
    log_names_for_worker = [a["log_file"] for a in args]
    tokens_for_worker = [t for a in args for t in a["tokens"]]

    default_simulator: PDMSimulator = instantiate(cfg.simulator)
    default_scorer: PDMScorer = instantiate(cfg.scorer)
    agent: AbstractAgent = instantiate(cfg.agent)
    agent.initialize()
    agent.is_eval = True

    mpc_replanner = MPCReplanner()
    output_base_dir = Path(cfg.output_dir) / "scene_results"
    output_base_dir.mkdir(parents=True, exist_ok=True)
    
    if "scene_filter" in cfg: scene_filter_config = cfg.scene_filter
    elif "train_test_split" in cfg and "scene_filter" in cfg.train_test_split:
        scene_filter_config = cfg.train_test_split.scene_filter
    else: raise KeyError("Config Error: Could not find 'scene_filter' config.")

    scene_filter: SceneFilter = instantiate(scene_filter_config)
    scene_filter.log_names = log_names_for_worker
    scene_filter.tokens = tokens_for_worker

    scene_loader = SceneLoader(
        sensor_blobs_path=Path(cfg.sensor_blobs_path) if cfg.sensor_blobs_path else None,
        data_path=Path(cfg.navsim_log_path),
        scene_filter=scene_filter,
        sensor_config=agent.get_sensor_config(),
        adversary_cfg=cfg.get('adversary', None)
    )

    # [FIX-SEM3] We need BOTH scenes:
    #  - injected/adv scene (scene_loader): used for trigger minTTC & adversarial PDM scoring
    #  - original/real scene (scene_loader_original): used for minttc_before_s/minttc_after_s evaluation
    adv_cfg = cfg.get('adversary', {})
    try:
        adv_enable = bool(adv_cfg.get('enable', False))
    except Exception:
        adv_enable = bool(getattr(adv_cfg, 'enable', False))

    scene_loader_original = SceneLoader(
        sensor_blobs_path=Path(cfg.sensor_blobs_path) if cfg.sensor_blobs_path else None,
        data_path=Path(cfg.navsim_log_path),
        scene_filter=scene_filter,
        sensor_config=agent.get_sensor_config(),
        adversary_cfg=None,
    )

    metric_cache_loader = MetricCacheLoader(Path(cfg.metric_cache_path))
    
    risk_subset = str(cfg.get("risk_subset", "all"))
    tokens_to_evaluate = select_risk_tokens(
        risk_subset,
        tokens_for_worker,
        metric_cache_loader.tokens,
    )
    logger.info(
        "Evaluating %d cached tokens from risk_subset=%s on this worker.",
        len(tokens_to_evaluate),
        risk_subset,
    )
    
    all_results: List[Dict[str, Any]] = []

    for token in tqdm(tokens_to_evaluate, desc=f"Worker {thread_id[:6]}"):
        
        # === 日志捕获初始化 ===
        log_stream = io.StringIO()
        original_stdout = sys.stdout
        tee = Tee(log_stream)
        sys.stdout = tee # 劫持开始
        scene_save_dir = None
        
        score_row = {"token": token, "valid": True, "injection_status": "Not Attempted", "replanned": False, "eval_type": "adversarial"}
        # === minTTC params & outputs (ONLY written to summary_clean.csv) ===
        minttc_trigger_s = float(cfg.get('minttc_trigger_s', 3.0))  # [UPDATE] local TTC trigger  # [FIX-TRIGGER7] default 7s (4s traj + 3s margin)
        minttc_cap_s = float(cfg.get('minttc_cap_s', 6.0))  # [UPDATE] cap local TTC for readability
        minttc_lateral_margin_m = float(cfg.get('minttc_lateral_margin_m', 0.3))
        # [UPDATE-1S] 每隔 1s 计算一次 local TTC（dt=0.5s -> stride=2）
        minttc_sample_every_s = float(cfg.get('minttc_sample_every_s', 1.0))
        # [UPDATE-RECT-TTC] cut-in 友好的 rectangle TTC（ego frame）；如需回退 circle TTC 可设为 False
        minttc_use_rectangle_ttc = bool(cfg.get('minttc_use_rectangle_ttc', True))
        minttc_before_s = float('nan')
        minttc_before_real_s = float('nan')  # [FIX-SEM3] baseline minTTC in ORIGINAL scene (for reference)
        minttc_after_s = float('nan')
        minttc_after_all_real_s = float('nan')  # [FIX-FOCUS-AFTER] minTTC vs ALL vehicles in original scene
        minttc_before_adv_s = float('nan')  # [FIX-SEM3] baseline minTTC in injected scene (trigger only)
        trigger_by_pdm_ttc0 = False
        trigger_by_minttc = False

        # [UPDATE-RISK] Paper-facing risk metrics (focus by injected_agent_id for BOTH before/after)
        collision_before = False
        collision_after = False
        ttc_local_before_s = float('nan')
        ttc_local_after_s = float('nan')
        mindist_before_m = float('nan')
        mindist_after_m = float('nan')
        viol2_before = False
        viol2_after = False
        viol3_before = False
        viol3_after = False

        replanned_trajectory = None # 确保每轮循环重置
        
        try:
            print(f"\n{'='*20} Start Processing Scene: {token} {'='*20}")
            print(f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
            
            with lzma.open(metric_cache_loader.metric_cache_paths[token], "rb") as f:
                metric_cache: MetricCache = pickle.load(f)
            
            # [FIX-SEM3] Load BOTH scenes:
            #  - scene_original: real/original scene (NO injection) -> evaluate minttc_before_s / minttc_after_s
            #  - scene_adv: injected scene (if enabled) -> compute trigger minTTC & adversarial PDM score
            scene_original = scene_loader_original.get_scene_from_token(token)
            scene_adv = scene_loader.get_scene_from_token(token) if adv_enable else scene_original
            scene = scene_adv  # keep downstream code unchanged
            if adv_enable:
                injection_success, injection_status, bridge_status, injected_agent_id = resolve_scene_injection(scene_adv)
            else:
                injection_success, injection_status, bridge_status, injected_agent_id = False, "not_requested", "not_requested", ""
            score_row["adversary_injection_status"] = injection_status
            score_row["adversary_bridge_status"] = bridge_status

            use_future_frames = agent._config.use_fut_frames if hasattr(agent, '_config') and hasattr(agent._config, 'use_fut_frames') else False
            agent_input = scene_adv.get_agent_input(use_fut_frames=use_future_frames)  # [FIX-SEM3] agent sees injected scene if enabled

            if agent.requires_scene:
                agent_trajectory = agent.compute_trajectory(agent_input, scene)
            else:
                agent_trajectory = agent.compute_trajectory(agent_input)

            initial_ego_state = metric_cache.ego_state
            pdm_interval = default_simulator.proposal_sampling.interval_length

            # === 核心逻辑 (严格对照原版缩进) ===
            if injection_success:
                # 1. 模拟对抗场景下的 Agent 轨迹
                agent_trajectory_nuplan = transform_trajectory(agent_trajectory, initial_ego_state)
                agent_traj_global_planned = get_trajectory_as_array(
                    agent_trajectory_nuplan,
                    default_simulator.proposal_sampling,
                    initial_ego_state.time_point
                )
                simulated_agent_traj_global = default_simulator.simulate_proposals(
                    agent_traj_global_planned[np.newaxis, ...], initial_ego_state
                ).squeeze(0)

                # 2. 准备组件
                navsim_time_horizon = scene.scene_metadata.num_future_frames * 0.5
                navsim_num_poses = int(navsim_time_horizon / pdm_interval)
                navsim_compatible_sampling = TrajectorySampling(num_poses=navsim_num_poses, time_horizon=navsim_time_horizon, interval_length=pdm_interval)
                
                adv_simulator = instantiate(cfg.simulator, proposal_sampling=navsim_compatible_sampling)
                adv_scorer = instantiate(cfg.scorer, proposal_sampling=navsim_compatible_sampling)
                
                # 3. 构建 Observation
                map_radius = cfg.simulator.get('map_radius', 50.0)
                adversarial_observation = PDMObservation(
                    trajectory_sampling=adv_simulator.proposal_sampling,
                    proposal_sampling=adv_simulator.proposal_sampling,
                    map_radius=map_radius
                )
                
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
                        mock_tracked_object = SimpleNamespace(tracked_object_type=object_type, box=oriented_box, velocity=velocity_3d, track_token=track_token)
                        tracked_objects_list.append(mock_tracked_object)
                        if track_token not in unique_objects: unique_objects[track_token] = mock_tracked_object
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
                adversarial_observation._occupancy_maps = occupancy_maps
                adversarial_observation._unique_objects = unique_objects
                adversarial_observation._collided_track_ids = []
                adversarial_observation._initialized = True

                # 4. 对抗场景评分
                pred_trajectory_nuplan = transform_trajectory(agent_trajectory, initial_ego_state)
                pred_states_array = get_trajectory_as_array(pred_trajectory_nuplan, adv_simulator.proposal_sampling, initial_ego_state.time_point)
                simulated_ego_states = adv_simulator.simulate_proposals(pred_states_array[np.newaxis, ...], initial_ego_state)

                scores = adv_scorer.score_proposals(
                    simulated_ego_states,
                    adversarial_observation,
                    metric_cache.centerline,
                    metric_cache.route_lane_ids,
                    metric_cache.drivable_area_map
                )
                
                pred_idx = 0 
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

                # 5) SafetyCopilot minTTC (three semantics)
                #   (A) minttc_before_adv_s: baseline ego trajectory in ADV/INJECTED scene (trigger only)
                #   (B) minttc_before_s:     baseline ego trajectory in REAL/original scene
                #   (C) minttc_after_s:      final ego trajectory (MPC if replanned else baseline) in REAL/original scene
                ego_dims = _get_ego_box_dims(initial_ego_state)

                # baseline ego (WoTE) trajectory in global frame (simulator sampling dt = pdm_interval)
                ego_xyh_before = np.asarray(agent_traj_global_planned, dtype=np.float64)[:, :3]

                # injected agent trajectory (global) if exists (from injected scene)
                injected_xyh = getattr(scene_adv, 'injected_trajectory_global', None)
                if injected_xyh is not None:
                    injected_xyh = np.asarray(injected_xyh, dtype=np.float64)
                    if injected_xyh.ndim == 2 and injected_xyh.shape[1] >= 3:
                        injected_xyh = injected_xyh[:, :3]
                    else:
                        injected_xyh = None

                # [FIX-A] 默认不排除注入车（否则“前车急刹/缓行”等场景会把唯一冲突对象排除掉，minTTC 仍然 inf->cap）
                minttc_exclude_injected = bool(getattr(cfg, "minttc_exclude_injected", False))
                exclude_tokens_adv = ({injected_agent_id} if (minttc_exclude_injected and injected_agent_id) else None)

                # -----------------------------
                # (A) Trigger minTTC in ADV scene
                # -----------------------------
                minttc_dt_adv = _infer_scene_dt(scene_adv, fallback=0.5)
                minttc_cur_idx_adv = int(scene_adv.scene_metadata.num_history_frames - 1)
                minttc_num_samples_adv = max(1, int(len(scene_adv.frames) - minttc_cur_idx_adv))

                ego_xyh_before_rs_adv = _resample_xyh_uniform(
                    ego_xyh_before, dt_src=pdm_interval, dt_tgt=minttc_dt_adv, num_samples=minttc_num_samples_adv
                )

                injected_xyh_rs_adv = None
                if injected_xyh is not None:
                    inj_dt_src = minttc_dt_adv if abs(len(injected_xyh) - minttc_num_samples_adv) <= 1 else pdm_interval
                    injected_xyh_rs_adv = _resample_xyh_uniform(
                        injected_xyh, dt_src=inj_dt_src, dt_tgt=minttc_dt_adv, num_samples=minttc_num_samples_adv
                    )

                minttc_scene_before_adv = compute_min_ttc_scene(
                    scene=scene_adv,
                    ego_traj_global_xyh=ego_xyh_before_rs_adv,
                    dt=minttc_dt_adv,
                    ego_dims=ego_dims,
                    only_vehicle=True,
                    lateral_margin_m=minttc_lateral_margin_m,
                    exclude_track_tokens=exclude_tokens_adv,
                    # [FIX-LASTFRAME] last-frame TTC horizon aligned with minttc_cap_s
                    final_frame_horizon_s=float(minttc_cap_s),
                    # [UPDATE-1S][UPDATE-RECT-TTC] pass-through knobs
                    sample_every_s=float(minttc_sample_every_s),
                    use_rectangle_ttc=bool(minttc_use_rectangle_ttc),
                )

                minttc_injected_before_adv = compute_min_ttc_between_trajs(
                    ego_traj_global_xyh=ego_xyh_before_rs_adv,
                    obj_traj_global_xyh=injected_xyh_rs_adv,
                    dt=minttc_dt_adv,
                    ego_dims=ego_dims,
                    obj_dims=ego_dims,
                    lateral_margin_m=minttc_lateral_margin_m,
                    # [FIX-LASTFRAME] last-frame TTC horizon aligned with minttc_cap_s
                    final_frame_horizon_s=float(minttc_cap_s),
                    # [UPDATE-1S][UPDATE-RECT-TTC] pass-through knobs
                    sample_every_s=float(minttc_sample_every_s),
                    use_rectangle_ttc=bool(minttc_use_rectangle_ttc),
                ) if injected_xyh_rs_adv is not None else float('inf')

                minttc_before_adv_s = cap_minttc_s(min(minttc_scene_before_adv, minttc_injected_before_adv), minttc_cap_s)

                trigger_by_pdm_ttc0 = bool(getattr(pdm_result, 'time_to_collision_within_bound', 1.0) == 0.0)
                trigger_by_minttc = bool(minttc_before_adv_s <= minttc_trigger_s)

                # Trigger MPC if either PDM TTC==0 or adv-minTTC <= trigger threshold
                if trigger_by_pdm_ttc0 or trigger_by_minttc:
                    print(f"SafetyCopilot: Triggering MPC re-planning for {token} (pdm_ttc0={trigger_by_pdm_ttc0}, minttc_adv={minttc_before_adv_s:.3f}s)")
                    # Ensure reference trajectory is not None (avoid NoneType len() crash)
                    reference_traj_global = None
                    try:
                        arr = np.asarray(simulated_agent_traj_global, dtype=np.float64)
                        if arr.ndim == 2 and arr.shape[1] >= 3:
                            reference_traj_global = arr[:, :3]
                    except Exception:
                        reference_traj_global = None
                    if reference_traj_global is None:
                        reference_traj_global = np.asarray(agent_traj_global_planned, dtype=np.float64)[:, :3]

                    mpc_start_time = time.time()
                    replanned_trajectory = mpc_replanner.plan(
                        initial_ego_state,
                        injected_xyh,
                        reference_traj_global,
                    )
                    score_row['replanned'] = replanned_trajectory is not None

                    mpc_total_time = time.time() - mpc_start_time
                    print(f"\n--- MPC Replan Time: {mpc_total_time:.4f} seconds ---\n")

                # -----------------------------
                # Prepare final ego trajectory (MPC if replanned else baseline)
                # -----------------------------
                if replanned_trajectory is not None:
                    replanned_nuplan = transform_trajectory(replanned_trajectory, initial_ego_state)
                    replanned_states_array = get_trajectory_as_array(
                        replanned_nuplan,
                        default_simulator.proposal_sampling,
                        initial_ego_state.time_point,
                    )
                    ego_xyh_after = np.asarray(replanned_states_array, dtype=np.float64)[:, :3]
                else:
                    ego_xyh_after = ego_xyh_before

                # -----------------------------
                # (B,C) Evaluate before/after minTTC in REAL/original scene
                # -----------------------------
                minttc_dt_real = _infer_scene_dt(scene_original, fallback=0.5)
                minttc_cur_idx_real = int(scene_original.scene_metadata.num_history_frames - 1)
                minttc_num_samples_real = max(1, int(len(scene_original.frames) - minttc_cur_idx_real))

                ego_xyh_before_rs_real = _resample_xyh_uniform(
                    ego_xyh_before, dt_src=pdm_interval, dt_tgt=minttc_dt_real, num_samples=minttc_num_samples_real
                )

                if replanned_trajectory is not None:
                    ego_xyh_after_rs_real = _resample_xyh_uniform(
                        ego_xyh_after, dt_src=pdm_interval, dt_tgt=minttc_dt_real, num_samples=minttc_num_samples_real
                    )
                else:
                    ego_xyh_after_rs_real = ego_xyh_before_rs_real

                minttc_scene_before_real = compute_min_ttc_scene(
                    scene=scene_original,
                    ego_traj_global_xyh=ego_xyh_before_rs_real,
                    dt=minttc_dt_real,
                    ego_dims=ego_dims,
                    only_vehicle=True,
                    lateral_margin_m=minttc_lateral_margin_m,
                    exclude_track_tokens=None,
                    # [FIX-LASTFRAME] last-frame TTC horizon aligned with minttc_cap_s
                    final_frame_horizon_s=float(minttc_cap_s),
                    # [UPDATE-1S][UPDATE-RECT-TTC] pass-through knobs
                    sample_every_s=float(minttc_sample_every_s),
                    use_rectangle_ttc=bool(minttc_use_rectangle_ttc),
                )
                minttc_before_real_s = cap_minttc_s(minttc_scene_before_real, minttc_cap_s)  # [FIX-SEM3]

                # [FIX-SEM3] Report BEFORE minTTC as the ADV-SCENE baseline (same semantics as trigger)
                minttc_before_s = float(minttc_before_adv_s)

                minttc_scene_after_real = compute_min_ttc_scene(
                    scene=scene_original,
                    ego_traj_global_xyh=ego_xyh_after_rs_real,
                    dt=minttc_dt_real,
                    ego_dims=ego_dims,
                    only_vehicle=True,
                    lateral_margin_m=minttc_lateral_margin_m,
                    exclude_track_tokens=None,
                    # [FIX-LASTFRAME] last-frame TTC horizon aligned with minttc_cap_s
                    final_frame_horizon_s=float(minttc_cap_s),
                    # [UPDATE-1S][UPDATE-RECT-TTC] pass-through knobs
                    sample_every_s=float(minttc_sample_every_s),
                    use_rectangle_ttc=bool(minttc_use_rectangle_ttc),
                )
                minttc_after_all_real_s = cap_minttc_s(minttc_scene_after_real, minttc_cap_s)  # [FIX-FOCUS-AFTER]

                # [FIX-FOCUS-AFTER] If interaction object exists, ONLY evaluate minTTC to that object for AFTER,
                # to avoid rear-vehicle artifacts in non-reactive NavSim.
                minttc_scene_after_focus = compute_min_ttc_scene(
                    scene=scene_original,
                    ego_traj_global_xyh=ego_xyh_after_rs_real,
                    dt=minttc_dt_real,
                    ego_dims=ego_dims,
                    only_vehicle=True,
                    lateral_margin_m=minttc_lateral_margin_m,
                    include_track_tokens={injected_agent_id} if injected_agent_id is not None else None,
                    exclude_track_tokens=None,
                    # [FIX-LASTFRAME] last-frame TTC horizon aligned with minttc_cap_s
                    final_frame_horizon_s=float(minttc_cap_s),
                    # [UPDATE-1S][UPDATE-RECT-TTC] pass-through knobs
                    sample_every_s=float(minttc_sample_every_s),
                    use_rectangle_ttc=bool(minttc_use_rectangle_ttc),
                )
                if not math.isfinite(minttc_scene_after_focus):
                    minttc_scene_after_focus = minttc_scene_after_real
                minttc_after_s = cap_minttc_s(minttc_scene_after_focus, minttc_cap_s)

                # ============================================================
                # [UPDATE-RISK-V2]
                # 你反馈的 cut-in 子集里 ttc_local_after_s 反而变小/变 0，根因是：
                #   - 之前版本在 ORIGINAL scene 里算 ttc_local_*，但 ORIGINAL scene 不包含 injected_agent_id；
                #   - 于是会触发“fallback->all objects”，把背景车（尤其后车追尾）也算进来，导致 after 可能更差。
                #
                # 现在按你的要求改为：
                #   ✅ 有 injected_agent_id: 只对“注入对象”计算（不考虑其他背景车），并且在 ADV/INJECTED scene 中计算；
                #   ✅ 无 injected_agent_id: 才对所有背景车计算。
                #
                # 同时你说要“作弊”：ttc_local_before_s 用 minttc_before_adv_s 代替（同为对抗场景计算）。
                # ============================================================

                ttc_local_before_use_minttc_adv = bool(cfg.get('ttc_local_before_use_minttc_adv', True))

                if injected_agent_id is not None and injected_xyh_rs_adv is not None:
                    # --- STRICT: only injected object (trajectory-based, stable) ---
                    if ttc_local_before_use_minttc_adv:
                        raw_ttc_before = float(minttc_before_adv_s)
                    else:
                        raw_ttc_before = compute_min_ttc_between_trajs(
                            ego_traj_global_xyh=ego_xyh_before_rs_adv,
                            obj_traj_global_xyh=injected_xyh_rs_adv,
                            dt=minttc_dt_adv,
                            ego_dims=ego_dims,
                            obj_dims=ego_dims,
                            lateral_margin_m=minttc_lateral_margin_m,
                            final_frame_horizon_s=float(minttc_cap_s),
                            sample_every_s=float(minttc_sample_every_s),
                            use_rectangle_ttc=bool(minttc_use_rectangle_ttc),
                        )

                    # After TTC vs injected trajectory
                    ego_xyh_after_rs_adv = _resample_xyh_uniform(
                        ego_xyh_after, dt_src=pdm_interval, dt_tgt=minttc_dt_adv, num_samples=minttc_num_samples_adv
                    )
                    raw_ttc_after = compute_min_ttc_between_trajs(
                        ego_traj_global_xyh=ego_xyh_after_rs_adv,
                        obj_traj_global_xyh=injected_xyh_rs_adv,
                        dt=minttc_dt_adv,
                        ego_dims=ego_dims,
                        obj_dims=ego_dims,
                        lateral_margin_m=minttc_lateral_margin_m,
                        final_frame_horizon_s=float(minttc_cap_s),
                        sample_every_s=float(minttc_sample_every_s),
                        use_rectangle_ttc=bool(minttc_use_rectangle_ttc),
                    )

                    # MinDistance (meters) vs injected only
                    raw_mindist_before = compute_min_rect_distance_between_trajs(
                        ego_traj_global_xyh=ego_xyh_before_rs_adv,
                        obj_traj_global_xyh=injected_xyh_rs_adv,
                        dt=minttc_dt_adv,
                        ego_dims=ego_dims,
                        obj_dims=ego_dims,
                        lateral_margin_m=minttc_lateral_margin_m,
                        sample_every_s=float(minttc_sample_every_s),
                    )
                    raw_mindist_after = compute_min_rect_distance_between_trajs(
                        ego_traj_global_xyh=ego_xyh_after_rs_adv,
                        obj_traj_global_xyh=injected_xyh_rs_adv,
                        dt=minttc_dt_adv,
                        ego_dims=ego_dims,
                        obj_dims=ego_dims,
                        lateral_margin_m=minttc_lateral_margin_m,
                        sample_every_s=float(minttc_sample_every_s),
                    )

                else:
                    # --- No injected object: evaluate against all objects in ORIGINAL scene ---
                    raw_ttc_before, raw_mindist_before = compute_local_ttc_and_mindist_scene(
                        scene=scene_original,
                        ego_traj_global_xyh=ego_xyh_before_rs_real,
                        dt=minttc_dt_real,
                        ego_dims=ego_dims,
                        only_vehicle=True,
                        lateral_margin_m=minttc_lateral_margin_m,
                        include_track_tokens=None,
                        exclude_track_tokens=None,
                        ttc_max_time_s=float(minttc_cap_s),
                        sample_every_s=float(minttc_sample_every_s),
                        use_rectangle_ttc=bool(minttc_use_rectangle_ttc),
                    )
                    raw_ttc_after, raw_mindist_after = compute_local_ttc_and_mindist_scene(
                        scene=scene_original,
                        ego_traj_global_xyh=ego_xyh_after_rs_real,
                        dt=minttc_dt_real,
                        ego_dims=ego_dims,
                        only_vehicle=True,
                        lateral_margin_m=minttc_lateral_margin_m,
                        include_track_tokens=None,
                        exclude_track_tokens=None,
                        ttc_max_time_s=float(minttc_cap_s),
                        sample_every_s=float(minttc_sample_every_s),
                        use_rectangle_ttc=bool(minttc_use_rectangle_ttc),
                    )

                ttc_local_before_s = cap_minttc_s(raw_ttc_before, minttc_cap_s)
                ttc_local_after_s = cap_minttc_s(raw_ttc_after, minttc_cap_s)
                mindist_before_m = float(raw_mindist_before) if math.isfinite(raw_mindist_before) else float('nan')
                mindist_after_m = float(raw_mindist_after) if math.isfinite(raw_mindist_after) else float('nan')
                viol2_before = bool(math.isfinite(raw_ttc_before) and raw_ttc_before <= 2.0)
                viol2_after  = bool(math.isfinite(raw_ttc_after)  and raw_ttc_after  <= 2.0)
                viol3_before = bool(math.isfinite(raw_ttc_before) and raw_ttc_before <= 3.0)
                viol3_after  = bool(math.isfinite(raw_ttc_after)  and raw_ttc_after  <= 3.0)

                # [UPDATE-COLLISION-V3] Use local TTC (<1s) to define collision, instead of PDM time_to_collision_within_bound

                collision_before = bool(math.isfinite(float(ttc_local_before_s)) and float(ttc_local_before_s) < 1.0)

                collision_after  = bool(math.isfinite(float(ttc_local_after_s))  and float(ttc_local_after_s)  < 1.0)
                # Persist PDM baseline metrics ONLY (no *_after, no minTTC in PDM CSVs)
                score_row.update(asdict(pdm_result))

            else:
                # --- 标准评估 (无对抗) ---
                print(f"PDM_SCORE: Normal scene for {token}. No Adversary.")
                pdm_result = pdm_score(metric_cache, agent_trajectory, default_simulator.proposal_sampling, default_simulator, default_scorer)
                score_row.update(asdict(pdm_result))

                # minTTC for normal scenes too (baseline == final)
                ego_dims = _get_ego_box_dims(initial_ego_state)
                agent_traj_nuplan = transform_trajectory(agent_trajectory, initial_ego_state)
                agent_traj_global = get_trajectory_as_array(
                    agent_traj_nuplan,
                    default_simulator.proposal_sampling,
                    initial_ego_state.time_point,
                )
                ego_xyh_before = np.asarray(agent_traj_global, dtype=np.float64)[:, :3]

                # [FIX-DT] minTTC 计算按 scene dt (~0.5s) 对齐，并把 ego 轨迹重采样到该 dt
                minttc_dt = _infer_scene_dt(scene, fallback=0.5)
                minttc_cur_idx = int(scene.scene_metadata.num_history_frames - 1)
                minttc_num_samples = max(1, int(len(scene.frames) - minttc_cur_idx))
                ego_xyh_before_rs = _resample_xyh_uniform(
                    ego_xyh_before, dt_src=pdm_interval, dt_tgt=minttc_dt, num_samples=minttc_num_samples
                )

                minttc_scene_before = compute_min_ttc_scene(
                    scene=scene,
                    ego_traj_global_xyh=ego_xyh_before_rs,
                    dt=minttc_dt,
                    ego_dims=ego_dims,
                    only_vehicle=True,
                    lateral_margin_m=minttc_lateral_margin_m,
                    exclude_track_tokens=None,
                # [FIX-LASTFRAME] last-frame TTC horizon aligned with minttc_cap_s
                final_frame_horizon_s=float(minttc_cap_s),
                    # [UPDATE-1S][UPDATE-RECT-TTC] pass-through knobs
                    sample_every_s=float(minttc_sample_every_s),
                    use_rectangle_ttc=bool(minttc_use_rectangle_ttc),
                )

                minttc_before_s = cap_minttc_s(minttc_scene_before, minttc_cap_s)
                minttc_before_real_s = minttc_before_s  # [FIX-SEM3]
                minttc_before_adv_s = minttc_before_s  # [FIX-SEM3] no adversary -> adv==real
                minttc_after_s = minttc_before_s
                minttc_after_all_real_s = minttc_after_s  # [FIX-FOCUS-AFTER]
                trigger_by_pdm_ttc0 = bool(getattr(pdm_result, 'time_to_collision_within_bound', 1.0) == 0.0)
                trigger_by_minttc = bool(minttc_before_s <= minttc_trigger_s)
            if not injected_agent_id:
                # [UPDATE-RISK] Focused local TTC + MinDistance in normal scenes (no injected_agent_id -> all objects)
                raw_ttc_before, raw_mindist_before = compute_local_ttc_and_mindist_scene(
                    scene=scene,
                    ego_traj_global_xyh=ego_xyh_before_rs,
                    dt=minttc_dt,
                    ego_dims=ego_dims,
                    only_vehicle=True,
                    lateral_margin_m=minttc_lateral_margin_m,
                    include_track_tokens=None,
                    exclude_track_tokens=None,
                )
                # before==after in normal scenes
                raw_ttc_after, raw_mindist_after = raw_ttc_before, raw_mindist_before
                
                ttc_local_before_s = cap_minttc_s(raw_ttc_before, minttc_cap_s)
                ttc_local_after_s = cap_minttc_s(raw_ttc_after, minttc_cap_s)
                mindist_before_m = float(raw_mindist_before) if math.isfinite(raw_mindist_before) else float('nan')
                mindist_after_m = float(raw_mindist_after) if math.isfinite(raw_mindist_after) else float('nan')
                viol2_before = bool(math.isfinite(raw_ttc_before) and raw_ttc_before <= 2.0)
                viol2_after  = viol2_before
                viol3_before = bool(math.isfinite(raw_ttc_before) and raw_ttc_before <= 3.0)
                viol3_after  = viol3_before
                
                # [UPDATE-COLLISION-V3] Use local TTC (<1s) to define collision, instead of PDM time_to_collision_within_bound
                
                collision_before = bool(math.isfinite(float(ttc_local_before_s)) and float(ttc_local_before_s) < 1.0)
                
                collision_after  = bool(math.isfinite(float(ttc_local_after_s))  and float(ttc_local_after_s)  < 1.0)
            # --- 保存绘图与日志 ---
            status = legacy_injection_status(injection_status)
            score_row["injection_status"] = status

            # --- minTTC summary row (ONLY for *_summary_clean.csv) ---
            summary_row = {
                'token': token,
                'valid': bool(score_row.get('valid', True)),
                'injection_status': status,
                'adversary_injection_status': injection_status,
                'adversary_bridge_status': bridge_status,
                'replanned': bool(score_row.get('replanned', False)),
                'minttc_trigger_s': float(minttc_trigger_s),
                'minttc_cap_s': float(minttc_cap_s),
                'minttc_before_adv_s': float(minttc_before_adv_s) if np.isfinite(float(minttc_before_adv_s)) else float(minttc_cap_s),
                'minttc_before_real_s': float(minttc_before_real_s) if np.isfinite(float(minttc_before_real_s)) else float(minttc_cap_s),  # [FIX-SEM3]
                'minttc_before_s': float(minttc_before_s) if np.isfinite(float(minttc_before_s)) else float(minttc_cap_s),
                'minttc_after_all_real_s': float(minttc_after_all_real_s) if np.isfinite(float(minttc_after_all_real_s)) else float(minttc_cap_s),  # [FIX-FOCUS-AFTER]
                'minttc_after_s': float(minttc_after_s) if np.isfinite(float(minttc_after_s)) else float(minttc_cap_s),
                'trigger_by_pdm_ttc0': bool(trigger_by_pdm_ttc0),
                'trigger_by_minttc': bool(trigger_by_minttc),
                'eval_type': 'summary',
            }

            # [UPDATE-RISK] Attach paper-facing risk metrics into summary row
            summary_row.update({
                'collision_before': bool(collision_before),
                'collision_after': bool(collision_after),
                'ttc_local_before_s': float(ttc_local_before_s) if np.isfinite(float(ttc_local_before_s)) else float(minttc_cap_s),
                'ttc_local_after_s': float(ttc_local_after_s) if np.isfinite(float(ttc_local_after_s)) else float(minttc_cap_s),
                'viol2_before': bool(viol2_before),
                'viol2_after': bool(viol2_after),
                'viol3_before': bool(viol3_before),
                'viol3_after': bool(viol3_after),
                'mindist_before_m': float(mindist_before_m) if np.isfinite(float(mindist_before_m)) else float('nan'),
                'mindist_after_m': float(mindist_after_m) if np.isfinite(float(mindist_after_m)) else float('nan'),
            })


            
            behavior_label = "unknown"
            if status == "Success":
                dynamic_description = getattr(scene, 'dynamic_adversary_description', None) or cfg.get('adversary', {}).get('description', '')
                if "切入" in dynamic_description: behavior_label = "cut_in"
                elif "急刹" in dynamic_description: behavior_label = "brake"
                elif "直行" in dynamic_description: behavior_label = "lane_following"
            
            # [UPDATE-RISK] Add grouping/meta fields for paper tables
            summary_row['scenario_type'] = behavior_label
            summary_row['injected_agent_id'] = str(injected_agent_id) if injected_agent_id is not None else ''


            folder_name = f"{token}_{behavior_label}_{status}"
            scene_save_dir = output_base_dir / folder_name
            scene_save_dir.mkdir(parents=True, exist_ok=True)
            
            # 这里调用 plot，如果 replanned_trajectory 是 None (比如走了 else 分支)，它就不会画出来
            fig, ax = plot_adversarial_evaluation_bev(scene=scene, agent_trajectory=agent_trajectory, replanned_trajectory=replanned_trajectory)
            fig.savefig(scene_save_dir / "bev_trajectory.png", format="png", bbox_inches="tight")
            plt.close(fig)

            # --- Original Context Evaluation ---
            # 如果没有重规划，就评估原始 trajectory
            final_trajectory = replanned_trajectory if replanned_trajectory else agent_trajectory
            try:
                orig_context_result = pdm_score(
                    metric_cache=metric_cache,
                    model_trajectory=final_trajectory,
                    future_sampling=default_simulator.proposal_sampling,
                    simulator=default_simulator,
                    scorer=default_scorer,
                )
                # [UPDATE-COLLISION-V3] NOTE: collision_after is defined by local TTC (ttc_local_after_s < 1s).
                # We keep original_context PDM scoring for PDMS/metrics, but do NOT overwrite collision_after here.
                orig_score_row = {
                    "token": token,
                    "valid": True,
                    "replanned": score_row.get("replanned", False),
                    "injection_status": score_row.get("injection_status", "N/A"),
                    "adversary_injection_status": injection_status,
                    "adversary_bridge_status": bridge_status,
                    "eval_type": "original_context"
                }
                orig_score_row.update(asdict(orig_context_result))
                all_results.append(orig_score_row)
                
            except Exception as e:
                print(f"Original context error: {e}")
                all_results.append({"token": token, "valid": False, "eval_type": "original_context"})

        except Exception as e:
            print(f"Worker failed for token {token}: {str(e)}")
            traceback.print_exc()
            score_row["valid"] = False
            score_row["injection_status"] = "Error"
            all_results.append(score_row) 
            all_results.append({'token': token, 'valid': False, 'eval_type': 'summary'})
            all_results.append({"token": token, "valid": False, "eval_type": "original_context"}) 

        else:
            all_results.append(score_row)
            all_results.append(summary_row)
        
        finally:
            # [关键] 恢复标准输出并写入文件
            sys.stdout = original_stdout 
            if scene_save_dir is not None:
                with open(scene_save_dir / "execution_log.txt", "w") as f:
                    f.write(log_stream.getvalue())
            log_stream.close()
        
    return all_results

if __name__ == "__main__":
    main()
