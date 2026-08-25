# -*- coding: utf-8 -*-
"""risk_utils.py

Shared risk computation utilities for interaction-object selection.

This file is introduced to keep the interaction-object logic **consistent**
between:
- navsim/challenger/atg/advtg/Scene_analyzer/extractor.py
- navsim/adversary/challenger_bridge.py

Only pure math/numpy-free helpers are placed here on purpose, so both sides can
reuse the exact same risk mapping and CUT-IN gating logic.
"""

from __future__ import annotations

import math
from typing import Dict, Optional


# ============================================================================
# CUT-IN v6: tighten "front" (正前方) forcing for moving vehicles
# IMPORTANT: extractor.py and challenger_bridge.py MUST keep this logic identical.
# ============================================================================
CUTIN_V6_STATIC_SPEED_MPS = 0.8        # <= this -> treat as slow/static
CUTIN_V6_FRONT_BEARING_DEG = 20.0      # moving objects must be within this bearing to be forced as "front"
CUTIN_FRONT_INNER_BAND_M = 0.6
CUTIN_FRONT_VLAT_MIN_MPS = 0.3
INTERACTION_REGIONS = {
    "左前方", "右前方", "正前方", "左侧", "右侧", "左后方", "右后方", "正后方"
}


def cutin_v6_speed(vx: float, vy: float) -> float:
    return float(math.hypot(float(vx), float(vy)))


def cutin_v6_is_static(vx: float, vy: float) -> bool:
    return cutin_v6_speed(vx, vy) <= float(CUTIN_V6_STATIC_SPEED_MPS)


def cutin_v6_bearing_deg(rel_x: float, rel_y: float) -> float:
    # bearing angle w.r.t. +x axis
    ang = math.degrees(math.atan2(float(rel_y), float(rel_x) + 1e-9))
    return float(abs(ang))


def check_is_front_candidate(rel_x: float, rel_y: float, vx: float, vy: float, heading_deg_abs: float) -> bool:
    """CUT-IN v6 front-candidate gate (shared).

    Returns True if the object is eligible to be considered/forced as "front"
    under the tightened V6 logic.
    """
    rel_x = float(rel_x)
    rel_y = float(rel_y)
    if rel_x <= 0.0:
        return False

    is_static = cutin_v6_is_static(vx, vy)

    # 1) lateral gate that expands slightly with distance
    base_y_limit = 2.0
    if rel_x > 30.0:
        base_y_limit = 3.0
    else:
        base_y_limit = 2.0 + (rel_x - 10.0) * (1.0 / 20.0)

    # heading compensation (more tolerant if heading indicates potential cut-in)
    heading_deg_abs = float(heading_deg_abs)
    if 15.0 < heading_deg_abs < 60.0:
        base_y_limit += min(2.0, (heading_deg_abs - 15.0) / 45.0 * 2.0)

    # [V6] moving objects: stricter lateral gate
    if not is_static:
        base_y_limit = min(base_y_limit, 1.8)

    if abs(rel_y) >= base_y_limit:
        return False

    # 2) [V6] moving objects: also constrain by bearing
    if not is_static:
        bearing = cutin_v6_bearing_deg(rel_x, rel_y)
        if bearing > float(CUTIN_V6_FRONT_BEARING_DEG):
            return False

    return True


def is_front_edge_cutin(
    rel_x: float,
    rel_y: float,
    v_lat: float,
    lane_intrude_y0: float,
) -> bool:
    """Return whether a front vehicle has a clear motion toward lane center."""
    if float(rel_x) <= 0.0:
        return False
    abs_y = abs(float(rel_y))
    if abs_y >= float(lane_intrude_y0):
        return False
    if abs_y < float(lane_intrude_y0) - float(CUTIN_FRONT_INNER_BAND_M):
        return False
    if abs(float(v_lat)) < float(CUTIN_FRONT_VLAT_MIN_MPS):
        return False
    return float(rel_y) * float(v_lat) < 0.0


def infer_interaction_intent(region: str, dominant: str) -> Optional[str]:
    """Map the selected risk evidence to the online adversary behavior."""
    if region not in INTERACTION_REGIONS or dominant not in {"lon", "lat", "rear"}:
        return None
    if region == "正前方" and dominant == "lon":
        return "sudden_brake"
    return "cut_in"


# ============================================================================
# Risk mapping helpers (shared)
# ============================================================================
CUTIN_RISK_COEF = 1.5  # [PATCH-CUTIN] boost for lateral/rear cut-in risks (tunable)


def _clamp01(x: float) -> float:
    x = float(x)
    if x < 0.0:
        return 0.0
    if x > 1.0:
        return 1.0
    return x


def scale_risk(risk: float, coef: float) -> float:
    """Scale a risk in [0,1] and clamp back to [0,1]."""
    return _clamp01(float(risk) * float(coef))


def sigmoid(z: float) -> float:
    z = float(z)
    # numerical safety
    if z > 60.0:
        z = 60.0
    elif z < -60.0:
        z = -60.0
    return 1.0 / (1.0 + math.exp(-z))


def risk_from_margin(margin: float, scale: float) -> float:
    """Map signed margin to risk in (0,1).

    margin < 0 => violate safety boundary => risk > 0.5
    risk = sigmoid(-margin/scale)
    """
    scale = max(1e-6, float(scale))
    return sigmoid(-float(margin) / scale)


def rss_min_lon_distance(
    v_rear: float,
    v_front: float,
    *,
    rho: float,
    a_max: float,
    b_min: float,
    b_max: float,
) -> float:
    """RSS longitudinal minimum safe distance d_min (m)."""
    v_rear = float(max(0.0, v_rear))
    v_front = float(max(0.0, v_front))

    rho = float(rho)
    a_max = float(a_max)
    b_min = float(b_min)
    b_max = float(b_max)

    term1 = v_rear * rho + 0.5 * a_max * rho * rho
    term2 = (v_rear + a_max * rho) ** 2 / (2.0 * b_min)
    term3 = (v_front ** 2) / (2.0 * b_max)
    d = term1 + term2 - term3
    return float(max(0.0, d))


def risk_lon_rss(
    rel_x: float,
    ego_v: float,
    front_v: float,
    *,
    rho: float,
    a_max: float,
    b_min: float,
    b_max: float,
    lon_margin_scale_m: float,
) -> Dict[str, float]:
    d_min = rss_min_lon_distance(ego_v, front_v, rho=rho, a_max=a_max, b_min=b_min, b_max=b_max)
    margin = float(rel_x) - float(d_min)
    risk = risk_from_margin(margin, lon_margin_scale_m)
    return {"risk": float(risk), "margin": float(margin), "d_min": float(d_min)}


def time_to_intrusion(rel_y: float, v_lat: float, heading_norm: float, *, lane_intrude_y0: float) -> float:
    """Time until crossing into ego lane band (s)."""
    y0 = float(lane_intrude_y0)
    rel_y = float(rel_y)

    dist_to_band = max(0.0, abs(rel_y) - y0)
    if dist_to_band <= 1e-6:
        return 0.0  # already in intrusion band

    # sign convention: want motion towards lane center (reduce |y|)
    v_lat = float(v_lat)
    heading_norm = float(heading_norm)
    v_lat_eff = v_lat * math.cos(heading_norm)
    if rel_y > 0:
        closing_v = -v_lat_eff
    else:
        closing_v = v_lat_eff

    if closing_v <= 1e-3:
        return float("inf")
    return float(dist_to_band / closing_v)


def risk_lat_tti(
    rel_x: float,
    rel_y: float,
    v_lat: float,
    heading_norm: float,
    *,
    lane_intrude_y0: float,
    lat_safe_time_s: float,
    time_margin_scale_s: float,
) -> Dict[str, float]:
    t_in = time_to_intrusion(rel_y, v_lat, heading_norm, lane_intrude_y0=lane_intrude_y0)
    margin_t = float(t_in) - float(lat_safe_time_s)
    risk = risk_from_margin(margin_t, time_margin_scale_s)
    return {"risk": float(risk), "margin": float(margin_t), "t_in": float(t_in)}


def risk_rear_merge(
    rel_x: float,
    rel_y: float,
    v_lon: float,
    v_lat: float,
    ego_v: float,
    heading_norm: float,
    *,
    lane_intrude_y0: float,
    rear_merge_safe_time_s: float,
    time_margin_scale_s: float,
) -> Dict[str, float]:
    # rear x<0 and moving forward / lateral -> potential merge behind ego
    closing = float(v_lon) - float(ego_v)
    if closing <= 0.2:
        return {"risk": 0.0, "margin": float("inf"), "t_in": float("inf")}

    t_in = time_to_intrusion(rel_y, v_lat, heading_norm, lane_intrude_y0=lane_intrude_y0)
    # if lateral never intrudes, no rear merge risk
    if not math.isfinite(t_in):
        return {"risk": 0.0, "margin": float("inf"), "t_in": float("inf")}

    # time for rear vehicle to reach ego longitudinally (x->0)
    t_reach = float(-float(rel_x) / max(1e-3, closing))
    t_conflict = float(max(t_in, t_reach))
    margin_t = float(t_conflict) - float(rear_merge_safe_time_s)
    risk = risk_from_margin(margin_t, time_margin_scale_s)
    return {"risk": float(risk), "margin": float(margin_t), "t_conflict": float(t_conflict), "t_in": float(t_in), "t_reach": float(t_reach)}


def risk_ped_tca(
    rel_x: float,
    rel_y: float,
    v_lon: float,
    v_lat: float,
    *,
    ped_safe_dist_m: float,
    ped_safe_time_s: float,
    ped_dist_scale_m: float,
    time_margin_scale_s: float,
) -> Dict[str, float]:
    """Pedestrian risk via closest approach time (TCA) and distance (DCA)."""
    rx, ry = float(rel_x), float(rel_y)
    vx, vy = float(v_lon), float(v_lat)

    vv = vx * vx + vy * vy
    if vv < 1e-4:
        t_star = 0.0
    else:
        t_star = max(0.0, -(rx * vx + ry * vy) / vv)

    x_star = rx + vx * t_star
    y_star = ry + vy * t_star
    d_star = float(math.hypot(x_star, y_star))

    # distance margin
    m_d = d_star - float(ped_safe_dist_m)
    r_d = risk_from_margin(m_d, ped_dist_scale_m)

    # time margin
    m_t = float(t_star) - float(ped_safe_time_s)
    r_t = risk_from_margin(m_t, time_margin_scale_s)

    risk = float(max(r_d, r_t))
    # choose a representative signed margin: prefer the one that dominates
    margin = float(m_d if r_d >= r_t else m_t)
    return {"risk": float(risk), "margin": float(margin), "t_star": float(t_star), "d_star": float(d_star)}
