"""Paper-era risk-scene cohorts used by the WoTE evaluator.

The ordering is the recovered manifest ordering: the 64 front/brake candidates
from the current evaluator followed by the 33 cut-in candidates from
``AAA_Backup``.  It is intentionally independent of worker allocation.
"""

from typing import Any, Collection, Dict, List, Optional, Sequence, Tuple

import numpy as np


BRAKE_TOKENS: Tuple[str, ...] = (
    "1ff00d6929bb5569", "14cb24f3f9fc51c8", "38b4ff11393c5dec", "40f09c66198258e6",
    "61a236d173ef5055", "159b8a11bd775e91", "25226305bdff5efd", "10909749099354e6",
    "a0da100b0dcb543c", "a6b34e50b7995664", "ae6787095e5e545a", "f8b10bcaa98a53e8",
    "f4458a9c09795afa", "3d4616d64a4c5f53", "3f56f99e2cf15355", "4c53f29ce2365ef1",
    "5a80299213875068", "5d7eedc503ef575c", "7ae00644dbef537f", "26e5d2127cf9563d",
    "37c816fee82753e3", "39cbed62434a528b", "46e5a6cf37de5493", "47e64379df6b55b2",
    "52c6827af61d5b87", "83aba0a1454c59e4", "95de48bebbb35484", "205dd2add8b357f6",
    "304be364cb4050ce", "885f450f0b875861", "1679f30058f75db4", "2631b349e0ce5b83",
    "2882be3ae16b50e3", "6376b9b848385361", "6410f5684be757b5", "09027c0129cd568b",
    "11482e143a4e5dec", "69742b86e6b25ecc", "431869f33ace51a0", "836615f5978b56e5",
    "5576401890e55a6e", "a2c3aa64478d533b", "a02d58c7e9ee50f5", "a0024513b78656f1",
    "a2701552b0f95f7b", "b5a8b9b436b05bad", "b87ed2985e545397", "bc667a4fc0f454d7",
    "c5ff90667143574a", "c7c04f1581855ac4", "cbe3a6c80bfb5327", "cf1ad202aadb5ee6",
    "d925879cb467504c", "dac744da64d35664", "dd162898ecf351d4", "e4c83b8feafe5cb4",
    "e5b0b2c83a395163", "e6fd7389cbfb5943", "ee492610c55b5440", "f1d33f8016b153ef",
    "f1dabe118a6955d6", "f5ebfa68c2315d0c", "f512480c969a5eab", "fb7d83b69f38539f",
)

CUT_IN_TOKENS: Tuple[str, ...] = (
    "4104c86ea5425c40", "f4cc7553b85f5fb0", "e1d5cb7ac38f5038", "f53ece8c1cb9562c",
    "d0785c050c1350e7", "8fb11d5808355072", "87554f4ef47252e4", "bd4dcb8371d85f1d",
    "c580790700c057e0", "de49d859c60758e9", "015011d2b73158b7", "e776468d9bf65a8a",
    "8d21608fa8c354f1", "819d4bdcb0855118", "919ee41f5fa65358", "fc7b8441f81b5296",
    "4d31d76919495557", "2b04c510144e5545", "6bd234c45e885cb2", "0bdc177e43cf5df8",
    "52c337a436ab5362", "42b065f7e76d50ed", "8abc81ff3045543b", "bf72d4d6b25f5b27",
    "f07e9711c5285e75", "1d4b518f1b175184", "01d061d9a66451ea", "03e24d87e7315809",
    "4c22cdcc527e5a36", "8486dcafaee75d76", "6ce7347fb53b5d83", "160e6592389759c5",
    "4749b2486da65268",
)

RISK_TOKENS: Tuple[str, ...] = BRAKE_TOKENS + CUT_IN_TOKENS

assert len(BRAKE_TOKENS) == 64
assert len(CUT_IN_TOKENS) == 33
assert not set(BRAKE_TOKENS).intersection(CUT_IN_TOKENS)
assert len(RISK_TOKENS) == 97


def select_risk_tokens(
    subset: str,
    worker_tokens: Sequence[str],
    metric_cache_tokens: Collection[str],
) -> List[str]:
    """Return this worker's cached cohort entries in recovered manifest order."""
    normalized_subset = subset.lower()
    manifests = {"all": RISK_TOKENS, "brake": BRAKE_TOKENS, "cut_in": CUT_IN_TOKENS}
    if normalized_subset not in manifests:
        raise ValueError("risk_subset must be one of: all, brake, cut_in")

    worker_token_set = set(worker_tokens)
    metric_cache_token_set = set(metric_cache_tokens)
    return [
        token
        for token in manifests[normalized_subset]
        if token in worker_token_set and token in metric_cache_token_set
    ]


def missing_risk_subset_tokens(
    subset: str,
    scene_tokens: Collection[str],
    metric_cache_tokens: Collection[str],
) -> Tuple[List[str], List[str]]:
    """Report missing manifest entries before the worker-level intersection is applied."""
    normalized_subset = subset.lower()
    manifests = {"all": RISK_TOKENS, "brake": BRAKE_TOKENS, "cut_in": CUT_IN_TOKENS}
    if normalized_subset not in manifests:
        raise ValueError("risk_subset must be one of: all, brake, cut_in")

    scene_token_set = set(scene_tokens)
    metric_cache_token_set = set(metric_cache_tokens)
    manifest = manifests[normalized_subset]
    return (
        [token for token in manifest if token not in scene_token_set],
        [token for token in manifest if token not in metric_cache_token_set],
    )


def order_evaluation_results(results: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Restore manifest order after distributed workers return in completion order."""
    token_rank = {token: index for index, token in enumerate(RISK_TOKENS)}
    unknown_rank = len(token_rank)
    return [
        result
        for _, result in sorted(
            enumerate(results),
            key=lambda item: (token_rank.get(str(item[1].get("token", "")), unknown_rank), item[0]),
        )
    ]


def resolve_scene_injection(scene: Any) -> Tuple[bool, str, str, Optional[str]]:
    """Accept a scene injection only when the Task 2 stable contract is complete."""
    stable_status = str(getattr(scene, "adversary_injection_status", "injection_error"))
    bridge_status = str(getattr(scene, "adversary_bridge_status", stable_status))
    injected_agent_id = getattr(scene, "injected_agent_id", None)
    trajectory = getattr(scene, "injected_trajectory_global", None)

    trajectory_is_valid = False
    if trajectory is not None:
        try:
            array = np.asarray(trajectory, dtype=np.float64)
            trajectory_is_valid = array.ndim == 2 and array.shape[0] > 0 and array.shape[1] >= 3 and np.isfinite(array[:, :3]).all()
        except (TypeError, ValueError):
            trajectory_is_valid = False

    if stable_status == "success" and injected_agent_id and trajectory_is_valid:
        return True, "success", bridge_status, str(injected_agent_id)
    if stable_status == "success":
        stable_status = "injection_error"
    return False, stable_status, bridge_status, None


def legacy_injection_status(stable_status: str) -> str:
    """Map the stable Task 2 enum only at the legacy CSV presentation boundary."""
    return {
        "success": "Success",
        "not_requested": "Not Attempted",
        "skipped": "Skipped",
        "no_target": "No target",
        "generation_error": "Generation failed",
        "injection_error": "Injection error",
    }.get(stable_status, stable_status)
