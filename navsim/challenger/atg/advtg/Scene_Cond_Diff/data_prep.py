"""Convert SafetyCopilot CEM extraction packets into the Challenger training dataset.

``histories_global`` is retained for compatibility with the existing trainer,
but its values are in the standard-local model frame.  This is the same frame
used by :mod:`navsim.adversary.challenger_bridge` at online inference time.
"""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path
from typing import Any, Dict, Iterable, List

import numpy as np
import torch


LABEL_TO_ID = {
    "lane_following": 0,
    "cut_in": 1,
    "sudden_brake": 2,
}


def _require_array(value: Any, field_name: str, shape: tuple[int, ...]) -> np.ndarray:
    """Return a float32 array after checking the extraction contract."""
    array = np.asarray(value, dtype=np.float32)
    if array.shape != shape:
        raise ValueError(f"{field_name} must have shape {shape}, got {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError(f"{field_name} contains non-finite values")
    return array


def _require_future_trajectory(value: Any) -> np.ndarray:
    """Validate the producer's flat 48-value output, with legacy matrix support."""
    future = np.asarray(value, dtype=np.float32)
    if future.shape not in ((48,), (16, 3)):
        raise ValueError(
            "future_trajectory_local_physical must have shape (48,) or legacy (16, 3), "
            f"got {future.shape}"
        )
    if not np.isfinite(future).all():
        raise ValueError("future_trajectory_local_physical contains non-finite values")
    return future.reshape(48)


def global_history_to_standard_local(history_global_7d: Any) -> np.ndarray:
    """Use the bridge's last-frame, +Y-forward standard-local convention."""
    history = _require_array(history_global_7d, "history_trajectory", (5, 7)).copy()
    origin = history[-1]
    rotation = np.pi / 2.0 - origin[6]
    cosine, sine = np.cos(rotation), np.sin(rotation)
    offset = history[:, :2] - origin[:2]

    history[:, 0] = offset[:, 0] * cosine - offset[:, 1] * sine
    history[:, 1] = offset[:, 0] * sine + offset[:, 1] * cosine
    heading = history[:, 6] + rotation
    history[:, 6] = np.arctan2(np.sin(heading), np.cos(heading))
    return history


def _packet_metadata(packet: Dict[str, Any], trajectory: Dict[str, Any]) -> Dict[str, Any]:
    """Keep source identifiers for auditability without changing trainer inputs."""
    required_packet_fields = ("scene_token", "target_obj_idx", "attack_st_ts")
    required_trajectory_fields = ("plan_timestamp", "rank", "score")
    missing = [field for field in required_packet_fields if field not in packet]
    missing.extend(field for field in required_trajectory_fields if field not in trajectory)
    if missing:
        raise ValueError(f"extraction packet is missing metadata fields: {', '.join(missing)}")
    return {
        "scene_token": packet["scene_token"],
        "target_obj_idx": packet["target_obj_idx"],
        "attack_st_ts": packet["attack_st_ts"],
        "plan_timestamp": trajectory["plan_timestamp"],
        "rank": trajectory["rank"],
        "score": trajectory["score"],
    }


def build_training_dataset(packets: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    """Build the exact tensor dictionary consumed by ``train_con_dmodel.py``.

    One output sample is emitted for every retained CEM top-N trajectory.  The
    extractor already writes its candidate in model-frame physical coordinates,
    so ``future_trajectory_local_physical`` is flattened directly rather than
    projected through a global trajectory a second time.
    """
    histories: List[np.ndarray] = []
    futures: List[np.ndarray] = []
    conditions: List[np.ndarray] = []
    labels: List[List[int]] = []
    metadata: List[Dict[str, Any]] = []

    for packet_index, packet in enumerate(packets):
        if not isinstance(packet, dict):
            raise ValueError(f"packet {packet_index} must be a dictionary")
        label_name = packet.get("semantic_label")
        if label_name not in LABEL_TO_ID:
            raise ValueError(f"packet {packet_index} has unsupported semantic_label: {label_name!r}")
        if "history_trajectory" not in packet:
            raise ValueError("extraction packet is missing history_trajectory")
        history = global_history_to_standard_local(packet["history_trajectory"])
        trajectory_infos = packet.get("generated_trajectories_info")
        if not isinstance(trajectory_infos, list) or not trajectory_infos:
            raise ValueError("generated_trajectories_info must be a non-empty list")

        for trajectory_index, trajectory in enumerate(trajectory_infos):
            if not isinstance(trajectory, dict):
                raise ValueError(f"generated_trajectories_info[{trajectory_index}] must be a dictionary")
            if "dynamic_conditions" not in trajectory:
                raise ValueError("trajectory is missing dynamic_conditions")
            if "future_trajectory_local_physical" not in trajectory:
                raise ValueError("trajectory is missing future_trajectory_local_physical")
            condition = _require_array(trajectory["dynamic_conditions"], "dynamic_conditions", (6,))
            future = _require_future_trajectory(trajectory["future_trajectory_local_physical"])
            histories.append(history)
            futures.append(future)
            conditions.append(condition)
            labels.append([LABEL_TO_ID[label_name]])
            metadata.append(_packet_metadata(packet, trajectory))

    if not histories:
        raise ValueError("no extraction samples were supplied")

    return {
        "histories_global": torch.from_numpy(np.stack(histories)),
        "futures_std": torch.from_numpy(np.stack(futures)),
        "dynamic_conditions": torch.from_numpy(np.stack(conditions)),
        "semantic_labels": torch.tensor(labels, dtype=torch.long),
        "sample_metadata": metadata,
    }


def load_extraction_packets(input_path: Path) -> List[Dict[str, Any]]:
    """Load the final list written by ``run_data_extraction.py``."""
    if not input_path.is_file():
        raise FileNotFoundError(f"Extraction packet file not found: {input_path}")
    with input_path.open("rb") as stream:
        payload = pickle.load(stream)
    if isinstance(payload, dict):
        return [payload]
    if not isinstance(payload, list):
        raise ValueError(f"Expected a packet or packet list in {input_path}, got {type(payload).__name__}")
    return payload


def process_data_for_training(input_path: Path, output_path: Path) -> Dict[str, Any]:
    """Load one CEM output pickle, validate it, and save the trainer dataset."""
    dataset = build_training_dataset(load_extraction_packets(input_path))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dataset, output_path)
    return dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="navsim_atg_train_final.pkl from CEM extraction")
    parser.add_argument("--output", type=Path, required=True, help="output context_aware_trajectory_dataset.pt")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset = process_data_for_training(args.input, args.output)
    print(
        "Saved Challenger training dataset: "
        f"samples={dataset['histories_global'].shape[0]}, output={args.output}"
    )


if __name__ == "__main__":
    main()
