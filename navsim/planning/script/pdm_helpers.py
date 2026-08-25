# 文件: navsim/planning/script/pdm_helpers.py

from typing import List, Dict
import numpy as np

from nuplan.common.actor_state.state_representation import StateSE2
from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
from nuplan.common.actor_state.tracked_objects import TrackedObject
from nuplan.common.actor_state.oriented_box import OrientedBox
from nuplan.planning.scenario_builder.abstract_scenario import AbstractScenario
from nuplan.planning.simulation.observation.observation_type import DetectionsTracks

from navsim.planning.simulation.planner.pdm_planner.observation.pdm_observation import PDMObservation
from navsim.planning.simulation.planner.pdm_planner.observation.pdm_occupancy_map import PDMOccupancyMap

def build_correct_observation(scenario: AbstractScenario, pdm_observation_template: PDMObservation) -> PDMObservation:
    """
    手动、正确地为对抗场景构建一个功能完整的 PDMObservation 对象。
    :param scenario: 包含对抗轨迹的 NavSimScenario 对象。
    :param pdm_observation_template: 一个模板对象，用于获取配置参数如 _observation_samples。
    :return: 一个填充了正确数据的新的 PDMObservation 对象。
    """
    scene_obj = getattr(scenario, '_scene', None)
    if not scene_obj:
        raise ValueError("The provided scenario object does not have a '_scene' attribute.")

    # 创建一个新的、干净的 PDMObservation 实例
    new_observation = PDMObservation(
        trajectory_sampling=pdm_observation_template._trajectory_sampling,
        proposal_sampling=pdm_observation_template._proposal_sampling,
        map_radius=pdm_observation_template._map_radius
    )

    # --- 以下逻辑是重写的、正确的 update_replay ---
    detection_tracks: List[DetectionsTracks] = []
    unique_objects: Dict[str, TrackedObject] = {}
    
    iteration_index = scene_obj.scene_metadata.num_history_frames - 1

    for i in range(pdm_observation_template._observation_samples + 1):
        frame_idx = iteration_index + i
        if frame_idx >= len(scene_obj.frames):
            break
        
        current_frame = scene_obj.frames[frame_idx]
        
        tracked_objects_list = []
        for agent_idx, track_token in enumerate(current_frame.annotations.track_tokens):
            box_7d = current_frame.annotations.boxes[agent_idx]
            velocity_3d = current_frame.annotations.velocity_3d[agent_idx]
            object_type_str = current_frame.annotations.names[agent_idx]
            
            center_pose = StateSE2(x=box_7d[0], y=box_7d[1], heading=box_7d[6])
            oriented_box_obj = OrientedBox(center=center_pose, length=box_7d[3], width=box_7d[4], height=box_7d[5])

            try:
                object_type = next(t for t in TrackedObjectType if t.name.lower() in object_type_str.lower())
            except StopIteration:
                object_type = TrackedObjectType.UNKNOWN
            
            # 创建一个临时的、符合 TrackedObject 结构的 "模拟" 对象或字典
            # 因为 TrackedObject 的实例化可能有问题，我们只创建评分器需要的部分
            tracked_object = TrackedObject(
                tracked_object_type=object_type,
                box=oriented_box_obj,
                velocity=velocity_3d,
                track_token=track_token
            )
            tracked_objects_list.append(tracked_object)

            if track_token not in unique_objects:
                unique_objects[track_token] = tracked_object

        detection_track = DetectionsTracks(tracked_objects=tracked_objects_list)
        detection_tracks.append(detection_track)

    # 手动构建 occupancy_maps
    occupancy_maps: List[PDMOccupancyMap] = []
    for detection_track in detection_tracks:
        tokens, polygons = [], []
        for tracked_object in detection_track.tracked_objects:
            tokens.append(tracked_object.track_token)
            polygons.append(tracked_object.box.geometry)
        occupancy_maps.append(PDMOccupancyMap(tokens, np.array(polygons, dtype=object)))

    # 填充
    expected_len = pdm_observation_template._observation_samples + 1
    if len(occupancy_maps) < expected_len:
        # ... (填充逻辑) ...
        pad_len = expected_len - len(occupancy_maps)
        last_map = occupancy_maps[-1] if occupancy_maps else PDMOccupancyMap([], np.array([], dtype=object))
        occupancy_maps.extend([last_map] * pad_len)


    # --- 将所有必需的属性手动设置到新创建的 observation 对象上 ---
    new_observation._occupancy_maps = occupancy_maps
    new_observation._unique_objects = unique_objects
    new_observation._collided_track_ids = []  # 初始化为空列表，这是 scorer 所需要的
    new_observation._initialized = True

    return new_observation