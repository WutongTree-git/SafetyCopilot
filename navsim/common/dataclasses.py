from __future__ import annotations

import io
import os
import traceback
from pathlib import Path
import numpy as np
import numpy.typing as npt
from PIL import Image

from navsim.planning.simulation.planner.pdm_planner.utils.pdm_geometry_utils import (
    convert_absolute_to_relative_se2_array,
)

from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
from nuplan.common.actor_state.state_representation import StateSE2
from nuplan.common.maps.abstract_map import AbstractMap
from nuplan.common.maps.nuplan_map.map_factory import get_maps_api
from nuplan.database.maps_db.gpkg_mapsdb import MAP_LOCATIONS
from nuplan.database.utils.pointclouds.lidar import LidarPointCloud

from pyquaternion import Quaternion
from dataclasses import dataclass, asdict, field
from typing import Any, Dict, List, Optional, Tuple, BinaryIO, Union
import copy


NAVSIM_INTERVAL_LENGTH: float = 0.5
OPENSCENE_DATA_ROOT = os.environ.get("OPENSCENE_DATA_ROOT")
NUPLAN_MAPS_ROOT = os.environ.get("NUPLAN_MAPS_ROOT")


@dataclass
##########################表示单个相机的数据，包含图像、传感器到激光雷达的变换矩阵、内参和畸变参数######################
class Camera:
    image: Optional[npt.NDArray[np.float32]] = None

    sensor2lidar_rotation: Optional[npt.NDArray[np.float32]] = None
    sensor2lidar_translation: Optional[npt.NDArray[np.float32]] = None
    intrinsics: Optional[npt.NDArray[np.float32]] = None
    distortion: Optional[npt.NDArray[np.float32]] = None



@dataclass
##########################表示一组相机（8 个)#######################################################################
class Cameras:

    cam_f0: Camera
    cam_l0: Camera
    cam_l1: Camera
    cam_l2: Camera
    cam_r0: Camera
    cam_r1: Camera
    cam_r2: Camera
    cam_b0: Camera

    @classmethod
    def from_camera_dict(
        cls,
        sensor_blobs_path: Path,
        camera_dict: Dict[str, Any],
        sensor_names: List[str],
    ) -> Cameras:

        data_dict: Dict[str, Camera] = {}
        for camera_name in camera_dict.keys():
            camera_identifier = camera_name.lower()
            if camera_identifier in sensor_names:
                image_path = sensor_blobs_path / camera_dict[camera_name]["data_path"]
                data_dict[camera_identifier] = Camera(
                    image=np.array(Image.open(image_path)),
                    sensor2lidar_rotation=camera_dict[camera_name]["sensor2lidar_rotation"],
                    sensor2lidar_translation=camera_dict[camera_name]["sensor2lidar_translation"],
                    intrinsics=camera_dict[camera_name]["cam_intrinsic"],
                    distortion=camera_dict[camera_name]["distortion"],
                )
            else:
                data_dict[camera_identifier] = Camera()  # empty camera

        return Cameras(
            cam_f0=data_dict["cam_f0"],
            cam_l0=data_dict["cam_l0"],
            cam_l1=data_dict["cam_l1"],
            cam_l2=data_dict["cam_l2"],
            cam_r0=data_dict["cam_r0"],
            cam_r1=data_dict["cam_r1"],
            cam_r2=data_dict["cam_r2"],
            cam_b0=data_dict["cam_b0"],
        )


@dataclass
class Lidar:

    # NOTE:
    # merged lidar point cloud as (6,n) float32 array with n points
    # first axis: (x, y, z, intensity, ring, lidar_id), see LidarIndex
    lidar_pc: Optional[npt.NDArray[np.float32]] = None

    @staticmethod
    def _load_bytes(lidar_path: Path) -> BinaryIO:
        with open(lidar_path, "rb") as fp:
            return io.BytesIO(fp.read())

    @classmethod
    def from_paths(
        cls,
        sensor_blobs_path: Path,
        lidar_path: Path,
        sensor_names: List[str],
    ) -> Lidar:

        # NOTE: this could be extended to load specific LiDARs in the merged pc
        if "lidar_pc" in sensor_names:
            global_lidar_path = sensor_blobs_path / lidar_path
            lidar_pc = LidarPointCloud.from_buffer(cls._load_bytes(global_lidar_path), "pcd").points
            return Lidar(lidar_pc)
        return Lidar()  # empty lidar


@dataclass
class EgoStatus:

    ego_pose: npt.NDArray[np.float64]
    ego_velocity: npt.NDArray[np.float32]
    ego_acceleration: npt.NDArray[np.float32]
    driving_command: npt.NDArray[np.int]
    in_global_frame: bool = False  # False for AgentInput


@dataclass
class AgentInput:

    ego_statuses: List[EgoStatus]
    cameras: List[Cameras]
    lidars: List[Lidar]

    @classmethod
    ##############################表示代理（自车）的输入数据，包含历史帧的状态、相机和激光雷达数据###################################
    def from_scene_dict_list(
        cls,
        scene_dict_list: List[Dict],
        sensor_blobs_path: Path,
        num_history_frames: int,
        sensor_config: SensorConfig,
        use_fut_frames: bool = False,
    ) -> AgentInput:
        assert len(scene_dict_list) > 0, "Scene list is empty!"

        global_ego_poses = []
        for frame_idx in range(num_history_frames):
            ego_translation = scene_dict_list[frame_idx]["ego2global_translation"]
            ego_quaternion = Quaternion(*scene_dict_list[frame_idx]["ego2global_rotation"])
            global_ego_pose = np.array(
                [ego_translation[0], ego_translation[1], ego_quaternion.yaw_pitch_roll[0]],
                dtype=np.float64,
            )
            global_ego_poses.append(global_ego_pose)

        local_ego_poses = convert_absolute_to_relative_se2_array(
            StateSE2(*global_ego_poses[-1]), np.array(global_ego_poses, dtype=np.float64)
        )

        ego_statuses: List[EgoStatus] = []
        cameras: List[EgoStatus] = []
        lidars: List[Lidar] = []

        if use_fut_frames:
            num_future_frames = 10
            len_frame = num_history_frames + num_future_frames # num_future_frames=10
        else:
            len_frame = num_history_frames

        for frame_idx in range(len_frame):
            if frame_idx < num_history_frames:
                ego_dynamic_state = scene_dict_list[frame_idx]["ego_dynamic_state"]
                ego_status = EgoStatus(
                    ego_pose=np.array(local_ego_poses[frame_idx], dtype=np.float32),
                    ego_velocity=np.array(ego_dynamic_state[:2], dtype=np.float32),
                    ego_acceleration=np.array(ego_dynamic_state[2:], dtype=np.float32),
                    driving_command=scene_dict_list[frame_idx]["driving_command"],
                )
                ego_statuses.append(ego_status)

            sensor_names = sensor_config.get_sensors_at_iteration(frame_idx)
            cameras.append(
                Cameras.from_camera_dict(
                    sensor_blobs_path=sensor_blobs_path,
                    camera_dict=scene_dict_list[frame_idx]["cams"],
                    sensor_names=sensor_names,
                )
            )

            lidars.append(
                Lidar.from_paths(
                    sensor_blobs_path=sensor_blobs_path,
                    lidar_path=Path(scene_dict_list[frame_idx]["lidar_path"]),
                    sensor_names=sensor_names,
                )
            )

        return AgentInput(ego_statuses, cameras, lidars)

    # def get_agent_input(self, use_fut_frames=False) -> AgentInput:

    #     local_ego_poses = self.get_history_trajectory().poses
    #     ego_statuses: List[EgoStatus] = []
    #     cameras: List[Cameras] = []
    #     lidars: List[Lidar] = []

    #     if use_fut_frames:
    #         len_frame = self.scene_metadata.num_history_frames + self.scene_metadata.num_future_frames
    #     else:
    #         len_frame = self.scene_metadata.num_history_frames

    #     for frame_idx in range(len_frame):
    #         frame_ego_status = self.frames[frame_idx].ego_status

    #         if frame_idx < self.scene_metadata.num_history_frames:
    #             ego_statuses.append(
    #                 EgoStatus(
    #                     ego_pose=local_ego_poses[frame_idx],
    #                     ego_velocity=frame_ego_status.ego_velocity,
    #                     ego_acceleration=frame_ego_status.ego_acceleration,
    #                     driving_command=frame_ego_status.driving_command,
    #                 )
    #             )
    #         cameras.append(self.frames[frame_idx].cameras)
    #         lidars.append(self.frames[frame_idx].lidar)

    #     return AgentInput(ego_statuses, cameras, lidars)




#########################################################表示场景中的物体标注（例如其他车辆、行人）######################################
@dataclass
class Annotations:

    boxes: npt.NDArray[np.float32]
    names: List[str]
    velocity_3d: npt.NDArray[np.float32]
    instance_tokens: List[str]
    track_tokens: List[str]

    def __post_init__(self):
        annotation_lengths: Dict[str, int] = {
            attribute_name: len(attribute) for attribute_name, attribute in vars(self).items()
        }
        assert (
            len(set(annotation_lengths.values())) == 1
        ), f"Annotations expects all attributes to have equal length, but got {annotation_lengths}"


@dataclass
class Trajectory:
    poses: npt.NDArray[np.float32]  # local coordinates
    trajectory_sampling: TrajectorySampling = TrajectorySampling(
        time_horizon=4, interval_length=0.5
    )

    def __post_init__(self):
        assert (
            self.poses.ndim == 2
        ), "Trajectory poses should have two dimensions for samples and poses."
        assert (
            self.poses.shape[0] == self.trajectory_sampling.num_poses
        ), "Trajectory poses and sampling have unequal number of poses."
        assert self.poses.shape[1] == 3, "Trajectory requires (x, y, heading) at last dim."


@dataclass
class SceneMetadata:
    log_name: str
    scene_token: str
    map_name: str
    initial_token: str

    num_history_frames: int
    num_future_frames: int


#################################################场景中的一帧数据###############################################################
@dataclass
class Frame:

    token: str
    timestamp: int
    roadblock_ids: List[str]
    traffic_lights: List[Tuple[str, bool]]
    annotations: Annotations

    ego_status: EgoStatus
    lidar: Lidar
    cameras: Cameras



################################################表示完整的场景，包含元数据、地图 API 和帧列表#######################################
@dataclass
class Scene:

    # Ground truth information
    scene_metadata: SceneMetadata
    map_api: AbstractMap
    frames: List[Frame]

    def get_future_trajectory(self, 
                        num_trajectory_frames: Optional[int] = None, 
                        frame_offset = 0
                    ) -> Trajectory:

        if num_trajectory_frames is None:
            num_trajectory_frames = self.scene_metadata.num_future_frames

        start_frame_idx = self.scene_metadata.num_history_frames - 1 + frame_offset

        global_ego_poses = []
        for frame_idx in range(start_frame_idx, start_frame_idx + num_trajectory_frames + 1):
            global_ego_poses.append(self.frames[frame_idx].ego_status.ego_pose)

        local_ego_poses = convert_absolute_to_relative_se2_array(
            StateSE2(*global_ego_poses[0]), np.array(global_ego_poses[1:], dtype=np.float64)
        )

        return Trajectory(
            local_ego_poses,
            TrajectorySampling(
                num_poses=len(local_ego_poses),
                interval_length=NAVSIM_INTERVAL_LENGTH,
            ),
        )

    def get_history_trajectory(self, num_trajectory_frames: Optional[int] = None) -> Trajectory:

        if num_trajectory_frames is None:
            num_trajectory_frames = self.scene_metadata.num_history_frames

        global_ego_poses = []
        for frame_idx in range(num_trajectory_frames):
            global_ego_poses.append(self.frames[frame_idx].ego_status.ego_pose)

        origin = StateSE2(*global_ego_poses[-1])
        local_ego_poses = convert_absolute_to_relative_se2_array(
            origin, np.array(global_ego_poses, dtype=np.float64)
        )

        return Trajectory(
            local_ego_poses,
            TrajectorySampling(
                num_poses=len(local_ego_poses),
                interval_length=NAVSIM_INTERVAL_LENGTH,
            ),
        )

    def get_agent_input(self, use_fut_frames=False) -> AgentInput:

        local_ego_poses = self.get_history_trajectory().poses
        ego_statuses: List[EgoStatus] = []
        cameras: List[Cameras] = []
        lidars: List[Lidar] = []

        if use_fut_frames:
            len_frame = self.scene_metadata.num_history_frames + self.scene_metadata.num_future_frames
        else:
            len_frame = self.scene_metadata.num_history_frames

        for frame_idx in range(len_frame):
            frame_ego_status = self.frames[frame_idx].ego_status

            if frame_idx < self.scene_metadata.num_history_frames:
                ego_statuses.append(
                    EgoStatus(
                        ego_pose=local_ego_poses[frame_idx],
                        ego_velocity=frame_ego_status.ego_velocity,
                        ego_acceleration=frame_ego_status.ego_acceleration,
                        driving_command=frame_ego_status.driving_command,
                    )
                )
            cameras.append(self.frames[frame_idx].cameras)
            lidars.append(self.frames[frame_idx].lidar)

        return AgentInput(ego_statuses, cameras, lidars)

    #========================== (*** 新增：三个核心的辅助方法 ***) =========================================
    # NEW: 添加自定义属性，确保在copy时持久化
    injected_agent_id: Optional[str] = field(default=None)
    #<<< CORE FIX (V12): ONLY store GLOBAL trajectories as the source of truth >>>
    injected_trajectory: Optional[Trajectory] = field(default=None)
    injected_history_global: Optional[np.ndarray] = field(default=None)
    injected_trajectory_global: Optional[np.ndarray] = field(default=None)
    # <<< END OF FIX >>>

    def copy(self) -> Scene:
        return Scene(
            scene_metadata=self.scene_metadata,
            map_api=self.map_api,
            frames=copy.deepcopy(self.frames),
            injected_agent_id=self.injected_agent_id,
            injected_trajectory_global=copy.deepcopy(self.injected_trajectory_global) if self.injected_trajectory_global is not None else None,
            injected_history_global=copy.deepcopy(self.injected_history_global) if self.injected_history_global is not None else None
        )

    # NEW: 为pickle/copy添加state方法，确保自定义属性复制
    def __getstate__(self):
        state = self.__dict__.copy()
        # 原有：处理map_api
        if hasattr(self, 'map_api'):
            state['map_api'] = None  # 或序列化必要信息，如map_name
        # NEW: 显式序列化自定义属性
        state['injected_agent_id'] = self.injected_agent_id
        state['injected_trajectory'] = {
            'poses': self.injected_trajectory.poses.copy() if self.injected_trajectory else None,
            'trajectory_sampling': self.injected_trajectory.trajectory_sampling if self.injected_trajectory else None
        } if hasattr(self, 'injected_trajectory') else None
        print("PICKLE DEBUG: Getting state - injected_id:", state['injected_agent_id'], "traj poses len:", len(state['injected_trajectory']['poses']) if state['injected_trajectory'] else 0)
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        # 原有：恢复map_api
        if 'map_api' not in state or state['map_api'] is None:
            self.map_api = self._build_map_api(self.scene_metadata.map_name)
        # NEW: 恢复自定义属性
        self.injected_agent_id = state.get('injected_agent_id', None)
        traj_data = state.get('injected_trajectory', None)
        if traj_data and traj_data['poses'] is not None:
            self.injected_trajectory = Trajectory(
                poses=traj_data['poses'],
                trajectory_sampling=traj_data['trajectory_sampling']
            )
            print("PICKLE DEBUG: Setting state - injected_id:", self.injected_agent_id, "traj poses len:", len(self.injected_trajectory.poses))
        else:
            self.injected_trajectory = None


    def get_agent_future_trajectory(self, agent_id: str, start_time_idx: int) -> Trajectory:
        """获取指定agent在指定时间点之后的原始未来轨迹。"""
        future_poses = []
        # 未来从 start_time_idx + 1 开始
        for i in range(start_time_idx + 1, len(self.frames)):
            frame = self.frames[i]
            if agent_id in frame.annotations.track_tokens:
                agent_idx = frame.annotations.track_tokens.index(agent_id)
                pose_7d = frame.annotations.boxes[agent_idx]
                future_poses.append(pose_7d[[0, 1, 6]]) # 提取 x, y, heading
        
        # 确保我们返回的是一个有10个点的轨迹，如果原始轨迹不足，则用最后一个点填充
        num_poses_found = len(future_poses)
        if num_poses_found < self.scene_metadata.num_future_frames:
            if num_poses_found > 0:
                last_pose = future_poses[-1]
                for _ in range(self.scene_metadata.num_future_frames - num_poses_found):
                    future_poses.append(last_pose)
            else: # 如果未来完全找不到这个agent，返回一个零轨迹
                future_poses = np.zeros((self.scene_metadata.num_future_frames, 3))
                
        return Trajectory(poses=np.array(future_poses))

    # def get_scene_with_injected_trajectory(self, agent_id_to_inject: str, start_time_idx: int, injected_poses_global: np.ndarray) -> Scene:
    #     # <<< ROBUST INJECTION FUNCTION (V2) >>>
    #     try:
    #         print(f"INJECT START: Injecting GLOBAL poses for agent {agent_id_to_inject} from frame {start_time_idx}, poses shape={injected_poses_global.shape}")
    #         new_scene = self.copy()
    #         num_steps_to_inject = min(len(injected_poses_global), new_scene.scene_metadata.num_future_frames)
            
    #         start_frame = new_scene.frames[start_time_idx]
    #         if agent_id_to_inject in start_frame.annotations.track_tokens:
    #             agent_idx_start = start_frame.annotations.track_tokens.index(agent_id_to_inject)
    #             last_known_box_7d = start_frame.annotations.boxes[agent_idx_start].copy()
    #         else:
    #             print(f"INJECT ERROR: Agent missing in start frame! Cannot get size info.")
    #             return new_scene

    #         injected_frames_count = 0
    #         for i in range(num_steps_to_inject):
    #             frame_idx_to_update = start_time_idx + 1 + i
    #             if frame_idx_to_update >= len(new_scene.frames):
    #                 break
                
    #             frame = new_scene.frames[frame_idx_to_update]
    #             pose_to_inject_global_3d = injected_poses_global[i]
                
    #             if agent_id_to_inject in frame.annotations.track_tokens:
    #                 agent_idx = frame.annotations.track_tokens.index(agent_id_to_inject)
    #             else:
    #                 frame.annotations.track_tokens = np.append(frame.annotations.track_tokens, agent_id_to_inject)
    #                 frame.annotations.instance_tokens = np.append(frame.annotations.instance_tokens, "injected")
    #                 frame.annotations.names = np.append(frame.annotations.names, "vehicle")
    #                 frame.annotations.boxes = np.append(frame.annotations.boxes, [last_known_box_7d], axis=0)
    #                 frame.annotations.velocity_3d = np.append(frame.annotations.velocity_3d, [np.zeros(3)], axis=0)
    #                 agent_idx = len(frame.annotations.track_tokens) - 1

    #             frame.annotations.boxes[agent_idx, 0] = pose_to_inject_global_3d[0]
    #             frame.annotations.boxes[agent_idx, 1] = pose_to_inject_global_3d[1]
    #             frame.annotations.boxes[agent_idx, 6] = pose_to_inject_global_3d[2]
                
    #             prev_pose_global = last_known_box_7d if i == 0 else injected_poses_global[i-1]
    #             dt = (frame.timestamp - new_scene.frames[frame_idx_to_update - 1].timestamp) * 1e-9
    #             if dt > 1e-6:
    #                 vx = (pose_to_inject_global_3d[0] - prev_pose_global[0]) / dt
    #                 vy = (pose_to_inject_global_3d[1] - prev_pose_global[1]) / dt
    #                 frame.annotations.velocity_3d[agent_idx] = [vx, vy, 0.0]
                
    #             last_known_box_7d = frame.annotations.boxes[agent_idx].copy()
    #             injected_frames_count += 1
            
    #         new_scene.injected_agent_id = agent_id_to_inject
            
    #         # <<< CORE FIX for AssertionError >>>
    #         # 1. Convert the injected GLOBAL poses to EGO-RELATIVE for storage
    #         ego_future_poses = np.array([f.ego_status.ego_pose for f in new_scene.frames[start_time_idx+1 : start_time_idx+1+num_steps_to_inject]])
    #         injected_poses_ego_relative = global_to_ego_relative(injected_poses_global, ego_future_poses)

    #         # 2. Create a TrajectorySampling object that MATCHES the length of the poses
    #         num_poses_to_store = len(injected_poses_ego_relative)
    #         if num_poses_to_store > 0:
    #             sampling = TrajectorySampling(
    #                 num_poses=num_poses_to_store, 
    #                 interval_length=NAVSIM_INTERVAL_LENGTH # Assuming 0.5s interval
    #             )
    #             new_scene.injected_trajectory = Trajectory(
    #                 poses=injected_poses_ego_relative, 
    #                 trajectory_sampling=sampling # Pass it explicitly
    #             )
    #         else:
    #              new_scene.injected_trajectory = None

    #         print(f"INJECT FINAL: Successfully injected {injected_frames_count} frames.")
    #         return new_scene
            
    #     except Exception as e:
    #         print("INJECT FATAL ERROR in get_scene_with_injected_trajectory:")
    #         traceback.print_exc()
    #         return self

    def get_scene_with_injected_trajectory(self, agent_id_to_inject: str, start_time_idx: int, injected_poses_global: np.ndarray) -> Scene:
        # <<< --- THIS IS THE PROVEN-TO-WORK VERSION FROM YOUR ROLLBACK --- >>>
        try:
            print(f"INJECT START: Injecting GLOBAL poses for agent {agent_id_to_inject} from frame {start_time_idx}, poses shape={injected_poses_global.shape}")
            new_scene = self.copy()
            num_steps_to_inject = min(len(injected_poses_global), new_scene.scene_metadata.num_future_frames)
            
            start_frame = new_scene.frames[start_time_idx]
            if agent_id_to_inject in start_frame.annotations.track_tokens:
                agent_idx_start = start_frame.annotations.track_tokens.index(agent_id_to_inject)
                last_known_box_7d = start_frame.annotations.boxes[agent_idx_start].copy()
            else:
                print(f"INJECT ERROR: Agent missing in start frame!")
                return new_scene

            injected_frames_count = 0
            for i in range(num_steps_to_inject):
                frame_idx_to_update = start_time_idx + 1 + i
                if frame_idx_to_update >= len(new_scene.frames): break
                
                frame = new_scene.frames[frame_idx_to_update]
                pose_to_inject_global_3d = injected_poses_global[i]
                
                if agent_id_to_inject in frame.annotations.track_tokens:
                    agent_idx = frame.annotations.track_tokens.index(agent_id_to_inject)
                else:
                    # Extend annotations if agent disappears
                    frame.annotations.track_tokens = np.append(frame.annotations.track_tokens, agent_id_to_inject)
                    frame.annotations.instance_tokens = np.append(frame.annotations.instance_tokens, "injected")
                    frame.annotations.names = np.append(frame.annotations.names, "vehicle")
                    frame.annotations.boxes = np.append(frame.annotations.boxes, [last_known_box_7d], axis=0)
                    frame.annotations.velocity_3d = np.append(frame.annotations.velocity_3d, [np.zeros(3)], axis=0)
                    agent_idx = len(frame.annotations.track_tokens) - 1

                # Update frame data with GLOBAL poses
                frame.annotations.boxes[agent_idx, [0, 1, 6]] = pose_to_inject_global_3d
                
                prev_pose_global = last_known_box_7d if i == 0 else injected_poses_global[i-1]
                dt = (frame.timestamp - new_scene.frames[frame_idx_to_update - 1].timestamp) * 1e-9
                if dt > 1e-6:
                    vx = (pose_to_inject_global_3d[0] - prev_pose_global[0]) / dt
                    vy = (pose_to_inject_global_3d[1] - prev_pose_global[1]) / dt
                    frame.annotations.velocity_3d[agent_idx] = [vx, vy, 0.0]
                
                last_known_box_7d = frame.annotations.boxes[agent_idx].copy()
                injected_frames_count += 1
            
            new_scene.injected_agent_id = agent_id_to_inject
            
            # --- This part is CRITICAL for plotting and consistency ---
            # 1. Convert the injected GLOBAL poses to EGO-RELATIVE for storage
            ego_future_poses = np.array([f.ego_status.ego_pose for f in new_scene.frames[start_time_idx+1 : start_time_idx+1+num_steps_to_inject]])
            # Ensure we only convert as many poses as we have ego futures
            num_poses_to_store = min(len(injected_poses_global), len(ego_future_poses))
            injected_poses_ego_relative = global_to_ego_relative(injected_poses_global[:num_poses_to_store], ego_future_poses)

            # 2. Create and assign the Trajectory OBJECT
            if num_poses_to_store > 0:
                sampling = TrajectorySampling(
                    num_poses=num_poses_to_store, 
                    interval_length=NAVSIM_INTERVAL_LENGTH
                )
                new_scene.injected_trajectory = Trajectory(
                    poses=injected_poses_ego_relative, 
                    trajectory_sampling=sampling
                )
            # --- End of critical part ---

            print(f"INJECT FINAL: Successfully injected {injected_frames_count} frames.")
            return new_scene
            
        except Exception as e:
            print("INJECT FATAL ERROR in get_scene_with_injected_trajectory:")
            traceback.print_exc()
            return self
    #========================================================================================================

    @classmethod
    def _build_map_api(cls, map_name: str) -> AbstractMap:
        assert (
            map_name in MAP_LOCATIONS
        ), f"The map name {map_name} is invalid, must be in {MAP_LOCATIONS}"
        return get_maps_api(NUPLAN_MAPS_ROOT, "nuplan-maps-v1.0", map_name)

    @classmethod
    def _build_annotations(
        cls,
        scene_frame: Dict,
    ) -> Annotations:
        return Annotations(
            boxes=scene_frame["anns"]["gt_boxes"],
            names=scene_frame["anns"]["gt_names"],
            velocity_3d=scene_frame["anns"]["gt_velocity_3d"],
            instance_tokens=scene_frame["anns"]["instance_tokens"],
            track_tokens=scene_frame["anns"]["track_tokens"],
        )

    @classmethod
    def _build_ego_status(
        cls,
        scene_frame: Dict,
    ) -> EgoStatus:
        ego_translation = scene_frame["ego2global_translation"]
        ego_quaternion = Quaternion(*scene_frame["ego2global_rotation"])
        global_ego_pose = np.array(
            [ego_translation[0], ego_translation[1], ego_quaternion.yaw_pitch_roll[0]],
            dtype=np.float64,
        )
        ego_dynamic_state = scene_frame["ego_dynamic_state"]
        return EgoStatus(
            ego_pose=global_ego_pose,
            ego_velocity=np.array(ego_dynamic_state[:2], dtype=np.float32),
            ego_acceleration=np.array(ego_dynamic_state[2:], dtype=np.float32),
            driving_command=scene_frame["driving_command"],
            in_global_frame=True,
        )


    ###############################################从帧数据列表构建 Scene###########################################
    @classmethod
    def from_scene_dict_list(
        cls,
        scene_dict_list: List[Dict],
        sensor_blobs_path: Path,
        num_history_frames: int,
        num_future_frames: int,
        sensor_config: SensorConfig,
    ) -> Scene:
        assert len(scene_dict_list) >= 0, "Scene list is empty!"

        scene_metadata = SceneMetadata(
            log_name=scene_dict_list[num_history_frames - 1]["log_name"],
            scene_token=scene_dict_list[num_history_frames - 1]["scene_token"],
            map_name=scene_dict_list[num_history_frames - 1]["map_location"],
            initial_token=scene_dict_list[num_history_frames - 1]["token"],
            num_history_frames=num_history_frames,
            num_future_frames=num_future_frames,
        )
        map_api = cls._build_map_api(scene_metadata.map_name)

        frames: List[Frame] = []
        for frame_idx in range(len(scene_dict_list)):
            global_ego_status = cls._build_ego_status(scene_dict_list[frame_idx])
            annotations = cls._build_annotations(scene_dict_list[frame_idx])

            sensor_names = sensor_config.get_sensors_at_iteration(frame_idx)

            cameras = Cameras.from_camera_dict(
                sensor_blobs_path=sensor_blobs_path,
                camera_dict=scene_dict_list[frame_idx]["cams"],
                sensor_names=sensor_names,
            )

            lidar = Lidar.from_paths(
                sensor_blobs_path=sensor_blobs_path,
                lidar_path=Path(scene_dict_list[frame_idx]["lidar_path"]),
                sensor_names=sensor_names,
            )

            frame = Frame(
                token=scene_dict_list[frame_idx]["token"],
                timestamp=scene_dict_list[frame_idx]["timestamp"],
                roadblock_ids=scene_dict_list[frame_idx]["roadblock_ids"],
                traffic_lights=scene_dict_list[frame_idx]["traffic_lights"],
                annotations=annotations,
                ego_status=global_ego_status,
                lidar=lidar,
                cameras=cameras,
            )
            frames.append(frame)

        return Scene(scene_metadata=scene_metadata, map_api=map_api, frames=frames)


# <<< ADD THIS HELPER FUNCTION INSIDE THE FILE, BUT OUTSIDE THE CLASS >>>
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

@dataclass
class SceneFilter:

    num_history_frames: int = 4
    num_future_frames: int = 10
    frame_interval: Optional[int] = None
    has_route: bool = True

    max_scenes: Optional[int] = None
    log_names: Optional[List[str]] = None
    tokens: Optional[List[str]] = None
    # TODO: expand filter options

    def __post_init__(self):

        if self.frame_interval is None:
            self.frame_interval = self.num_frames  #如果未指定（None），则将其设置为 num_frames（默认 14），意味着场景之间没有重叠。

        assert (
            self.num_history_frames >= 1
        ), "SceneFilter: num_history_frames must greater equal one."
        assert (
            self.num_future_frames >= 0
        ), "SceneFilter: num_future_frames must greater equal zero."
        assert self.frame_interval >= 1, "SceneFilter: frame_interval must greater equal one."

    @property
    def num_frames(self) -> int:
        return self.num_history_frames + self.num_future_frames   #一共是14帧：4+10=14



#########################################################定义传感器加载配置###########################################################
@dataclass
class SensorConfig:

    # 每个传感器（8 个相机 + 1 个激光雷达）可以是 bool（是否加载）或 List[int]（指定帧索引）
    cam_f0: Union[bool, List[int]]
    cam_l0: Union[bool, List[int]]
    cam_l1: Union[bool, List[int]]
    cam_l2: Union[bool, List[int]]
    cam_r0: Union[bool, List[int]]
    cam_r1: Union[bool, List[int]]
    cam_r2: Union[bool, List[int]]
    cam_b0: Union[bool, List[int]]
    lidar_pc: Union[bool, List[int]]


    #返回指定帧的传感器名称列表
    def get_sensors_at_iteration(self, iteration: int) -> List[str]:
        sensors_at_iteration: List[str] = []
        for sensor_name, sensor_include in asdict(self).items():
            if isinstance(sensor_include, bool) and sensor_include:
                sensors_at_iteration.append(sensor_name)
            elif isinstance(sensor_include, list) and iteration in sensor_include:
                sensors_at_iteration.append(sensor_name)

        return sensors_at_iteration




    @classmethod
    def build_cam_f0_only(cls, include: Union[bool, List[int]] = True) -> SensorConfig:
        return SensorConfig(
            cam_f0=include,
            # cam_f0=True,
            cam_l0=False,
            cam_l1=False,
            cam_l2=False,
            cam_r0=False,
            cam_r1=False,
            cam_r2=False,
            cam_b0=False,
            lidar_pc=False,
        )
    
    @classmethod
    def build_lidar_only(cls, include: Union[bool, List[int]] = True) -> SensorConfig:
        return SensorConfig(
            cam_f0=False,
            cam_l0=False,
            cam_l1=False,
            cam_l2=False,
            cam_r0=False,
            cam_r1=False,
            cam_r2=False,
            cam_b0=False,
            lidar_pc=include,
        )
    
    @classmethod
    def build_tfu_sensors(cls, include: Union[bool, List[int]] = True) -> SensorConfig:
        return SensorConfig(
            cam_f0=include,
            cam_l0=include,
            cam_l1=False,
            cam_l2=False,
            cam_r0=include,
            cam_r1=False,
            cam_r2=False,
            cam_b0=False,
            lidar_pc=include,
        )
    
    @classmethod
    def build_no_sensors(cls) -> SensorConfig:
        return cls.build_all_sensors(include=False)

    @classmethod
    def build_all_sensors(cls, include: Union[bool, List[int]] = True) -> SensorConfig:
        return SensorConfig(
            cam_f0=include,
            cam_l0=include,
            cam_l1=include,
            cam_l2=include,
            cam_r0=include,
            cam_r1=include,
            cam_r2=include,
            cam_b0=include,
            lidar_pc=include,
        )



@dataclass
class PDMResults:
    no_at_fault_collisions: float
    drivable_area_compliance: float
    driving_direction_compliance: float
    ego_progress: float
    time_to_collision_within_bound: float
    comfort: float
    score: float
