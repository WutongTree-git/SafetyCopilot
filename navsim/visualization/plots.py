from typing import Any, Callable, List, Tuple, Optional
import matplotlib.pyplot as plt
from tqdm import tqdm
from PIL import Image
import io
from typing import Dict, Union, List
from pathlib import Path
from matplotlib import cm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from navsim.common.dataclasses import Trajectory

from navsim.common.dataclasses import Scene
from navsim.visualization.config import BEV_PLOT_CONFIG, TRAJECTORY_CONFIG, CAMERAS_PLOT_CONFIG
from navsim.agents.abstract_agent import AbstractAgent
from navsim.visualization.bev import add_configured_bev_on_ax, add_trajectory_to_bev_ax, add_configured_bev_on_ax_with_highlight
from navsim.visualization.camera import (
    add_annotations_to_camera_ax,
    add_lidar_to_camera_ax,
    add_camera_ax,
)
from navsim.planning.simulation.planner.pdm_planner.utils.pdm_geometry_utils import (
    convert_absolute_to_relative_se2_array,
)
from nuplan.common.actor_state.state_representation import StateSE2
import numpy as np
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
from navsim.planning.simulation.planner.pdm_planner.observation.pdm_observation import PDMObservation
from shapely.plotting import plot_polygon # 需要导入这个

#TODO:
# print('larger figure margin to 128')
# BEV_PLOT_CONFIG["figure_margin"] = (128, 128)

def configure_bev_ax(ax: plt.Axes) -> plt.Axes:
    """
    Configure the plt ax object for birds-eye-view plots
    :param ax: matplotlib ax object
    :return: configured ax object
    """

    margin_x, margin_y = BEV_PLOT_CONFIG["figure_margin"]
    ax.set_aspect("equal")

    # NOTE: x forward, y sideways
    ax.set_xlim(-margin_y / 2, margin_y / 2)
    ax.set_ylim(-margin_x / 2, margin_x / 2)

    # # NOTE: left is y positive, right is y negative
    # ax.invert_xaxis()

    # ax.set_aspect("equal")
    # ax.set_xlim(-64, 64)  # 左右64米
    # ax.set_ylim(-64, 64)  # 前方64米，从-64开始到64
    ax.invert_xaxis()  # 保持 x 轴方向（左正右负）

    return ax


def configure_ax(ax: plt.Axes) -> plt.Axes:
    """
    Configure the ax object for general plotting
    :param ax: matplotlib ax object
    :return: ax object without a,y ticks
    """
    ax.set_xticks([])
    ax.set_yticks([])
    return ax


def configure_all_ax(ax: List[List[plt.Axes]]) -> List[List[plt.Axes]]:
    """
    Iterates through 2D ax list/array to apply configurations
    :param ax: 2D list/array of matplotlib ax object
    :return: configure axes
    """
    for i in range(len(ax)):
        for j in range(len(ax[i])):
            configure_ax(ax[i][j])

    return ax


def plot_bev_frame(scene: Scene, frame_idx: int) -> Tuple[plt.Figure, plt.Axes]:
    """
    General plot for birds-eye-view visualization
    :param scene: navsim scene dataclass
    :param frame_idx: index of selected frame
    :return: figure and ax object of matplotlib
    """
    fig, ax = plt.subplots(1, 1, figsize=BEV_PLOT_CONFIG["figure_size"])
    add_configured_bev_on_ax(ax, scene.map_api, scene.frames[frame_idx])
    configure_bev_ax(ax)
    configure_ax(ax)

    # # 强制设置坐标轴范围（必须添加此行）
    # ax.set_xlim(-4, 4)
    # ax.set_ylim(0, 16)

    return fig, ax


##########################################绘制单一最佳轨迹############################################
def plot_bev_with_agent(scene: Scene, agent: AbstractAgent) -> Tuple[plt.Figure, plt.Axes]:
    """
    Plots agent and human trajectory in birds-eye-view visualization
    :param scene: navsim scene dataclass
    :param agent: navsim agent
    :return: figure and ax object of matplotlib
    """

    human_trajectory = scene.get_future_trajectory()
    require_scene = agent.requires_scene if hasattr(agent, "requires_scene") else False
    if require_scene:
        agent_trajectory = agent.compute_trajectory(scene.get_agent_input(), scene)
    else:
        agent_trajectory = agent.compute_trajectory(scene.get_agent_input())

    frame_idx = scene.scene_metadata.num_history_frames - 1
    fig, ax = plt.subplots(1, 1, figsize=BEV_PLOT_CONFIG["figure_size"])
    add_configured_bev_on_ax(ax, scene.map_api, scene.frames[frame_idx])
    add_trajectory_to_bev_ax(ax, human_trajectory, TRAJECTORY_CONFIG["human"])
    add_trajectory_to_bev_ax(ax, agent_trajectory, TRAJECTORY_CONFIG["agent"])
    configure_bev_ax(ax)
    configure_ax(ax)

    return fig, ax

TAB_10: Dict[int, str] = {
    0: "#1f77b4",
    1: "#ff7f0e",
    2: "#2ca02c",
    3: "#d62728",
    4: "#9467bd",
    5: "#8c564b",
    6: "#e377c2",
    7: "#7f7f7f",
    8: "#bcbd22",
    9: "#17becf",
}


NEW_TAB_10: Dict[int, str] = {
    0: "#4e79a7",  # blue
    1: "#f28e2b",  # orange
    2: "#e15759",  # red
    3: "#76b7b2",  # cyan
    4: "#59a14f",  # green
    5: "#edc948",  # yellow
    6: "#b07aa1",  # violet
    7: "#ff9da7",
    8: "#9c755f",
    9: "#bab0ac",
}


ELLIS_5: Dict[int, str] = {
    0: "#DE7061",  # red
    1: "#B0E685",  # green
    2: "#4AC4BD",  # cyan
    3: "#E38C47",  # orange
    4: "#699CDB",  # blue
}

TRAJECTORY_WITH_CANDIDATES_CONFIG: Dict[str, Any] = {
    "human": {
        "fill_color": NEW_TAB_10[4],
        "fill_color_alpha": 1.0,
        "line_color": NEW_TAB_10[4],
        "line_color_alpha": 1.0,
        "line_width": 2.0,
        "line_style": "-",
        "marker": "o",
        "marker_size": 5,
        "marker_edge_color": "black",
        "zorder": 3,
    },
    "agent": {
        "fill_color": ELLIS_5[0],
        "fill_color_alpha": 1.0,
        "line_color": ELLIS_5[0],
        "line_color_alpha": 1.0,
        "line_width": 2.0,
        "line_style": "-",
        "marker": "o",
        "marker_size": 5,
        "marker_edge_color": "black",
        "zorder": 3,
    },
    "candidates": {
        "line_color": "yellow",               # 低分轨迹的基础颜色
        "line_color_alpha": 0.5,              # 低分轨迹的透明度
        "line_width": 2.0,
        "line_style": "--",
        "zorder": 2,
        "score_threshold": 0.5,               # 分数阈值，用于筛选轨迹
        "colormap": "plasma",                 # 颜色映射方案
        "line_alpha": 1.0,                    # 高分轨迹的透明度系数
        "low_score_color": "gray",            # 低分轨迹的颜色
        "low_score_alpha": 0.3,               # 低分轨迹的透明度
    }
}



##################################绘制所有轨迹候选#############################################
def plot_bev_with_agent_and_traj_candidates(scene: Scene, agent: AbstractAgent,ax: plt.Axes = None, 
    all_traj_candidates: np.ndarray = None, 
    scores: np.ndarray = None) -> Tuple[plt.Figure, plt.Axes]:
    """
    Plots agent and human trajectory with candidates in birds-eye-view visualization
    :param scene: navsim scene dataclass
    :param agent: navsim agent
    :param ax: matplotlib axes object (optional)
    :param all_traj_candidates: array of trajectory candidates
    :param scores: scores for trajectory candidates
    :return: figure and ax object of matplotlib
    """

    if ax is None:
        fig, ax = plt.subplots(1, 1, figsize=BEV_PLOT_CONFIG["figure_size"])
    else:
        fig = ax.get_figure()

    human_trajectory = scene.get_future_trajectory()
    agent_trajectory, all_traj_candidates, final_scores, im_rewards = agent.compute_trajectory_with_vis(scene.get_agent_input())

    frame_idx = scene.scene_metadata.num_history_frames - 1
    # fig, ax = plt.subplots(1, 1, figsize=BEV_PLOT_CONFIG["figure_size"])
    add_configured_bev_on_ax(ax, scene.map_api, scene.frames[frame_idx])
    
    # Add all trajectory candidates to the plot
    add_trajectory_candidates_to_bev_ax(ax, all_traj_candidates, final_scores, TRAJECTORY_WITH_CANDIDATES_CONFIG["candidates"])
    
    # Add the selected agent trajectory to the plot
    # add_trajectory_to_bev_ax(ax, agent_trajectory, TRAJECTORY_WITH_CANDIDATES_CONFIG["agent"])
    
    # Add human trajectory to the plot
    add_trajectory_to_bev_ax(ax, human_trajectory, TRAJECTORY_WITH_CANDIDATES_CONFIG["human"])
    
    configure_bev_ax(ax)
    configure_ax(ax)

    return fig, ax






##########################################未来BEV语义地图#################################################
from navsim.visualization.bev import add_configured_bev_on_ax, add_semantic_map_to_bev_ax
from navsim.visualization.config import BEV_PLOT_CONFIG

def plot_bev_with_future_semantic_map(scene: Scene, fut_bev_semantic_map: np.ndarray, frame_idx: int, future_step: int = 0) -> tuple[plt.Figure, plt.Axes]:
    """
    Plots the BEV visualization with a future semantic map overlay.
    
    :param scene: NavSim scene dataclass.
    :param fut_bev_semantic_map: Future BEV semantic map, shape [num_future_steps, H, W, num_classes].
    :param frame_idx: Index of the current frame.
    :param future_step: Index of the future time step to visualize.
    :return: Matplotlib figure and axes objects.
    """
    fig, ax = plt.subplots(1, 1, figsize=BEV_PLOT_CONFIG["figure_size"])
    
    human_trajectory = scene.get_future_trajectory()
    # Draw current BEV map as background
    add_configured_bev_on_ax(ax, scene.map_api, scene.frames[frame_idx])
    
    # Draw future semantic map
    semantic_map = fut_bev_semantic_map[future_step]  # Shape: [H, W, num_classes]
    add_semantic_map_to_bev_ax(ax, semantic_map)

    # Add human trajectory to the plot
    add_trajectory_to_bev_ax(ax, human_trajectory, TRAJECTORY_WITH_CANDIDATES_CONFIG["human"])
    
    # Configure axes
    configure_bev_ax(ax)
    configure_ax(ax)
    
    # Add title
    ax.set_title(f"Future BEV Semantic Map (Step {future_step})")
    
    return fig, ax











def add_trajectory_candidates_to_bev_ax(
        ax: plt.Axes, 
        all_trajectories: np.ndarray, 
        scores: np.ndarray, 
        config: Dict[str, Any]
    ) -> plt.Axes:
    """
    Add all trajectory candidates to the plot, with color intensity representing their scores.
    :param ax: matplotlib ax object
    :param all_trajectories: numpy array of shape [256, 8, 3] containing all trajectory candidates
    :param scores: numpy array of shape [256] containing scores for each trajectory
    :param config: dictionary with plot parameters for 'candidates'
    :return: ax with plot
    """
    # 获取阈值
    threshold = config.get("score_threshold", 0.0)
    
    # 筛选分数大于阈值的轨迹
    valid_indices = scores > threshold
    if not np.any(valid_indices):
        print("No trajectories exceed the score threshold.")
        return ax

    # 仅使用分数大于阈值的轨迹来计算归一化分数
    valid_scores = scores[valid_indices]
    normalized_scores = (valid_scores - valid_scores.min()) / (valid_scores.max() - valid_scores.min())
    
    # 获取颜色映射
    cmap_name = config.get("colormap", "viridis")
    cmap = cm.get_cmap(cmap_name)
    norm = plt.Normalize(vmin=valid_scores.min(), vmax=valid_scores.max())
    
    # 遍历所有轨迹
    for i, trajectory in enumerate(all_trajectories):
        poses = np.concatenate([np.array([[0, 0]]), trajectory[:, :2]])

        if scores[i] > threshold:
            # 获取归一化分数并映射到颜色
            color = cmap(norm(scores[i]))
            # 获取归一化分数对应的alpha值
            normalized_score = (scores[i] - valid_scores.min()) / (valid_scores.max() - valid_scores.min())
            alpha = np.clip(normalized_score * config.get("line_alpha", 1.0), 0, 1)
        else:
            # # 对于低于阈值的轨迹，使用更轻微透明的颜色
            # color = "#A3B8C8"  # A soft, light blue color for low-scoring trajectories
            # alpha = config.get("low_score_alpha", 0.2)  # Lower alpha for more transparency

            color = "#d3d3d3"  # 淡灰色
            alpha = 0.4  # 更低的透明度
        
        ax.plot(
            poses[:, 1],
            poses[:, 0],
            color=color,
            alpha=alpha,
            linewidth=config.get("line_width", 1.0),
            linestyle=config.get("line_style", "-"),
            zorder=config.get("zorder", 1),
        )
    
    # 添加颜色条（仅当有高分轨迹时）
    if np.any(valid_indices):
        sm = cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])  # 仅用于颜色条
        cbar = plt.colorbar(sm, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label('Trajectory Score')
    
    return ax


def plot_cameras_frame(scene: Scene, frame_idx: int) -> Tuple[plt.Figure, Any]:
    """
    Plots 8x cameras and birds-eye-view visualization in 3x3 grid
    :param scene: navsim scene dataclass
    :param frame_idx: index of selected frame
    :return: figure and ax object of matplotlib
    """

    frame = scene.frames[frame_idx]
    fig, ax = plt.subplots(3, 3, figsize=CAMERAS_PLOT_CONFIG["figure_size"])

    add_camera_ax(ax[0, 0], frame.cameras.cam_l0)
    add_camera_ax(ax[0, 1], frame.cameras.cam_f0)
    add_camera_ax(ax[0, 2], frame.cameras.cam_r0)

    add_camera_ax(ax[1, 0], frame.cameras.cam_l1)
    add_configured_bev_on_ax(ax[1, 1], scene.map_api, frame)
    add_camera_ax(ax[1, 2], frame.cameras.cam_r1)

    add_camera_ax(ax[2, 0], frame.cameras.cam_l2)
    add_camera_ax(ax[2, 1], frame.cameras.cam_b0)
    add_camera_ax(ax[2, 2], frame.cameras.cam_r2)

    configure_all_ax(ax)
    configure_bev_ax(ax[1, 1])
    fig.tight_layout()
    fig.subplots_adjust(wspace=0.01, hspace=0.01, left=0.01, right=0.99, top=0.99, bottom=0.01)

    return fig, ax


def plot_cameras_frame_with_lidar(scene: Scene, frame_idx: int) -> Tuple[plt.Figure, Any]:
    """
    Plots 8x cameras (including the lidar pc) and birds-eye-view visualization in 3x3 grid
    :param scene: navsim scene dataclass
    :param frame_idx: index of selected frame
    :return: figure and ax object of matplotlib
    """

    frame = scene.frames[frame_idx]
    fig, ax = plt.subplots(3, 3, figsize=CAMERAS_PLOT_CONFIG["figure_size"])

    add_lidar_to_camera_ax(ax[0, 0], frame.cameras.cam_l0, frame.lidar)
    add_lidar_to_camera_ax(ax[0, 1], frame.cameras.cam_f0, frame.lidar)
    add_lidar_to_camera_ax(ax[0, 2], frame.cameras.cam_r0, frame.lidar)

    add_lidar_to_camera_ax(ax[1, 0], frame.cameras.cam_l1, frame.lidar)
    add_configured_bev_on_ax(ax[1, 1], scene.map_api, frame)
    add_lidar_to_camera_ax(ax[1, 2], frame.cameras.cam_r1, frame.lidar)

    add_lidar_to_camera_ax(ax[2, 0], frame.cameras.cam_l2, frame.lidar)
    add_lidar_to_camera_ax(ax[2, 1], frame.cameras.cam_b0, frame.lidar)
    add_lidar_to_camera_ax(ax[2, 2], frame.cameras.cam_r2, frame.lidar)

    configure_all_ax(ax)
    configure_bev_ax(ax[1, 1])
    fig.tight_layout()
    fig.subplots_adjust(wspace=0.01, hspace=0.01, left=0.01, right=0.99, top=0.99, bottom=0.01)

    return fig, ax


def plot_cameras_frame_with_annotations(scene: Scene, frame_idx: int) -> Tuple[plt.Figure, Any]:
    """
    Plots 8x cameras (including the bounding boxes) and birds-eye-view visualization in 3x3 grid
    :param scene: navsim scene dataclass
    :param frame_idx: index of selected frame
    :return: figure and ax object of matplotlib
    """

    frame = scene.frames[frame_idx]
    fig, ax = plt.subplots(3, 3, figsize=CAMERAS_PLOT_CONFIG["figure_size"])

    add_annotations_to_camera_ax(ax[0, 0], frame.cameras.cam_l0, frame.annotations)
    add_annotations_to_camera_ax(ax[0, 1], frame.cameras.cam_f0, frame.annotations)
    add_annotations_to_camera_ax(ax[0, 2], frame.cameras.cam_r0, frame.annotations)

    add_annotations_to_camera_ax(ax[1, 0], frame.cameras.cam_l1, frame.annotations)
    add_configured_bev_on_ax(ax[1, 1], scene.map_api, frame)
    add_annotations_to_camera_ax(ax[1, 2], frame.cameras.cam_r1, frame.annotations)

    add_annotations_to_camera_ax(ax[2, 0], frame.cameras.cam_l2, frame.annotations)
    add_annotations_to_camera_ax(ax[2, 1], frame.cameras.cam_b0, frame.annotations)
    add_annotations_to_camera_ax(ax[2, 2], frame.cameras.cam_r2, frame.annotations)

    configure_all_ax(ax)
    configure_bev_ax(ax[1, 1])
    fig.tight_layout()
    fig.subplots_adjust(wspace=0.01, hspace=0.01, left=0.01, right=0.99, top=0.99, bottom=0.01)

    return fig, ax


def frame_plot_to_pil(
    callable_frame_plot: Callable[[Scene, int], Tuple[plt.Figure, Any]],
    scene: Scene,
    frame_indices: List[int],
) -> List[Image.Image]:
    """
    Plots a frame according to plotting function and return a list of PIL images
    :param callable_frame_plot: callable to plot a single frame
    :param scene: navsim scene dataclass
    :param frame_indices: list of indices to save
    :return: list of PIL images
    """

    images: List[Image.Image] = []

    for frame_idx in tqdm(frame_indices, desc="Rendering frames"):
        fig, ax = callable_frame_plot(scene, frame_idx)

        # Creating PIL image from fig
        buf = io.BytesIO()
        fig.savefig(buf, format="png")
        buf.seek(0)
        images.append(Image.open(buf).copy())

        # close buffer and figure
        buf.close()
        plt.close(fig)

    return images


def frame_plot_to_gif(
    file_name: str,
    callable_frame_plot: Callable[[Scene, int], Tuple[plt.Figure, Any]],
    scene: Scene,
    frame_indices: List[int],
    duration: float = 500,
) -> None:
    """
    Saves a frame-wise plotting function as GIF (hard G)
    :param callable_frame_plot: callable to plot a single frame
    :param scene: navsim scene dataclass
    :param frame_indices: list of indices
    :param file_name: file path for saving to save
    :param duration: frame interval in ms, defaults to 500
    """
    images = frame_plot_to_pil(callable_frame_plot, scene, frame_indices)
    images[0].save(file_name, save_all=True, append_images=images[1:], duration=duration, loop=0)


###################################### 绘制历史轨迹+对抗轨迹+自车轨迹+人类轨迹 ###############################################
def plot_adversarial_evaluation_bev(
    scene: Scene, 
    agent_trajectory: Trajectory,
    replanned_trajectory: Optional[Trajectory] = None # <--- 新增可选参数
) -> Tuple[plt.Figure, plt.Axes]:
    
    # 从 scene 对象中提取所有必要数据
    injected_agent_id = getattr(scene, 'injected_agent_id', None)
    injected_history_global = getattr(scene, 'injected_history_global', None)
    injected_trajectory_global = getattr(scene, 'injected_trajectory_global', None)

    #########################################################
    # manual_global_trajectory = np.array([
    #     [664462.5, 3997393.0, np.deg2rad(90.0)],   # t=1: Y增加约5米, X增加约0.5米, 朝向开始轻微右转
    #     [664463.3, 3997398.0, np.deg2rad(87.0)],   # t=2: 继续加速前进
    #     [664464.4, 3997403.0, np.deg2rad(83.0)],   # t=3: 开始有明显的右移趋势
    #     [664465.8, 3997407.8, np.deg2rad(78.0)],   # t=4
    #     [664467.5, 3997412.4, np.deg2rad(73.0)],   # t=5: 轨迹中点，切入动作最明显
    #     [664469.4, 3997416.8, np.deg2rad(70.0)],   # t=6
    #     [664471.4, 3997421.0, np.deg2rad(68.0)],   # t=7: 逐渐稳定
    #     [664473.5, 3997425.0, np.deg2rad(67.0)],   # t=8
    #     [664475.6, 3997428.8, np.deg2rad(66.5)],   # t=9
    #     [664477.7, 3997432.5, np.deg2rad(66.0)],   # t=10: 稳定在新车道方向
    # ])
    # injected_trajectory_global = manual_global_trajectory

    # new_poses = agent_trajectory.poses.copy()
    # scaling_factor = 0.5
    # new_poses[:, 0:2] *= scaling_factor
    # agent_trajectory = Trajectory(
    #         poses=new_poses,
    #         trajectory_sampling=agent_trajectory.trajectory_sampling
    #     )
    ##########################################################

    fig, ax = plt.subplots(1, 1, figsize=(10, 10))
    frame_idx = scene.scene_metadata.num_history_frames - 1
    frame = scene.frames[frame_idx]
    
    # 1. 绘制基础地图并高亮对抗车辆
    add_configured_bev_on_ax_with_highlight(ax, scene.map_api, frame, injected_agent_id)
    
    # 2. 准备对抗轨迹数据（从全局转换到自车局部坐标）
    ego_pose_global_at_planning = frame.ego_status.ego_pose
    origin = StateSE2(ego_pose_global_at_planning[0], ego_pose_global_at_planning[1], ego_pose_global_at_planning[2])

    history_local_poses = None
    if injected_history_global is not None:
        history_local_poses = convert_absolute_to_relative_se2_array(origin, injected_history_global[:, [0, 1, 6]])

    future_local_poses = None
    if injected_trajectory_global is not None:
        future_local_poses = convert_absolute_to_relative_se2_array(origin, injected_trajectory_global)
        
    # (*** 核心修正：手动绘制对抗轨迹，不再使用 add_trajectory_to_bev_ax ***)
    if history_local_poses is not None and future_local_poses is not None:
        # 将历史轨迹的最后一个点和未来轨迹的所有点连接起来，形成一个完整的路径
        full_adv_path_local = np.vstack([history_local_poses[-1], future_local_poses])

        # a. 绘制历史轨迹部分 (用虚线)
        config_hist = TRAJECTORY_CONFIG["agent"].copy()
        config_hist["line_color"] = "black" # 黑色
        # config_hist["line_style"] = ":"     # 虚线
        ax.plot(
            history_local_poses[:, 1], # 绘图横轴是车辆的 lateral (y)
            history_local_poses[:, 0], # 绘图纵轴是车辆的 longitudinal (x)
            color=config_hist["line_color"],
            linestyle=config_hist["line_style"],
            linewidth=config_hist["line_width"],
            zorder=4
        )
        
        # b. 绘制未来轨迹部分 (用实线和标记点)
        config_future = TRAJECTORY_CONFIG["agent"].copy()
        config_future["line_color"] = "red"
        config_future["fill_color"] = "red"
        
        # 绘制连接线
        ax.plot(
            full_adv_path_local[:, 1], # 从历史终点开始连接未来轨迹
            full_adv_path_local[:, 0],
            color=config_future["line_color"],
            alpha=config_future["line_color_alpha"],
            linewidth=config_future["line_width"],
            linestyle=config_future["line_style"],
            zorder=4
        )
        # 绘制标记点
        ax.scatter(
            future_local_poses[:, 1],
            future_local_poses[:, 0],
            s=config_future["marker_size"]**2,
            facecolor=config_future["fill_color"],
            edgecolor=config_future["marker_edge_color"],
            alpha=config_future["fill_color_alpha"],
            zorder=5
        )
    # ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

    # 3. 使用辅助函数绘制自车相关的轨迹 (这些轨迹起点就是0,0)
    add_trajectory_to_bev_ax(ax, agent_trajectory, TRAJECTORY_CONFIG["agent"])
    # human_trajectory = scene.get_future_trajectory()
    # add_trajectory_to_bev_ax(ax, human_trajectory, TRAJECTORY_CONFIG["human"])

    # +++ c. 如果有重规划轨迹，则绘制它 (NEW) +++
    if replanned_trajectory:
        replanned_config = TRAJECTORY_CONFIG["agent"].copy()
        replanned_config["line_color"] = "#9467bd"  # 紫色
        replanned_config["fill_color"] = "#9467bd"
        add_trajectory_to_bev_ax(ax, replanned_trajectory, replanned_config)
    
    # 4. 配置坐标轴和图例
    configure_bev_ax(ax)
    configure_ax(ax)

    legend_elements = [
        Line2D([0], [0], color=TRAJECTORY_CONFIG['agent']['line_color'], lw=2, label='WoTE Agent Plan'),
        # Line2D([0], [0], color=TRAJECTORY_CONFIG['human']['line_color'], lw=2, label='Ground Truth Future'),
    ]
    if injected_trajectory_global is not None:
        legend_elements.append(Line2D([0], [0], color='red', lw=2, label='Adversarial Trajectory'))

    if injected_history_global is not None:
        legend_elements.append(Line2D([0], [0], color='black', lw=2, label='Adversarial History'))

    # +++ 如果有重规划轨迹，也添加到图例中 (NEW) +++
    if replanned_trajectory:
        legend_elements.append(Line2D([0], [0], color="#9467bd", lw=2, label='SafetyCopilot Replanned Trajectory'))

    ax.legend(handles=legend_elements, loc='upper right', fontsize='x-large')
    
    return fig, ax




# ####################################### 绘制历史轨迹+对抗轨迹 ###############################################
# def plot_adversarial_evaluation_bev(scene: Scene, agent_trajectory: Trajectory) -> Tuple[plt.Figure, plt.Axes]:
#     # 从 scene 对象中提取所有必要数据
#     injected_agent_id = getattr(scene, 'injected_agent_id', None)
#     injected_history_global = getattr(scene, 'injected_history_global', None)
#     injected_trajectory_global = getattr(scene, 'injected_trajectory_global', None)

#     #######################################################
#     manual_global_trajectory = np.array([
#         [664462.5, 3997393.0, np.deg2rad(90.0)],   # t=1: Y增加约5米, X增加约0.5米, 朝向开始轻微右转
#         [664463.3, 3997398.0, np.deg2rad(87.0)],   # t=2: 继续加速前进
#         [664464.4, 3997403.0, np.deg2rad(83.0)],   # t=3: 开始有明显的右移趋势
#         [664465.8, 3997407.8, np.deg2rad(78.0)],   # t=4
#         [664467.5, 3997412.4, np.deg2rad(73.0)],   # t=5: 轨迹中点，切入动作最明显
#         [664469.4, 3997416.8, np.deg2rad(70.0)],   # t=6
#         [664471.4, 3997421.0, np.deg2rad(68.0)],   # t=7: 逐渐稳定
#         [664473.5, 3997425.0, np.deg2rad(67.0)],   # t=8
#         [664475.6, 3997428.8, np.deg2rad(66.5)],   # t=9
#         [664477.7, 3997432.5, np.deg2rad(66.0)],   # t=10: 稳定在新车道方向
#     ])
#     injected_trajectory_global = manual_global_trajectory
#     ##########################################################

#     fig, ax = plt.subplots(1, 1, figsize=(10, 10))
#     frame_idx = scene.scene_metadata.num_history_frames - 1
#     frame = scene.frames[frame_idx]
    
#     # 1. 绘制基础地图并高亮对抗车辆
#     add_configured_bev_on_ax_with_highlight(ax, scene.map_api, frame, injected_agent_id)
    
#     # 2. 准备对抗轨迹数据（从全局转换到自车局部坐标）
#     ego_pose_global_at_planning = frame.ego_status.ego_pose
#     origin = StateSE2(ego_pose_global_at_planning[0], ego_pose_global_at_planning[1], ego_pose_global_at_planning[2])

#     history_local_poses = None
#     if injected_history_global is not None:
#         history_local_poses = convert_absolute_to_relative_se2_array(origin, injected_history_global[:, [0, 1, 6]])

#     future_local_poses = None
#     if injected_trajectory_global is not None:
#         future_local_poses = convert_absolute_to_relative_se2_array(origin, injected_trajectory_global)
        
#     # (*** 核心修正：手动绘制对抗轨迹，不再使用 add_trajectory_to_bev_ax ***)
#     if history_local_poses is not None and future_local_poses is not None:
#         # 将历史轨迹的最后一个点和未来轨迹的所有点连接起来，形成一个完整的路径
#         full_adv_path_local = np.vstack([history_local_poses[-1], future_local_poses])

#         # a. 绘制历史轨迹部分 (用虚线)
#         config_hist = TRAJECTORY_CONFIG["agent"].copy()
#         config_hist["line_color"] = "black" # 黑色
#         # config_hist["line_style"] = ":"     # 虚线
#         ax.plot(
#             history_local_poses[:, 1], # 绘图横轴是车辆的 lateral (y)
#             history_local_poses[:, 0], # 绘图纵轴是车辆的 longitudinal (x)
#             color=config_hist["line_color"],
#             linestyle=config_hist["line_style"],
#             linewidth=config_hist["line_width"],
#             zorder=4
#         )
        
#         # b. 绘制未来轨迹部分 (用实线和标记点)
#         config_future = TRAJECTORY_CONFIG["agent"].copy()
#         config_future["line_color"] = "red"
#         config_future["fill_color"] = "red"
        
#         # 绘制连接线
#         ax.plot(
#             full_adv_path_local[:, 1], # 从历史终点开始连接未来轨迹
#             full_adv_path_local[:, 0],
#             color=config_future["line_color"],
#             alpha=config_future["line_color_alpha"],
#             linewidth=config_future["line_width"],
#             linestyle=config_future["line_style"],
#             zorder=4
#         )
#         # 绘制标记点
#         ax.scatter(
#             future_local_poses[:, 1],
#             future_local_poses[:, 0],
#             s=config_future["marker_size"]**2,
#             facecolor=config_future["fill_color"],
#             edgecolor=config_future["marker_edge_color"],
#             alpha=config_future["fill_color_alpha"],
#             zorder=5
#         )
#     # ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
#     # 4. 配置坐标轴和图例
#     configure_bev_ax(ax)
#     configure_ax(ax)

#     legend_elements = []
#     if injected_trajectory_global is not None:
#         legend_elements.append(Line2D([0], [0], color='red', lw=2, label='Adversarial Trajectory'))

#     if injected_history_global is not None:
#         legend_elements.append(Line2D([0], [0], color='black', lw=2, label='Adversarial History'))

#     ax.legend(handles=legend_elements, loc='upper right', fontsize='xx-large')
    
#     return fig, ax    


# ###################################### 绘制自车轨迹+人类轨迹 ###############################################
# def plot_adversarial_evaluation_bev(scene: Scene, agent_trajectory: Trajectory) -> Tuple[plt.Figure, plt.Axes]:
#     # 从 scene 对象中提取所有必要数据
#     injected_agent_id = getattr(scene, 'injected_agent_id', None)
#     injected_history_global = getattr(scene, 'injected_history_global', None)
#     injected_trajectory_global = getattr(scene, 'injected_trajectory_global', None)

#     fig, ax = plt.subplots(1, 1, figsize=(10, 10))
#     frame_idx = scene.scene_metadata.num_history_frames - 1
#     frame = scene.frames[frame_idx]
    
#     # 1. 绘制基础地图并不显示高亮对抗车辆
#     injected_agent_id = None
#     add_configured_bev_on_ax_with_highlight(ax, scene.map_api, frame, injected_agent_id)
    
#     # # 2. 准备对抗轨迹数据（从全局转换到自车局部坐标）
#     # ego_pose_global_at_planning = frame.ego_status.ego_pose
#     # origin = StateSE2(ego_pose_global_at_planning[0], ego_pose_global_at_planning[1], ego_pose_global_at_planning[2])

#     # history_local_poses = None
#     # if injected_history_global is not None:
#     #     history_local_poses = convert_absolute_to_relative_se2_array(origin, injected_history_global[:, [0, 1, 6]])

#     # future_local_poses = None
#     # if injected_trajectory_global is not None:
#     #     future_local_poses = convert_absolute_to_relative_se2_array(origin, injected_trajectory_global)
        
#     # # (*** 核心修正：手动绘制对抗轨迹，不再使用 add_trajectory_to_bev_ax ***)
#     # if history_local_poses is not None and future_local_poses is not None:
#     #     # 将历史轨迹的最后一个点和未来轨迹的所有点连接起来，形成一个完整的路径
#     #     full_adv_path_local = np.vstack([history_local_poses[-1], future_local_poses])

#     #     # a. 绘制历史轨迹部分 (用虚线)
#     #     config_hist = TRAJECTORY_CONFIG["agent"].copy()
#     #     config_hist["line_color"] = "black" # 黑色
#     #     # config_hist["line_style"] = ":"     # 虚线
#     #     ax.plot(
#     #         history_local_poses[:, 1], # 绘图横轴是车辆的 lateral (y)
#     #         history_local_poses[:, 0], # 绘图纵轴是车辆的 longitudinal (x)
#     #         color=config_hist["line_color"],
#     #         linestyle=config_hist["line_style"],
#     #         linewidth=config_hist["line_width"],
#     #         zorder=4
#     #     )
        
#     #     # b. 绘制未来轨迹部分 (用实线和标记点)
#     #     config_future = TRAJECTORY_CONFIG["agent"].copy()
#     #     config_future["line_color"] = "red"
#     #     config_future["fill_color"] = "red"
        
#     #     # 绘制连接线
#     #     ax.plot(
#     #         full_adv_path_local[:, 1], # 从历史终点开始连接未来轨迹
#     #         full_adv_path_local[:, 0],
#     #         color=config_future["line_color"],
#     #         alpha=config_future["line_color_alpha"],
#     #         linewidth=config_future["line_width"],
#     #         linestyle=config_future["line_style"],
#     #         zorder=4
#     #     )
#     #     # 绘制标记点
#     #     ax.scatter(
#     #         future_local_poses[:, 1],
#     #         future_local_poses[:, 0],
#     #         s=config_future["marker_size"]**2,
#     #         facecolor=config_future["fill_color"],
#     #         edgecolor=config_future["marker_edge_color"],
#     #         alpha=config_future["fill_color_alpha"],
#     #         zorder=5
#     #     )
#     # # ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

#     # 3. 使用辅助函数绘制自车相关的轨迹 (这些轨迹起点就是0,0)
#     add_trajectory_to_bev_ax(ax, agent_trajectory, TRAJECTORY_CONFIG["agent"])
#     human_trajectory = scene.get_future_trajectory()
#     add_trajectory_to_bev_ax(ax, human_trajectory, TRAJECTORY_CONFIG["human"])
    
#     # 4. 配置坐标轴和图例
#     configure_bev_ax(ax)
#     configure_ax(ax)

#     legend_elements = [
#         Line2D([0], [0], color=TRAJECTORY_CONFIG['agent']['line_color'], lw=2, label='WoTE Agent Plan'),
#         Line2D([0], [0], color=TRAJECTORY_CONFIG['human']['line_color'], lw=2, label='Ground Truth Future'),
#     ]

#     # if injected_trajectory_global is not None:
#     #     legend_elements.append(Line2D([0], [0], color='red', lw=2, label='Adversarial Trajectory'))

#     # if injected_history_global is not None:
#     #     legend_elements.append(Line2D([0], [0], color='black', lw=2, label='Adversarial History'))

#     ax.legend(handles=legend_elements, loc='upper right', fontsize='xx-large')
    
#     return fig, ax


# === 新增：专门用于数据提取阶段的 BEV 绘图函数 ===
def plot_data_extraction_bev(
    scene: Scene, 
    top_n_trajectories_global: Optional[np.ndarray] = None, # Shape: (N, T, 3)
    save_path: Union[str, Path] = None
) -> Tuple[plt.Figure, plt.Axes]:
    """
    绘制数据提取阶段的验证图：
    1. 基础地图 + 高亮目标车 (Injected Agent)
    2. Ego 的 Ground Truth 未来轨迹 (绿色实线)
    3. Top-N 对抗轨迹 (Top-1 红色高亮，其余 橙色透明)
    """
    
    fig, ax = plt.subplots(1, 1, figsize=(10, 10))
    
    # 1. 获取当前帧 (历史最后一帧)
    frame_idx = scene.scene_metadata.num_history_frames - 1
    frame = scene.frames[frame_idx]
    
    # 2. 绘制地图并高亮目标车
    injected_agent_id = getattr(scene, 'injected_agent_id', None)
    add_configured_bev_on_ax_with_highlight(ax, scene.map_api, frame, injected_agent_id)
    
    # 3. 绘制 Ego Ground Truth (从 scene 获取真实未来)
    human_trajectory = scene.get_future_trajectory()
    # 强制使用 Human 配置 (绿色)
    add_trajectory_to_bev_ax(ax, human_trajectory, TRAJECTORY_WITH_CANDIDATES_CONFIG["human"])
    
    # 4. 绘制 Top-N 对抗轨迹
    if top_n_trajectories_global is not None and len(top_n_trajectories_global) > 0:
        # 准备坐标转换: Global -> Ego Local
        ego_pose = frame.ego_status.ego_pose # (x, y, heading)
        origin = StateSE2(ego_pose[0], ego_pose[1], ego_pose[2])
        
        # 倒序绘制，确保 Top-1 (Rank 0) 在最上层
        num_trajs = len(top_n_trajectories_global)
        for i in range(num_trajs - 1, -1, -1): 
            traj_global = top_n_trajectories_global[i] # (T, 3)
            
            # 坐标转换
            traj_local = convert_absolute_to_relative_se2_array(origin, traj_global)
            
            # 样式区分
            if i == 0: # Top-1 (最优)
                color = "red"
                alpha = 1.0
                lw = 2.5
                zorder = 100
                label = "Best Adversarial Traj"
            else: # Top 2-N (候选)
                color = "orange"
                alpha = 0.4 # 透明度高一点
                lw = 1.0
                zorder = 50
                label = "Top-N Candidates" if i == 1 else None # 只显示一次图例
            
            # 绘制轨迹线
            ax.plot(
                traj_local[:, 1], # y (lateral)
                traj_local[:, 0], # x (longitudinal)
                color=color,
                alpha=alpha,
                linewidth=lw,
                linestyle="-",
                zorder=zorder,
                label=label
            )
            
            # 仅给 Top-1 画关键点
            if i == 0:
                ax.scatter(
                    traj_local[:, 1], traj_local[:, 0],
                    s=10, facecolor=color, edgecolor='black', zorder=zorder+1
                )

    # 5. 配置坐标轴
    configure_bev_ax(ax)
    configure_ax(ax)
    
    # 6. 设置图例
    # 手动构建图例，确保清晰
    legend_elements = [
        Line2D([0], [0], color=TRAJECTORY_WITH_CANDIDATES_CONFIG['human']['line_color'], lw=2, label='Ego Ground Truth'),
    ]
    if top_n_trajectories_global is not None:
        legend_elements.append(Line2D([0], [0], color='red', lw=2.5, label='Best Adv Trajectory'))
        legend_elements.append(Line2D([0], [0], color='orange', lw=1, alpha=0.5, label='Top-10 Candidates'))
        
    ax.legend(handles=legend_elements, loc='upper right', fontsize='large')
    
    # 7. 保存并关闭
    if save_path:
        fig.savefig(save_path, format="png", bbox_inches="tight")
        plt.close(fig)
        
    return fig, ax