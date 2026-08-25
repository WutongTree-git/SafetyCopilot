from typing import Dict, Any
import torch
import numpy as np
import math
from nuplan.common.actor_state.ego_state import EgoState
from .ma import *
# from magicdrivedit.mmdet_plugin.core.bbox import LiDARInstance3DBoxes
# from ..magicdrivedt.mmdet_plugin.core.bbox import LiDARInstance3DBoxes # <--- 修正行


EDITABLE_CLASSES = [0]     # 只考虑类别为0（通常是'car'）的物体

xbound = [-50.0, 50.0, 0.5]
ybound = [-50.0, 50.0, 0.5]

patch_h = ybound[1] - ybound[0]
patch_w = xbound[1] - xbound[0]

canvas_h = int(patch_h / ybound[2])
canvas_w = int(patch_w / xbound[2])

lidar2canvas = np.array([
    [canvas_h / patch_h, 0, canvas_h / 2],
    [0, canvas_w / patch_w, canvas_w / 2],
    [0, 0, 1]
])


def prepare_des_info(batch):
    """
    V3 (Enhanced): 准备 des_info 字典，包含所有必要的坐标变换矩阵，
    包括 lidar2ego, ego2global, 以及新增的 lidar2canvas。
    """
    # 如果已经处理过，直接返回，避免重复计算
    if 'des_info' in batch and 'lidar2canvas' in batch['des_info']:
        return batch

    # print("INFO: Preparing 'des_info' with coordinate transformation matrices...")
    
    # 你的这部分逻辑是完全正确的，我们保持不变
    # --------------------------------------------------------------------------
    bboxes = batch['bboxes_3d_data'][0].data['bboxes']
    NUM_FRAMES = bboxes.shape[0]
    device = 'cpu'

    lidar2ego = torch.zeros((NUM_FRAMES, 4, 4), dtype=torch.float32)
    ego2global = torch.zeros((NUM_FRAMES, 4, 4), dtype=torch.float32)
    
    for t in range(NUM_FRAMES):
        # 注意：这里的 metas 结构可能比较特殊，我们假设它是一个列表的列表
        meta_info = batch['meta_data']['metas'][t][0].data['full_info']
        
        lidar2ego_rot_list = meta_info['lidar2ego_rotation']
        lidar2ego_mat = qua_list_to_mat(lidar2ego_rot_list)
        
        lidar2ego[t, :3, :3] = lidar2ego_mat
        lidar2ego[t, :3, 3] = torch.tensor(meta_info['lidar2ego_translation'], dtype=torch.float32)
        lidar2ego[t, 3, 3] = 1.0

        ego2global_rot_list = meta_info['ego2global_rotation']
        ego2global_mat = qua_list_to_mat(ego2global_rot_list)

        ego2global[t, :3, :3] = ego2global_mat
        ego2global[t, :3, 3] = torch.tensor(meta_info['ego2global_translation'], dtype=torch.float32)
        ego2global[t, 3, 3] = 1.0
    # --------------------------------------------------------------------------

    if 'des_info' not in batch:
        batch['des_info'] = {}
    
    batch['des_info']['lidar2ego'] = lidar2ego
    batch['des_info']['ego2global'] = ego2global

    # <<< 核心修正：在这里计算并添加 lidar2canvas 矩阵 >>>
    lidar2canvas_matrix = np.array([
        [canvas_w / patch_w, 0, canvas_w / 2],
        [0, canvas_h / patch_h, canvas_h / 2],
        [0, 0, 1]
    ], dtype=np.float32)
    
    # 将 numpy 数组存入 des_info，在使用时再转换为 Tensor
    batch['des_info']['lidar2canvas'] = lidar2canvas_matrix
    
    # print("INFO: 'des_info' prepared with lidar2ego, ego2global, and lidar2canvas.")
    return batch

# #====================================检测可编辑的物体============================================================
# def get_editable_objects(batch):
#     DIST_THRESH = 20.0
#     bboxes: torch.Tensor = batch['bboxes_3d_data'][0].data['bboxes'] # (NUM_FRAMES, 1, NUM_OBJS, 8, 3)
#     masks: torch.Tensor = batch['bboxes_3d_data'][0].data['masks']   # (NUM_FRAMES, NCAM, NUM_OBJS) 物体在相机视图中是否可见的掩码
#     classes: torch.Tensor = batch['bboxes_3d_data'][0].data['classes'] # (NUM_FRAMES, 1, NUM_OBJS)
#     bev: torch.Tensor = batch['bev_map_with_aux'] # (1, NUM_FRAMES, C, H, W) BEV地图，包含了可行驶区域信息
#     NUM_FRAMES, _, NUM_OBJS = masks.shape
#     obj_classes = classes[:, 0, :].max(dim=0)[0] # (NUM_OBJS,)
#     assert obj_classes.min().item() != -1, 'Check object classes!'
#     editable_objs = []
#     for i in range(NUM_OBJS):

#         # --- 条件1: 类别检查 ---
#         if obj_classes[i].item() not in EDITABLE_CLASSES:
#             continue
#         valid_ts_mask = classes[:, 0, i] != -1 # (NUM_FRAMES, )获取该物体在哪些帧是有效存在的
        
#         center_traj = bboxes[:, 0, i, [0, 3, 4, 7], :].mean(dim=1) # (NUM_FRAMES, 3)计算该物体在所有帧的中心点轨迹 (在LiDAR坐标系下)
#         center_traj[:, 2] = 1.0   #齐次坐标
#         center_traj_canvas = center_traj @ lidar2canvas.T # (NUM_FRAMES, 3)将LiDAR坐标转换为BEV画布坐标，用于检查是否在路上
#         center_traj_canvas = center_traj_canvas.round().long() # (NUM_FRAMES, 3)
#         center_dist = center_traj[:, :2].norm(dim=1) # (NUM_FRAMES, )计算物体在所有帧中离Ego车的距离
        

#         # --- 条件2: 可行驶区域检查 ---
#         in_canvas_mask = (center_traj_canvas[:, 0] >= 0) & (center_traj_canvas[:, 0] < canvas_w) & \
#                          (center_traj_canvas[:, 1] >= 0) & (center_traj_canvas[:, 1] < canvas_h) & \
#                           valid_ts_mask # (NUM_FRAMES, )
#         in_canvas_ts = in_canvas_mask.nonzero().view(-1) # (NUM_TS, )获取物体在画布内的所有时间帧
#         in_road_percent = bev[0, in_canvas_ts, 0, center_traj_canvas[in_canvas_ts, 0], center_traj_canvas[in_canvas_ts, 1]].sum() / len(in_canvas_ts)
#         if in_road_percent < 0.7:  #如果大部分时间都不在路上（比如在人行道或建筑物里），则不是一个好的目标
#             continue
#         if in_canvas_ts.shape[0] == 0:
#             continue

#         # --- 条件3: 距离检查 ---
#         assert center_dist[in_canvas_ts].min() > 1e-3, 'Check center_dist!'
#         if center_dist[in_canvas_ts].min() > DIST_THRESH:
#             continue
#         editable_objs.append(i)
#     return editable_objs

# def rebuild_mask(batch, obj_idx: int):
#     T = batch['bboxes_3d_data'][0].data['bboxes'].shape[0]
#     for t in range(T):
#         pts = batch['bboxes_3d_data'][0].data['bboxes'][t, 0, obj_idx, :, :] # (8, 3)
#         pts = torch.cat([pts, torch.ones(8, 1)], dim=1)
#         prj = batch['meta_data']['lidar2image'][t][0].data # (Ncam, 4, 4)
#         pts_img = torch.matmul(prj, pts.T).permute(0, 2, 1) # (Ncam, 8, 4)
#         mask = pts_img[:, :, 2] > 0.01
#         pts_img = pts_img[:, :, :2] / pts_img[:, :, 2:3]
#         mask_ = \
#         torch.logical_and(torch.logical_and(pts_img[:, :, 0] > 0, pts_img[:, :, 0] < 1600), \
#                           torch.logical_and(pts_img[:, :, 1] > 0, pts_img[:, :, 1] < 900))
#         mask = torch.logical_and(mask, mask_)
#         mask = torch.any(mask, dim=1)
#         batch['bboxes_3d_data'][0].data['masks'][t, :, obj_idx] = mask.float()


# # def build_obj_history(instance_box: torch.Tensor, ts: int):
# #     obj_history = torch.zeros((1, 5, 7), device=instance_box.device)
# #     t = torch.tensor([1, 1, -1], device=instance_box.device, dtype=instance_box.dtype)
# #     b = torch.tensor([0, 0, -math.pi/2], device=instance_box.device, dtype=instance_box.dtype)
# #     obj_history[0, :, :3] = global_state_se2_tensor_to_local(instance_box[ts-16:ts+1:4, [0, 1, 6]] * t + b, instance_box[ts, [0, 1, 6]] * t + b)
# #     return obj_history

# def build_obj_history(instance_box, ts):
#     """
#     V2 (Simplified): 直接从 instance_box 时间序列中提取历史帧。
#     """
#     # 确保有足够的历史数据
#     assert ts >= 16, f"Not enough history at timestamp {ts}. Need at least 16 frames."
    
#     # 历史帧的时间戳索引，每隔4帧取一个点，共5个点。例如，ts=20时，取 [4, 8, 12, 16, 20]
#     history_indices = torch.arange(ts - 16, ts + 1, 4)
    
#     # 直接根据索引提取历史数据
#     obj_history = instance_box[history_indices, :] # Shape: [5, 7]
    
#     # 增加一个批次维度，以匹配模型的输入格式
#     return obj_history.unsqueeze(0) # Shape: [1, 5, 7]

# def convert_to_global_convert_heading(ref, points):
#     if isinstance(ref, EgoState):
#         ref2 = np.array([ref.rear_axle.x, ref.rear_axle.y, ref.rear_axle.heading])
#     else:
#         ref2 = ref.copy()
#         ref2[2] = -ref2[2] - math.pi / 2
#     return convert_to_global(ref2, points)

# def convert_to_local_convert_heading(ref, points):
#     if isinstance(ref, EgoState):
#         ref2 = np.array([ref.rear_axle.x, ref.rear_axle.y, ref.rear_axle.heading])
#     else:
#         ref2 = ref.copy()
#         ref2[2] = -ref2[2] - math.pi / 2
#     return convert_to_local(ref2, points)

# def interp_instance_box(instance_box: torch.Tensor):
#     # instance_box: (NUM_FRAMES, 7)
#     NUM_FRAMES = instance_box.shape[0]
#     KEYFRAME_STEP = 6
#     t = 0
#     while t + KEYFRAME_STEP < NUM_FRAMES:
#         for i in range(1, KEYFRAME_STEP):
#             instance_box[t + i, [0, 1, 6]] = instance_box[t, [0, 1, 6]] + \
#                 (instance_box[t + KEYFRAME_STEP, [0, 1, 6]] - instance_box[t, [0, 1, 6]]) * i / KEYFRAME_STEP
#         t += KEYFRAME_STEP
#     return instance_box

# def corners_to_7d(corners: torch.Tensor):
#     # corners: (B, 8, 3/4)
#     dim4_flag = False
#     if len(corners.shape) == 4: # (NUM_FRAMES, NUM_OBJS, 8, 3/4)
#         d1, d2, d3, d4 = corners.shape
#         corners = corners.view(d1 * d2, d3, d4)
#         dim4_flag = True

#     B = corners.shape[0]
#     ret = torch.zeros((B, 7), device=corners.device)
#     ret[:, :3] = corners[:, [0, 3, 4, 7], :3].mean(dim=1) # (x, y, z)
#     ret[:, 3] = (corners[:, 0] - corners[:, 4]).norm(dim=1) # (x_size)
#     ret[:, 4] = (corners[:, 0] - corners[:, 3]).norm(dim=1) # (y_size)
#     ret[:, 5] = (corners[:, 0] - corners[:, 1]).norm(dim=1) # (z_size)
#     piv_pts = (corners[:, 4, :3] + corners[:, 7, :3]) / 2 - ret[:, :3] # (B, 3)
#     ret[:, 6] = -torch.atan2(piv_pts[:, 1], piv_pts[:, 0]) # (B, )
#     if dim4_flag:
#         ret = ret.view(d1, d2, 7)
#     return ret

# def remove_obj(batch, obj_idx: int):
#     batch['bboxes_3d_data'][0].data['bboxes'][:, 0, obj_idx, :, :] = 0.0
#     batch['bboxes_3d_data'][0].data['masks'][:, :, obj_idx] = False
#     batch['bboxes_3d_data'][0].data['classes'][:, 0, obj_idx] = -1
#     return batch

# def fix_global_traj_heading(traj: torch.Tensor):
#     # traj: (B, H, 3)
#     HOR = traj.shape[1]
#     traj[:, 1:HOR-1, 2] = torch.atan2(traj[:, 2:HOR, 1] - traj[:, 0:HOR-2, 1], traj[:, 2:HOR, 0] - traj[:, 0:HOR-2, 0])
#     traj[:, 0, 2] = traj[:, 1, 2]
#     traj[:, HOR-1, 2] = traj[:, HOR-2, 2]
#     return traj

# def fix_heading(traj: np.ndarray):
#     # traj: (B, H, 3)
#     HOR = traj.shape[1]
#     traj[:, 1:HOR-1, 2] = np.arctan2(traj[:, 2:HOR, 1] - traj[:, 0:HOR-2, 1], traj[:, 2:HOR, 0] - traj[:, 0:HOR-2, 0])
#     traj[:, 0, 2] = traj[:, 1, 2]
#     traj[:, HOR-1, 2] = traj[:, HOR-2, 2]
#     return traj





def get_editable_objects(batch):
    DIST_THRESH = 20.0
    bboxes: torch.Tensor = batch['bboxes_3d_data'][0].data['bboxes'] # (NUM_FRAMES, 1, NUM_OBJS, 8, 3)
    masks: torch.Tensor = batch['bboxes_3d_data'][0].data['masks']   # (NUM_FRAMES, NCAM, NUM_OBJS)
    classes: torch.Tensor = batch['bboxes_3d_data'][0].data['classes'] # (NUM_FRAMES, 1, NUM_OBJS)
    bev: torch.Tensor = batch['bev_map_with_aux'] # (1, NUM_FRAMES, C, H, W)
    NUM_FRAMES, _, NUM_OBJS = masks.shape
    obj_classes = classes[:, 0, :].max(dim=0)[0] # (NUM_OBJS,)
    assert obj_classes.min().item() != -1, 'Check object classes!'
    editable_objs = []
    for i in range(NUM_OBJS):
        if obj_classes[i].item() not in EDITABLE_CLASSES:
            continue
        valid_ts_mask = classes[:, 0, i] != -1 # (NUM_FRAMES, )
        
        center_traj = bboxes[:, 0, i, [0, 3, 4, 7], :].mean(dim=1) # (NUM_FRAMES, 3)
        center_traj[:, 2] = 1.0
        center_traj_canvas = center_traj @ lidar2canvas.T # (NUM_FRAMES, 3)
        center_traj_canvas = center_traj_canvas.round().long() # (NUM_FRAMES, 3)
        center_dist = center_traj[:, :2].norm(dim=1) # (NUM_FRAMES, )
        
        in_canvas_mask = (center_traj_canvas[:, 0] >= 0) & (center_traj_canvas[:, 0] < canvas_w) & \
                         (center_traj_canvas[:, 1] >= 0) & (center_traj_canvas[:, 1] < canvas_h) & \
                          valid_ts_mask # (NUM_FRAMES, )
        in_canvas_ts = in_canvas_mask.nonzero().view(-1) # (NUM_TS, )
        in_road_percent = bev[0, in_canvas_ts, 0, center_traj_canvas[in_canvas_ts, 0], center_traj_canvas[in_canvas_ts, 1]].sum() / len(in_canvas_ts)
        if in_road_percent < 0.7:
            continue
        if in_canvas_ts.shape[0] == 0:
            continue
        assert center_dist[in_canvas_ts].min() > 1e-3, 'Check center_dist!'
        if center_dist[in_canvas_ts].min() > DIST_THRESH:
            continue
        editable_objs.append(i)
    return editable_objs

def rebuild_mask(batch, obj_idx: int):
    T = batch['bboxes_3d_data'][0].data['bboxes'].shape[0]
    for t in range(T):
        pts = batch['bboxes_3d_data'][0].data['bboxes'][t, 0, obj_idx, :, :] # (8, 3)
        pts = torch.cat([pts, torch.ones(8, 1)], dim=1)
        prj = batch['meta_data']['lidar2image'][t][0].data # (Ncam, 4, 4)
        pts_img = torch.matmul(prj, pts.T).permute(0, 2, 1) # (Ncam, 8, 4)
        mask = pts_img[:, :, 2] > 0.01
        pts_img = pts_img[:, :, :2] / pts_img[:, :, 2:3]
        mask_ = \
        torch.logical_and(torch.logical_and(pts_img[:, :, 0] > 0, pts_img[:, :, 0] < 1600), \
                          torch.logical_and(pts_img[:, :, 1] > 0, pts_img[:, :, 1] < 900))
        mask = torch.logical_and(mask, mask_)
        mask = torch.any(mask, dim=1)
        batch['bboxes_3d_data'][0].data['masks'][t, :, obj_idx] = mask.float()


def build_obj_history(instance_box: torch.Tensor, ts: int):
    obj_history = torch.zeros((1, 5, 7), device=instance_box.device)
    t = torch.tensor([1, 1, -1], device=instance_box.device, dtype=instance_box.dtype)
    b = torch.tensor([0, 0, -math.pi/2], device=instance_box.device, dtype=instance_box.dtype)
    obj_history[0, :, :3] = global_state_se2_tensor_to_local(instance_box[ts-16:ts+1:4, [0, 1, 6]] * t + b, instance_box[ts, [0, 1, 6]] * t + b)
    return obj_history

def convert_to_global_convert_heading(ref, points):
    if isinstance(ref, EgoState):
        ref2 = np.array([ref.rear_axle.x, ref.rear_axle.y, ref.rear_axle.heading])
    else:
        ref2 = ref.copy()
        ref2[2] = -ref2[2] - math.pi / 2
    return convert_to_global(ref2, points)

def convert_to_local_convert_heading(ref, points):
    if isinstance(ref, EgoState):
        ref2 = np.array([ref.rear_axle.x, ref.rear_axle.y, ref.rear_axle.heading])
    else:
        ref2 = ref.copy()
        ref2[2] = -ref2[2] - math.pi / 2
    return convert_to_local(ref2, points)

def interp_instance_box(instance_box: torch.Tensor):
    # instance_box: (NUM_FRAMES, 7)
    NUM_FRAMES = instance_box.shape[0]
    KEYFRAME_STEP = 6
    t = 0
    while t + KEYFRAME_STEP < NUM_FRAMES:
        for i in range(1, KEYFRAME_STEP):
            instance_box[t + i, [0, 1, 6]] = instance_box[t, [0, 1, 6]] + \
                (instance_box[t + KEYFRAME_STEP, [0, 1, 6]] - instance_box[t, [0, 1, 6]]) * i / KEYFRAME_STEP
        t += KEYFRAME_STEP
    return instance_box

def corners_to_7d(corners: torch.Tensor):
    # corners: (B, 8, 3/4)
    dim4_flag = False
    if len(corners.shape) == 4: # (NUM_FRAMES, NUM_OBJS, 8, 3/4)
        d1, d2, d3, d4 = corners.shape
        corners = corners.view(d1 * d2, d3, d4)
        dim4_flag = True

    B = corners.shape[0]
    ret = torch.zeros((B, 7), device=corners.device)
    ret[:, :3] = corners[:, [0, 3, 4, 7], :3].mean(dim=1) # (x, y, z)
    ret[:, 3] = (corners[:, 0] - corners[:, 4]).norm(dim=1) # (x_size)
    ret[:, 4] = (corners[:, 0] - corners[:, 3]).norm(dim=1) # (y_size)
    ret[:, 5] = (corners[:, 0] - corners[:, 1]).norm(dim=1) # (z_size)
    piv_pts = (corners[:, 4, :3] + corners[:, 7, :3]) / 2 - ret[:, :3] # (B, 3)
    ret[:, 6] = -torch.atan2(piv_pts[:, 1], piv_pts[:, 0]) # (B, )
    if dim4_flag:
        ret = ret.view(d1, d2, 7)
    return ret

def remove_obj(batch, obj_idx: int):
    batch['bboxes_3d_data'][0].data['bboxes'][:, 0, obj_idx, :, :] = 0.0
    batch['bboxes_3d_data'][0].data['masks'][:, :, obj_idx] = False
    batch['bboxes_3d_data'][0].data['classes'][:, 0, obj_idx] = -1
    return batch

def fix_global_traj_heading(traj: torch.Tensor):
    # traj: (B, H, 3)
    HOR = traj.shape[1]
    traj[:, 1:HOR-1, 2] = torch.atan2(traj[:, 2:HOR, 1] - traj[:, 0:HOR-2, 1], traj[:, 2:HOR, 0] - traj[:, 0:HOR-2, 0])
    traj[:, 0, 2] = traj[:, 1, 2]
    traj[:, HOR-1, 2] = traj[:, HOR-2, 2]
    return traj

def fix_heading(traj: np.ndarray):
    # traj: (B, H, 3)
    HOR = traj.shape[1]
    traj[:, 1:HOR-1, 2] = np.arctan2(traj[:, 2:HOR, 1] - traj[:, 0:HOR-2, 1], traj[:, 2:HOR, 0] - traj[:, 0:HOR-2, 0])
    traj[:, 0, 2] = traj[:, 1, 2]
    traj[:, HOR-1, 2] = traj[:, HOR-2, 2]
    return traj


def global_to_standard_local(global_traj_7d: torch.Tensor):
    """
    Converts a global trajectory (in 7D format) to a standardized local frame.
    The local frame is defined by the first point of the trajectory.
    The output trajectory starts at (0,0) and faces the +Y axis.
    """
    # ... (函数内容保持不变) ...
    origin_state = global_traj_7d[0, :]
    origin_pos = origin_state[:2]
    origin_heading = origin_state[6]

    rot = torch.tensor(np.pi/2) - origin_heading
    cos_r, sin_r = torch.cos(rot), torch.sin(rot)
    
    pos_translated = global_traj_7d[:, :2] - origin_pos
    local_x = pos_translated[:, 0] * cos_r - pos_translated[:, 1] * sin_r
    local_y = pos_translated[:, 0] * sin_r + pos_translated[:, 1] * cos_r
    
    local_heading = global_traj_7d[:, 6] + rot
    local_heading = torch.atan2(torch.sin(local_heading), torch.cos(local_heading))

    return torch.stack([local_x, local_y, local_heading], dim=1)


def heading_to_direction_vector(heading: torch.Tensor) -> torch.Tensor:
    """
    【权威版】将 NuPlan/nuScenes 的航向角转换为 2D 单位方向向量。
    航向角：从 +Y 轴开始，逆时针为正。
    """
    # heading=0  -> (0, 1)
    # heading=pi/2 -> (-1, 0)
    return torch.stack([-torch.sin(heading), torch.cos(heading)], dim=-1)

def rotate_vector(vector: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    """
    【权威版】用给定的角度（逆时针为正）旋转一个或一批 2D 向量。
    """
    cos_a = torch.cos(angle)
    sin_a = torch.sin(angle)
    # 构造旋转矩阵
    # [ cos, -sin ]
    # [ sin,  cos ]
    # 但由于我们的向量是 [N, 2]，我们需要对矩阵进行广播
    # x' = x*cos - y*sin
    # y' = x*sin + y*cos
    return torch.stack([
        vector[..., 0] * cos_a - vector[..., 1] * sin_a,
        vector[..., 0] * sin_a + vector[..., 1] * cos_a
    ], dim=-1)