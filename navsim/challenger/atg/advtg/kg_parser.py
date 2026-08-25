import pickle
import torch
from .deb import *
from .utils import *
from .ma import qua_list_to_mat # 确保导入这个函数
from tqdm import tqdm
import argparse
import copy

def world_to_ego_transform(ego_pose, target_pos_global):
    """
    Standard Coordinate Transform.
    Input:
        ego_pose: [x, y, ..., heading] (Global)
        target_pos_global: [x, y] (Global)
    Output:
        x_local: Longitudinal distance (Positive = Front)
        y_local: Lateral distance (Positive = Left)
    """
    dx = target_pos_global[0] - ego_pose[0]
    dy = target_pos_global[1] - ego_pose[1]
    heading = ego_pose[6] # Yaw

    # NavSim / NuPlan Convention:
    # Heading is counter-clockwise from East.
    # We want to project (dx, dy) onto the Ego's Forward and Left axes.
    
    # Forward Vector (Unit)
    cos_h = np.cos(heading)
    sin_h = np.sin(heading)
    
    # Left Vector (Unit) - Rotated 90 deg counter-clockwise
    # x' = x cos(90) - y sin(90) = -y
    # y' = x sin(90) + y cos(90) = x
    # So Left Vector is (-sin_h, cos_h)
    
    # Dot Product
    x_local = dx * cos_h + dy * sin_h        # Projection on Forward
    y_local = dx * (-sin_h) + dy * cos_h     # Projection on Left
    
    return x_local, y_local

def get_relative_semantic_region(longitudinal_dist, lateral_dist):
    """
    根据 NavSim 局部坐标判断语义区域。
    
    Args:
        longitudinal_dist (float): 纵向距离 (Local X)，正数=前方，负数=后方
        lateral_dist (float): 横向距离 (Local Y)，正数=左侧，负数=右侧
    
    Returns:
        str: 语义区域标签
    """
    # 阈值设定
    FRONT_THRESHOLD = 2.0  # 车头前方 2m 开始算前方
    REAR_THRESHOLD = -2.0  # 车尾后方 2m 开始算后方
    
    # 左/右侧判定的宽度阈值
    # 0.5m ~ 8.0m 算邻车道，大于 8.0m 算远端
    CENTER_WIDTH = 1.5 
    FAR_THRESHOLD = 8.0

    # 1. 判断前后
    if longitudinal_dist > FRONT_THRESHOLD: # 前方区域
        if lateral_dist > FAR_THRESHOLD:
            return "远左前方"
        elif lateral_dist > CENTER_WIDTH:
            return "左前方"
        elif lateral_dist < -FAR_THRESHOLD:
            return "远右前方"
        elif lateral_dist < -CENTER_WIDTH:
            return "右前方"
        else:
            return "正前方"

    elif longitudinal_dist < REAR_THRESHOLD: # 后方区域
        if lateral_dist > FAR_THRESHOLD:
            return "远左后方"
        elif lateral_dist > CENTER_WIDTH:
            return "左后方"
        elif lateral_dist < -FAR_THRESHOLD:
            return "远右后方"
        elif lateral_dist < -CENTER_WIDTH:
            return "右后方"
        else:
            return "正后方"

    else: # 侧方区域 (与本车并排)
        if lateral_dist > 0:
            return "左侧"
        else:
            return "右侧"


def get_relative_semantic_region_global(ego_state, target_state, return_coords=False):
    """
    接收全局坐标，先转换为局部坐标，再判断语义。
    """
    # 1. 计算局部坐标
    dx = target_state[0] - ego_state[0]
    dy = target_state[1] - ego_state[1]
    heading = ego_state[6]

    cos_h = np.cos(heading)
    sin_h = np.sin(heading)

    # NavSim 转换公式:
    # Local X (Front) = dx * cos + dy * sin
    # Local Y (Left)  = -dx * sin + dy * cos
    local_x = dx * cos_h + dy * sin_h
    local_y = -dx * sin_h + dy * cos_h
    
    # 2. 调用上面的逻辑函数
    region = get_relative_semantic_region(local_x, local_y)
    
    if return_coords:
        return region, (local_x, local_y)
    return region

# =========================== 新增的、用于地图感知的辅助函数 =================================
def is_in_intersection(map_api, point_global, threshold=1.0):
    """
    检查一个全局坐标点是否在交叉口内。
    这需要 nuscenes-devkit 的 map_api。
    """
    if not map_api:
        # 如果没有地图API，我们退化为简单逻辑，假设都不在路口
        return False
    
    # get_records_on_patch 检查一个矩形区域内的图层
    patch_box = (point_global[0] - threshold, point_global[1] - threshold, 
                 point_global[0] + threshold, point_global[1] + threshold)
    
    # 如果点所在的区域有 'road_segment' 的 'is_intersection' 属性为 True，则在路口
    records_in_patch = map_api.get_records_on_patch(patch_box, ['road_segment'], mode='within')
    
    for record_token in records_in_patch.get('road_segment', []):
        road_segment_record = map_api.get('road_segment', record_token)
        if road_segment_record.get('is_intersection', False):
            return True  
    return False


def is_in_intersection_heuristic(instance_boxes_global, t, num_objs, ego_idx):
    """
    V2: Heuristic-based intersection detection without a map API.
    Infers intersection-like situations based on Ego's state and surrounding traffic flow.
    
    Args:
        instance_boxes_global (torch.Tensor): Global coordinates of all objects [T, N+1, 7].
        t (int): The current timestamp.
        num_objs (int): The number of background objects (N).
        ego_idx (int): The index of the ego vehicle in the tensor (usually N).
        
    Returns:
        bool: True if the situation resembles an intersection.
    """
    # === Heuristic 1: Ego Vehicle State ===
    # 如果 Ego 车几乎静止，或者正在转弯，则很可能在路口。
    
    # 计算 Ego 车的当前速度
    if t > 0:
        ego_speed = torch.norm(instance_boxes_global[t, ego_idx, :2] - instance_boxes_global[t-1, ego_idx, :2]) / 0.1 # 假设 0.1s/step
    else:
        ego_speed = torch.norm(instance_boxes_global[t, ego_idx, :2]) # 初始速度
        
    # 计算 Ego 车的航向角速度 (转弯速率)
    if t > 0:
        ego_yaw_rate = abs(instance_boxes_global[t, ego_idx, 6] - instance_boxes_global[t-1, ego_idx, 6]) / 0.1
    else:
        ego_yaw_rate = 0.0
    
    # 如果 Ego 速度很低 (小于 3m/s, 约 10km/h) 或转弯速率较大
    if ego_speed < 3.0 or ego_yaw_rate > 0.2: # 0.2 rad/s 约 11.5 deg/s
        return True

    # === Heuristic 2: Perpendicular Traffic Flow (The Strongest Signal) ===
    # 检查附近是否有与 Ego 车行驶方向垂直的车辆。
    
    ego_pos = instance_boxes_global[t, ego_idx, :2]
    ego_heading = instance_boxes_global[t, ego_idx, 6]
    
    num_perpendicular_agents = 0
    for i in range(num_objs):
        # 只考虑附近 30 米内的车辆
        obj_pos = instance_boxes_global[t, i, :2]
        if torch.norm(ego_pos - obj_pos) < 30.0:
            obj_heading = instance_boxes_global[t, i, 6]
            
            # 计算航向角差异 (处理周期性)
            heading_diff = abs(ego_heading - obj_heading)
            heading_diff_deg = np.rad2deg(min(heading_diff, 2 * np.pi - heading_diff))
            
            # 如果航向角差异在 90 度左右 (e.g., 75-105 度 或 255-285 度)，则认为是垂直交通
            if (75 < heading_diff_deg < 105) or (255 < heading_diff_deg < 285):
                num_perpendicular_agents += 1
                
    # 如果存在任何垂直交通流，我们就认为处于交叉口环境
    if num_perpendicular_agents > 0:
        return True

    # 如果以上条件都不满足，则认为是普通路段
    return False



# def find_best_attack_opportunity(batch, target_description: str):
#     """
#     遍历所有可编辑对象，并为每个对象搜索整个时间窗口，
#     以找到满足语义、距离和历史条件的最佳攻击机会。
#     """
#     # ==================== STEP 1: 物理筛选 ====================
#     print("--- Step 3.1: Finding physically editable objects ---")
#     editable_obj_indices = get_editable_objects(batch)
#     if not editable_obj_indices:
#         print("ERROR: Found no physically editable objects.")
#         return None, -1 # 返回目标和时间戳
#     print(f"Found {len(editable_obj_indices)} physically editable objects: {editable_obj_indices}")
    
#     # ==================== STEP 2: 动态搜索最佳攻击机会 ====================
#     print(f"\n--- Step 3.2: Dynamically searching for best attack opportunity matching '{target_description}' ---")
    
#     # 从batch中提取所需数据
#     bboxes_data = batch['bboxes_3d_data'][0].data
#     corners_lidar = bboxes_data['bboxes']
#     classes = bboxes_data['classes']
#     center_dist = corners_lidar[:, 0, :, [0, 3, 4, 7], :2].mean(dim=2).norm(dim=2)

#     NUM_FRAMES = corners_lidar.shape[0]
#     HISTORY_LEN = 4
#     LAUNCH_THRESHOLD = 25.0

#     best_opportunity = {
#         'obj_idx': None,
#         'timestamp': -1,
#         'distance': float('inf') # 我们优先选择距离最近的机会
#     }

#     # 遍历每一个可编辑的物体
#     for obj_idx in editable_obj_indices:
#         # 为这个物体搜索它可能发起攻击的所有时间点
#         # 搜索范围从 HISTORY_LEN 到场景末尾
#         for t in range(HISTORY_LEN, NUM_FRAMES, 5):  # 每5帧检查一次，避免过于频繁的检查
            
#             # --- 条件1: 物理触发条件 (距离和历史) ---
#             is_close_enough = center_dist[t, obj_idx] < LAUNCH_THRESHOLD
#             has_history = classes[t - HISTORY_LEN : t + 1, 0, obj_idx].min() != -1
            
#             if not (is_close_enough and has_history):
#                 continue

#             # --- 条件2: 语义匹配条件 ---
#             center_lidar_t = corners_lidar[t, 0, obj_idx, :4, :2].mean(dim=0)
#             x, y = center_lidar_t[0].item(), center_lidar_t[1].item()
#             region = get_relative_semantic_region(x, y)

#             if target_description in region:
#                 # 找到了一个有效的攻击机会！
#                 current_distance = center_dist[t, obj_idx].item()
#                 print(f"  - Found potential opportunity: obj {obj_idx} at frame {t}, region: '{region}', distance: {current_distance:.2f}m")
                
#                 # --- 决策：是否是至今为止最好的机会？---
#                 # 这里的策略可以是“选最早的”，也可以是“选最近的”。我们用“最近的”。
#                 if current_distance < best_opportunity['distance']:
#                     best_opportunity['obj_idx'] = obj_idx
#                     best_opportunity['timestamp'] = t
#                     best_opportunity['distance'] = current_distance

#     if best_opportunity['obj_idx'] is None:
#         print(f"ERROR: No attack opportunity found for description '{target_description}' across the entire scene.")
#         return None, -1

#     print(f"\nINFO: Final selected attack opportunity: obj {best_opportunity['obj_idx']} at frame {best_opportunity['timestamp']} (distance: {best_opportunity['distance']:.2f}m).")
    
#     return best_opportunity['obj_idx'], best_opportunity['timestamp']



def select_target_vehicle(batch, target_description: str):
    """
    根据语义描述，从高质量的候选池中选择最合适的目标车辆。
    这个版本在单个时间点 (eval_frame) 进行语义判断，
    并确保被选中的目标在该时间点之前拥有连续的历史轨迹。
    """
    # ==================== STEP 1: 物理筛选 ====================
    print("--- Step 3.1: Finding physically editable objects ---")
    editable_obj_indices = get_editable_objects(batch)
    
    if not editable_obj_indices:
        print("ERROR: Found no physically editable objects in this scene.")
        return None
    print(f"Found {len(editable_obj_indices)} physically editable objects: {editable_obj_indices}")

    # ==================== STEP 2: 语义筛选 (单帧语义 + 历史检查) ====================
    # 定义评估的单个时间点
    NUM_FRAMES = batch['bboxes_3d_data'][0].data['bboxes'].shape[0]
    HISTORY_LEN = 4 # 扩散模型需要过去4帧的历史 + 当前帧，共5帧
    
    # 我们不能在太早的帧进行评估，必须确保有足够的历史
    eval_frame = min(20, NUM_FRAMES - 1)
    if eval_frame < HISTORY_LEN:
        print(f"ERROR: Scene is too short to evaluate at frame {eval_frame}. Need at least {HISTORY_LEN} history frames.")
        return None

    print(f"\n--- Step 3.2: Searching for vehicle matching '{target_description}' at frame {eval_frame} with history check ---")
    
    # 从batch中提取信息
    bboxes_data = batch['bboxes_3d_data'][0].data
    corners_lidar = bboxes_data['bboxes']
    classes = bboxes_data['classes']
    
    candidate_vehicles = {} # 使用字典存储 {obj_idx: distance}
    
    for obj_idx in editable_obj_indices:
        
        # *** 关键修复点：增加历史连续性检查 ***
        # 检查从 [eval_frame - HISTORY_LEN] 到 [eval_frame] 这段时间内，物体是否都存在
        # 这确保了如果我们在 eval_frame 发起攻击，模型有足够的历史输入
        history_slice = classes[eval_frame - HISTORY_LEN : eval_frame + 1, 0, obj_idx]
        if history_slice.min().item() == -1:
            # print(f"  - obj {obj_idx}: Skipped. Lacks continuous history before frame {eval_frame}.") # 可选的调试信息
            continue

        # --- 以下是单帧语义位置检查 (保持不变) ---
        
        # 1. 获取其在LiDAR坐标系下的中心点
        center_lidar = corners_lidar[eval_frame, 0, obj_idx, :4, :2].mean(dim=0)
        x, y = center_lidar[0].item(), center_lidar[1].item()
        
        # 2. 获取其语义区域标签
        region = get_relative_semantic_region(x, y)

        # 3. 判断是否匹配知识图谱的描述
        if target_description in region:
            distance = np.sqrt(x**2 + y**2)
            print(f"  - Found semantic match: obj {obj_idx} (real region: '{region}', distance: {distance:.2f}m, has history: True).")
            print(f"    [DIAGNOSTIC] LiDAR Coords for obj {obj_idx} at frame {eval_frame}: (x={x:.2f}, y={y:.2f})")
            candidate_vehicles[obj_idx] = distance
            
    if not candidate_vehicles:
        print(f"ERROR: Among the editable objects, none matched '{target_description}' at frame {eval_frame} while also having a continuous history.")
        return None

    # 4. 从所有满足条件的候选中，选择距离最近的那个
    best_obj_idx = min(candidate_vehicles, key=candidate_vehicles.get)
    print(f"\nINFO: Final selected target: obj {best_obj_idx} (physically, semantically, and historically suitable).")
    return best_obj_idx



# =================== 升级版！智能、鲁棒的机会查找函数 ================================================#
def find_all_attack_opportunities(batch, target_description: str):
    """
    V10: 寻找所有满足语义和物理条件的攻击机会，并返回列表。
    - 智能过滤：区分交叉口和路段，应用不同筛选策略。
    - 鲁棒过滤：有效过滤无关的对向来车。
    - 为每个合格目标找到其最早的攻击时机。
    """
    # === STAGE 1: 获取基础数据 ===
    print("--- Step 3.1: Finding physically editable objects ---")
    editable_obj_indices = get_editable_objects(batch)
    if not editable_obj_indices:
        print("ERROR: Found no physically editable objects.")
        return []
    print(f"Found {len(editable_obj_indices)} physically editable objects: {editable_obj_indices}")

    print(f"\n--- Step 3.2: Finding all opportunities matching '{target_description}' ---")
    # 从 batch 中获取预先计算好的数据
    instance_boxes_global = batch['des_info']['instance_boxes_global']
    corners_lidar = batch['bboxes_3d_data'][0].data['bboxes']
    classes = batch['bboxes_3d_data'][0].data['classes']
    
    NUM_FRAMES = corners_lidar.shape[0]
    NUM_OBJS = corners_lidar.shape[2]
    HISTORY_LEN = 4
    
    # 筛选阈值
    LAUNCH_THRESHOLD = 30.0
    # 对于路段，横向距离不应超过两条车道宽度（约7米）
    ROAD_SEGMENT_LATERAL_DIST_MAX = 7.0 
    # 对于“左/右侧”的物体，横向速度不应太快，否则可能是正在远离
    SIDE_VEHICLE_LATERAL_SPEED_MAX = 2.0
    OPPOSITE_HEADING_LOWER_DEG = 150.0  # 更严格的角度
    OPPOSITE_HEADING_UPPER_DEG = 210.0
    EGO_IDX = NUM_OBJS # Ego 车在 instance_boxes_global 中的索引是最后一个

    # === STAGE 2: 遍历所有可编辑对象，筛选出所有合格的候选车辆及其有效时间戳 ===
    potential_candidates = {} 
    
    for obj_idx in editable_obj_indices:
        valid_timestamps = []
        for t in range(20, NUM_FRAMES - 48): # 留出足够长的生成时间
            # ===============--- 基础物理条件检查 ---================================#
            # 1. 检查历史轨迹是否存在
            has_history = classes[t - HISTORY_LEN : t + 1, 0, obj_idx].min() != -1
            if not has_history:
                continue
            
            # 2. 计算中心点和距离 (修正后的核心逻辑)
            #    使用底面4个角点计算中心，这比原版代码更标准、更鲁棒
            pos_lidar_t = corners_lidar[t, 0, obj_idx, :4, :2].mean(dim=0)
            center_dist = pos_lidar_t.norm().item()

            # 3. 检查距离是否满足阈值
            if not (center_dist < LAUNCH_THRESHOLD):
                continue

            # ======================--- 智能过滤组合拳 ---===========================#
            # 获取局部和全局坐标 (pos_lidar_t 已经计算好了)
            x_local, y_local = pos_lidar_t[0].item(), pos_lidar_t[1].item() # X横向, Y纵向
            pos_global_t = instance_boxes_global[t, obj_idx, :2].cpu().numpy()

            # 1. 语义位置匹配
            region = get_relative_semantic_region(x_local, y_local)
            if region not in target_description:
                continue
                
            # # 2. 检查是否在交叉口
            # # in_intersection = is_in_intersection(nusc_map, pos_global_t)
            # in_intersection = is_in_intersection_heuristic(instance_boxes_global, t, NUM_OBJS, EGO_IDX)

            # # 3. 根据是否在路口，应用不同的筛选策略
            # if not in_intersection:
            #     # 在普通路段上
            #     # a. 严格过滤横向距离过远的车辆
            #     if abs(x_local) > ROAD_SEGMENT_LATERAL_DIST_MAX:
            #         continue
                    
            #     # b. 过滤对向来车 (基于全局航向角)
            #     ego_heading_global = instance_boxes_global[t, NUM_OBJS, 6].item()
            #     obj_heading_global = instance_boxes_global[t, obj_idx, 6].item()
            #     heading_diff = abs(ego_heading_global - obj_heading_global)
            #     heading_diff_deg = np.rad2deg(min(heading_diff, 2 * np.pi - heading_diff))
            #     if OPPOSITE_HEADING_LOWER_DEG < heading_diff_deg < OPPOSITE_HEADING_UPPER_DEG:
            #         continue

            #     # c. 对于侧方车辆，过滤横向速度过快的（可能正在远离或不相关）
            #     if "侧" in target_description:
            #         pos_lidar_t_minus_1 = corners_lidar[t - 1, 0, obj_idx, :4, :2].mean(dim=0)
            #         lateral_speed = abs((pos_lidar_t[0] - pos_lidar_t_minus_1[0]).item() / 0.1) # X轴方向的速度
            #         if lateral_speed > SIDE_VEHICLE_LATERAL_SPEED_MAX:
            #             continue
            # else:
            #     # 在交叉口处，我们放宽横向距离限制，但仍需过滤完全逆行的车辆
            #     ego_heading_global = instance_boxes_global[t, NUM_OBJS, 6].item()
            #     obj_heading_global = instance_boxes_global[t, obj_idx, 6].item()
            #     heading_diff = abs(ego_heading_global - obj_heading_global)
            #     heading_diff_deg = np.rad2deg(min(heading_diff, 2 * np.pi - heading_diff))
            #     if 170 < heading_diff_deg < 190: # 仅过滤几乎完全逆行的
            #         continue

            # 如果通过所有检查，则这是一个有效的时间戳
            valid_timestamps.append(t)
        
        if valid_timestamps:
            potential_candidates[obj_idx] = valid_timestamps

    if not potential_candidates:
        print(f"INFO: No vehicle was found to ever satisfy all conditions for '{target_description}'.")
        return []

    print(f"INFO: Found {len(potential_candidates)} potential candidate vehicles: {list(potential_candidates.keys())}")

    # === STAGE 3: 为每个候选者找到其最早的机会点并整理返回 ===
    all_opportunities = []
    for obj_idx, timestamps in potential_candidates.items():
        earliest_t = min(timestamps)
        all_opportunities.append({
            'obj_idx': obj_idx,
            'timestamp': earliest_t
        })
        print(f"  - Qualified Candidate: obj {obj_idx}, earliest opportunity at frame {earliest_t}")
        
    return all_opportunities
#===============================================================================================================#



def parse_kg_subchain(description: str):
    """
    V4 (Refined): 只从描述中解析【核心行为】，并生成一个规范化的行为标签。
    如果未解析到核心行为，则返回空的奖励列表。
    """
    
    config = {
        'rewards': [],
        'label': None # 默认为 None
    }
    
    # print(f"--- Parsing description: '{description}' ---")

    # 按优先级解析核心行为
    if "切入" in description:
        config['label'] = 'cut_in'
        config['rewards'].append({'type': 'cut_in', 'weight': 2.5})
        
    elif "左转" in description:
        config['label'] = 'turn_left'
        config['rewards'].append({'type': 'turn', 'direction': 'left', 'weight': 3.0})
        
    elif "右转" in description:
        config['label'] = 'turn_right'
        config['rewards'].append({'type': 'turn', 'direction': 'right', 'weight': 3.0})
        
    elif "左变道" in description:
        config['label'] = 'lane_change_left'
        config['rewards'].append({'type': 'lane_change_simple', 'direction': 'left', 'weight': 2.0})
        
    elif "右变道" in description:
        config['label'] = 'lane_change_right'
        config['rewards'].append({'type': 'lane_change_simple', 'direction': 'right', 'weight': 2.0})

    elif "急刹" in description or "避让" in description:
        config['label'] = 'sudden_brake'
        config['rewards'].append({ 'type': 'sudden_brake_global', 'weight': 2.5 })
        
    elif "加速" in description:
        config['label'] = 'accelerate'
        config['rewards'].append({'type': 'accelerate_global', 'target_speed_increase': 5.0, 'weight': 1.5})

    elif "直行" in description:
        config['label'] = 'lane_following'
        config['rewards'].append({ 'type': 'lane_following_global', 'weight': 1.0 })

    # --- 关键改动 ---
    # 我们不再在这里自动添加通用奖励
    
    # --- 如果解析到了核心行为，打印出来 ---
    if config['rewards']:
        print(f"  - Core behavior detected: {config['label']}")
    else:
        print("  - No specific core behavior detected. Will use default adversarial behavior.")

    print(f"INFO: Parsed core reward config: {config}")
    return config