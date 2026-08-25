import pickle
import os
import torch
import numpy as np
from pathlib import Path

# 确保能从你的项目中导入这些函数
from advtg.deb import frame_vis
from advtg.utils import *
from advtg.kg_parser import *

def diagnose_coordinates(batch_path: str, frame_to_inspect: int):
    """
    一个专门用于诊断坐标系的函数。
    它会打印指定帧所有物体的局部雷达坐标，并生成对应的BEV图。
    """
    print(f"--- Starting Coordinate Diagnosis for: {batch_path} ---")
    print(f"--- Inspecting Frame: {frame_to_inspect} ---")

    # 1. 加载数据
    with open(batch_path, 'rb') as f:
        batch = pickle.load(f)
    
    # 确保 des_info 存在
    batch = prepare_des_info(batch)

    # 2. 提取所需数据
    corners_lidar = batch['bboxes_3d_data'][0].data['bboxes']
    classes = batch['bboxes_3d_data'][0].data['classes']
    NUM_OBJS = corners_lidar.shape[2]
    
    # 3. 生成 BEV 图像以供参考
    output_image_path = f"coord_debug_frame_{frame_to_inspect}.png"
    print(f"\nGenerating reference BEV image: {output_image_path}")
    # 调用 frame_vis，注意要用 ego_mode=True，因为雷达坐标是 ego 局部坐标
    frame_vis(batch, frame_to_inspect, ego_mode=True, render_bev=True, rich_bev=True, save_pth=output_image_path)
    print("BEV image saved.")

    # 4. 遍历所有物体，打印坐标和语义区域
    print("\n--- Object Coordinates and Semantic Regions at this frame ---")
    print("="*60)
    print(f"{'Obj ID':<8} | {'LiDAR Coords (x, y)':<25} | {'Semantic Region':<15}")
    print("-"*60)
    
    for obj_idx in range(NUM_OBJS):
        # 检查物体在当前帧是否存在
        if classes[frame_to_inspect, 0, obj_idx].item() == -1:
            continue
            
        # 提取中心点坐标
        center_lidar = corners_lidar[frame_to_inspect, 0, obj_idx, :4, :2].mean(dim=0)
        x = center_lidar[0].item()
        y = center_lidar[1].item()
        
        # 使用你现有的 get_relative_semantic_region 函数进行判断
        # 注意：这里我们同时打印两种可能的坐标映射，来找出正确的一种
        region_xy = get_relative_semantic_region(x, y) # 假设 x是横向, y是纵向
        region_yx = get_relative_semantic_region(y, -x) # 假设 x是纵向, y是横向(左为正)
                                                      # y轴取反，因为我们的函数x>0为右

        print(f"{obj_idx:<8} | (x={x:6.2f}, y={y:6.2f}){'':<8} | Raw(x,y)->'{region_xy}' | YX(-Y)->'{region_yx}'")

    print("="*60)
    print("\nDiagnosis complete. Please compare the printed coordinates with the generated image.")


if __name__ == '__main__':
    # --- 在这里填入你的文件路径和想检查的帧 ---
    atg_root = Path(__file__).resolve().parents[1]
    BATCH_FILE_PATH = os.environ.get('CHALLENGER_BATCH_FILE', str(atg_root / 'data/batch_0016.pkl'))
    FRAME_TO_INSPECT = 20 # 我们选择 t=20，因为你之前的函数能在这帧正常工作

    diagnose_coordinates(BATCH_FILE_PATH, FRAME_TO_INSPECT)
