import pickle
import torch
import torchvision.transforms as T
from PIL import Image
import numpy as np
import os
from pathlib import Path

# # 修改为你的 .pkl 文件路径
# file_path = os.environ["CHALLENGER_BATCH_FILE"]

# try:
#     with open(file_path, "rb") as f:
#         data_batch = pickle.load(f)

#     print("成功加载 pkl 文件！")
#     print("\nBatch 中包含的键 (Keys):")
#     for key in data_batch.keys():
#         value = data_batch[key]
#         value_type = type(value)
#         shape_info = ""
#         if isinstance(value, torch.Tensor):
#             shape_info = f" | Shape: {value.shape}"
#         print(f"- {key}: <{value_type.__name__}>{shape_info}")

# except FileNotFoundError:
#     print(f"错误：找不到文件 {file_path}")
# except Exception as e:
#     print(f"加载或分析文件时发生错误: {e}")

############ Batch 中包含的键 (Keys):
############ pixel_values: <Tensor> | Shape: torch.Size([1, 233, 6, 3, 224, 400])  [批次为1，233帧，6个视角，每个图像3通道224x400]##############





# --- 配置区 ---
ATG_ROOT = Path(__file__).resolve().parents[1]
pkl_path = os.environ.get("CHALLENGER_BATCH_FILE", str(ATG_ROOT / "data/batch_0015.pkl"))
output_dir = os.environ.get("CHALLENGER_CAMERA_VIS_DIR", str(ATG_ROOT / "outputs/camera_vis"))
frame_to_visualize = 20  # 选择你想要可视化的帧索引
# ----------------

# 确保输出目录存在
os.makedirs(output_dir, exist_ok=True)

# 1. 加载 .pkl 文件
with open(pkl_path, 'rb') as f:
    data_batch = pickle.load(f)

# 2. 提取并准备 pixel_values 张量
pixel_values_tensor = data_batch['pixel_values'].squeeze(0) # 移除batch维度
num_frames, num_views, C, H, W = pixel_values_tensor.shape
print(f"场景包含 {num_frames} 帧, 每帧有 {num_views} 个视角, 图像尺寸: {H}x{W}")

# 3. 提取指定帧的所有6个视角图像
if frame_to_visualize >= num_frames:
    print(f"错误：帧索引 {frame_to_visualize} 超出范围 (共 {num_frames} 帧)")
else:
    # 形状: [num_views, C, H, W]
    frame_images_tensor = pixel_values_tensor[frame_to_visualize]
    
    pil_images = []
    for i in range(num_views):
        single_image_tensor = frame_images_tensor[i]
        
        # 反归一化: 从 [-1, 1] -> [0, 1]
        unnormalized_tensor = (single_image_tensor + 1.0) / 2.0
        
        # 转换为 PIL Image
        transform_to_pil = T.ToPILImage()
        pil_img = transform_to_pil(unnormalized_tensor)
        pil_images.append(pil_img)
        
    print(f"已将第 {frame_to_visualize} 帧的 {len(pil_images)} 张图像转换为PIL Image。")

    # 4. 拼接图像
    # 我们将图像排列成一个 2x3 的网格
    # 排列顺序通常是：
    # CAM_FRONT_LEFT,  CAM_FRONT,  CAM_FRONT_RIGHT
    # CAM_BACK_LEFT,   CAM_BACK,   CAM_BACK_RIGHT
    # (这个顺序需要根据下面的方法确认，但我们可以先按这个假设拼接)
    
    # 假设 view_index 的顺序对应下面的摄像头名称（稍后我们会验证）
    # cam_order = ['CAM_FRONT', 'CAM_FRONT_RIGHT', 'CAM_BACK_RIGHT', 'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_FRONT_LEFT']
    # 让我们先假设一个常见的 mmdet3d 顺序：
    # [CAM_FRONT, CAM_FRONT_RIGHT, CAM_FRONT_LEFT, CAM_BACK, CAM_BACK_RIGHT, CAM_BACK_LEFT]
    # 根据这个假设，重新排列图像以方便拼接
    # top_row = [pil_images[2], pil_images[0], pil_images[1]] # F_L, F, F_R
    # bottom_row = [pil_images[5], pil_images[3], pil_images[4]] # B_L, B, B_R
    
    # 为了避免猜错顺序，我们先按索引 0-5 的原始顺序拼接
    # 0, 1, 2
    # 3, 4, 5
    top_row = pil_images[0:3]
    bottom_row = pil_images[3:6]

    # 将PIL Image列表转换为numpy数组以便拼接
    top_row_np = [np.array(img) for img in top_row]
    bottom_row_np = [np.array(img) for img in bottom_row]

    # 横向拼接
    stitched_top = np.hstack(top_row_np)
    stitched_bottom = np.hstack(bottom_row_np)
    
    # 纵向拼接
    final_image_np = np.vstack([stitched_top, stitched_bottom])
    
    # 将最终的numpy数组转回PIL Image
    final_image_pil = Image.fromarray(final_image_np)
    
    # 5. 保存最终的拼接大图
    # 从 pkl 文件名中提取场景信息
    scene_name = os.path.basename(pkl_path).replace('.pkl', '')
    save_path = os.path.join(output_dir, f"{scene_name}_frame_{frame_to_visualize}.png")
    final_image_pil.save(save_path)
    
    print(f"\n拼接后的环视图已保存到: {save_path}")
