import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os
from diffusers import DDIMScheduler
import math
from typing import cast
from advtg.Scene_Cond_Diff.nnp import *
import datetime
import pickle


def fix_frictions_and_headings(traj: torch.Tensor):
    # traj: (batch_size, H * 3) in local frame
    # steps at the beginning of each trajectory are usually irregular, interpolate them
    batch_size = traj.shape[0]
    traj = traj.reshape(batch_size, -1, 3) # (batch_size, H, 3)
    # traj[:, 0, :] = 0.0
    valid_mask = traj[:, :, 0].abs() > 0.5
    valid_idxs = valid_mask.long().argmax(dim=1) # (batch_size,)
    for i in range(batch_size):
        # int_input = traj[i:i+1, [0, valid_idxs[i]], :].permute(0, 2, 1) # (1, 3, 2)
        # int_output = F.interpolate(int_input, size=valid_idxs[i] + 1, mode='linear') # (1, 3, vi)
        # traj[i:i+1, :valid_idxs[i] + 1, :] = int_output.permute(0, 2, 1)
        wei = torch.arange(1, valid_idxs[i] + 1, device=traj.device).float() / (valid_idxs[i] + 1) # (vi,)
        traj[i, :valid_idxs[i], :] = traj[i, valid_idxs[i], :] * wei[:, None] 
    
    # traj: (B, H, 3)
    HOR = traj.shape[1]
    traj[:, 1:HOR-1, 2] = torch.atan2(traj[:, 2:HOR, 1] - traj[:, 0:HOR-2, 1], traj[:, 2:HOR, 0] - traj[:, 0:HOR-2, 0])
    traj[:, 0, 2] = traj[:, 1, 2]
    traj[:, HOR-1, 2] = traj[:, HOR-2, 2]

    traj = traj.reshape(batch_size, -1)
    return traj


#########数据增强（添加扰动，增加轨迹多样性，轨迹数量不变，只是对轨迹进行了形状的改变）
def aug_traj(traj: torch.Tensor):
    traj = traj.reshape(traj.shape[0], -1, 3)
    # traj: (B, H, 3)
    BATCH_SIZE = traj.shape[0]
    SLICE_SIZE = BATCH_SIZE // 4
    scale = torch.rand((SLICE_SIZE, 1), device=traj.device) * 0.6 + 0.2 # [0.2, 0.8]
    traj[1*SLICE_SIZE:2*SLICE_SIZE, :, 0] *= scale
    scale = torch.rand((SLICE_SIZE, 1), device=traj.device) * 0.6 + 1.2 # [1.2, 1.8]
    traj[2*SLICE_SIZE:3*SLICE_SIZE, :, 0] *= scale
    scale = torch.rand((SLICE_SIZE, 1), device=traj.device) + 0.5 # [0.5, 1.5]
    traj[3*SLICE_SIZE:4*SLICE_SIZE, :, 0:2] *= scale[..., None]
    # idx = np.random.randint(0, BATCH_SIZE)
    # traj[idx] *= 0.01 # add a stop option
    return traj.reshape(traj.shape[0], -1)


class AdvKinematicDiffusionModel(nn.Module):
    def __init__(
        self,
        feature_dim: int = 256,
        T: int = 100,
        predictions_per_sample: int = 16,
        max_dist: float = 200,           # used to normalize ALL tokens (incl. trajectory)
        easy_validation: bool = False,  # instead of starting from pure noise, start with not that much noise at inference,
        use_verlet: bool = True,
        ignore_history: bool = True,
        ckpt_path: str = None,
        # ========== 新增参数 =============
        use_semantic_embedding: bool = False, # 控制是否使用语义的总开关
        num_semantic_classes: int = 10,       # 你的语义类别总数 (e.g., "直行", "左转"...)
        semantic_embed_dim: int = 768,         # 推荐使用与文本编码器匹配的维度
        #=========== 新增参数 =============
        use_dynamic_conditions: bool = False, # 控制是否使用场景信息的总开关
        condition_vector_dim: int = 6         # 您的场景向量维度
    ):
        
        super(AdvKinematicDiffusionModel, self).__init__()
    
        self.feature_dim = feature_dim
        self.T = T
        self.H = 16
        self.output_dim = self.H * 3
        self.predictions_per_sample = predictions_per_sample
        self.max_dist = max_dist
        self.easy_validation = easy_validation
        self.use_verlet = use_verlet
        self.ignore_history = ignore_history

        self.standardizer = VerletStandardizer()

        # DIFFUSER
        self.scheduler = DDIMScheduler(
            num_train_timesteps=self.T,
            beta_schedule='scaled_linear',
            prediction_type='epsilon',
        )
        self.scheduler.set_timesteps(self.T)

        self.history_encoder = nn.Sequential(
            nn.Linear(7, self.feature_dim),
            nn.ReLU(),
            nn.Linear(self.feature_dim, self.feature_dim)
        )

        self.sigma_encoder = nn.Sequential(
            SinusoidalPosEmb(self.feature_dim),
            nn.Linear(self.feature_dim, self.feature_dim),
            nn.ReLU(),
            nn.Linear(self.feature_dim, self.feature_dim)
        )
        self.sigma_proj_layer = nn.Linear(self.feature_dim * 2, self.feature_dim)

        self.trajectory_encoder = nn.Linear(3, self.feature_dim)
        self.trajectory_time_embeddings = RotaryPositionEncoding(self.feature_dim)
        self.type_embedding = nn.Embedding(3, self.feature_dim) # trajectory, noise token

        # ==================== 新增：语义条件化模块 ====================
        self.use_semantic_embedding = use_semantic_embedding
        if self.use_semantic_embedding:
            # 方案A: 简单的 Embedding 层 (如果你用整数代表语义类别)
            self.semantic_encoder = nn.Embedding(num_semantic_classes, self.feature_dim)
            
            # 方案B: 使用预训练的文本编码器 (更强大，如果你用自然语言做输入)
            # from transformers import T5EncoderModel
            # self.text_encoder = T5EncoderModel.from_pretrained("t5-small")
            # # 需要一个投影层来匹配维度
            # self.text_projection = nn.Linear(self.text_encoder.config.d_model, self.feature_dim)

        # ==================== 新增：场景条件化模块 ====================
        self.use_dynamic_conditions = use_dynamic_conditions
        if self.use_dynamic_conditions:
            # 创建一个简单的MLP来编码场景向量
            self.dynamic_condition_encoder = nn.Sequential(
                nn.Linear(condition_vector_dim, self.feature_dim // 2),
                nn.ReLU(),
                nn.Linear(self.feature_dim // 2, self.feature_dim)
            )
        
        ########################交叉注意力开启###########################################
        self.global_attention_layers = torch.nn.ModuleList([
            ParallelAttentionLayer(
                d_model=self.feature_dim, 
                self_attention1=True, self_attention2=False,
                cross_attention1=False, cross_attention2=True, ###############<--- 关键修改：开启交叉注意力############
                rotary_pe=True
            )for _ in range(8)
        ])

        self.decoder_mlp = nn.Sequential(
            nn.Linear(self.feature_dim, self.feature_dim),
            nn.ReLU(),
            nn.Linear(self.feature_dim, 3)
        )

        self.all_trajs = []

        if ckpt_path is not None:
            self.load_state_dict(torch.load(ckpt_path))
        else:
            self.apply(self._init_weights)

        self.precompute_variances()

    def precompute_variances(self):
        """
        Precompute variances from alphas
        """
        sqrt_alpha_prod = self.scheduler.alphas_cumprod[self.scheduler.timesteps] ** 0.5
        sqrt_one_minus_alpha_prod = (1 - self.scheduler.alphas_cumprod[self.scheduler.timesteps]) ** 0.5
        self._variances = sqrt_one_minus_alpha_prod / sqrt_alpha_prod

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            module.weight.data.normal_(mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)
    
    def encode_scene_features(self, his_ego_trajectory):
        if self.ignore_history:
            his_ego_trajectory = torch.zeros_like(his_ego_trajectory)
        ego_features = self.history_encoder(his_ego_trajectory) # Bx5x7 -> Bx5xD

        ego_type_embedding = self.type_embedding(torch.as_tensor([[0]], device=ego_features.device))
        ego_type_embedding = ego_type_embedding.repeat(ego_features.shape[0],5,1)

        return ego_features, ego_type_embedding

    def denoise(self, ego_trajectory, sigma, state_features, semantic_condition=None, dynamic_conditions=None):
        batch_size = ego_trajectory.shape[0]

        state_features, state_type_embedding = state_features
        
        # Trajectory features
        ego_trajectory = ego_trajectory.reshape(ego_trajectory.shape[0],self.H,3)
        trajectory_features = self.trajectory_encoder(ego_trajectory)

        trajectory_type_embedding = self.type_embedding(
            torch.as_tensor([1], device=ego_trajectory.device)
        )[None].repeat(batch_size,self.H,1)


        # ==================== 新增：处理语义条件 =====================
        semantic_context = None
        if self.use_semantic_embedding and semantic_condition is not None:
            # 方案A: 如果 semantic_condition 是整数类别
            semantic_context = self.semantic_encoder(semantic_condition) 
            # semantic_context = semantic_context.unsqueeze(1) 

            # 方案B: 如果 semantic_condition 是文本 token
            # with torch.no_grad():
            #     encoder_outputs = self.text_encoder(input_ids=semantic_condition)
            # semantic_context = encoder_outputs.last_hidden_state # Shape: [B, SeqLen, D_text]
            # semantic_context = self.text_projection(semantic_context) # Shape: [B, SeqLen, D]
        # ==============================================================


        # ================(*** NEW ***) 处理动态场景条件========================#
        dynamic_context = None
        if self.use_dynamic_conditions and dynamic_conditions is not None:
            dynamic_context = self.dynamic_condition_encoder(dynamic_conditions) # Shape: [B, D]
            dynamic_context = dynamic_context.unsqueeze(1) # Shape: [B, 1, D]

        ####################(*** NEW ***) 组合所有条件上下文################################
        combined_context = []
        if semantic_context is not None:
            combined_context.append(semantic_context)
        if dynamic_context is not None:
            combined_context.append(dynamic_context)
        
        if combined_context:
            context_features = torch.cat(combined_context, dim=1) # Shape: [B, NumContexts, D]
        else:
            context_features = None
        # ================================================================================#


        # Concatenate all features
        all_features = torch.cat([state_features, trajectory_features], dim=1)
        all_type_embedding = torch.cat([state_type_embedding, trajectory_type_embedding], dim=1)

        # Sigma encoding
        sigma = sigma.reshape(-1,1)
        if sigma.numel() == 1:
            sigma = sigma.repeat(batch_size,1)
        sigma = sigma.float() / self.T
        sigma_embeddings = self.sigma_encoder(sigma)
        sigma_embeddings = sigma_embeddings.reshape(batch_size,1,self.feature_dim)

        # Concatenate sigma features and project back to original feature_dim
        sigma_embeddings = sigma_embeddings.repeat(1,all_features.shape[1],1)
        all_features = torch.cat([all_features, sigma_embeddings], dim=2)
        all_features = self.sigma_proj_layer(all_features)

        # Generate attention mask
        seq_len = all_features.shape[1]
        indices = torch.arange(seq_len, device=all_features.device)
        dists = (indices[None] - indices[:,None]).abs()
        attn_mask = dists > 1       # TODO: magic number

        # Generate relative temporal embeddings
        temporal_embedding = self.trajectory_time_embeddings(indices[None].repeat(batch_size,1))

        # Global self-attentions
        for layer in self.global_attention_layers:            
            all_features, _ = layer(
                seq1=all_features, 
                seq2=context_features,  # 传入组合后的上下文
                seq1_key_padding_mask=None, 
                seq2_key_padding_mask=None,
                seq1_pos=temporal_embedding,
                seq2_pos=None,  # 语义条件通常没有时序位置编码
                seq1_sem_pos=all_type_embedding,
                seq2_sem_pos=None, # 语义条件也没有语义位置编码
                attn_mask_11=attn_mask,
                attn_mask_12=None,
                attn_mask_21=None,
                attn_mask_22=None
            )

        trajectory_features = all_features[:,-self.H:]
        out = self.decoder_mlp(trajectory_features).reshape(trajectory_features.shape[0],-1)
        return out # , all_weights
    

    # =========================== 新增的生成函数 =================================
    # ==========================================================================
    @torch.no_grad()
    def generate_trajectory(self, state_features, semantic_condition=None, dynamic_conditions=None):
        """
        在推理时，从纯噪声开始，根据条件生成一条轨迹。
        
        Args:
            state_features: 模型编码后的历史轨迹特征。
            semantic_condition: 语义标签，shape [B, 1]。
            use_ema: 是否使用 Exponential Moving Average (如果未来你实现了的话)。
            
        Returns:
            torch.Tensor: 生成的未来轨迹, shape [B, 48]。
        """
        self.eval() # 确保模型在评估模式
        
        # 获取批次大小
        batch_size = state_features[0].shape[0]
        device = state_features[0].device
        
        # 1. 从纯高斯噪声开始
        # 注意 ego_trajectory 是模型的直接输入，应该是标准化后的
        ego_trajectory = torch.randn((batch_size, self.output_dim), device=device)
        
        # 2. 迭代去噪
        for t in self.scheduler.timesteps:
            # 预测噪声
            predicted_noise = self.denoise(ego_trajectory, t.to(device), state_features, semantic_condition, dynamic_conditions) # <--- 传递新参数
            
            # 使用 scheduler 计算上一步的样本
            # eta=0.0 表示 DDIM，是确定性去噪，推理时常用
            out = self.scheduler.step(predicted_noise, t, ego_trajectory, eta=0.0)
            ego_trajectory = out.prev_sample

        # 3. 逆标准化，得到物理世界的轨迹
        # 注意: standardizer 需要的是原始历史轨迹，而不是编码后的特征
        # 在实际训练脚本中，你需要传递原始的 history tensor
        # 这里我们假设 state_features 是从 history tensor 来的，所以无法直接用
        # 这是一个设计上的提示，我们将在训练脚本中处理
        
        # 暂时返回标准化后的轨迹，在训练脚本中处理逆标准化
        return ego_trajectory

    
    def rollout(
        self,
        state_features,
        ego_trajectory,
        ego_agent_features,
        scorer_fn,
        semantic_condition=None,  ##### <<<核心修改 1：在这里添加 semantic_condition 参数 >>>
        initial_rollout=True, 
        deterministic=False,   #####确定性：deterministic=False: 在去噪时加入额外的随机性（eta > 0.0）。这会显著增加生成轨迹的多样性
        n_trunc_steps=5, 
        noise_scale=1.0, 
        ablate_diffusion=False
    ):
        if initial_rollout:
            timesteps = self.scheduler.timesteps
        else:
            timesteps = self.scheduler.timesteps[-n_trunc_steps:]

        if ablate_diffusion and not initial_rollout:
            timesteps = []

        for t in timesteps:
            residual = torch.zeros_like(ego_trajectory)

            with torch.no_grad():
                #==============================将接收到的条件传递给 denoise 函数=========================================#
                residual += self.denoise(ego_trajectory, t.to(ego_trajectory.device), state_features, semantic_condition)

            if deterministic:
                eta = 0.0
            else:
                prev_alpha = self.scheduler.alphas[t-1]
                alpha = self.scheduler.alphas[t]
                eta = noise_scale * torch.sqrt((1 - prev_alpha) / (1 - alpha)) * \
                        torch.sqrt((1 - alpha) / prev_alpha)

            out = self.scheduler.step(residual, t, ego_trajectory, eta=eta)
            ego_trajectory = out.prev_sample
        # 逆标准化，得到物理轨迹
        ego_trajectory = self.standardizer.untransform_features(ego_agent_features, ego_trajectory)

        # 数据增强，只在初始生成时做
        if initial_rollout:
            ego_trajectory = aug_traj(ego_trajectory)

        # <<< 核心修改 3：评分函数也可能需要条件信息 >>>--------为了灵活性，我们可以在这里把条件也传给评分函数
        scores, info = scorer_fn(ego_trajectory, semantic_condition)

        return ego_trajectory, scores, info



    def renoise(self, ego_trajectory, t):
        noise = torch.randn(ego_trajectory.shape, device=ego_trajectory.device)
        ego_trajectory = self.scheduler.add_noise(ego_trajectory, noise, self.scheduler.timesteps[-t])
        return ego_trajectory