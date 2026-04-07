"""
Within-Domain Augmentation in Latent Space
论文 3.3.1 节实现

包含两种核心变换：
1. Centrifugal Transformation: 离心变换，让样本远离域中心，创造困难样本
2. Additive Transformation: 加性变换，添加GMM噪声增加鲁棒性

优化点:
1. ✅ Centrifugal 支持 Direct 和 Indirect 两种模式
2. ✅ Additive 使用 GMM 噪声
3. ✅ 只对 Fake 样本进行增强
4. ✅ Fusion Layer 融合原始和增强特征
5. ✅ 支持训练/推理模式切换
6. ✅ 兼容 AMP 混合精度训练
7. ✅✅✅ [修复] labels=None 时严格报错
8. ✅✅✅ [修复] 数值安全检查提前到子函数
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class AdditiveTransformation(nn.Module):
    """
    Within-Domain Augmentation 模块
    
    结合 Centrifugal 和 Additive 两种变换：
    
    1. Centrifugal (论文 Eq. 2-3):
       - Direct:   ẑ = z + β(z - μ)     # 远离域中心
       - Indirect: ẑ = z + β(a - z)     # 靠近困难样本
    
    2. Additive (论文 Eq. 5):
       - ẑ = z + β·ε, 其中 ε ~ GMM
    
    ✅ 只对 Fake 样本进行增强，Real 样本保持不变
    
    Args:
        num_components: GMM 的高斯分量数 (G)
        beta: 噪声缩放因子的最大值，实际 β ∈ [0, beta]
        feature_dim: 特征维度 (C)
        learnable_params: 是否学习 GMM 参数
        use_fusion: 是否使用 Fusion Layer
        fusion_type: Fusion 类型 ('linear', 'gated', 'residual')
        use_centrifugal: 是否启用离心变换
        centrifugal_beta: 离心变换的 β 最大值
        centrifugal_mode: 离心模式 ('direct', 'indirect', 'both')
        use_additive: 是否启用加性变换
        centrifugal_weight: 离心变换权重
        additive_weight: 加性变换权重
    """
    
    def __init__(
        self, 
        num_components: int = 3,
        beta: float = 0.1,
        feature_dim: int = 1024,
        learnable_params: bool = False,
        use_fusion: bool = True,
        fusion_type: str = 'gated',
        # ✅ [新增] Centrifugal 参数
        use_centrifugal: bool = True,
        centrifugal_beta: float = 0.3,
        centrifugal_mode: str = 'direct',  # 'direct', 'indirect', 'both'
        # ✅ [新增] Additive 开关
        use_additive: bool = True,
        # ✅ [新增] 变换权重
        centrifugal_weight: float = 1.0,
        additive_weight: float = 1.0,
    ):
        super().__init__()
        
        # 基础参数
        self.num_components = num_components
        self.beta_max = beta  # Additive 的 β 最大值
        self.feature_dim = feature_dim
        self.learnable_params = learnable_params
        self.use_fusion = use_fusion
        self.fusion_type = fusion_type
        
        # Centrifugal 参数
        self.use_centrifugal = use_centrifugal
        self.centrifugal_beta = centrifugal_beta
        self.centrifugal_mode = centrifugal_mode
        
        # Additive 参数
        self.use_additive = use_additive
        
        # 变换权重
        self.centrifugal_weight = centrifugal_weight
        self.additive_weight = additive_weight
        
        # ============ GMM 参数初始化 ============
        if learnable_params:
            self.pi_logits = nn.Parameter(torch.zeros(num_components))
            log_std = torch.zeros(num_components, feature_dim)
            nn.init.normal_(log_std, mean=-2.0, std=0.5)
            self.log_std = nn.Parameter(log_std)
        else:
            pi = torch.ones(num_components) / num_components
            self.register_buffer('pi', pi)
            std_values = torch.linspace(0.1, 0.5, num_components).unsqueeze(1)
            std_values = std_values.expand(-1, feature_dim).clone()
            self.register_buffer('std', std_values)
        
        # ============ Fusion Layer ============
        if use_fusion:
            if fusion_type == 'linear':
                self.fusion = nn.Sequential(
                    nn.Linear(feature_dim * 2, feature_dim),
                    nn.LayerNorm(feature_dim),
                    nn.GELU(),
                    nn.Linear(feature_dim, feature_dim)
                )
                self._init_fusion_linear()
                
            elif fusion_type == 'gated':
                self.gate_net = nn.Sequential(
                    nn.Linear(feature_dim * 2, feature_dim),
                    nn.Sigmoid()
                )
                self._init_fusion_gated()
                
            elif fusion_type == 'residual':
                self.residual_scale = nn.Parameter(torch.tensor(0.1))
            
            else:
                raise ValueError(f"Unknown fusion_type: {fusion_type}")
        
        self._print_config()
    
    def _print_config(self):
        """打印配置信息"""
        print(f"\n[AdditiveTransform] ========== Configuration ==========")
        print(f"  Feature dim: {self.feature_dim}")
        print(f"  ✅ Fake-only augmentation: ENABLED")
        print(f"  --- Centrifugal Transformation ---")
        print(f"    Enabled: {self.use_centrifugal}")
        if self.use_centrifugal:
            print(f"    Mode: {self.centrifugal_mode}")
            print(f"    Beta range: [0, {self.centrifugal_beta}]")
            print(f"    Weight: {self.centrifugal_weight}")
        print(f"  --- Additive Transformation ---")
        print(f"    Enabled: {self.use_additive}")
        if self.use_additive:
            print(f"    GMM components: {self.num_components}")
            print(f"    Beta range: [0, {self.beta_max}]")
            print(f"    Learnable params: {self.learnable_params}")
            print(f"    Weight: {self.additive_weight}")
        print(f"  --- Fusion ---")
        print(f"    Enabled: {self.use_fusion}")
        if self.use_fusion:
            print(f"    Type: {self.fusion_type}")
        print(f"{'='*50}\n")
    
    def _init_fusion_linear(self):
        """初始化线性融合层"""
        nn.init.zeros_(self.fusion[-1].weight)
        nn.init.zeros_(self.fusion[-1].bias)
    
    def _init_fusion_gated(self):
        """初始化门控融合层，使初始 gate 接近较小值"""
        nn.init.zeros_(self.gate_net[0].weight)
        nn.init.constant_(self.gate_net[0].bias, -2.0)  # sigmoid(-2) ≈ 0.12
    
    # ==================== Centrifugal Transformation ====================
    def _compute_centrifugal(self, z, fake_mask_bool):
        """
        计算离心变换
        
        论文公式：
        - Direct (Eq. 2):   ẑ = z + β(z - μ)
        - Indirect (Eq. 3): ẑ = z + β(a - z)
        
        Args:
            z: [B, N, C] 特征
            fake_mask_bool: [B] bool tensor，True 表示 fake
        
        Returns:
            centrifugal_delta: [B, N, C] 离心方向的增量
        """
        B, N, C = z.shape
        device = z.device
        dtype = z.dtype
        
        # 如果没有 fake 样本，返回零
        if fake_mask_bool.sum() == 0:
            return torch.zeros_like(z)
        
        # 提取 fake 样本
        fake_features = z[fake_mask_bool]  # [num_fake, N, C]
        num_fake = fake_features.shape[0]
        
        # ============ 计算域中心 μ (Eq. 1) ============
        # μ = (1/B) * Σ z_j
        fake_center = fake_features.mean(dim=0, keepdim=True)  # [1, N, C]
        
        # ============ 随机采样 β ============
        beta = torch.rand(1, device=device, dtype=dtype) * self.centrifugal_beta
        
        # ============ 计算离心方向 ============
        if self.centrifugal_mode == 'direct':
            # Direct (Eq. 2): 远离中心
            # direction = z - μ
            direction = fake_features - fake_center  # [num_fake, N, C]
            
        elif self.centrifugal_mode == 'indirect':
            # Indirect (Eq. 3): 靠近困难样本
            # 找到距离中心最远的样本 a
            
            # 使用 CLS token (第一个 token) 计算距离
            cls_features = fake_features[:, 0, :]  # [num_fake, C]
            cls_center = fake_center[:, 0, :]  # [1, C]
            
            distances = torch.norm(cls_features - cls_center, dim=-1)  # [num_fake]
            hardest_idx = distances.argmax()
            
            hard_example = fake_features[hardest_idx:hardest_idx+1]  # [1, N, C]
            
            # direction = a - z (朝向困难样本)
            direction = hard_example - fake_features  # [num_fake, N, C]
            
        elif self.centrifugal_mode == 'both':
            # 结合两种模式（随机选择）
            use_direct = torch.rand(1, device=device) > 0.5
            
            if use_direct:
                direction = fake_features - fake_center
            else:
                cls_features = fake_features[:, 0, :]
                cls_center = fake_center[:, 0, :]
                distances = torch.norm(cls_features - cls_center, dim=-1)
                hardest_idx = distances.argmax()
                hard_example = fake_features[hardest_idx:hardest_idx+1]
                direction = hard_example - fake_features
        
        else:
            raise ValueError(f"Unknown centrifugal_mode: {self.centrifugal_mode}")
        
        # ✅✅✅ [修复2] 数值安全检查提前到这里
        direction = torch.nan_to_num(direction, nan=0.0, posinf=0.0, neginf=0.0)
        
        # ============ 构建完整的增量张量 ============
        centrifugal_delta = torch.zeros_like(z)
        centrifugal_delta[fake_mask_bool] = beta * direction
        
        return centrifugal_delta
    
    # ==================== Additive Transformation ====================
    def _sample_gmm_noise(self, shape, device, dtype):
        """
        从高斯混合模型采样噪声
        
        论文 Eq. 5: ε ~ Σ π_k · N(0, Σ_k)
        """
        B, N, C = shape
        
        if self.learnable_params:
            pi = torch.softmax(self.pi_logits, dim=0)
            std = torch.exp(self.log_std)
        else:
            pi = self.pi
            std = self.std
        
        # 采样分量索引
        component_indices = torch.multinomial(
            pi, 
            num_samples=B * N, 
            replacement=True
        ).view(B, N)
        
        # 采样基础噪声
        base_noise = torch.randn(B, N, C, device=device, dtype=dtype)
        
        # 根据分量缩放
        noise = torch.zeros_like(base_noise)
        for k in range(self.num_components):
            mask = (component_indices == k).unsqueeze(-1)
            noise = noise + mask * base_noise * std[k].to(device).to(dtype)
        
        # ✅✅✅ [修复2] 数值安全检查提前到这里
        noise = torch.nan_to_num(noise, nan=0.0, posinf=0.0, neginf=0.0)
        
        return noise
    
    def _compute_additive(self, z, fake_mask_float):
        """
        计算加性变换
        
        论文 Eq. 5: ẑ = z + β·ε
        
        Args:
            z: [B, N, C] 特征
            fake_mask_float: [B, 1, 1] float mask
        
        Returns:
            additive_delta: [B, N, C] 加性噪声增量
        """
        B, N, C = z.shape
        device = z.device
        dtype = z.dtype
        
        # 随机采样 β
        beta = torch.rand(1, device=device, dtype=dtype) * self.beta_max
        
        # 采样 GMM 噪声（内部已做数值安全检查）
        noise = self._sample_gmm_noise((B, N, C), device, dtype)
        
        # 只对 fake 样本添加噪声
        additive_delta = beta * noise * fake_mask_float
        
        return additive_delta
    
    # ==================== Forward ====================
    def forward(self, z, labels=None):
        """
        前向传播
        
        应用 Centrifugal 和 Additive 变换（只对 Fake 样本）
        
        Args:
            z: [B, N, C] 潜在特征
            labels: [B] 样本标签 (0=real, 1=fake)
        
        Returns:
            z_out: [B, N, C] 增强后的特征
        """
        # 推理模式不增强
        if not self.training:
            return z
        
        B, N, C = z.shape
        device = z.device
        dtype = z.dtype
        
        # ============ ✅✅✅ [修复1] 构建 Fake Mask - 严格模式 ============
        if labels is not None:
            fake_mask_bool = (labels == 1)  # [B] bool
            fake_mask_float = fake_mask_bool.float().view(B, 1, 1)  # [B, 1, 1]
            
            # 如果没有 fake 样本，直接返回
            if fake_mask_bool.sum() == 0:
                return z
        else:
            # ✅✅✅ [修复1] 训练时必须提供 labels
            if self.training:
                raise ValueError(
                    "[AdditiveTransform] Training mode requires labels! "
                    "Fake-only augmentation cannot work without label information. "
                    "Please pass labels (0=real, 1=fake) to the forward function."
                )
            # 推理时不增强（这行理论上不会执行，因为前面已经 return）
            return z
        
        # ============ 初始化增量 ============
        total_delta = torch.zeros_like(z)
        num_transforms = 0
        
        # ============ 1. Centrifugal Transformation ============
        if self.use_centrifugal:
            centrifugal_delta = self._compute_centrifugal(z, fake_mask_bool)
            total_delta = total_delta + self.centrifugal_weight * centrifugal_delta
            num_transforms += self.centrifugal_weight
        
        # ============ 2. Additive Transformation ============
        if self.use_additive:
            additive_delta = self._compute_additive(z, fake_mask_float)
            total_delta = total_delta + self.additive_weight * additive_delta
            num_transforms += self.additive_weight
        
        # ============ 加权平均（如果两个都启用）============
        if num_transforms > 0:
            total_delta = total_delta / num_transforms
        
        # ============ 应用增强 ============
        z_aug = z + total_delta
        
        # ============ Fusion Layer ============
        if self.use_fusion:
            if self.fusion_type == 'linear':
                z_concat = torch.cat([z, z_aug], dim=-1)
                z_fused = self.fusion(z_concat)
                # 残差连接 + fake mask
                z_out = z + fake_mask_float * z_fused
                
            elif self.fusion_type == 'gated':
                z_concat = torch.cat([z, z_aug], dim=-1)
                gate = self.gate_net(z_concat)
                # gate 控制增强程度
                z_out = z + fake_mask_float * gate * (z_aug - z)
                
            elif self.fusion_type == 'residual':
                z_out = z + fake_mask_float * self.residual_scale * (z_aug - z)
        else:
            # 无 fusion，直接混合
            z_out = z * (1 - fake_mask_float) + z_aug * fake_mask_float
        
        # ✅✅✅ [注释] 这里不再需要，因为在子函数中已经做了
        # z_out = torch.nan_to_num(z_out, nan=0.0, posinf=0.0, neginf=0.0)
        
        return z_out
    
    def get_current_gate(self):
        """获取当前门控值（用于监控）"""
        if self.use_fusion and self.fusion_type == 'gated':
            with torch.no_grad():
                bias = self.gate_net[0].bias.mean()
                return torch.sigmoid(bias).item()
        elif self.use_fusion and self.fusion_type == 'residual':
            return self.residual_scale.item()
        return None
    
    def extra_repr(self):
        """打印额外信息"""
        info = []
        info.append(f'feature_dim={self.feature_dim}')
        
        if self.use_centrifugal:
            info.append(f'centrifugal(mode={self.centrifugal_mode}, β_max={self.centrifugal_beta})')
        if self.use_additive:
            info.append(f'additive(GMM={self.num_components}, β_max={self.beta_max})')
        
        if self.use_fusion:
            gate_val = self.get_current_gate()
            gate_str = f', gate={gate_val:.3f}' if gate_val is not None else ''
            info.append(f'fusion={self.fusion_type}{gate_str}')
        
        return ', '.join(info)
