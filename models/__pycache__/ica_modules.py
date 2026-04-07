"""
Illumination Consistency Adapter (ICA) Module
光照一致性适配器：检测局部与全局光照方向的不一致性

设计要点:
1. ✅ CLS Token 正确处理
2. ✅ AMP 兼容 (动态 dtype 转换)
3. ✅ 使用 GroupNorm/LayerNorm 替代 BatchNorm
4. ✅ 加权全局方向计算 (梯度幅度加权)
5. ✅ 全面的 NaN 防护机制
6. ✅ 可选的低频平滑 (AvgPool 近似)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class IlluminationConsistencyAdapter(nn.Module):
    """
    光照一致性适配器 (ICA)
    
    核心思想：
    - 从特征图估计 shading map
    - 用 Sobel 算子计算局部光照梯度
    - 通过加权平均得到全局光照方向
    - 计算局部与全局方向的余弦一致性
    - 用一致性图调制特征
    
    Args:
        dim: 特征维度 (CLIP ViT-L/14 = 1024)
        grid_size: patch 网格大小 (ViT-L/14 with 224 input = 16)
        num_groups: GroupNorm 的分组数
        dropout: Dropout 概率
        use_low_freq: 是否使用低频平滑
        low_freq_kernel: 低频平滑的 kernel size
    """
    
    def __init__(
        self, 
        dim: int, 
        grid_size: int = 16, 
        num_groups: int = 32, 
        dropout: float = 0.1,
        use_low_freq: bool = True,
        low_freq_kernel: int = 3
    ):
        super().__init__()
        self.dim = dim
        self.grid_h = self.grid_w = grid_size
        self.num_patches = grid_size * grid_size
        self.use_low_freq = use_low_freq
        self.low_freq_kernel = low_freq_kernel
        
        # ============ Sobel 滤波器 (不可学习) ============
        # 使用 register_buffer 而非 Parameter
        sobel_x = torch.tensor([
            [-1, 0, 1], 
            [-2, 0, 2], 
            [-1, 0, 1]
        ], dtype=torch.float32)
        
        sobel_y = torch.tensor([
            [-1, -2, -1], 
            [ 0,  0,  0], 
            [ 1,  2,  1]
        ], dtype=torch.float32)
        
        # 形状: (2, 1, 3, 3) - 2个滤波器，1个输入通道
        sobel_kernel = torch.stack([sobel_x, sobel_y]).unsqueeze(1)
        self.register_buffer('sobel_kernel', sobel_kernel)
        
        # ============ Shading 估计器 ============
        # 特征 → 标量 shading 值
        # 使用 LayerNorm (对 batch size 无依赖)
        hidden_dim = max(dim // 4, 64)  # 确保至少64维
        
        self.shading_estimator = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
            nn.Softplus()  # 非负输出，比 Sigmoid 梯度更稳定
        )
        
        # ============ 注意力调制 ============
        # 一致性图 → 特征加权
        # 确保 num_groups 能整除 dim
        actual_groups = min(num_groups, dim)
        while dim % actual_groups != 0:
            actual_groups -= 1
        
        self.attn_proj = nn.Sequential(
            nn.Conv2d(1, dim, kernel_size=1),
            nn.GroupNorm(actual_groups, dim),
            nn.GELU(),
            nn.Conv2d(dim, dim, kernel_size=1),
        )
        
        # ============ 可学习缩放因子 ============
        # 初始化为0，逐渐学习（类似 LoRA 的 alpha）
        self.scale = nn.Parameter(torch.zeros(1))
        
        # ============ 数值稳定性常量 ============
        self.eps = 1e-6
        
        self._init_weights()
        
        print(f"[ICA] Initialized:")
        print(f"  - dim: {dim}, grid: {grid_size}x{grid_size}")
        print(f"  - num_groups: {actual_groups}")
        print(f"  - use_low_freq: {use_low_freq}")
    
    def _init_weights(self):
        """权重初始化"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def _get_low_freq(self, x: torch.Tensor) -> torch.Tensor:
        """
        获取低频分量 (用 AvgPool 近似 DWT LL)
        
        Args:
            x: (B, 1, H, W)
        Returns:
            low_freq: (B, 1, H, W)
        """
        if not self.use_low_freq:
            return x
        
        padding = self.low_freq_kernel // 2
        return F.avg_pool2d(
            x, 
            kernel_size=self.low_freq_kernel, 
            stride=1, 
            padding=padding
        )
    
    def _compute_gradients(self, shading_map: torch.Tensor) -> torch.Tensor:
        """
        计算 shading map 的梯度
        
        Args:
            shading_map: (B, 1, H, W)
        Returns:
            gradients: (B, 2, H, W) - [grad_x, grad_y]
        """
        # ✅ 关键：动态转换 dtype 以兼容 AMP
        kernel = self.sobel_kernel.to(dtype=shading_map.dtype)
        
        # 计算梯度
        gradients = F.conv2d(shading_map, kernel, padding=1)
        
        return gradients
    
    def _compute_global_direction(self, gradients: torch.Tensor) -> torch.Tensor:
        """
        计算全局光照方向 (加权平均)
        
        使用梯度幅度作为权重，抑制平坦区域的噪声贡献
        
        Args:
            gradients: (B, 2, H, W) - 局部梯度 [dx, dy]
        Returns:
            global_dir: (B, 2, 1, 1) - 全局光照方向向量
        """
        # Step 1: 计算每个像素的梯度模长作为权重
        magnitude = torch.norm(gradients, p=2, dim=1, keepdim=True)  # (B, 1, H, W)
        
        # Step 2: 加权平均（高梯度区域贡献更大）
        weighted_sum = (gradients * magnitude).sum(dim=[2, 3], keepdim=True)  # (B, 2, 1, 1)
        weight_total = magnitude.sum(dim=[2, 3], keepdim=True) + self.eps  # (B, 1, 1, 1)
        
        global_direction = weighted_sum / weight_total  # (B, 2, 1, 1)
        
        # Step 3: 归一化为单位向量
        global_norm = torch.norm(global_direction, p=2, dim=1, keepdim=True) + self.eps
        global_direction = global_direction / global_norm
        
        # Step 4: 处理可能的 NaN（极端情况：整张图完全平坦）
        global_direction = torch.nan_to_num(global_direction, nan=0.0, posinf=0.0, neginf=0.0)
        
        return global_direction
    
    def _compute_consistency(
        self, 
        local_grad: torch.Tensor, 
        global_dir: torch.Tensor
    ) -> torch.Tensor:
        """
        计算局部与全局方向的余弦相似度
        
        Args:
            local_grad: (B, 2, H, W) - 局部梯度
            global_dir: (B, 2, 1, 1) - 全局方向
        Returns:
            consistency_map: (B, 1, H, W) - 值域 [-1, 1]
        """
        # 归一化局部梯度
        local_norm = torch.norm(local_grad, p=2, dim=1, keepdim=True) + self.eps
        local_unit = local_grad / local_norm
        
        # 余弦相似度: (B, 1, H, W)
        cos_sim = (local_unit * global_dir).sum(dim=1, keepdim=True)
        
        # 限制范围防止数值问题 (acos 在边界处梯度无穷大)
        cos_sim = torch.clamp(cos_sim, -1.0 + self.eps, 1.0 - self.eps)
        
        return cos_sim
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: (B, N+1, C) - 包含 CLS token 的 CLIP 特征
        Returns:
            out: (B, N+1, C) - 调制后的特征
        """
        B, N_plus_1, C = x.shape
        N = self.num_patches
        
        # ============ Step 0: 输入验证 ============
        assert N_plus_1 == N + 1, \
            f"[ICA] Expected {N+1} tokens (including CLS), got {N_plus_1}. " \
            f"Check grid_size={self.grid_h} matches your model."
        
        # ============ Step 1: 分离 CLS token ============
        cls_token = x[:, :1, :]      # (B, 1, C)
        x_spatial = x[:, 1:, :]      # (B, N, C)
        
        # ============ Step 2: 估计 shading map ============
        shading = self.shading_estimator(x_spatial)  # (B, N, 1)
        shading_map = shading.transpose(1, 2).view(B, 1, self.grid_h, self.grid_w)  # (B, 1, H, W)
        
        # 可选：低频平滑
        shading_map = self._get_low_freq(shading_map)
        
        # ============ Step 3: 计算梯度 ============
        gradients = self._compute_gradients(shading_map)  # (B, 2, H, W)
        
        # ============ Step 4: 计算全局光照方向 ============
        global_dir = self._compute_global_direction(gradients)  # (B, 2, 1, 1)
        
        # ============ Step 5: 计算一致性图 ============
        consistency_map = self._compute_consistency(gradients, global_dir)  # (B, 1, H, W)
        
        # ============ Step 6: 生成注意力权重 ============
        attn_weights = self.attn_proj(consistency_map)  # (B, C, H, W)
        attn_weights = attn_weights.flatten(2).transpose(1, 2)  # (B, N, C)
        
        # ============ Step 7: 残差连接 ============
        # scale.tanh() 限制在 [-1, 1]，初始值接近 0
        x_spatial = x_spatial + self.scale.tanh() * attn_weights * x_spatial
        
        # ============ Step 8: 重新拼接 CLS token ============
        return torch.cat([cls_token, x_spatial], dim=1)
    
    def get_debug_info(self, x: torch.Tensor) -> dict:
        """
        获取调试信息（用于可视化）
        
        Args:
            x: (B, N+1, C)
        Returns:
            dict with shading_map, gradients, consistency_map, global_dir
        """
        with torch.no_grad():
            B, N_plus_1, C = x.shape
            x_spatial = x[:, 1:, :]
            
            shading = self.shading_estimator(x_spatial)
            shading_map = shading.transpose(1, 2).view(B, 1, self.grid_h, self.grid_w)
            shading_map = self._get_low_freq(shading_map)
            
            gradients = self._compute_gradients(shading_map)
            global_dir = self._compute_global_direction(gradients)
            consistency_map = self._compute_consistency(gradients, global_dir)
            
            return {
                'shading_map': shading_map,
                'gradients': gradients,
                'global_dir': global_dir,
                'consistency_map': consistency_map,
                'scale': self.scale.tanh().item()
            }


class MultiScaleICA(nn.Module):
    """
    多尺度光照一致性适配器
    
    在多个分辨率上计算光照一致性，融合结果
    
    Args:
        dim: 特征维度
        grid_size: 基础网格大小
        scales: 下采样尺度列表 (e.g., [1, 2, 4] 表示原始、1/2、1/4)
    """
    
    def __init__(self, dim: int, grid_size: int = 16, scales: list = [1, 2]):
        super().__init__()
        self.scales = scales
        
        self.ica_modules = nn.ModuleList([
            IlluminationConsistencyAdapter(
                dim=dim,
                grid_size=grid_size // s,
                use_low_freq=(s == 1)  # 只在原始尺度使用低频平滑
            )
            for s in scales
        ])
        
        # 融合层
        self.fusion = nn.Sequential(
            nn.Linear(dim * len(scales), dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Linear(dim, dim)
        )
        
        self.scale = nn.Parameter(torch.zeros(1))
        
        print(f"[MultiScaleICA] Initialized with scales: {scales}")
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, N+1, C)
        Returns:
            out: (B, N+1, C)
        """
        B, N_plus_1, C = x.shape
        cls_token = x[:, :1, :]
        x_spatial = x[:, 1:, :]
        
        outputs = []
        
        for scale, ica in zip(self.scales, self.ica_modules):
            if scale == 1:
                out = ica(x)[:, 1:, :]  # 去掉 CLS
            else:
                # 下采样处理
                N = x_spatial.shape[1]
                H = W = int(math.sqrt(N))
                
                x_2d = x_spatial.transpose(1, 2).view(B, C, H, W)
                x_down = F.avg_pool2d(x_2d, kernel_size=scale, stride=scale)
                
                # 重新构造为 token 序列
                H_down, W_down = H // scale, W // scale
                x_down_seq = x_down.flatten(2).transpose(1, 2)  # (B, N_down, C)
                x_down_with_cls = torch.cat([cls_token, x_down_seq], dim=1)
                
                out_down = ica(x_down_with_cls)[:, 1:, :]  # (B, N_down, C)
                
                # 上采样回原始分辨率
                out_2d = out_down.transpose(1, 2).view(B, C, H_down, W_down)
                out_up = F.interpolate(out_2d, size=(H, W), mode='bilinear', align_corners=False)
                out = out_up.flatten(2).transpose(1, 2)  # (B, N, C)
            
            outputs.append(out)
        
        # 融合多尺度输出
        fused = torch.cat(outputs, dim=-1)  # (B, N, C*num_scales)
        fused = self.fusion(fused)  # (B, N, C)
        
        # 残差连接
        x_spatial = x_spatial + self.scale.tanh() * fused
        
        return torch.cat([cls_token, x_spatial], dim=1)
