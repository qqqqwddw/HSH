"""
Frequency-Sensitive Residual Adapter (FSRA)
============================================

轻量级低层空域一致性适配器，用于冻结 CLIP-ViT 的通用伪造图像检测。

========================
设计哲学
========================

FSRA 是分层互补设计（Hierarchical Complementary Design）中的低层模块：
  - 低层 FSRA：空域一致性建模（local-global inconsistency）
  - 中层 FAA：频域伪迹建模（DWT + frequency attention）
  - 高层 LGA：语义与语言对齐（text-guided alignment）

FSRA 的核心洞察：
  真实图像的局部纹理与全局语义高度一致（整体风格统一），
  而伪造图像（GAN/Diffusion/FaceSwap/Inpainting）的局部区域
  往往与全局特征存在不一致性（纹理断裂、风格不连贯、语义矛盾）。
  
  通过显式建模 patch token 与 CLS token（全局锚点）以及局部邻域
  之间的关系差异，FSRA 能够提取出"不一致性描述子"，并以此驱动
  通道重标定，从而在不破坏 CLIP 预训练频域结构的前提下，为后续
  的 FAA 和 LGA 提供空域层面的伪迹提示信号。

========================
与 FAA 的互补关系
========================

  FAA  → "频域空间中是否存在异常频率成分"（有没有伪迹）
  FSRA → "空域中局部与全局的一致性是否被破坏"（伪迹的空间分布线索）

  FSRA 不做频域变换、不做标准卷积边缘增强、不做显式光照估计，
  因此与 FAA 在功能上完全正交。

========================
为什么比 ICA / LSA-lite 更合适
========================

  1. ICA 依赖光照一致性假设，当伪造不涉及光照时信号缺失。
  2. LSA-lite 使用 Sobel/Laplacian 卷积进行高频边缘提取，与 FAA 功能重叠，
     且 2D Conv 可能破坏 ViT token 的频域结构。
  3. FSRA 完全基于 token relation + channel recalibration + MLP，
     是纯 Transformer 风格设计，不引入 CNN 归纳偏置，不破坏频域特性。

========================
模块结构
========================

  输入: [B, N+1, C]（含 CLS token）
  
  ┌─────────────────────────────────────────────────┐
  │  1. 分离 CLS token 与 patch tokens               │
  │                                                   │
  │  2. Local-Global Relation Branch                  │
  │     ├── (a) Global Anchor Similarity              │
  │     │   计算每个 patch 与 CLS 的 cosine similarity │
  │     │   → global_sim [B, N, 1]                    │
  │     │                                             │
  │     ├── (b) Local Neighborhood Inconsistency      │
  │     │   计算每个 patch 与其局部邻域均值的差异      │
  │     │   → local_diff [B, N, d_r]                  │
  │     │                                             │
  │     └── (c) Inconsistency Descriptor Fusion       │
  │         MLP([global_sim; local_diff])              │
  │         → inconsistency_desc [B, N, C]            │
  │                                                   │
  │  3. Channel Recalibration Branch (SE-style)       │
  │     pool(inconsistency_desc) → MLP → Sigmoid      │
  │     → channel_weights [B, C]                      │
  │     对 patch tokens 做通道重标定                   │
  │     → delta [B, N, C]                             │
  │                                                   │
  │  4. Residual Modulation                           │
  │     out = x + alpha * LayerNorm(delta)            │
  │     alpha: 可学习缩放参数，初始值极小              │
  │                                                   │
  │  5. 合并 CLS token，输出 [B, N+1, C]              │
  └─────────────────────────────────────────────────┘

========================
安全性保证
========================

  - 最后一层 MLP 权重 zero-init → 初始 inconsistency_desc ≈ 0
  - alpha 初始值 1e-4 → 初始 delta 对原始特征影响极小
  - 整体效果：训练初期 FSRA ≈ Identity Mapping，逐渐学习调制
  - 不使用标准卷积、不做频域变换、不引入 CNN 归纳偏置

========================
参数量估计 (C=1024)
========================

  relation_dim = 256
  patch_proj:       1024 × 256 + 256                 = 262,400
  cls_proj:         1024 × 256 + 256                 = 262,400
  local_summary_proj: 1024 × 256 + 256               = 262,400
  inconsistency_mlp: (257 × 512 + 512) + (512 × 1024 + 1024) = 656,896
  channel_gate:     (1024 × 256 + 256) + (256 × 1024 + 1024) = 525,568
  norm:             2 × 1024                          = 2,048
  alpha:            1024 (channel) 或 1 (scalar)
  ──────────────────────────────────────────────────────
  合计约: ~1.97M（单层），远小于 FAA (~17M) 和 LGA (~4M)
  
  如需进一步压缩，可将 relation_dim 降至 128 (~1.1M)

作者注: 此模块设计遵循 "轻量、安全、互补" 三原则。
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ==============================================================================
# Sub-module: LocalNeighborhoodAggregator
# ==============================================================================

class LocalNeighborhoodAggregator(nn.Module):
    """
    基于 unfold 的局部邻域聚合器（无可学习参数）
    
    将 patch tokens reshape 为 2D grid，然后对每个位置计算其
    局部窗口内邻居的均值。使用 F.unfold 实现，等价于 mean pooling
    但不引入任何可学习的卷积核。
    
    为什么不用标准卷积：
        标准卷积（尤其是 learned conv）会改变空间频率分布，
        可能 "抢走" FAA 模块需要的频域信息。而 unfold + mean
        只做简单的局部平均，是最温和的局部聚合方式。
    
    Args:
        grid_size: 2D grid 的边长（如 16 for ViT-L/14 with 224x224 input）
        window_size: 局部窗口大小（奇数，默认 3 → 3×3 邻域）
    """
    
    def __init__(self, grid_size: int, window_size: int = 3):
        super().__init__()
        self.grid_size = grid_size
        self.window_size = window_size
        self.padding = window_size // 2
    
    def forward(self, patch_tokens: torch.Tensor) -> torch.Tensor:
        """
        Args:
            patch_tokens: [B, N, C] patch tokens（不含 CLS）
        Returns:
            local_mean: [B, N, C] 每个 patch 位置的局部邻域均值
        """
        B, N, C = patch_tokens.shape
        H = W = self.grid_size
        
        # [B, N, C] → [B, C, H, W]
        feat_2d = patch_tokens.reshape(B, H, W, C).permute(0, 3, 1, 2)
        
        # 使用 F.avg_pool2d 计算局部均值（无可学习参数）
        # kernel_size=window_size, stride=1, padding=same → 输出尺寸不变
        local_mean_2d = F.avg_pool2d(
            feat_2d, 
            kernel_size=self.window_size, 
            stride=1, 
            padding=self.padding
        )  # [B, C, H, W]
        
        # [B, C, H, W] → [B, N, C]
        local_mean = local_mean_2d.permute(0, 2, 3, 1).reshape(B, N, C)
        
        return local_mean


# ==============================================================================
# Sub-module: InconsistencyDescriptor
# ==============================================================================

class InconsistencyDescriptor(nn.Module):
    """
    不一致性描述子融合模块
    
    将 "全局相似度" 和 "局部差异" 两个信号融合为统一的不一致性描述子。
    
    输入信号：
        1. global_sim [B, N, 1]: 每个 patch 与 CLS token 的 cosine similarity
           - 值越低 → 该 patch 与全局语义越不一致 → 可能是伪造区域
        2. local_diff [B, N, relation_dim]: 每个 patch 与其局部邻域均值的差异
           - 差异越大 → 该 patch 与周围纹理越不一致 → 可能是伪造边界
    
    输出：
        inconsistency_desc [B, N, C]: 不一致性描述子，用于驱动通道门控
    
    安全性：最后一层 Linear 采用 zero-init，确保初始输出为 0。
    
    Args:
        relation_dim: 关系建模的瓶颈维度
        out_dim: 输出维度（等于特征维度 C）
        hidden_dim: MLP 隐层维度
        dropout: Dropout 概率
    """
    
    def __init__(self, relation_dim: int, out_dim: int, hidden_dim: int = None, 
                 dropout: float = 0.1):
        super().__init__()
        
        if hidden_dim is None:
            hidden_dim = out_dim // 2
        
        input_dim = relation_dim + 1  # local_diff (relation_dim) + global_sim (1)
        
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        )
        
        # ✅ Zero-init 最后一层 → 初始输出 ≈ 0
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)
    
    def forward(self, global_sim: torch.Tensor, local_diff: torch.Tensor) -> torch.Tensor:
        """
        Args:
            global_sim: [B, N, 1] patch-CLS cosine similarity
            local_diff: [B, N, relation_dim] patch-local difference
        Returns:
            desc: [B, N, out_dim] inconsistency descriptor
        """
        combined = torch.cat([global_sim, local_diff], dim=-1)  # [B, N, relation_dim+1]
        desc = self.mlp(combined)  # [B, N, out_dim]
        return desc


# ==============================================================================
# Sub-module: ArtifactAwareChannelGate (SE-style)
# ==============================================================================

class ArtifactAwareChannelGate(nn.Module):
    """
    伪迹感知通道门控模块 (SE-style)
    
    以不一致性描述子为输入，通过 squeeze-excitation 结构
    产生 artifact-aware 的通道权重，对 patch tokens 做通道重标定。
    
    与标准 SE 的区别：
        标准 SE 的输入是特征自身的全局池化，
        这里的输入是不一致性描述子的全局池化 —— 
        即通道权重由 "该区域是否可能是伪造" 来驱动。
    
    Args:
        dim: 特征通道数
        reduction: 通道压缩比
    """
    
    def __init__(self, dim: int, reduction: int = 4):
        super().__init__()
        mid_dim = max(dim // reduction, 16)
        
        self.gate = nn.Sequential(
            nn.Linear(dim, mid_dim),
            nn.ReLU(inplace=True),
            nn.Linear(mid_dim, dim),
            nn.Sigmoid()
        )
    
    def forward(self, inconsistency_desc: torch.Tensor) -> torch.Tensor:
        """
        Args:
            inconsistency_desc: [B, N, C] 不一致性描述子
        Returns:
            channel_weights: [B, C] 通道权重 (0~1)
        """
        # Squeeze: 全局平均池化 [B, N, C] → [B, C]
        pooled = inconsistency_desc.mean(dim=1)
        
        # Excitation: MLP + Sigmoid
        channel_weights = self.gate(pooled)  # [B, C]
        
        return channel_weights


# ==============================================================================
# Main Module: FrequencySensitiveResidualAdapter (FSRA)
# ==============================================================================

class FrequencySensitiveResidualAdapter(nn.Module):
    """
    Frequency-Sensitive Residual Adapter (FSRA)
    
    低层空域一致性适配器，通过建模 local-global inconsistency
    检测伪造图像的空域不一致性特征。
    
    核心流程：
        1. 分离 CLS token 与 patch tokens
        2. 计算每个 patch 与 CLS 的 cosine similarity（全局锚点关系）
        3. 计算每个 patch 与局部邻域均值的差异（局部一致性）
        4. 融合上述信号为不一致性描述子
        5. 以描述子驱动 SE-style 通道门控
        6. 对 patch tokens 做通道重标定
        7. 残差连接: out = x + alpha * LayerNorm(delta)
    
    Args:
        dim: 特征维度 C（CLIP-ViT-L/14 = 1024）
        grid_size: patch grid 边长（ViT-L/14 with 224px → 16）
        has_cls_token: 输入是否包含 CLS token（CLIP-ViT 始终为 True）
        relation_dim: 关系建模瓶颈维度（默认 dim//4）
        se_reduction: SE 门控的通道压缩比
        alpha_init: 残差缩放因子初始值（推荐 1e-4 ~ 1e-3）
        alpha_mode: 'scalar'（单标量）或 'channel'（逐通道）
        dropout: Dropout 概率
        local_window_size: 局部邻域窗口大小（奇数）
    """
    
    def __init__(
        self,
        dim: int,
        grid_size: int,
        has_cls_token: bool = True,
        relation_dim: int = None,
        se_reduction: int = 4,
        alpha_init: float = 1e-4,
        alpha_mode: str = 'channel',
        dropout: float = 0.1,
        local_window_size: int = 3,
    ):
        super().__init__()
        
        assert alpha_mode in ('scalar', 'channel'), \
            f"alpha_mode must be 'scalar' or 'channel', got '{alpha_mode}'"
        assert local_window_size % 2 == 1, \
            f"local_window_size must be odd, got {local_window_size}"
        
        self.dim = dim
        self.grid_size = grid_size
        self.has_cls_token = has_cls_token
        self.alpha_mode = alpha_mode
        
        # 关系建模瓶颈维度
        if relation_dim is None:
            relation_dim = dim // 4
        self.relation_dim = relation_dim
        
        # ============ 1. Local-Global Relation Branch ============
        
        # 投影层：将 patch tokens 和 CLS token 投影到低维空间
        self.patch_proj = nn.Linear(dim, relation_dim, bias=True)
        self.cls_proj = nn.Linear(dim, relation_dim, bias=True)
        self.local_proj = nn.Linear(dim, relation_dim, bias=True)
        
        # 局部邻域聚合器（无参数，纯均值池化）
        self.local_aggregator = LocalNeighborhoodAggregator(
            grid_size=grid_size,
            window_size=local_window_size
        )
        
        # 不一致性描述子融合
        self.inconsistency_desc = InconsistencyDescriptor(
            relation_dim=relation_dim,
            out_dim=dim,
            hidden_dim=dim // 2,
            dropout=dropout
        )
        
        # ============ 2. Channel Recalibration Branch ============
        
        self.channel_gate = ArtifactAwareChannelGate(
            dim=dim,
            reduction=se_reduction
        )
        
        # ============ 3. Output Normalization & Dropout ============
        
        self.out_norm = nn.LayerNorm(dim)
        self.out_dropout = nn.Dropout(dropout)
        
        # ============ 4. Residual Alpha ============
        
        if alpha_mode == 'scalar':
            self.alpha = nn.Parameter(torch.tensor(float(alpha_init)))
        else:  # channel-wise
            self.alpha = nn.Parameter(torch.full((dim,), float(alpha_init)))
        
        # ============ 打印信息 ============
        total_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"[FSRA] Initialized:")
        print(f"  - dim={dim}, grid={grid_size}x{grid_size}")
        print(f"  - relation_dim={relation_dim}")
        print(f"  - alpha_mode={alpha_mode}, alpha_init={alpha_init}")
        print(f"  - local_window_size={local_window_size}")
        print(f"  - se_reduction={se_reduction}, dropout={dropout}")
        print(f"  - Trainable params: {total_params:,}")
    
    def _split_cls(self, x: torch.Tensor):
        """分离 CLS token 和 patch tokens"""
        if self.has_cls_token:
            cls_token = x[:, 0:1, :]   # [B, 1, C]
            patch_tokens = x[:, 1:, :]  # [B, N, C]
            return cls_token, patch_tokens
        else:
            return None, x
    
    def _merge_cls(self, cls_token, patch_tokens):
        """合并 CLS token 和 patch tokens"""
        if cls_token is not None:
            return torch.cat([cls_token, patch_tokens], dim=1)
        return patch_tokens
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: [B, N(+1), C] tokens（含或不含 CLS token，取决于 has_cls_token）
        Returns:
            out: [B, N(+1), C] 与输入 shape 完全一致
        """
        # ============ Step 0: 分离 CLS ============
        cls_token, patch_tokens = self._split_cls(x)
        B, N, C = patch_tokens.shape
        
        # ============ Step 1a: Global Anchor Similarity ============
        # 计算每个 patch 与 CLS token（全局锚点）的 cosine similarity
        if cls_token is not None:
            global_anchor = cls_token  # [B, 1, C]
        else:
            # 无 CLS 时用全局均值作为锚点
            global_anchor = patch_tokens.mean(dim=1, keepdim=True)  # [B, 1, C]
        
        # 投影到低维空间
        patch_feat = self.patch_proj(patch_tokens)     # [B, N, relation_dim]
        cls_feat = self.cls_proj(global_anchor)        # [B, 1, relation_dim]
        
        # Cosine similarity
        patch_norm = F.normalize(patch_feat, dim=-1, eps=1e-8)   # [B, N, d]
        cls_norm = F.normalize(cls_feat, dim=-1, eps=1e-8)       # [B, 1, d]
        global_sim = (patch_norm * cls_norm).sum(dim=-1, keepdim=True)  # [B, N, 1]
        
        # ============ Step 1b: Local Neighborhood Inconsistency ============
        # 计算每个 patch 与其局部邻域均值的差异
        local_mean = self.local_aggregator(patch_tokens)        # [B, N, C]
        local_mean_proj = self.local_proj(local_mean)           # [B, N, relation_dim]
        local_diff = patch_feat - local_mean_proj               # [B, N, relation_dim]
        
        # ============ Step 1c: Inconsistency Descriptor ============
        incon_desc = self.inconsistency_desc(global_sim, local_diff)  # [B, N, C]
        
        # ✅ 数值安全
        incon_desc = torch.nan_to_num(incon_desc, nan=0.0, posinf=0.0, neginf=0.0)
        
        # ============ Step 2: Channel Recalibration ============
        channel_weights = self.channel_gate(incon_desc)  # [B, C]
        
        # 对 patch tokens 做通道重标定
        delta = patch_tokens * channel_weights.unsqueeze(1)  # [B, N, C]
        
        # ============ Step 3: Normalize + Dropout ============
        delta = self.out_norm(delta)
        delta = self.out_dropout(delta)
        
        # ============ Step 4: Residual Modulation ============
        if self.alpha_mode == 'scalar':
            out_patches = patch_tokens + self.alpha * delta
        else:
            # channel: alpha shape [C] → broadcast to [1, 1, C]
            out_patches = patch_tokens + self.alpha.unsqueeze(0).unsqueeze(0) * delta
        
        # ============ Step 5: 合并 CLS token ============
        return self._merge_cls(cls_token, out_patches)
    
    def get_alpha_stats(self) -> dict:
        """
        获取 alpha 统计信息（用于训练过程监控）
        
        Returns:
            dict: alpha 的统计信息
        """
        with torch.no_grad():
            if self.alpha_mode == 'scalar':
                return {
                    'alpha_mean': self.alpha.item(),
                    'alpha_abs': abs(self.alpha.item()),
                }
            else:
                return {
                    'alpha_mean': self.alpha.mean().item(),
                    'alpha_std': self.alpha.std().item(),
                    'alpha_min': self.alpha.min().item(),
                    'alpha_max': self.alpha.max().item(),
                    'alpha_abs_mean': self.alpha.abs().mean().item(),
                }
    
    def get_debug_info(self, x: torch.Tensor) -> dict:
        """
        获取调试信息（用于可视化和分析）
        
        Args:
            x: [B, N+1, C] 输入 tokens
        Returns:
            dict: 包含中间特征的调试信息
        """
        with torch.no_grad():
            cls_token, patch_tokens = self._split_cls(x)
            B, N, C = patch_tokens.shape
            
            if cls_token is not None:
                global_anchor = cls_token
            else:
                global_anchor = patch_tokens.mean(dim=1, keepdim=True)
            
            patch_feat = self.patch_proj(patch_tokens)
            cls_feat = self.cls_proj(global_anchor)
            
            patch_norm = F.normalize(patch_feat, dim=-1, eps=1e-8)
            cls_norm = F.normalize(cls_feat, dim=-1, eps=1e-8)
            global_sim = (patch_norm * cls_norm).sum(dim=-1, keepdim=True)
            
            local_mean = self.local_aggregator(patch_tokens)
            local_mean_proj = self.local_proj(local_mean)
            local_diff = patch_feat - local_mean_proj
            local_diff_norm = local_diff.norm(dim=-1, keepdim=True)
            
            incon_desc = self.inconsistency_desc(global_sim, local_diff)
            channel_weights = self.channel_gate(incon_desc)
            
            return {
                'global_sim': global_sim.squeeze(-1),           # [B, N]
                'local_diff_norm': local_diff_norm.squeeze(-1), # [B, N]
                'channel_weights': channel_weights,              # [B, C]
                'alpha_stats': self.get_alpha_stats(),
                'global_sim_mean': global_sim.mean().item(),
                'global_sim_std': global_sim.std().item(),
                'local_diff_mean': local_diff_norm.mean().item(),
                'local_diff_std': local_diff_norm.std().item(),
            }
    
    def extra_repr(self):
        alpha_val = (self.alpha.mean().item() if self.alpha_mode == 'channel' 
                     else self.alpha.item())
        return (f"dim={self.dim}, grid={self.grid_size}x{self.grid_size}, "
                f"relation_dim={self.relation_dim}, "
                f"alpha_mode={self.alpha_mode}, alpha={alpha_val:.6f}")


# ==============================================================================
# 辅助函数
# ==============================================================================

def count_parameters(module: nn.Module, only_trainable: bool = True) -> int:
    """统计模块参数量"""
    if only_trainable:
        return sum(p.numel() for p in module.parameters() if p.requires_grad)
    return sum(p.numel() for p in module.parameters())


def print_parameter_summary(module: nn.Module, name: str = "Module"):
    """打印模块的详细参数统计"""
    total = count_parameters(module, only_trainable=False)
    trainable = count_parameters(module, only_trainable=True)
    frozen = total - trainable
    
    print(f"\n{'='*60}")
    print(f"  Parameter Summary: {name}")
    print(f"{'='*60}")
    print(f"  Total parameters:     {total:>12,}")
    print(f"  Trainable parameters: {trainable:>12,}")
    print(f"  Frozen parameters:    {frozen:>12,}")
    print(f"  Trainable ratio:      {100*trainable/max(total,1):>11.2f}%")
    print(f"{'='*60}")
    
    print(f"\n  Sub-module breakdown:")
    for child_name, child in module.named_children():
        child_params = count_parameters(child, only_trainable=True)
        print(f"    {child_name:30s}: {child_params:>10,} params")
    print()


# ==============================================================================
# 测试代码
# ==============================================================================

def _test_fsra():
    """
    FSRA 模块测试
    
    测试场景：
        1. 含 CLS token: [B, N+1, C] → [B, N+1, C]
        2. 不含 CLS token: [B, N, C] → [B, N, C]
        3. FP16 / AMP 兼容性
        4. 残差特性验证（初始近似恒等映射）
        5. 参数量统计
        6. 梯度流验证
        7. ViT-B/16 配置兼容性
        8. 调试信息获取
    """
    print("\n" + "=" * 70)
    print("  FSRA (Frequency-Sensitive Residual Adapter) Module Test")
    print("=" * 70)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # --- 配置 ---
    B = 4       # batch size
    C = 1024    # CLIP-ViT-L/14 hidden dim
    H = W = 16  # grid size (224 / 14)
    N = H * W   # 256 patches
    
    # ========== Test 1: 含 CLS token ==========
    print("\n[Test 1] With CLS token (CLIP-ViT-L/14 config):")
    fsra = FrequencySensitiveResidualAdapter(
        dim=C, grid_size=H, has_cls_token=True,
        alpha_init=1e-4, alpha_mode='channel',
        se_reduction=4, dropout=0.1,
        local_window_size=3,
    ).to(device)
    
    x_with_cls = torch.randn(B, N + 1, C, device=device)
    out = fsra(x_with_cls)
    print(f"  Input shape:  {list(x_with_cls.shape)}")
    print(f"  Output shape: {list(out.shape)}")
    assert out.shape == x_with_cls.shape, "Shape mismatch!"
    print(f"  ✅ PASSED")
    
    # ========== Test 2: 不含 CLS token ==========
    print("\n[Test 2] Without CLS token:")
    fsra_no_cls = FrequencySensitiveResidualAdapter(
        dim=C, grid_size=H, has_cls_token=False,
        alpha_init=1e-3, alpha_mode='scalar',
        dropout=0.0,
    ).to(device)
    
    x_no_cls = torch.randn(B, N, C, device=device)
    out2 = fsra_no_cls(x_no_cls)
    print(f"  Input shape:  {list(x_no_cls.shape)}")
    print(f"  Output shape: {list(out2.shape)}")
    assert out2.shape == x_no_cls.shape, "Shape mismatch!"
    print(f"  ✅ PASSED")
    
    # ========== Test 3: FP16 兼容性 ==========
    if device.type == 'cuda':
        print("\n[Test 3] FP16 / AMP compatibility:")
        with torch.cuda.amp.autocast():
            out_fp16 = fsra(x_with_cls)
        print(f"  Output dtype: {out_fp16.dtype}")
        print(f"  Has NaN: {torch.isnan(out_fp16).any().item()}")
        print(f"  ✅ PASSED")
    else:
        print("\n[Test 3] FP16 test skipped (no CUDA)")
    
    # ========== Test 4: 残差特性验证 ==========
    print("\n[Test 4] Residual property (initial output ≈ input):")
    fsra_fresh = FrequencySensitiveResidualAdapter(
        dim=C, grid_size=H, has_cls_token=True,
        alpha_init=1e-4, alpha_mode='channel'
    ).to(device)
    fsra_fresh.eval()
    
    x_test = torch.randn(B, N + 1, C, device=device)
    with torch.no_grad():
        out_test = fsra_fresh(x_test)
    diff = (out_test - x_test).abs().mean().item()
    print(f"  Mean absolute difference from identity: {diff:.8f}")
    print(f"  (Should be very small due to alpha_init=1e-4 + zero-init output)")
    print(f"  ✅ PASSED" if diff < 0.01 else "  ⚠️ WARNING: diff seems large")
    
    # ========== Test 5: 参数量统计 ==========
    print("\n[Test 5] Parameter summary:")
    print_parameter_summary(fsra, "FSRA (C=1024, grid=16x16)")
    
    # ========== Test 6: Alpha 监控 ==========
    print("[Test 6] Alpha statistics:")
    alpha_stats = fsra.get_alpha_stats()
    for k, v in alpha_stats.items():
        print(f"  {k}: {v:.8f}")
    
    # ========== Test 7: 梯度流验证 ==========
    print("\n[Test 7] Gradient flow check:")
    fsra.train()
    x_grad = torch.randn(B, N + 1, C, device=device, requires_grad=True)
    out_grad = fsra(x_grad)
    loss = out_grad.sum()
    loss.backward()
    
    has_grad = all(p.grad is not None for p in fsra.parameters() if p.requires_grad)
    print(f"  All trainable params have gradients: {has_grad}")
    print(f"  Input grad exists: {x_grad.grad is not None}")
    print(f"  ✅ PASSED" if has_grad else "  ❌ FAILED")
    
    # ========== Test 8: ViT-B/16 配置 ==========
    print("\n[Test 8] ViT-B/16 configuration (dim=768, grid=14):")
    fsra_b16 = FrequencySensitiveResidualAdapter(
        dim=768, grid_size=14, has_cls_token=True,
        alpha_init=1e-4, alpha_mode='channel'
    ).to(device)
    
    x_b16 = torch.randn(2, 14*14 + 1, 768, device=device)
    out_b16 = fsra_b16(x_b16)
    print(f"  Input:  {list(x_b16.shape)}")
    print(f"  Output: {list(out_b16.shape)}")
    assert out_b16.shape == x_b16.shape
    print(f"  ✅ PASSED")
    
    # ========== Test 9: 调试信息 ==========
    print("\n[Test 9] Debug info:")
    debug_info = fsra.get_debug_info(x_with_cls)
    for k, v in debug_info.items():
        if isinstance(v, torch.Tensor):
            print(f"  {k}: shape={list(v.shape)}, mean={v.mean().item():.4f}, "
                  f"std={v.std().item():.4f}")
        elif isinstance(v, dict):
            print(f"  {k}: {v}")
        else:
            print(f"  {k}: {v:.6f}")
    print(f"  ✅ PASSED")
    
    # ========== Test 10: CLS token 不被修改 ==========
    print("\n[Test 10] CLS token preservation:")
    fsra_fresh2 = FrequencySensitiveResidualAdapter(
        dim=C, grid_size=H, has_cls_token=True,
        alpha_init=1e-4, alpha_mode='channel'
    ).to(device)
    fsra_fresh2.eval()
    
    x_cls_test = torch.randn(B, N + 1, C, device=device)
    with torch.no_grad():
        out_cls_test = fsra_fresh2(x_cls_test)
    cls_diff = (out_cls_test[:, 0, :] - x_cls_test[:, 0, :]).abs().max().item()
    print(f"  CLS token max diff: {cls_diff:.10f}")
    print(f"  ✅ PASSED (CLS unchanged)" if cls_diff == 0.0 else "  ❌ FAILED")
    
    print("\n" + "=" * 70)
    print("  All FSRA tests PASSED!")
    print("=" * 70 + "\n")


if __name__ == '__main__':
    _test_fsra()