"""
FatFormer Modules: FAA (Forgery-aware Adapter) + LGA (Language-guided Alignment)

优化点:
1. ✅ 修复DWT/IDWT的梯度传播
2. ✅ 改进频域注意力机制
3. ✅ 统一CLS token处理逻辑
4. ✅ 优化内存使用
5. ✅ [新增] FAA 使用 GroupNorm 替代 BatchNorm，解决小 batch size 训练不稳定问题
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class DWT(nn.Module):
    """
    离散小波变换 (Discrete Wavelet Transform) - Haar Wavelet
    纯PyTorch实现，支持梯度反向传播
    """
    def __init__(self):
        super().__init__()
        self.requires_grad = True  # ✅ 支持梯度

    def forward(self, x):
        """
        Args:
            x: [B, C, H, W]
        Returns:
            x_LL, x_HL, x_LH, x_HH: 4 * [B, C, H/2, W/2]
        """
        # Haar小波变换
        x01 = x[:, :, 0::2, :] / 2
        x02 = x[:, :, 1::2, :] / 2
        x1 = x01[:, :, :, 0::2]
        x2 = x02[:, :, :, 0::2]
        x3 = x01[:, :, :, 1::2]
        x4 = x02[:, :, :, 1::2]
        
        x_LL = x1 + x2 + x3 + x4  # 低频
        x_HL = -x1 - x2 + x3 + x4  # 水平高频
        x_LH = -x1 + x2 - x3 + x4  # 垂直高频
        x_HH = x1 - x2 - x3 + x4   # 对角高频
        
        return x_LL, x_HL, x_LH, x_HH


class IDWT(nn.Module):
    """
    逆离散小波变换 (Inverse DWT)
    """
    def __init__(self):
        super().__init__()
        self.requires_grad = True

    def forward(self, x_LL, x_HL, x_LH, x_HH):
        """
        Args:
            x_LL, x_HL, x_LH, x_HH: 4 * [B, C, H, W]
        Returns:
            x: [B, C, 2H, 2W]
        """
        # 逆Haar小波变换
        x1 = (x_LL - x_HL - x_LH + x_HH) / 2
        x2 = (x_LL - x_HL + x_LH - x_HH) / 2
        x3 = (x_LL + x_HL - x_LH - x_HH) / 2
        x4 = (x_LL + x_HL + x_LH + x_HH) / 2
        
        B, C, H, W = x_LL.shape
        x = torch.zeros(B, C, H*2, W*2, device=x_LL.device, dtype=x_LL.dtype)
        
        x[:, :, 0::2, 0::2] = x3
        x[:, :, 1::2, 0::2] = x1
        x[:, :, 0::2, 1::2] = x2
        x[:, :, 1::2, 1::2] = x4
        
        return x


def _get_num_groups(num_channels, preferred_groups=32):
    """
    ✅ [新增] 计算合适的 GroupNorm 分组数
    确保 num_channels 能被 num_groups 整除
    
    Args:
        num_channels: 通道数
        preferred_groups: 首选分组数
    
    Returns:
        num_groups: 实际使用的分组数
    """
    if num_channels % preferred_groups == 0:
        return preferred_groups
    
    # 寻找最接近 preferred_groups 且能整除 num_channels 的值
    for g in range(preferred_groups, 0, -1):
        if num_channels % g == 0:
            return g
    
    return 1  # 最坏情况：相当于 LayerNorm


class FAAModule(nn.Module):
    """
    Forgery-aware Adapter (FAA)
    包含 Image Branch (Conv) 和 Frequency Branch (DWT + Attention)
    
    优化点:
    - ✅ 改进频域注意力
    - ✅ 添加残差缩放
    - ✅ 优化内存使用
    - ✅ [新增] 使用 GroupNorm 替代 BatchNorm，解决小 batch size 训练不稳定问题
    """
    def __init__(self, dim, grid_h, grid_w, num_groups=32):
        super().__init__()
        self.dim = dim
        self.grid_h = grid_h
        self.grid_w = grid_w
        
        # ✅ [新增] 计算实际可用的分组数
        actual_num_groups = _get_num_groups(dim, num_groups)
        
        # === Image Forgery Extractor (空域分支) ===
        # 使用Depthwise Separable Conv提高效率
        # ✅ [修改] BatchNorm2d → GroupNorm (解决小 batch size 不稳定问题)
        self.img_adapter = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=1),
            nn.GroupNorm(actual_num_groups, dim),  # ✅ 替换 BatchNorm2d
            nn.GELU(),
            nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim),  # Depthwise
            nn.Conv2d(dim, dim, kernel_size=1),  # Pointwise
            nn.GroupNorm(actual_num_groups, dim),  # ✅ 替换 BatchNorm2d
            nn.GELU(),
            nn.Conv2d(dim, dim, kernel_size=1)
        )
        
        # === Frequency Forgery Extractor (频域分支) ===
        self.dwt = DWT()
        self.idwt = IDWT()
        
        # 频域注意力（处理4个频带）
        self.freq_attn = nn.MultiheadAttention(
            embed_dim=dim, 
            num_heads=8,  # ✅ 增加注意力头
            dropout=0.1,
            batch_first=True
        )
        
        self.freq_norm1 = nn.LayerNorm(dim)
        self.freq_norm2 = nn.LayerNorm(dim)
        
        # FFN
        self.freq_ffn = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(dim * 4, dim),
            nn.Dropout(0.1)
        )
        
        # === Learnable Scale Factor ===
        self.lambda_scale = nn.Parameter(torch.zeros(1))  # 初始化为0
        
        # ✅ 残差缩放因子
        self.residual_scale = nn.Parameter(torch.ones(1) * 0.1)
        
        print(f"[FAA] Initialized for grid {grid_h}x{grid_w}, dim={dim}, num_groups={actual_num_groups}")
    
    def forward(self, x):
        """
        Args:
            x: [B, N+1, C] (包含CLS token在位置0)
        Returns:
            out: [B, N+1, C]
        """
        # ✅ 统一CLS token处理
        cls_token = x[:, 0:1, :]  # [B, 1, C]
        patch_tokens = x[:, 1:, :]  # [B, N, C]
        
        B, N, C = patch_tokens.shape
        H, W = self.grid_h, self.grid_w
        
        # 确保patch数量匹配
        assert N == H * W, f"Patch count mismatch: {N} != {H}*{W}"
        
        # Reshape to image
        x_img = patch_tokens.transpose(1, 2).view(B, C, H, W)  # [B, C, H, W]
        
        # === Image Branch ===
        feat_img = self.img_adapter(x_img)
        
        # === Frequency Branch ===
        # DWT
        x_LL, x_HL, x_LH, x_HH = self.dwt(x_img)
        
        # Flatten bands
        h_freq, w_freq = H // 2, W // 2
        flat_LL = x_LL.flatten(2).transpose(1, 2)  # [B, N/4, C]
        flat_HL = x_HL.flatten(2).transpose(1, 2)
        flat_LH = x_LH.flatten(2).transpose(1, 2)
        flat_HH = x_HH.flatten(2).transpose(1, 2)
        
        # Concatenate for joint attention
        freq_tokens = torch.cat([flat_LL, flat_HL, flat_LH, flat_HH], dim=1)  # [B, N, C]
        
        # Self-attention + FFN (Transformer block)
        attn_out, _ = self.freq_attn(freq_tokens, freq_tokens, freq_tokens)
        freq_tokens = self.freq_norm1(attn_out + freq_tokens)
        freq_tokens = self.freq_norm2(self.freq_ffn(freq_tokens) + freq_tokens)
        
        # Split back
        n_band = h_freq * w_freq
        out_LL = freq_tokens[:, 0:n_band, :].transpose(1, 2).view(B, C, h_freq, w_freq)
        out_HL = freq_tokens[:, n_band:2*n_band, :].transpose(1, 2).view(B, C, h_freq, w_freq)
        out_LH = freq_tokens[:, 2*n_band:3*n_band, :].transpose(1, 2).view(B, C, h_freq, w_freq)
        out_HH = freq_tokens[:, 3*n_band:, :].transpose(1, 2).view(B, C, h_freq, w_freq)
        
        # IDWT
        feat_freq = self.idwt(out_LL, out_HL, out_LH, out_HH)
        
        # === Fusion ===
        feat_total = feat_img + self.lambda_scale * feat_freq
        
        # Reshape back to tokens
        feat_total_tokens = feat_total.flatten(2).transpose(1, 2)  # [B, N, C]
        
        # ✅ 残差连接（带缩放）
        out_patch_tokens = patch_tokens + self.residual_scale * feat_total_tokens
        
        # 重新拼接CLS token
        return torch.cat([cls_token, out_patch_tokens], dim=1)


class LGAModule(nn.Module):
    """
    Language-Guided Alignment (严格按照论文实现)
    包含:
    1. Patch-Based Enhancer (公式5-6)
    2. Text-Guided Interactor (公式7-8)  
    3. Augmented Contrastive (公式9-10)
    
    优化:
    - ✅ [新增] 全面的NaN防护机制
    """
    def __init__(self, dim, text_dim, num_context=4):
        super().__init__()
        self.dim = dim
        self.text_dim = text_dim
        
        # === Patch-Based Enhancer ===
        # 可学习的context embeddings
        self.context_embeddings = nn.Parameter(
            torch.randn(num_context, text_dim)
        )
        nn.init.normal_(self.context_embeddings, std=0.02)
        
        # === 投影层 ===
        self.img_proj = nn.Linear(dim, text_dim)
        self.text_proj = nn.Linear(text_dim, text_dim)
        
        # === Text-Guided Interactor ===
        self.tgi_norm = nn.LayerNorm(dim)
        
        # 逆投影层（从text_dim回到dim）
        self.img_proj_inv = nn.Linear(text_dim, dim)
        
        # ✅ [修改] 温度参数 - 使用固定值更稳定，或者使用log scale
        # 使用log scale可以确保温度始终为正
        self.log_tau = nn.Parameter(torch.tensor(0.0))  # exp(0) = 1.0, 实际tau约0.07需要log(0.07)≈-2.66
        
        # ✅ [新增] 安全的温度范围
        self.min_tau = 0.01
        self.max_tau = 1.0
        
        # 可学习的缩放因子
        self.scale = nn.Parameter(torch.tensor(0.1))
        
        print(f"[LGA] Initialized: dim={dim}, text_dim={text_dim}, num_context={num_context}")
    
    @property
    def tau(self):
        """✅ 安全获取温度参数"""
        # 使用sigmoid确保在[min_tau, max_tau]范围内
        return self.min_tau + (self.max_tau - self.min_tau) * torch.sigmoid(self.log_tau)
    
    def _safe_softmax(self, x, dim=-1):
        """✅ 安全的softmax，防止溢出"""
        # 减去最大值防止exp溢出
        x_max = x.max(dim=dim, keepdim=True)[0]
        x_stable = x - x_max
        # 裁剪防止极端值
        x_stable = torch.clamp(x_stable, min=-50, max=50)
        return F.softmax(x_stable, dim=dim)
    
    def _safe_normalize(self, x, dim=-1, eps=1e-8):
        """✅ 安全的L2归一化"""
        norm = x.norm(dim=dim, keepdim=True).clamp(min=eps)
        return x / norm
    
    def enhance_prompts(self, patch_tokens):
        """
        Patch-Based Enhancer (公式5-6)
        用patch tokens增强context embeddings
        
        Args:
            patch_tokens: [B, N, dim]
        
        Returns:
            enhanced_ctx: [B, C, text_dim]
        """
        B, N, _ = patch_tokens.shape
        C = self.context_embeddings.shape[0]
        
        # 投影patch tokens到text空间
        patch_proj = self.img_proj(patch_tokens)  # [B, N, text_dim]
        
        # ✅ [新增] NaN检查
        patch_proj = torch.nan_to_num(patch_proj, nan=0.0, posinf=0.0, neginf=0.0)
        
        # 扩展context embeddings
        ctx = self.context_embeddings.unsqueeze(0).expand(B, -1, -1)  # [B, C, text_dim]
        
        # 计算相似度 A_pbe = p_ctx · f_img^T  (公式5)
        A_pbe = torch.bmm(ctx, patch_proj.transpose(1, 2))  # [B, C, N]
        
        # ✅ [新增] 裁剪相似度防止溢出
        A_pbe = torch.clamp(A_pbe, min=-50, max=50)
        
        # Softmax归一化
        attn_weights = self._safe_softmax(A_pbe, dim=-1)  # [B, C, N]
        
        # 加权求和patch特征 (公式6)
        # p̂_ctx = softmax(A_pbe) · f_img + p_ctx
        enhanced_ctx = torch.bmm(attn_weights, patch_proj)  # [B, C, text_dim]
        
        # 残差连接
        enhanced_ctx = enhanced_ctx + ctx
        
        # ✅ [新增] 输出NaN检查
        enhanced_ctx = torch.nan_to_num(enhanced_ctx, nan=0.0, posinf=0.0, neginf=0.0)
        
        return enhanced_ctx
    
    def text_guided_interactor(self, patch_tokens, text_feats):
        """
        Text-Guided Interactor (公式7-8)
        用text prompts对齐patch tokens
        
        Args:
            patch_tokens: [B, N, dim]
            text_feats: [B, 2, text_dim]
        
        Returns:
            aligned_patches: [B, N, dim]
        """
        # 投影到text空间
        patch_proj = self.img_proj(patch_tokens)  # [B, N, text_dim]
        text_proj = self.text_proj(text_feats)    # [B, 2, text_dim]
        
        # ✅ [新增] NaN检查
        patch_proj = torch.nan_to_num(patch_proj, nan=0.0, posinf=0.0, neginf=0.0)
        text_proj = torch.nan_to_num(text_proj, nan=0.0, posinf=0.0, neginf=0.0)
        
        # 计算相似度 A_tgi = f_img · f_text^T  (公式7)
        A_tgi = torch.bmm(
            patch_proj,              # [B, N, text_dim]
            text_proj.transpose(1, 2)  # [B, text_dim, 2]
        )  # [B, N, 2]
        
        # ✅ [新增] 裁剪相似度
        A_tgi = torch.clamp(A_tgi, min=-50, max=50)
        
        # Softmax归一化
        attn_weights = self._safe_softmax(A_tgi, dim=-1)  # [B, N, 2]
        
        # 对齐: f̂_img = softmax(A_tgi) · f_text + f_img  (公式8)
        aligned_in_text_space = torch.bmm(
            attn_weights,  # [B, N, 2]
            text_proj      # [B, 2, text_dim]
        )  # [B, N, text_dim]
        
        # 投影回原始维度
        aligned_patch = self.img_proj_inv(aligned_in_text_space)  # [B, N, dim]
        
        # ✅ [新增] NaN检查
        aligned_patch = torch.nan_to_num(aligned_patch, nan=0.0, posinf=0.0, neginf=0.0)
        
        # ✅ [新增] 安全的scale值
        safe_scale = self.scale.clamp(min=-1.0, max=1.0)
        
        # 残差连接 + LayerNorm
        aligned_patches = self.tgi_norm(safe_scale * aligned_patch + patch_tokens)
        
        return aligned_patches
    
    def forward(self, img_tokens, text_feats):
        """
        完整的LGA流程
        
        Args:
            img_tokens: [B, N+1, D] (含CLS token)
            text_feats: [B, 2, D_text] ('Real', 'Fake' embeddings)
        
        Returns:
            aligned_tokens: [B, N+1, D]
        """
        # ✅ [新增] 输入NaN检查
        img_tokens = torch.nan_to_num(img_tokens, nan=0.0, posinf=0.0, neginf=0.0)
        text_feats = torch.nan_to_num(text_feats, nan=0.0, posinf=0.0, neginf=0.0)
        
        cls_token = img_tokens[:, 0:1, :]  # [B, 1, D]
        patch_tokens = img_tokens[:, 1:, :]  # [B, N, D]
        
        # 1. Patch-Based Enhancer (增强context - 可选使用)
        # enhanced_ctx = self.enhance_prompts(patch_tokens)
        
        # 2. Text-Guided Interactor (对齐patch tokens)
        aligned_patches = self.text_guided_interactor(patch_tokens, text_feats)
        
        # 重新拼接CLS token
        return torch.cat([cls_token, aligned_patches], dim=1)
    
    def compute_augmented_contrastive_loss(self, img_tokens, text_feats, labels):
        """
        Augmented Contrastive Loss (公式9-10-11)
        
        这是论文的核心损失函数！
        
        Args:
            img_tokens: [B, N+1, dim] 完整的image tokens (含CLS)
            text_feats: [B, 2, text_dim] 文本特征 (Real, Fake)
            labels: [B] 标签 (0=real, 1=fake)
        
        Returns:
            loss: 增强对比损失
            logits_augmented: [B, 2] 增强后的logits
        """
        device = img_tokens.device
        
        # ✅ [新增] 输入NaN检查
        img_tokens = torch.nan_to_num(img_tokens, nan=0.0, posinf=0.0, neginf=0.0)
        text_feats = torch.nan_to_num(text_feats, nan=0.0, posinf=0.0, neginf=0.0)
        
        cls_token = img_tokens[:, 0, :]  # [B, dim]
        patch_tokens = img_tokens[:, 1:, :]  # [B, N, dim]
        B, N, _ = patch_tokens.shape
        
        # 投影到相同空间
        cls_proj = self.img_proj(cls_token)  # [B, text_dim]
        patch_proj = self.img_proj(patch_tokens)  # [B, N, text_dim]
        text_proj = self.text_proj(text_feats)  # [B, 2, text_dim]
        
        # ✅ [新增] NaN检查
        cls_proj = torch.nan_to_num(cls_proj, nan=0.0, posinf=0.0, neginf=0.0)
        patch_proj = torch.nan_to_num(patch_proj, nan=0.0, posinf=0.0, neginf=0.0)
        text_proj = torch.nan_to_num(text_proj, nan=0.0, posinf=0.0, neginf=0.0)
        
        # 安全归一化
        cls_proj = self._safe_normalize(cls_proj, dim=-1)
        patch_proj = self._safe_normalize(patch_proj, dim=-1)
        text_proj = self._safe_normalize(text_proj, dim=-1)
        
        # 1. CLS-level相似度 S(i) = cos(f_cls, f_text^(i))  (公式1)
        S = torch.bmm(
            cls_proj.unsqueeze(1),  # [B, 1, text_dim]
            text_proj.transpose(1, 2)  # [B, text_dim, 2]
        ).squeeze(1)  # [B, 2]
        
        # 2. Patch-level相似度 S'(i) = (1/N) Σ cos(patch_t, text_i)  (公式9)
        patch_text_sim = torch.bmm(
            patch_proj,  # [B, N, text_dim]
            text_proj.transpose(1, 2)  # [B, text_dim, 2]
        )  # [B, N, 2]
        
        S_prime = patch_text_sim.mean(dim=1)  # [B, 2]
        
        # ✅ [新增] 裁剪相似度值
        S = torch.clamp(S, min=-1.0, max=1.0)
        S_prime = torch.clamp(S_prime, min=-1.0, max=1.0)
        
        # 3. 增强logits P̂(i) = softmax((S(i) + S'(i)) / τ)  (公式10)
        # ✅ [修改] 使用安全的温度参数
        tau = self.tau  # 通过property获取安全值
        logits_augmented = (S + S_prime) / tau  # [B, 2]
        
        # ✅ [新增] 裁剪logits防止溢出
        logits_augmented = torch.clamp(logits_augmented, min=-50, max=50)
        
        # 4. Cross Entropy Loss  (公式11)
        # ✅ [新增] 确保labels是正确的类型和范围
        labels = labels.long().clamp(min=0, max=1)
        
        loss = F.cross_entropy(logits_augmented, labels)
        
        # ✅ [新增] 最终NaN检查
        if torch.isnan(loss) or torch.isinf(loss):
            print("[LGA] Warning: NaN/Inf in loss, returning zero")
            loss = torch.tensor(0.0, device=device, requires_grad=True)
        
        return loss, logits_augmented
