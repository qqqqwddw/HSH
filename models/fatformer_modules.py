"""
FatFormer Modules: FAA (Forgery-aware Adapter) + LGA (Language-guided Alignment)

优化点:
1. ✅ 修复DWT/IDWT的梯度传播
2. ✅ 改进频域注意力机制
3. ✅ 统一CLS token处理逻辑
4. ✅ 优化内存使用
5. ✅ FAA 使用 GroupNorm 替代 BatchNorm，解决小 batch size 训练不稳定问题
6. ✅ [新增] 添加 Dropout 正则化，提升泛化能力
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
        self.requires_grad = True

    def forward(self, x):
        """
        Args:
            x: [B, C, H, W]
        Returns:
            x_LL, x_HL, x_LH, x_HH: 4 * [B, C, H/2, W/2]
        """
        x01 = x[:, :, 0::2, :] / 2
        x02 = x[:, :, 1::2, :] / 2
        x1 = x01[:, :, :, 0::2]
        x2 = x02[:, :, :, 0::2]
        x3 = x01[:, :, :, 1::2]
        x4 = x02[:, :, :, 1::2]
        
        x_LL = x1 + x2 + x3 + x4
        x_HL = -x1 - x2 + x3 + x4
        x_LH = -x1 + x2 - x3 + x4
        x_HH = x1 - x2 - x3 + x4
        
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
    ✅ 计算合适的 GroupNorm 分组数
    确保 num_channels 能被 num_groups 整除
    """
    if num_channels % preferred_groups == 0:
        return preferred_groups
    
    for g in range(preferred_groups, 0, -1):
        if num_channels % g == 0:
            return g
    
    return 1


class FAAModule(nn.Module):
    """
    Forgery-aware Adapter (FAA)
    包含 Image Branch (Conv) 和 Frequency Branch (DWT + Attention)
    
    优化点:
    - ✅ 改进频域注意力
    - ✅ 添加残差缩放
    - ✅ 优化内存使用
    - ✅ 使用 GroupNorm 替代 BatchNorm
    - ✅ [新增] 添加 Dropout 正则化
    """
    def __init__(self, dim, grid_h, grid_w, num_groups=32, dropout=0.2):
        """
        Args:
            dim: 特征维度
            grid_h, grid_w: patch grid大小
            num_groups: GroupNorm分组数
            dropout: Dropout概率 (默认0.1)
        """
        super().__init__()
        self.dim = dim
        self.grid_h = grid_h
        self.grid_w = grid_w
        
        actual_num_groups = _get_num_groups(dim, num_groups)
        
        # === Image Forgery Extractor (空域分支) ===
        # ✅ [修改] 在每个Conv block后添加 Dropout2d
        self.img_adapter = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=1),
            nn.GroupNorm(actual_num_groups, dim),
            nn.GELU(),
            nn.Dropout2d(p=dropout),  # ✅ 添加 Dropout2d
            
            nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim),
            nn.Conv2d(dim, dim, kernel_size=1),
            nn.GroupNorm(actual_num_groups, dim),
            nn.GELU(),
            nn.Dropout2d(p=dropout),  # ✅ 添加 Dropout2d
            
            nn.Conv2d(dim, dim, kernel_size=1)
        )
        
        # === Frequency Forgery Extractor (频域分支) ===
        self.dwt = DWT()
        self.idwt = IDWT()
        
        # ✅ [修改] MultiheadAttention已内置dropout，这里增加dropout值
        self.freq_attn = nn.MultiheadAttention(
            embed_dim=dim, 
            num_heads=8,
            dropout=dropout,  # ✅ 注意力内的dropout
            batch_first=True
        )
        
        self.freq_norm1 = nn.LayerNorm(dim)
        self.freq_norm2 = nn.LayerNorm(dim)
        
        # ✅ [修改] FFN中已有dropout，保持一致
        self.freq_ffn = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),  # ✅ FFN dropout
            nn.Linear(dim * 4, dim),
            nn.Dropout(dropout)   # ✅ FFN dropout
        )
        
        # ✅ [新增] 融合后的dropout (作用于融合特征)
        self.fusion_dropout = nn.Dropout(dropout)
        
        # === Learnable Scale Factor ===
        self.lambda_scale = nn.Parameter(torch.zeros(1))
        self.residual_scale = nn.Parameter(torch.ones(1) * 0.1)
        
        print(f"[FAA] Initialized: grid {grid_h}x{grid_w}, dim={dim}, "
              f"num_groups={actual_num_groups}, dropout={dropout}")
    
    def forward(self, x):
        """
        Args:
            x: [B, N+1, C] (包含CLS token在位置0)
        Returns:
            out: [B, N+1, C]
        """
        cls_token = x[:, 0:1, :]
        patch_tokens = x[:, 1:, :]
        
        B, N, C = patch_tokens.shape
        H, W = self.grid_h, self.grid_w
        
        assert N == H * W, f"Patch count mismatch: {N} != {H}*{W}"
        
        x_img = patch_tokens.transpose(1, 2).view(B, C, H, W)
        
        # === Image Branch (已内置Dropout2d) ===
        feat_img = self.img_adapter(x_img)
        
        # === Frequency Branch ===
        x_LL, x_HL, x_LH, x_HH = self.dwt(x_img)
        
        h_freq, w_freq = H // 2, W // 2
        flat_LL = x_LL.flatten(2).transpose(1, 2)
        flat_HL = x_HL.flatten(2).transpose(1, 2)
        flat_LH = x_LH.flatten(2).transpose(1, 2)
        flat_HH = x_HH.flatten(2).transpose(1, 2)
        
        freq_tokens = torch.cat([flat_LL, flat_HL, flat_LH, flat_HH], dim=1)
        
        # Transformer block (attention已内置dropout)
        attn_out, _ = self.freq_attn(freq_tokens, freq_tokens, freq_tokens)
        freq_tokens = self.freq_norm1(attn_out + freq_tokens)
        freq_tokens = self.freq_norm2(self.freq_ffn(freq_tokens) + freq_tokens)
        
        # Split and IDWT
        n_band = h_freq * w_freq
        out_LL = freq_tokens[:, 0:n_band, :].transpose(1, 2).view(B, C, h_freq, w_freq)
        out_HL = freq_tokens[:, n_band:2*n_band, :].transpose(1, 2).view(B, C, h_freq, w_freq)
        out_LH = freq_tokens[:, 2*n_band:3*n_band, :].transpose(1, 2).view(B, C, h_freq, w_freq)
        out_HH = freq_tokens[:, 3*n_band:, :].transpose(1, 2).view(B, C, h_freq, w_freq)
        
        feat_freq = self.idwt(out_LL, out_HL, out_LH, out_HH)
        
        # === Fusion ===
        feat_total = feat_img + self.lambda_scale * feat_freq
        
        # ✅ [新增] 融合后应用dropout
        feat_total_tokens = feat_total.flatten(2).transpose(1, 2)
        feat_total_tokens = self.fusion_dropout(feat_total_tokens)
        
        # 残差连接
        out_patch_tokens = patch_tokens + self.residual_scale * feat_total_tokens
        
        return torch.cat([cls_token, out_patch_tokens], dim=1)


class LGAModule(nn.Module):
    """
    Language-Guided Alignment
    
    优化:
    - ✅ 全面的NaN防护机制
    - ✅ [新增] 添加 Dropout 正则化
    """
    def __init__(self, dim, text_dim, num_context=4, dropout=0.2):
        """
        Args:
            dim: 图像特征维度
            text_dim: 文本特征维度
            num_context: context embedding数量
            dropout: Dropout概率
        """
        super().__init__()
        self.dim = dim
        self.text_dim = text_dim
        
        # === Patch-Based Enhancer ===
        self.context_embeddings = nn.Parameter(
            torch.randn(num_context, text_dim)
        )
        nn.init.normal_(self.context_embeddings, std=0.02)
        
        # === 投影层 ===
        # ✅ [新增] 投影层后添加dropout
        self.img_proj = nn.Sequential(
            nn.Linear(dim, text_dim),
            nn.Dropout(dropout)
        )
        self.text_proj = nn.Sequential(
            nn.Linear(text_dim, text_dim),
            nn.Dropout(dropout)
        )
        
        # === Text-Guided Interactor ===
        self.tgi_norm = nn.LayerNorm(dim)
        
        # ✅ [新增] 逆投影也添加dropout
        self.img_proj_inv = nn.Sequential(
            nn.Linear(text_dim, dim),
            nn.Dropout(dropout)
        )
        
        # ✅ [新增] 注意力权重dropout (更强的正则化)
        self.attn_dropout = nn.Dropout(dropout)
        
        # 温度参数
        self.log_tau = nn.Parameter(torch.tensor(0.0))
        self.min_tau = 0.01
        self.max_tau = 1.0
        
        self.scale = nn.Parameter(torch.tensor(0.1))
        
        print(f"[LGA] Initialized: dim={dim}, text_dim={text_dim}, "
              f"num_context={num_context}, dropout={dropout}")
    
    @property
    def tau(self):
        """安全获取温度参数"""
        return self.min_tau + (self.max_tau - self.min_tau) * torch.sigmoid(self.log_tau)
    
    def _safe_softmax(self, x, dim=-1):
        """安全的softmax"""
        x_max = x.max(dim=dim, keepdim=True)[0]
        x_stable = x - x_max
        x_stable = torch.clamp(x_stable, min=-50, max=50)
        return F.softmax(x_stable, dim=dim)
    
    def _safe_normalize(self, x, dim=-1, eps=1e-8):
        """安全的L2归一化"""
        norm = x.norm(dim=dim, keepdim=True).clamp(min=eps)
        return x / norm
    
    def enhance_prompts(self, patch_tokens):
        """
        Patch-Based Enhancer (公式5-6)
        
        Args:
            patch_tokens: [B, N, dim]
        Returns:
            enhanced_ctx: [B, C, text_dim]
        """
        B, N, _ = patch_tokens.shape
        C = self.context_embeddings.shape[0]
        
        # ✅ 投影已内置dropout
        patch_proj = self.img_proj(patch_tokens)  # [B, N, text_dim]
        patch_proj = torch.nan_to_num(patch_proj, nan=0.0, posinf=0.0, neginf=0.0)
        
        ctx = self.context_embeddings.unsqueeze(0).expand(B, -1, -1)
        
        A_pbe = torch.bmm(ctx, patch_proj.transpose(1, 2))
        A_pbe = torch.clamp(A_pbe, min=-50, max=50)
        
        attn_weights = self._safe_softmax(A_pbe, dim=-1)
        
        # ✅ [新增] 对注意力权重应用dropout
        attn_weights = self.attn_dropout(attn_weights)
        
        enhanced_ctx = torch.bmm(attn_weights, patch_proj)
        enhanced_ctx = enhanced_ctx + ctx
        enhanced_ctx = torch.nan_to_num(enhanced_ctx, nan=0.0, posinf=0.0, neginf=0.0)
        
        return enhanced_ctx
    
    def text_guided_interactor(self, patch_tokens, text_feats):
        """
        Text-Guided Interactor (公式7-8)
        
        Args:
            patch_tokens: [B, N, dim]
            text_feats: [B, 2, text_dim]
        Returns:
            aligned_patches: [B, N, dim]
        """
        # ✅ 投影已内置dropout
        patch_proj = self.img_proj(patch_tokens)
        text_proj = self.text_proj(text_feats)
        
        patch_proj = torch.nan_to_num(patch_proj, nan=0.0, posinf=0.0, neginf=0.0)
        text_proj = torch.nan_to_num(text_proj, nan=0.0, posinf=0.0, neginf=0.0)
        
        A_tgi = torch.bmm(
            patch_proj,
            text_proj.transpose(1, 2)
        )
        A_tgi = torch.clamp(A_tgi, min=-50, max=50)
        
        attn_weights = self._safe_softmax(A_tgi, dim=-1)
        
        # ✅ [新增] 对注意力权重应用dropout
        attn_weights = self.attn_dropout(attn_weights)
        
        aligned_in_text_space = torch.bmm(attn_weights, text_proj)
        
        # ✅ 逆投影已内置dropout
        aligned_patch = self.img_proj_inv(aligned_in_text_space)
        aligned_patch = torch.nan_to_num(aligned_patch, nan=0.0, posinf=0.0, neginf=0.0)
        
        safe_scale = self.scale.clamp(min=-1.0, max=1.0)
        aligned_patches = self.tgi_norm(safe_scale * aligned_patch + patch_tokens)
        
        return aligned_patches
    
    def forward(self, img_tokens, text_feats):
        """
        完整的LGA流程
        
        Args:
            img_tokens: [B, N+1, D] (含CLS token)
            text_feats: [B, 2, D_text]
        Returns:
            aligned_tokens: [B, N+1, D]
        """
        img_tokens = torch.nan_to_num(img_tokens, nan=0.0, posinf=0.0, neginf=0.0)
        text_feats = torch.nan_to_num(text_feats, nan=0.0, posinf=0.0, neginf=0.0)
        
        cls_token = img_tokens[:, 0:1, :]
        patch_tokens = img_tokens[:, 1:, :]
        
        aligned_patches = self.text_guided_interactor(patch_tokens, text_feats)
        
        return torch.cat([cls_token, aligned_patches], dim=1)
    
    def compute_augmented_contrastive_loss(self, img_tokens, text_feats, labels):
        """
        Augmented Contrastive Loss (公式9-10-11)
        
        Args:
            img_tokens: [B, N+1, dim]
            text_feats: [B, 2, text_dim]
            labels: [B]
        Returns:
            loss: 增强对比损失
            logits_augmented: [B, 2]
        """
        device = img_tokens.device
        
        img_tokens = torch.nan_to_num(img_tokens, nan=0.0, posinf=0.0, neginf=0.0)
        text_feats = torch.nan_to_num(text_feats, nan=0.0, posinf=0.0, neginf=0.0)
        
        cls_token = img_tokens[:, 0, :]
        patch_tokens = img_tokens[:, 1:, :]
        B, N, _ = patch_tokens.shape
        
        # ✅ 投影层已内置dropout
        cls_proj = self.img_proj(cls_token)
        patch_proj = self.img_proj(patch_tokens)
        text_proj = self.text_proj(text_feats)
        
        cls_proj = torch.nan_to_num(cls_proj, nan=0.0, posinf=0.0, neginf=0.0)
        patch_proj = torch.nan_to_num(patch_proj, nan=0.0, posinf=0.0, neginf=0.0)
        text_proj = torch.nan_to_num(text_proj, nan=0.0, posinf=0.0, neginf=0.0)
        
        cls_proj = self._safe_normalize(cls_proj, dim=-1)
        patch_proj = self._safe_normalize(patch_proj, dim=-1)
        text_proj = self._safe_normalize(text_proj, dim=-1)
        
        # CLS-level similarity
        S = torch.bmm(
            cls_proj.unsqueeze(1),
            text_proj.transpose(1, 2)
        ).squeeze(1)
        
        # Patch-level similarity
        patch_text_sim = torch.bmm(
            patch_proj,
            text_proj.transpose(1, 2)
        )
        
        S_prime = patch_text_sim.mean(dim=1)
        
        S = torch.clamp(S, min=-1.0, max=1.0)
        S_prime = torch.clamp(S_prime, min=-1.0, max=1.0)
        
        tau = self.tau
        logits_augmented = (S + S_prime) / tau
        logits_augmented = torch.clamp(logits_augmented, min=-50, max=50)
        
        labels = labels.long().clamp(min=0, max=1)
        
        loss = F.cross_entropy(logits_augmented, labels)
        
        if torch.isnan(loss) or torch.isinf(loss):
            print("[LGA] Warning: NaN/Inf in loss, returning zero")
            loss = torch.tensor(0.0, device=device, requires_grad=True)
        
        return loss, logits_augmented
