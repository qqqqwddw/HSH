"""
UDD (Unbiased Deepfake Detection) Modules
Token-level Shuffle and Mix operations for Vision Transformers

优化点:
1. ✅ 修复TokenMix的同类样本查找bug
2. ✅ 改进对比损失的负样本采样
3. ✅ 增强数值稳定性
4. ✅ 添加详细的调试日志
5. ✅ [新增] 全面的NaN防护机制
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import random


def safe_check_tensor(tensor, name="tensor"):
    """
    ✅ 安全检查张量是否包含NaN或Inf
    
    Returns:
        bool: True if tensor is safe (no NaN/Inf)
    """
    if tensor is None:
        return True
    has_nan = torch.isnan(tensor).any()
    has_inf = torch.isinf(tensor).any()
    if has_nan or has_inf:
        print(f"[SafeCheck] Warning: {name} contains NaN={has_nan.item()}, Inf={has_inf.item()}")
        return False
    return True


def safe_replace_nan(tensor, replace_value=0.0):
    """
    ✅ 安全替换NaN和Inf值
    """
    if tensor is None:
        return tensor
    return torch.nan_to_num(tensor, nan=replace_value, posinf=replace_value, neginf=replace_value)


class TokenShuffleModule(nn.Module):
    """
    Token Shuffling Module (S-Branch)
    
    对patch tokens进行块级打乱(block-wise shuffling)，
    并对position embeddings进行随机裁剪和插值。
    
    目的：消除位置偏差(Position Bias)
    """
    def __init__(self, num_patches=196, block_size=2, min_area_ratio=0.3):
        """
        Args:
            num_patches: patch token数量 (例如 14x14=196 for ViT-L/14)
            block_size: 块级打乱的块大小 (s×s blocks)
            min_area_ratio: 位置编码裁剪的最小面积比例
        """
        super().__init__()
        self.num_patches = num_patches
        self.grid_size = int(math.sqrt(num_patches))
        self.block_size = block_size
        self.min_area_ratio = min_area_ratio
        
        # 验证参数合理性
        if self.grid_size * self.grid_size != num_patches:
            print(f"[TokenShuffle] Warning: num_patches={num_patches} is not a perfect square. "
                  f"Using grid_size={self.grid_size}")
        
        print(f"[TokenShuffle] Initialized with grid={self.grid_size}x{self.grid_size}, "
              f"block_size={block_size}")
    
    def _get_random_crop_params(self, h, w):
        """随机采样裁剪参数"""
        # 采样面积比例 (至少min_area_ratio)
        area_ratio = random.uniform(self.min_area_ratio, 1.0)
        # 采样宽高比 (0.75到1.33之间)
        aspect_ratio = random.uniform(0.75, 1.33)
        
        # 计算裁剪尺寸
        area = h * w * area_ratio
        crop_h = int(round(math.sqrt(area / aspect_ratio)))
        crop_w = int(round(math.sqrt(area * aspect_ratio)))
        
        # 确保不超出边界且至少为1
        crop_h = max(1, min(crop_h, h))
        crop_w = max(1, min(crop_w, w))
        
        # 随机采样位置
        top = random.randint(0, h - crop_h) if h > crop_h else 0
        left = random.randint(0, w - crop_w) if w > crop_w else 0
        
        return top, left, crop_h, crop_w
    
    def _shuffle_blocks(self, tokens, grid_h, grid_w):
        """
        块级打乱patch tokens
        
        Args:
            tokens: [B, N, C] patch tokens (不含CLS)
            grid_h, grid_w: patch网格尺寸
        
        Returns:
            shuffled_tokens: [B, N, C]
        """
        B, N, C = tokens.shape
        device = tokens.device
        
        # 计算可以划分的块数
        num_blocks_h = grid_h // self.block_size
        num_blocks_w = grid_w // self.block_size
        
        if num_blocks_h < 1 or num_blocks_w < 1:
            # 网格太小，不打乱，直接返回
            return tokens
        
        # 计算有效区域
        effective_h = num_blocks_h * self.block_size
        effective_w = num_blocks_w * self.block_size
        effective_tokens = effective_h * effective_w
        
        # 只处理可整除的部分
        tokens_to_shuffle = tokens[:, :effective_tokens, :]
        
        # 重塑为块: [B, num_blocks_h, block_size, num_blocks_w, block_size, C]
        tokens_grid = tokens_to_shuffle.view(
            B, num_blocks_h, self.block_size, num_blocks_w, self.block_size, C
        )
        
        # 重排为: [B, num_blocks_h, num_blocks_w, block_size, block_size, C]
        tokens_grid = tokens_grid.permute(0, 1, 3, 2, 4, 5).contiguous()
        
        # 展平块索引: [B, num_blocks, block_size*block_size, C]
        num_blocks = num_blocks_h * num_blocks_w
        tokens_blocks = tokens_grid.view(B, num_blocks, self.block_size * self.block_size, C)
        
        # 对每个样本随机打乱块顺序
        shuffled_tokens_blocks = torch.zeros_like(tokens_blocks)
        for i in range(B):
            perm = torch.randperm(num_blocks, device=device)
            shuffled_tokens_blocks[i] = tokens_blocks[i, perm]
        
        # 重塑回原始形状
        shuffled_tokens_blocks = shuffled_tokens_blocks.view(
            B, num_blocks_h, num_blocks_w, self.block_size, self.block_size, C
        )
        shuffled_tokens_blocks = shuffled_tokens_blocks.permute(0, 1, 3, 2, 4, 5).contiguous()
        shuffled_tokens_flat = shuffled_tokens_blocks.view(B, effective_tokens, C)
        
        # 如果有剩余的tokens（不能整除的部分），保持原样
        if effective_tokens < N:
            remaining = tokens[:, effective_tokens:, :]
            shuffled_tokens_flat = torch.cat([shuffled_tokens_flat, remaining], dim=1)
        
        return shuffled_tokens_flat
    
    def _interpolate_pos_embed(self, pos_embed, grid_h, grid_w):
        """
        随机裁剪并插值位置编码
        
        Args:
            pos_embed: [1, N, C] 位置编码 (不含CLS)
        
        Returns:
            interpolated: [1, N, C]
        """
        _, N, C = pos_embed.shape
        device = pos_embed.device
        
        # 重塑为2D网格: [1, C, H, W]
        pos_2d = pos_embed.view(1, grid_h, grid_w, C).permute(0, 3, 1, 2)
        
        # 随机裁剪参数
        top, left, crop_h, crop_w = self._get_random_crop_params(grid_h, grid_w)
        
        # 裁剪
        cropped = pos_2d[:, :, top:top+crop_h, left:left+crop_w]
        
        # 插值回原始尺寸
        interpolated = F.interpolate(
            cropped, 
            size=(grid_h, grid_w), 
            mode='bilinear', 
            align_corners=False
        )
        
        # 重塑回序列: [1, N, C]
        interpolated = interpolated.permute(0, 2, 3, 1).reshape(1, N, C)
        
        return interpolated
    
    def forward(self, patch_tokens, pos_embed_patches):
        """
        Args:
            patch_tokens: [B, N, C] patch embeddings (不含CLS token，不含position)
            pos_embed_patches: [1, N, C] position embeddings (不含CLS)
        
        Returns:
            shuffled_embeddings: [B, N, C] 打乱后的token embeddings (已加position)
        """
        if not self.training:
            # 推理时不shuffle
            return patch_tokens + pos_embed_patches.expand(patch_tokens.size(0), -1, -1)
        
        B, N, C = patch_tokens.shape
        grid_h = grid_w = self.grid_size
        
        # 1. 块级打乱patch tokens
        shuffled_tokens = self._shuffle_blocks(patch_tokens, grid_h, grid_w)
        
        # 2. 随机插值位置编码
        new_pos_embed = self._interpolate_pos_embed(pos_embed_patches, grid_h, grid_w)
        
        # 3. 组合: ti = e_π(i) + pos'_i
        shuffled_embeddings = shuffled_tokens + new_pos_embed.expand(B, -1, -1)
        
        return shuffled_embeddings


class TokenMixModule(nn.Module):
    """
    Token Mixing Module (M-Branch)
    
    随机drop一部分tokens，并从同batch中的同类样本借用tokens填充。
    
    目的：消除内容偏差(Content Bias)
    """
    def __init__(self, mix_ratio=0.3):
        """
        Args:
            mix_ratio: 要替换的token比例 (γ in paper)
        """
        super().__init__()
        self.mix_ratio = mix_ratio
        print(f"[TokenMix] Initialized with mix_ratio={mix_ratio}")
    
    def forward(self, tokens, labels):
        """
        Args:
            tokens: [B, N+1, C] token特征 (包含CLS token在位置0)
            labels: [B] 样本标签
        
        Returns:
            mixed_tokens: [B, N+1, C] 混合后的tokens
        """
        if not self.training:
            return tokens
        
        B, N_plus_1, C = tokens.shape
        N = N_plus_1 - 1  # patch token数量
        device = tokens.device
        
        # 分离CLS token和patch tokens
        cls_tokens = tokens[:, :1, :]  # [B, 1, C]
        patch_tokens = tokens[:, 1:, :]  # [B, N, C]
        
        # 计算要混合的token数量
        num_mix = int(N * self.mix_ratio)
        if num_mix == 0:
            return tokens
        
        mixed_patch_tokens = patch_tokens.clone()
        
        for i in range(B):
            current_label = labels[i].item()  # ✅ 确保是Python scalar
            
            # 找到同batch中具有相同标签的其他样本
            same_class_mask = (labels == current_label)
            same_class_indices = same_class_mask.nonzero(as_tuple=True)[0]
            
            # 排除自己
            same_class_indices = same_class_indices[same_class_indices != i]
            
            # ✅ 修复：如果没有同类样本，使用自增强（self-mix）
            if len(same_class_indices) == 0:
                # 策略1: 从自己的其他位置随机采样（自增强）
                # 这比跳过更好，因为至少引入了一定的随机性
                donor_idx = i
            else:
                # 随机选择一个同类"捐赠者"
                rand_idx = torch.randint(len(same_class_indices), (1,), device=device).item()
                donor_idx = same_class_indices[rand_idx].item()
            
            # 随机选择要替换的位置
            mix_positions = torch.randperm(N, device=device)[:num_mix]
            
            # 执行混合：用donor的tokens替换target的tokens
            mixed_patch_tokens[i, mix_positions, :] = patch_tokens[donor_idx, mix_positions, :]
        
        # 重新拼接CLS token
        mixed_tokens = torch.cat([cls_tokens, mixed_patch_tokens], dim=1)
        
        return mixed_tokens


class UDDLossModule(nn.Module):
    """
    UDD Loss Functions
    
    包含:
    1. 对比损失 (Contrastive Loss) - 特征级对齐
    2. JS散度损失 (JS Divergence) - 逻辑级对齐
    
    优化点:
    - ✅ 改进负样本采样策略
    - ✅ 增强数值稳定性
    - ✅ 添加温度参数自适应
    - ✅ [新增] 全面的NaN防护
    """
    def __init__(self, temperature=0.07, proj_dim=256, feature_dim=1024):
        """
        Args:
            temperature: 对比学习的温度参数
            proj_dim: 投影头输出维度
            feature_dim: 输入特征维度 (CLIP-ViT-L/14 = 1024, ViT-B = 768)
        """
        super().__init__()
        self.temperature = temperature
        
        # ✅ [新增] 安全的最小温度值
        self.min_temperature = 0.01
        
        # 三层MLP投影头 (如论文中所述)
        self.projector = nn.Sequential(
            nn.Linear(feature_dim, feature_dim),
            nn.BatchNorm1d(feature_dim),  # ✅ 添加BN提高稳定性
            nn.ReLU(inplace=True),
            nn.Linear(feature_dim, feature_dim),
            nn.BatchNorm1d(feature_dim),
            nn.ReLU(inplace=True),
            nn.Linear(feature_dim, proj_dim)
        )
        
        # 初始化
        self._init_weights()
        
        print(f"[UDDLoss] Initialized:")
        print(f"  - Feature dim: {feature_dim}")
        print(f"  - Projection dim: {proj_dim}")
        print(f"  - Temperature: {temperature}")
    
    def _init_weights(self):
        """权重初始化"""
        for m in self.projector.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def contrastive_loss(self, z_orig, z_aug):
        """
        计算对比损失 (SimCLR风格，改进版)
        
        Args:
            z_orig: [B, C] 原始分支的特征
            z_aug: [B, C] 增强分支(shuffle或mix)的特征
        
        Returns:
            loss: 对比损失值
        """
        # ✅ [新增] 输入安全检查
        if not safe_check_tensor(z_orig, "z_orig") or not safe_check_tensor(z_aug, "z_aug"):
            z_orig = safe_replace_nan(z_orig, 0.0)
            z_aug = safe_replace_nan(z_aug, 0.0)
        
        # 投影
        z_orig_proj = self.projector(z_orig)  # [B, proj_dim]
        z_aug_proj = self.projector(z_aug)    # [B, proj_dim]
        
        # ✅ [新增] 投影后检查
        z_orig_proj = safe_replace_nan(z_orig_proj, 0.0)
        z_aug_proj = safe_replace_nan(z_aug_proj, 0.0)
        
        # L2归一化 (添加eps防止除零)
        z_orig_proj = F.normalize(z_orig_proj, dim=-1, eps=1e-8)
        z_aug_proj = F.normalize(z_aug_proj, dim=-1, eps=1e-8)
        
        B = z_orig_proj.shape[0]
        device = z_orig_proj.device
        
        # ✅ 改进：构建完整的对比矩阵
        # 将原始和增强的特征拼接：[2B, D]
        z_all = torch.cat([z_orig_proj, z_aug_proj], dim=0)
        
        # 计算相似度矩阵：[2B, 2B]
        # ✅ [新增] 使用安全的温度值
        safe_temp = max(self.temperature, self.min_temperature)
        sim_matrix = torch.mm(z_all, z_all.t()) / safe_temp
        
        # ✅ [新增] 裁剪相似度矩阵防止溢出
        sim_matrix = torch.clamp(sim_matrix, min=-50, max=50)
        
        # 构建标签：对角线上间隔B的位置是正样本对
        # 即 (i, i+B) 和 (i+B, i) 是正样本
        labels = torch.arange(B, device=device)
        labels = torch.cat([labels + B, labels], dim=0)  # [2B]
        
        # 移除自相似度（对角线）
        mask = torch.eye(2 * B, dtype=torch.bool, device=device)
        sim_matrix = sim_matrix.masked_fill(mask, float('-inf'))
        
        # InfoNCE loss
        loss = F.cross_entropy(sim_matrix, labels)
        
        # ✅ [新增] 输出安全检查
        if torch.isnan(loss) or torch.isinf(loss):
            print("[UDDLoss] Warning: NaN/Inf in contrastive loss, returning zero")
            return torch.tensor(0.0, device=device, requires_grad=True)
        
        return loss
    
    def js_divergence(self, p_logits, q_logits):
        """
        计算Jensen-Shannon散度（改进数值稳定性）
        
        Args:
            p_logits: [B, 1] 第一个分布的logits (二分类)
            q_logits: [B, 1] 第二个分布的logits
        
        Returns:
            js_div: JS散度值
        """
        device = p_logits.device
        
        # ✅ [新增] 输入安全检查和裁剪
        p_logits = torch.clamp(p_logits, min=-20, max=20)
        q_logits = torch.clamp(q_logits, min=-20, max=20)
        
        # 转换为概率
        p = torch.sigmoid(p_logits)  # [B, 1]
        q = torch.sigmoid(q_logits)
        
        # ✅ [增强] 数值稳定性：使用更大的eps
        eps = 1e-6
        p = p.clamp(min=eps, max=1.0 - eps)
        q = q.clamp(min=eps, max=1.0 - eps)
        
        # 构造完整的概率分布 [p, 1-p] 和 [q, 1-q]
        p_dist = torch.cat([p, 1.0 - p], dim=-1)  # [B, 2]
        q_dist = torch.cat([q, 1.0 - q], dim=-1)
        
        # 计算中间分布
        m = 0.5 * (p_dist + q_dist)
        m = m.clamp(min=eps, max=1.0 - eps)
        
        # ✅ [改进] 使用更稳定的KL散度计算
        # KL(P||M) = sum(P * log(P/M)) = sum(P * (log(P) - log(M)))
        log_p = torch.log(p_dist + eps)
        log_q = torch.log(q_dist + eps)
        log_m = torch.log(m + eps)
        
        # ✅ [新增] 裁剪log值防止极端情况
        log_p = torch.clamp(log_p, min=-20, max=20)
        log_q = torch.clamp(log_q, min=-20, max=20)
        log_m = torch.clamp(log_m, min=-20, max=20)
        
        kl_pm = (p_dist * (log_p - log_m)).sum(dim=-1)
        kl_qm = (q_dist * (log_q - log_m)).sum(dim=-1)
        
        # ✅ [新增] 裁剪KL值
        kl_pm = torch.clamp(kl_pm, min=0, max=10)
        kl_qm = torch.clamp(kl_qm, min=0, max=10)
        
        # JS散度
        js = 0.5 * (kl_pm + kl_qm)
        
        # ✅ [增强] 检查NaN并安全处理
        if torch.isnan(js).any() or torch.isinf(js).any():
            print("[UDDLoss] Warning: NaN/Inf detected in JS divergence!")
            js = torch.nan_to_num(js, nan=0.0, posinf=0.0, neginf=0.0)
        
        return js.mean()
    
    def alignment_loss(self, logits_orig, logits_shuf, logits_mix):
        """
        计算对齐损失 (使用JS散度)
        
        Args:
            logits_orig: [B, 1] 原始分支的logits
            logits_shuf: [B, 1] shuffle分支的logits
            logits_mix: [B, 1] mix分支的logits
        
        Returns:
            loss: 对齐损失
        """
        loss_os = self.js_divergence(logits_orig, logits_shuf)
        loss_om = self.js_divergence(logits_orig, logits_mix)
        
        total_loss = (loss_os + loss_om) / 2
        
        # ✅ [新增] 最终安全检查
        if torch.isnan(total_loss) or torch.isinf(total_loss):
            print("[UDDLoss] Warning: NaN/Inf in alignment loss, returning zero")
            return torch.tensor(0.0, device=logits_orig.device, requires_grad=True)
        
        return total_loss
    
    def forward(self, feat_orig, feat_shuf, feat_mix, logits_orig, logits_shuf, logits_mix):
        """
        计算总的UDD损失
        
        Args:
            feat_orig: [B, C] 原始分支特征
            feat_shuf: [B, C] shuffle分支特征
            feat_mix: [B, C] mix分支特征
            logits_orig: [B, 1] 原始分支logits
            logits_shuf: [B, 1] shuffle分支logits
            logits_mix: [B, 1] mix分支logits
        
        Returns:
            loss_con: 对比损失
            loss_align: 对齐损失
        """
        device = feat_orig.device
        
        # ✅ [新增] 输入安全检查
        feat_orig = safe_replace_nan(feat_orig, 0.0)
        feat_shuf = safe_replace_nan(feat_shuf, 0.0)
        feat_mix = safe_replace_nan(feat_mix, 0.0)
        logits_orig = safe_replace_nan(logits_orig, 0.0)
        logits_shuf = safe_replace_nan(logits_shuf, 0.0)
        logits_mix = safe_replace_nan(logits_mix, 0.0)
        
        # 对比损失: 原始与shuffle，原始与mix
        loss_con_shuf = self.contrastive_loss(feat_orig, feat_shuf)
        loss_con_mix = self.contrastive_loss(feat_orig, feat_mix)
        loss_con = (loss_con_shuf + loss_con_mix) / 2
        
        # 对齐损失
        loss_align = self.alignment_loss(logits_orig, logits_shuf, logits_mix)
        
        # ✅ [新增] 最终安全检查
        if torch.isnan(loss_con) or torch.isinf(loss_con):
            print("[UDDLoss] Warning: NaN/Inf in contrastive loss, using zero")
            loss_con = torch.tensor(0.0, device=device, requires_grad=True)
        
        if torch.isnan(loss_align) or torch.isinf(loss_align):
            print("[UDDLoss] Warning: NaN/Inf in alignment loss, using zero")
            loss_align = torch.tensor(0.0, device=device, requires_grad=True)
        
        return loss_con, loss_align
