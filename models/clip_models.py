"""
CLIP-based Model with FatFormer + UDD + FSRA + Additive Transformation
===========================================================================

变更日志:
1. ✅ 修复Text Prompts初始化问题
2. ✅ 修复Branch Decoupling逻辑
3. ✅ 自动检测特征维度
4. ✅ 统一CLS Token处理
5. ✅ 改进forward逻辑
6. ✅ 修复 CLIPEncoderLayer 缺少 mask 参数的 TypeError
7. ✅ 支持返回完整tokens用于LGA损失计算
8. ✅ [已废弃] ICA → LSA-lite → FSRA
9. ✅ UDD混合层支持随机选择
10. ✅ 集成 Additive Transformation 潜在空间数据增强
11. ✅✅✅ AT应用在第24层输出之后、ln_post之前
12. ✅✅✅ AT只对fake样本加噪声，传递labels参数
13. ✅✅✅ [本次新增] FSRA 替换 LSA-lite / ICA，轻量级空域一致性适配器
"""

import torch
import torch.nn as nn
from transformers import CLIPModel, CLIPProcessor
from .udd_modules import TokenShuffleModule, TokenMixModule
from .fatformer_modules import FAAModule, LGAModule 
from .additive_transform import AdditiveTransformation

# ✅✅✅ [新增] 导入 FSRA 模块（替代 LSA-lite / ICA）
from .fsra_modules import FrequencySensitiveResidualAdapter


class ClipModel(nn.Module):
    def __init__(self, name, opt, num_classes=1):
        super(ClipModel, self).__init__()
        self.opt = opt
        self.use_udd = getattr(opt, 'use_udd', False)
        self.use_additive_transform = getattr(opt, 'use_additive_transform', False)

        # ✅ FatFormer modules 开关（之前代码会无条件创建 FAA/LGA，导致“禁用但仍占显存/参与前向”）
        self.use_faa = getattr(opt, 'use_faa', False)
        self.use_lga = getattr(opt, 'use_lga', False)
        # LGA loss 可能需要 text prompts / lga_module（即便不在 forward 中使用）
        self.use_lga_loss = getattr(opt, 'use_lga_loss', False)
        
        # ✅✅✅ [新增] FSRA 开关（替代 LSA-lite / ICA）
        self.use_fsra = getattr(opt, 'use_fsra', False)
        # ✅ [向后兼容] LSA-lite 和 ICA 开关
        self.use_lsa = getattr(opt, 'use_lsa', False) and not self.use_fsra
        self.use_ica = getattr(opt, 'use_ica', False) and not self.use_fsra and not self.use_lsa
        
        print(f"[ClipModel] Loading CLIP model: {name}")
        
        # ============ 1. 加载预训练CLIP ============
        self.model = CLIPModel.from_pretrained(name)
        self.processor = CLIPProcessor.from_pretrained(name)
        
        # 冻结主干网络（FatFormer要求）
        print("[ClipModel] Freezing CLIP backbone...")
        for param in self.model.parameters():
            param.requires_grad = False
        
        # ============ 2. 提取模型配置 ============
        vision_config = self.model.vision_model.config
        self.embed_dim = vision_config.hidden_size
        self.image_size = vision_config.image_size
        self.patch_size = vision_config.patch_size
        self.grid_size = self.image_size // self.patch_size
        self.num_patches = self.grid_size ** 2
        self.num_layers = len(self.model.vision_model.encoder.layers)
        
        # ✅ 保存text projection维度
        self.text_proj_dim = self.model.config.projection_dim
        
        print(f"[ClipModel] Model Config:")
        print(f"  - Hidden dim: {self.embed_dim}")
        print(f"  - Image size: {self.image_size}")
        print(f"  - Patch size: {self.patch_size}")
        print(f"  - Grid size: {self.grid_size}x{self.grid_size}")
        print(f"  - Num layers: {self.num_layers}")
        print(f"  - Text proj dim: {self.text_proj_dim}")
        
        # ============ 3. FatFormer Modules ============
        self.stage_interval = self.num_layers // 4
        
        # ✅✅✅ [新增] FAA 可配置层位插入
        self.faa_layer_indices = getattr(opt, 'faa_layers', None)
        
        if self.use_faa:
            if self.faa_layer_indices is not None:
                # 使用用户指定的层位
                for layer_idx in self.faa_layer_indices:
                    assert 0 <= layer_idx < self.num_layers, \
                        f"[FAA] Invalid layer index {layer_idx}, must be in [0, {self.num_layers-1}]"
                num_faa = len(self.faa_layer_indices)
                print(f"[ClipModel] FAA enabled at user-specified layers: {self.faa_layer_indices}")
            else:
                # 默认：按 stage boundary 自动插入 3 个模块（向后兼容）
                self.faa_layer_indices = [
                    self.stage_interval - 1,
                    2 * self.stage_interval - 1,
                    3 * self.stage_interval - 1
                ]
                num_faa = 3
                print(f"[ClipModel] FAA stage interval: {self.stage_interval}")
                print(f"[ClipModel] FAA enabled at stage boundaries: {self.faa_layer_indices}")
            
            # 创建 FAA 模块
            self.faa_modules = nn.ModuleList([
                FAAModule(self.embed_dim, self.grid_size, self.grid_size)
                for _ in range(num_faa)
            ])
        else:
            self.faa_modules = nn.ModuleList()
            self.faa_layer_indices = []

        # ✅✅✅ [新增] LGA 可配置层位插入
        self.lga_layer_index = getattr(opt, 'lga_layer', 'final')
        
        # LGA模块（仅在启用 LGA 或启用 LGA loss 时创建）
        if self.use_lga or self.use_lga_loss:
            self.lga_module = LGAModule(
                self.embed_dim,
                text_dim=self.text_proj_dim,
                num_context=4
            )
            # ✅ 修复：正确初始化Text Prompts（仅在需要时初始化）
            self._initialize_text_prompts()
            
            # 解析 LGA 层位
            if isinstance(self.lga_layer_index, str):
                if self.lga_layer_index == 'final':
                    self.lga_layer_index = 'final'  # 保持 'final' 表示在 encoder 结束后插入
                    print(f"[ClipModel] LGA enabled at: final (after encoder)")
                else:
                    # 尝试解析为整数
                    try:
                        self.lga_layer_index = int(self.lga_layer_index)
                        print(f"[ClipModel] LGA enabled at layer: {self.lga_layer_index}")
                    except ValueError:
                        print(f"[ClipModel] Warning: Invalid lga_layer '{self.lga_layer_index}', using 'final'")
                        self.lga_layer_index = 'final'
            else:
                # 整数类型
                assert 0 <= self.lga_layer_index < self.num_layers, \
                    f"[LGA] Invalid layer index {self.lga_layer_index}"
                print(f"[ClipModel] LGA enabled at layer: {self.lga_layer_index}")
        else:
            self.lga_module = None
            self.lga_layer_index = None
            # 占位，避免外部误用时报 AttributeError
            self.register_buffer('text_prompts_embed', torch.empty(0), persistent=False)
        
        # ============ 4. ✅✅✅ Additive Transformation ============
        if self.use_additive_transform:
            self.additive_transform = AdditiveTransformation(
                num_components=getattr(opt, 'gmm_components', 3),
                beta=getattr(opt, 'noise_beta', 0.1),
                feature_dim=self.embed_dim,
                learnable_params=getattr(opt, 'learnable_gmm', False),
                use_fusion=getattr(opt, 'at_use_fusion', True),
                fusion_type=getattr(opt, 'at_fusion_type', 'gated'),
                use_centrifugal=getattr(opt, 'use_centrifugal', True),
                centrifugal_beta=getattr(opt, 'centrifugal_beta', 0.3),
                centrifugal_mode=getattr(opt, 'centrifugal_mode', 'direct'),
                use_additive=getattr(opt, 'use_additive', True),
                centrifugal_weight=getattr(opt, 'centrifugal_weight', 1.0),
                additive_weight=getattr(opt, 'additive_weight', 1.0),
            )
            print(f"[ClipModel] Within-Domain Augmentation enabled:")
            print(f"  - Application point: After Layer-{self.num_layers-1}, before ln_post")
            print(f"  - Centrifugal: {getattr(opt, 'use_centrifugal', True)}")
            print(f"  - Additive: {getattr(opt, 'use_additive', True)}")
        
        # ============ 5. ✅✅✅ [新增] FSRA Modules（替代 LSA-lite / ICA） ============
        if self.use_fsra:
            self.fsra_layer_indices = getattr(opt, 'fsra_layers', [3, 5])
            
            for layer_idx in self.fsra_layer_indices:
                assert 0 <= layer_idx < self.num_layers, \
                    f"[FSRA] Invalid layer index {layer_idx}, must be in [0, {self.num_layers-1}]"
            
            self.fsra_modules = nn.ModuleDict({
                str(layer_idx): FrequencySensitiveResidualAdapter(
                    dim=self.embed_dim,
                    grid_size=self.grid_size,
                    has_cls_token=True,  # CLIP ViT 始终包含 CLS token
                    relation_dim=getattr(opt, 'fsra_relation_dim', None),  # None → dim//4
                    se_reduction=getattr(opt, 'fsra_se_reduction', 4),
                    alpha_init=getattr(opt, 'fsra_alpha_init', 1e-4),
                    alpha_mode=getattr(opt, 'fsra_alpha_mode', 'channel'),
                    dropout=getattr(opt, 'fsra_dropout', 0.1),
                    local_window_size=getattr(opt, 'fsra_local_window', 3),
                )
                for layer_idx in self.fsra_layer_indices
            })
            
            print(f"[ClipModel] FSRA enabled at layers: {self.fsra_layer_indices}")
            fsra_params = sum(
                p.numel() for m in self.fsra_modules.values() 
                for p in m.parameters() if p.requires_grad
            )
            print(f"  - Total FSRA params: {fsra_params:,}")
        
        # ============ 5b. [向后兼容] LSA-lite Modules ============
        if self.use_lsa:
            from .lsa_modules import LocalSpatialArtifactAdapter
            self.lsa_layer_indices = getattr(opt, 'lsa_layers', [3, 5])
            
            for layer_idx in self.lsa_layer_indices:
                assert 0 <= layer_idx < self.num_layers, \
                    f"[LSA-lite] Invalid layer index {layer_idx}, must be in [0, {self.num_layers-1}]"
            
            self.lsa_modules = nn.ModuleDict({
                str(layer_idx): LocalSpatialArtifactAdapter(
                    dim=self.embed_dim,
                    grid_size=self.grid_size,
                    num_hp_channels=getattr(opt, 'lsa_hp_channels', 3),
                    hp_mode=getattr(opt, 'lsa_hp_mode', 'learnable'),
                    se_reduction=getattr(opt, 'lsa_se_reduction', 4),
                    alpha_init=getattr(opt, 'lsa_alpha_init', 1e-2),
                    alpha_mode=getattr(opt, 'lsa_alpha_mode', 'channel'),
                    dropout=getattr(opt, 'lsa_dropout', 0.1),
                    has_cls_token=True,
                )
                for layer_idx in self.lsa_layer_indices
            })
            
            print(f"[ClipModel] LSA-lite enabled at layers: {self.lsa_layer_indices}")
            lsa_params = sum(
                p.numel() for m in self.lsa_modules.values() 
                for p in m.parameters() if p.requires_grad
            )
            print(f"  - Total LSA-lite params: {lsa_params:,}")
        
        # ============ 5c. [向后兼容] ICA Modules ============
        if self.use_ica:
            from .ica_modules import IlluminationConsistencyAdapter
            self.ica_layer_indices = getattr(opt, 'ica_layers', [6])
            
            for layer_idx in self.ica_layer_indices:
                assert 0 <= layer_idx < self.num_layers, \
                    f"[ICA] Invalid layer index {layer_idx}, must be in [0, {self.num_layers-1}]"
            
            self.ica_modules = nn.ModuleDict({
                str(layer_idx): IlluminationConsistencyAdapter(
                    dim=self.embed_dim,
                    grid_size=self.grid_size,
                    num_groups=getattr(opt, 'ica_num_groups', 32),
                    dropout=getattr(opt, 'ica_dropout', 0.1),
                    use_low_freq=getattr(opt, 'ica_use_low_freq', True),
                    low_freq_kernel=getattr(opt, 'ica_low_freq_kernel', 3)
                )
                for layer_idx in self.ica_layer_indices
            })
            
            print(f"[ClipModel] ICA enabled at layers: {self.ica_layer_indices}")
        
        # ============ 6. UDD Modules ============
        if self.use_udd:
            print("[ClipModel] Initializing UDD modules...")
            self.shuffle_module = TokenShuffleModule(
                num_patches=self.num_patches,
                block_size=getattr(opt, 'shuffle_block_size', 2),
                min_area_ratio=getattr(opt, 'shuffle_min_area', 0.3)
            )
            
            self.mix_module = TokenMixModule(
                mix_ratio=getattr(opt, 'mix_ratio', 0.3)
            )
            
            self.mix_layers = getattr(opt, 'mix_layers', None)
            if self.mix_layers is None:
                single_layer = getattr(opt, 'mix_layer', self.num_layers // 2)
                self.mix_layers = [min(single_layer, self.num_layers - 1)]
            else:
                self.mix_layers = [min(layer, self.num_layers - 1) for layer in self.mix_layers]
            
            print(f"  - Mix layers (candidates): {self.mix_layers}")
            print(f"  - Shuffle block size: {opt.shuffle_block_size}")
            print(f"  - Mix ratio: {opt.mix_ratio}")

        # ============ 7. Classifier Head ============
        self.fc = nn.Linear(self.embed_dim, num_classes)
        
        nn.init.normal_(self.fc.weight, std=0.01)
        nn.init.constant_(self.fc.bias, 0)
        
        # ============ 8. 统计可训练参数 ============
        self._print_trainable_params()
    
    def _print_trainable_params(self):
        """打印可训练参数统计"""
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in self.parameters())
        print(f"[ClipModel] Trainable params: {trainable_params:,} / {total_params:,} "
              f"({100 * trainable_params / total_params:.2f}%)")
        
        faa_params = 0
        if self.use_faa and self.faa_modules is not None:
            faa_params = sum(
                p.numel() for m in self.faa_modules
                for p in m.parameters() if p.requires_grad
            )

        lga_params = 0
        if self.lga_module is not None:
            lga_params = sum(p.numel() for p in self.lga_module.parameters() if p.requires_grad)

        print(f"  - FAA params: {faa_params:,}")
        print(f"  - LGA params: {lga_params:,}")
        
        # ✅✅✅ [新增] FSRA 参数统计
        if self.use_fsra:
            fsra_params = sum(p.numel() for m in self.fsra_modules.values() for p in m.parameters() if p.requires_grad)
            print(f"  - FSRA params: {fsra_params:,}")
        
        # [向后兼容] LSA-lite 参数统计
        if self.use_lsa:
            lsa_params = sum(p.numel() for m in self.lsa_modules.values() for p in m.parameters() if p.requires_grad)
            print(f"  - LSA-lite params: {lsa_params:,}")
        
        if self.use_ica:
            ica_params = sum(p.numel() for m in self.ica_modules.values() for p in m.parameters() if p.requires_grad)
            print(f"  - ICA params: {ica_params:,}")
        
        if self.use_additive_transform:
            at_params = sum(p.numel() for p in self.additive_transform.parameters() if p.requires_grad)
            print(f"  - Additive Transform params: {at_params:,}")
    
    def _initialize_text_prompts(self):
        """✅ 修复：正确初始化文本提示embeddings"""
        device = next(self.model.parameters()).device
        
        text_prompts = [
            "Camera",
            "deepfake"
        ]
        
        print(f"[ClipModel] Encoding text prompts: {text_prompts}")
        
        inputs = self.processor(
            text=text_prompts,
            return_tensors="pt",
            padding=True
        ).to(device)
        
        with torch.no_grad():
            text_features = self.model.get_text_features(**inputs)
        
        self.register_buffer(
            'text_prompts_embed', 
            text_features.unsqueeze(0)
        )
        
        print(f"[ClipModel] Text prompts initialized: shape={self.text_prompts_embed.shape}")

    def set_text_features(self, text_features):
        """手动设置文本特征"""
        if text_features.dim() == 2:
            text_features = text_features.unsqueeze(0)
        self.text_prompts_embed.data = text_features.data
        print(f"[ClipModel] Text features updated: shape={self.text_prompts_embed.shape}")

    def get_text_features(self, batch_size):
        """获取扩展后的文本特征"""
        return self.text_prompts_embed.expand(batch_size, -1, -1)

    def forward_features_custom(self, x, branch='original', labels=None, return_all_tokens=False):
        """
        自定义特征提取（支持三分支 + FSRA / LSA-lite / ICA + Additive Transformation）
        
        ✅✅✅ [核心变更] 用 FSRA 替代 LSA-lite / ICA 的插入逻辑
        
        FSRA 插入位置说明：
            插在 encoder layer 完整 block 输出后（attention + MLP 之后），
            与 LSA-lite / ICA 相同的插入点。
            
            理由：
            1. Attention 后的特征已完成全局信息聚合，此时注入
               local-global inconsistency 信号最合适。
            2. FSRA 通过 token relation 建模不一致性，不引入卷积，
               因此不会破坏 ViT 的 token 结构和频域特性。
            3. FSRA 的 zero-init + small alpha 保证初期近似恒等映射，
               不干扰 CLIP 预训练权重。
        
        Args:
            x: [B, 3, H, W] 输入图像
            branch: 'original' / 'shuffle' / 'mix'
            labels: [B] 标签（用于 AT 和 mix 分支）
            return_all_tokens: 是否返回完整tokens
        
        Returns:
            如果return_all_tokens=True: [B, N+1, embed_dim] 完整tokens
            否则: [B, embed_dim] CLS token特征
        """
        vision_model = self.model.vision_model
        
        # ✅ Branch Decoupling - 只在original分支使用adapters
        enable_adapters = (branch == 'original')
        
        # ============ Patch Embedding ============
        patch_embeds = vision_model.embeddings.patch_embedding(x)
        patch_embeds = patch_embeds.flatten(2).transpose(1, 2)
        B = patch_embeds.shape[0]
        
        class_embeds = vision_model.embeddings.class_embedding.expand(B, 1, -1)
        pos_embed = vision_model.embeddings.position_embedding.weight
        pos_embed_patches = pos_embed[1:, :].unsqueeze(0)
        pos_embed_cls = pos_embed[0:1, :]
        
        # ============ UDD: Token Shuffle ============
        if self.use_udd and branch == 'shuffle':
            patch_embeds_shuffled = self.shuffle_module(patch_embeds, pos_embed_patches)
            hidden_states = torch.cat(
                [class_embeds + pos_embed_cls, patch_embeds_shuffled], 
                dim=1
            )
        else:
            embeddings = patch_embeds + pos_embed_patches
            hidden_states = torch.cat(
                [class_embeds + pos_embed_cls, embeddings], 
                dim=1
            )
        
        hidden_states = vision_model.pre_layrnorm(hidden_states)
        
        # ✅ 每次前向传播随机选择一个mix层
        if self.use_udd and branch == 'mix':
            import random
            selected_mix_layer = random.choice(self.mix_layers)
        else:
            selected_mix_layer = None
        
        # ============ Encoder Loop ============
        encoder = vision_model.encoder
        faa_idx = 0
        
        for idx, layer in enumerate(encoder.layers):
            layer_out = layer(
                hidden_states, 
                attention_mask=None, 
                causal_attention_mask=None, 
                output_attentions=False
            )
            hidden_states = layer_out[0]
            
            # ✅ 只在随机选中的那一层插入 Mix
            if self.use_udd and branch == 'mix' and idx == selected_mix_layer:
                hidden_states = self.mix_module(hidden_states, labels)
            
            # ============ ✅✅✅ [修改] FAA: 按指定层位插入 ============
            if enable_adapters and self.use_faa:
                if self.faa_layer_indices and idx in self.faa_layer_indices:
                    # 找到当前层在列表中的索引
                    faa_module_idx = self.faa_layer_indices.index(idx)
                    if faa_module_idx < len(self.faa_modules):
                        hidden_states = self.faa_modules[faa_module_idx](hidden_states)
            
            # ============ ✅✅✅ [新增] LGA: 支持在指定 encoder layer 后插入 ============
            # 如果 lga_layer_index 是整数且等于当前层，则在此处插入 LGA
            if enable_adapters and self.lga_module is not None:
                if isinstance(self.lga_layer_index, int) and idx == self.lga_layer_index:
                    text_feats = self.text_prompts_embed.expand(B, -1, -1)
                    hidden_states = self.lga_module(hidden_states, text_feats)
            
            # ============ ✅✅✅ [新增] FSRA: Frequency-Sensitive Residual Adapter ============
            # 插在 encoder layer 输出后（相当于 attention + MLP 完整 block 后）
            if enable_adapters and self.use_fsra:
                if idx in self.fsra_layer_indices:
                    hidden_states = self.fsra_modules[str(idx)](hidden_states)
            
            # ============ [向后兼容] LSA-lite: Local Spatial Artifact Adapter ============
            if enable_adapters and self.use_lsa:
                if idx in self.lsa_layer_indices:
                    hidden_states = self.lsa_modules[str(idx)](hidden_states)
            
            # ============ [向后兼容] ICA: Illumination Consistency ============
            if enable_adapters and self.use_ica:
                if idx in self.ica_layer_indices:
                    hidden_states = self.ica_modules[str(idx)](hidden_states)
        
        # ============ Additive Transformation ============
        if self.use_additive_transform and branch != 'original' and self.training:
            hidden_states = self.additive_transform(hidden_states, labels=labels)
        
        # ============ ✅✅✅ [修改] FatFormer: LGA - 只在 lga_layer_index == 'final' 时在此插入 ============
        if enable_adapters and self.lga_module is not None:
            # 只有当 lga_layer_index == 'final' 时才在 encoder 结束后插入
            # 如果是整数，则已经在 encoder 循环内插入了
            if self.lga_layer_index == 'final':
                text_feats = self.text_prompts_embed.expand(B, -1, -1)
                hidden_states = self.lga_module(hidden_states, text_feats)
        
        # Post layer norm
        hidden_states = vision_model.post_layernorm(hidden_states)
        
        if return_all_tokens:
            return hidden_states
        else:
            return hidden_states[:, 0, :]

    def forward(self, x, labels=None, return_feature=False, return_tokens=False, branch='original'):
        """
        前向传播
        
        Args:
            x: [B, 3, H, W] 输入图像
            labels: [B] 标签（UDD mix分支 和 AT 需要）
            return_feature: 是否只返回CLS特征
            return_tokens: 是否返回完整tokens
            branch: 分支类型 'original'/'shuffle'/'mix'
        
        Returns:
            如果return_tokens=True: [B, N+1, embed_dim]
            如果return_feature=True: [B, embed_dim]
            否则: [B, num_classes]
        """
        if not self.use_udd:
            if return_tokens:
                return self.forward_features_custom(x, branch='original', labels=labels, return_all_tokens=True)
            features = self.forward_features_custom(x, branch='original', labels=labels)
        else:
            if return_tokens:
                return self.forward_features_custom(x, branch=branch, labels=labels, return_all_tokens=True)
            features = self.forward_features_custom(x, branch=branch, labels=labels)
        
        if return_feature:
            return features
        
        return self.fc(features)
    
    def get_fsra_debug_info(self):
        """
        获取 FSRA 模块的调试信息（用于训练监控）
        
        Returns:
            dict: 各层 FSRA 的 alpha 统计信息
        """
        if not self.use_fsra:
            return {}
        
        debug_info = {}
        for layer_idx_str, fsra_module in self.fsra_modules.items():
            debug_info[f'fsra_layer_{layer_idx_str}'] = fsra_module.get_alpha_stats()
        return debug_info
    
    def get_lsa_debug_info(self):
        """
        获取 LSA-lite 模块的调试信息（向后兼容）
        
        Returns:
            dict: 各层 LSA-lite 的 alpha 统计信息
        """
        if not self.use_lsa:
            return {}
        
        debug_info = {}
        for layer_idx_str, lsa_module in self.lsa_modules.items():
            debug_info[f'lsa_layer_{layer_idx_str}'] = lsa_module.get_alpha_stats()
        return debug_info
    
    def get_ica_debug_info(self, x, layer_idx=None):
        """获取 ICA 模块的调试信息（向后兼容）"""
        if not self.use_ica:
            return {}
        
        vision_model = self.model.vision_model
        
        patch_embeds = vision_model.embeddings.patch_embedding(x)
        patch_embeds = patch_embeds.flatten(2).transpose(1, 2)
        B = patch_embeds.shape[0]
        
        class_embeds = vision_model.embeddings.class_embedding.expand(B, 1, -1)
        pos_embed = vision_model.embeddings.position_embedding.weight
        pos_embed_patches = pos_embed[1:, :].unsqueeze(0)
        pos_embed_cls = pos_embed[0:1, :]
        
        embeddings = patch_embeds + pos_embed_patches
        hidden_states = torch.cat([class_embeds + pos_embed_cls, embeddings], dim=1)
        hidden_states = vision_model.pre_layrnorm(hidden_states)
        
        debug_info = {}
        encoder = vision_model.encoder
        faa_idx = 0
        
        for idx, layer_module in enumerate(encoder.layers):
            layer_out = layer_module(
                hidden_states, 
                attention_mask=None, 
                causal_attention_mask=None, 
                output_attentions=False
            )
            hidden_states = layer_out[0]
            
            if self.use_faa:
                if (idx + 1) % self.stage_interval == 0 and faa_idx < len(self.faa_modules):
                    hidden_states = self.faa_modules[faa_idx](hidden_states)
                    faa_idx += 1
            
            if idx in self.ica_layer_indices:
                if layer_idx is None or idx == layer_idx:
                    ica_module = self.ica_modules[str(idx)]
                    debug_info[f'layer_{idx}'] = ica_module.get_debug_info(hidden_states)
                hidden_states = self.ica_modules[str(idx)](hidden_states)
        
        return debug_info
