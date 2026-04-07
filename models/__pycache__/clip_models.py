"""
CLIP-based Model with FatFormer + UDD + ICA
优化点:
1. ✅ 修复Text Prompts初始化问题
2. ✅ 修复Branch Decoupling逻辑
3. ✅ 自动检测特征维度
4. ✅ 统一CLS Token处理
5. ✅ 改进forward逻辑
6. ✅ [本次修复] 修复 CLIPEncoderLayer 缺少 mask 参数的 TypeError
7. ✅ [新增] 支持返回完整tokens用于LGA损失计算
8. ✅ [新增] 集成 ICA (Illumination Consistency Adapter) 模块
"""

import torch
import torch.nn as nn
from transformers import CLIPModel, CLIPProcessor
from .udd_modules import TokenShuffleModule, TokenMixModule
from .fatformer_modules import FAAModule, LGAModule 
from .ica_modules import IlluminationConsistencyAdapter  # ✅ [ICA] 新增导入


class ClipModel(nn.Module):
    def __init__(self, name, opt, num_classes=1):
        super(ClipModel, self).__init__()
        self.opt = opt
        self.use_udd = getattr(opt, 'use_udd', False)
        self.use_ica = getattr(opt, 'use_ica', False)  # ✅ [ICA] 新增开关
        
        print(f"[ClipModel] Loading CLIP model: {name}")
        
        # ============ 1. 加载预训练CLIP ============
        self.model = CLIPModel.from_pretrained(name)
        self.processor = CLIPProcessor.from_pretrained(name)  # ✅ 用于text encoding
        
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
        print(f"[ClipModel] FAA stage interval: {self.stage_interval}")
        
        # FAA模块（插入在Stage边界）
        self.faa_modules = nn.ModuleList([
            FAAModule(self.embed_dim, self.grid_size, self.grid_size) 
            for _ in range(3)  # 3个FAA模块
        ])
        
        # ✅✅✅ [MODIFIED] LGA模块 - 添加 num_context 参数
        self.lga_module = LGAModule(
            self.embed_dim, 
            text_dim=self.text_proj_dim,
            num_context=4  # ✅ 新增：可学习的context embeddings数量
        )
        
        # ✅ 修复：正确初始化Text Prompts
        self._initialize_text_prompts()
        
        # ============ 4. ICA Modules ============ ✅ [ICA] 新增
        if self.use_ica:
            # ICA 插入层索引（默认在浅层 Layer 6，效果最佳）
            # 可配置为多层: [6, 12] 等
            self.ica_layer_indices = getattr(opt, 'ica_layers', [6])
            
            # 验证层索引有效性
            for layer_idx in self.ica_layer_indices:
                assert 0 <= layer_idx < self.num_layers, \
                    f"[ICA] Invalid layer index {layer_idx}, must be in [0, {self.num_layers-1}]"
            
            # 创建 ICA 模块（每个指定层一个）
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
        
        # ============ 5. UDD Modules ============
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
            
            # ✅ 确保mix_layer在有效范围内
            self.mix_layer = min(
                getattr(opt, 'mix_layer', 6), 
                self.num_layers - 1
            )
            print(f"  - Mix layer: {self.mix_layer}")
            print(f"  - Shuffle block size: {opt.shuffle_block_size}")
            print(f"  - Mix ratio: {opt.mix_ratio}")

        # ============ 6. Classifier Head ============
        self.fc = nn.Linear(self.embed_dim, num_classes)
        
        # 初始化分类头
        nn.init.normal_(self.fc.weight, std=0.01)
        nn.init.constant_(self.fc.bias, 0)
        
        # ============ 7. 统计可训练参数 ============
        self._print_trainable_params()
    
    def _print_trainable_params(self):
        """打印可训练参数统计"""
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in self.parameters())
        print(f"[ClipModel] Trainable params: {trainable_params:,} / {total_params:,} "
              f"({100 * trainable_params / total_params:.2f}%)")
        
        # ✅ [ICA] 分模块统计
        faa_params = sum(p.numel() for m in self.faa_modules for p in m.parameters() if p.requires_grad)
        lga_params = sum(p.numel() for p in self.lga_module.parameters() if p.requires_grad)
        print(f"  - FAA params: {faa_params:,}")
        print(f"  - LGA params: {lga_params:,}")
        
        if self.use_ica:
            ica_params = sum(p.numel() for m in self.ica_modules.values() for p in m.parameters() if p.requires_grad)
            print(f"  - ICA params: {ica_params:,}")
    
    def _initialize_text_prompts(self):
        """
        ✅ 修复：正确初始化文本提示embeddings
        使用CLIP的text encoder生成 "Camera" 和 "deepfake" 的特征
        """
        device = next(self.model.parameters()).device
        
        # ✅✅✅ [MODIFIED] 修改文本提示词
        text_prompts = [
            "Camera",
            "deepfake"
        ]
        
        print(f"[ClipModel] Encoding text prompts: {text_prompts}")
        
        # 使用CLIP的text encoder
        inputs = self.processor(
            text=text_prompts,
            return_tensors="pt",
            padding=True
        ).to(device)
        
        with torch.no_grad():
            text_features = self.model.get_text_features(**inputs)  # [2, projection_dim]
        
        # 注册为buffer（不需要梯度）
        self.register_buffer(
            'text_prompts_embed', 
            text_features.unsqueeze(0)  # [1, 2, projection_dim]
        )
        
        print(f"[ClipModel] Text prompts initialized: shape={self.text_prompts_embed.shape}")

    def set_text_features(self, text_features):
        """
        手动设置文本特征（可选，用于自定义prompts）
        
        Args:
            text_features: [1, 2, dim] 或 [2, dim]
        """
        if text_features.dim() == 2:
            text_features = text_features.unsqueeze(0)
        self.text_prompts_embed.data = text_features.data
        print(f"[ClipModel] Text features updated: shape={self.text_prompts_embed.shape}")

    def get_text_features(self, batch_size):
        """
        ✅ [新增] 获取扩展后的文本特征
        
        Args:
            batch_size: batch大小
        
        Returns:
            text_feats: [B, 2, text_dim]
        """
        return self.text_prompts_embed.expand(batch_size, -1, -1)

    def forward_features_custom(self, x, branch='original', labels=None, return_all_tokens=False):
        """
        自定义特征提取（支持三分支 + ICA）
        
        Args:
            x: [B, 3, H, W] 输入图像
            branch: 'original' / 'shuffle' / 'mix'
            labels: [B] 标签（mix分支需要）
            return_all_tokens: ✅ [新增] 是否返回完整tokens（用于LGA损失）
        
        Returns:
            如果return_all_tokens=True: [B, N+1, embed_dim] 完整tokens
            否则: [B, embed_dim] CLS token特征
        """
        vision_model = self.model.vision_model
        
        # ✅ 修复：Branch Decoupling - 只在original分支使用adapters
        enable_adapters = (branch == 'original')
        
        # ============ Patch Embedding ============
        patch_embeds = vision_model.embeddings.patch_embedding(x)
        patch_embeds = patch_embeds.flatten(2).transpose(1, 2)  # [B, N, C]
        B = patch_embeds.shape[0]
        
        # CLS token和position embeddings
        class_embeds = vision_model.embeddings.class_embedding.expand(B, 1, -1)
        pos_embed = vision_model.embeddings.position_embedding.weight
        pos_embed_patches = pos_embed[1:, :].unsqueeze(0)  # [1, N, C]
        pos_embed_cls = pos_embed[0:1, :]  # [1, C]
        
        # ============ UDD: Token Shuffle ============
        if self.use_udd and branch == 'shuffle':
            # Shuffle分支：打乱patch tokens和position embeddings
            patch_embeds_shuffled = self.shuffle_module(patch_embeds, pos_embed_patches)
            hidden_states = torch.cat(
                [class_embeds + pos_embed_cls, patch_embeds_shuffled], 
                dim=1
            )
        else:
            # Original/Mix分支：正常添加position embeddings
            embeddings = patch_embeds + pos_embed_patches
            hidden_states = torch.cat(
                [class_embeds + pos_embed_cls, embeddings], 
                dim=1
            )
        
        hidden_states = vision_model.pre_layrnorm(hidden_states)
        
        # ============ Encoder Loop ============
        encoder = vision_model.encoder
        faa_idx = 0
        
        for idx, layer in enumerate(encoder.layers):
            # Transformer layer
            # ✅✅✅ [FIXED] 显式传入 attention_mask 和 causal_attention_mask 为 None
            layer_out = layer(
                hidden_states, 
                attention_mask=None, 
                causal_attention_mask=None, 
                output_attentions=False
            )
            hidden_states = layer_out[0]
            
            # ============ UDD: Token Mix ============
            if self.use_udd and branch == 'mix' and idx == self.mix_layer:
                hidden_states = self.mix_module(hidden_states, labels)
            
            # ============ FatFormer: FAA ============
            # ✅ 只在original分支使用adapters（branch decoupling）
            if enable_adapters:
                if (idx + 1) % self.stage_interval == 0 and faa_idx < len(self.faa_modules):
                    hidden_states = self.faa_modules[faa_idx](hidden_states)
                    faa_idx += 1
            
            # ============ ICA: Illumination Consistency ============ ✅ [ICA] 新增
            # 在指定层之后应用 ICA（与 FAA 独立）
            if enable_adapters and self.use_ica:
                if idx in self.ica_layer_indices:
                    hidden_states = self.ica_modules[str(idx)](hidden_states)
        
        # ============ FatFormer: LGA ============
        if enable_adapters:
            text_feats = self.text_prompts_embed.expand(B, -1, -1)  # [B, 2, text_dim]
            hidden_states = self.lga_module(hidden_states, text_feats)
        
        # Post layer norm
        hidden_states = vision_model.post_layernorm(hidden_states)
        
        # ✅✅✅ [MODIFIED] 根据参数决定返回内容
        if return_all_tokens:
            return hidden_states  # [B, N+1, embed_dim] 完整tokens
        else:
            return hidden_states[:, 0, :]  # [B, embed_dim] 只返回CLS token

    def forward(self, x, labels=None, return_feature=False, return_tokens=False, branch='original'):
        """
        前向传播
        
        Args:
            x: [B, 3, H, W] 输入图像
            labels: [B] 标签（UDD mix分支需要）
            return_feature: 是否只返回CLS特征（不过分类头）
            return_tokens: ✅ [新增] 是否返回完整tokens [B, N+1, dim]（用于LGA损失）
            branch: 分支类型 'original'/'shuffle'/'mix'
        
        Returns:
            如果return_tokens=True: [B, N+1, embed_dim] 完整tokens
            如果return_feature=True: [B, embed_dim] CLS特征
            否则: [B, num_classes] logits
        """
        # 提取特征
        if not self.use_udd:
            # 非UDD模式：强制使用original分支
            if return_tokens:
                return self.forward_features_custom(x, branch='original', return_all_tokens=True)
            features = self.forward_features_custom(x, branch='original')
        else:
            # UDD模式：根据branch参数提取
            if return_tokens:
                return self.forward_features_custom(x, branch=branch, labels=labels, return_all_tokens=True)
            features = self.forward_features_custom(x, branch=branch, labels=labels)
        
        if return_feature:
            return features
        
        # 通过分类头
        return self.fc(features)
    
    # ✅ [ICA] 新增：获取 ICA 调试信息
    def get_ica_debug_info(self, x, layer_idx=None):
        """
        获取 ICA 模块的调试信息（用于可视化）
        
        Args:
            x: [B, 3, H, W] 输入图像
            layer_idx: 指定层索引，None 则返回所有层
        
        Returns:
            dict: 包含 shading_map, gradients, consistency_map 等
        """
        if not self.use_ica:
            return {}
        
        vision_model = self.model.vision_model
        
        # Patch Embedding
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
            
            # FAA
            if (idx + 1) % self.stage_interval == 0 and faa_idx < len(self.faa_modules):
                hidden_states = self.faa_modules[faa_idx](hidden_states)
                faa_idx += 1
            
            # ICA debug
            if idx in self.ica_layer_indices:
                if layer_idx is None or idx == layer_idx:
                    ica_module = self.ica_modules[str(idx)]
                    debug_info[f'layer_{idx}'] = ica_module.get_debug_info(hidden_states)
                hidden_states = self.ica_modules[str(idx)](hidden_states)
        
        return debug_info
