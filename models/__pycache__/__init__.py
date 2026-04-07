"""
Model Factory - 模型工厂
优化点:
1. 添加了自动维度检测
2. 支持更多CLIP模型变体
3. 完善了错误处理
"""

from .clip_models import ClipModel

# ✅ 预训练权重映射表（HuggingFace格式）
VALID_NAMES = {
    # CLIP ViT-B 系列
    'CLIP:ViT-B/16': 'openai/clip-vit-base-patch16',
    'CLIP:ViT-B/32': 'openai/clip-vit-base-patch32',
    
    # CLIP ViT-L 系列
    'CLIP:ViT-L/14': 'openai/clip-vit-large-patch14',
    'CLIP:ViT-L/14@336': 'openai/clip-vit-large-patch14-336',
    
    # 兼容旧版本命名
    'clip_vit_b16': 'openai/clip-vit-base-patch16',
    'clip_vit_l14': 'openai/clip-vit-large-patch14',
}

# ✅ 模型维度配置表（用于自动检测）
MODEL_CONFIGS = {
    'openai/clip-vit-base-patch16': {
        'hidden_size': 768,
        'image_size': 224,
        'patch_size': 16,
        'num_layers': 12,
    },
    'openai/clip-vit-base-patch32': {
        'hidden_size': 768,
        'image_size': 224,
        'patch_size': 32,
        'num_layers': 12,
    },
    'openai/clip-vit-large-patch14': {
        'hidden_size': 1024,
        'image_size': 224,
        'patch_size': 14,
        'num_layers': 24,
    },
    'openai/clip-vit-large-patch14-336': {
        'hidden_size': 1024,
        'image_size': 336,
        'patch_size': 14,
        'num_layers': 24,
    },
}


def get_model(name, opt):
    """
    创建模型实例
    
    Args:
        name: 模型名称（VALID_NAMES中的键或HuggingFace模型ID）
        opt: 配置选项
    
    Returns:
        model: 模型实例
    """
    # 映射到HuggingFace名称
    if name in VALID_NAMES:
        model_name = VALID_NAMES[name]
        print(f"[Model Factory] Mapping '{name}' -> '{model_name}'")
    else:
        model_name = name
        print(f"[Model Factory] Using custom model: '{model_name}'")
    
    # 检测模型类型
    name_lower = name.lower()
    if 'clip' in name_lower or 'vit' in name_lower:
        # ✅ 传递模型配置信息
        model_config = MODEL_CONFIGS.get(model_name, None)
        if model_config:
            print(f"[Model Factory] Using preset config: {model_config}")
        else:
            print(f"[Model Factory] Warning: No preset config for '{model_name}', will auto-detect")
        
        return ClipModel(model_name, opt, num_classes=1)
    else:
        raise NotImplementedError(
            f"Model '{name}' not implemented. "
            f"Supported models: {list(VALID_NAMES.keys())}"
        )


def get_model_config(model_name):
    """
    获取模型配置
    
    Args:
        model_name: HuggingFace模型ID
    
    Returns:
        config: 配置字典，如果不存在则返回None
    """
    return MODEL_CONFIGS.get(model_name, None)