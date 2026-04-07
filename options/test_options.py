"""
Test Options - 测试配置类
优化点:
1. 添加了TTA（Test-Time Augmentation）支持
2. 完善了评估模式参数
"""

from .base_options import BaseOptions


class TestOptions(BaseOptions):
    def initialize(self, parser):
        parser = BaseOptions.initialize(self, parser)
        
        # ============ 模型加载 ============
        parser.add_argument('--model_path', type=str, required=True,
                            help='预训练模型路径（.pth文件）')
        
        # ============ 测试模式 ============
        parser.add_argument('--no_resize', action='store_true',
                            help='禁用resize（使用原始尺寸）')
        parser.add_argument('--no_crop', action='store_true',
                            help='禁用crop（使用完整图像）')
        parser.add_argument('--eval', action='store_true', 
                            help='使用eval模式（禁用dropout/bn）')
        
        # ✅ 新增：TTA参数
        parser.add_argument('--tta', action='store_true',
                            help='启用Test-Time Augmentation')
        parser.add_argument('--tta_flips', type=int, default=2,
                            help='TTA翻转次数（0=无, 1=水平, 2=水平+垂直）')
        
        # ✅ 新增：输出参数
        parser.add_argument('--save_predictions', action='store_true',
                            help='保存预测结果到CSV')
        parser.add_argument('--output_dir', type=str, default='./results',
                            help='结果保存目录')
        
        self.isTrain = False
        return parser