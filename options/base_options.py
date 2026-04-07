"""
Base Options - 基础配置类
优化点:
1. 添加了学习率调度器参数
2. 完善了UDD参数的默认值
3. 添加了特征维度自动检测支持
"""

import argparse
import os
import torch


class BaseOptions():
    def __init__(self):
        self.initialized = False

    def initialize(self, parser):
        # ============ 模型架构参数 ============
        parser.add_argument('--mode', default='binary', 
                            help='任务模式: binary/multiclass')
        parser.add_argument('--arch', type=str, default='CLIP:ViT-L/14', 
                            help='模型架构，见models/__init__.py中的VALID_NAMES')
        parser.add_argument('--fix_backbone', action='store_true',
                            help='冻结主干网络（FatFormer要求）')
        parser.add_argument('--use_svd', action='store_true',
                            help='使用SVD分解（实验性功能）')

        # ============ 数据增强参数 ============
        parser.add_argument('--rz_interp', default='bilinear',
                            help='Resize插值方法，逗号分隔多个: bilinear,bicubic')
        parser.add_argument('--blur_prob', type=float, default=0.5,
                            help='高斯模糊概率')
        parser.add_argument('--blur_sig', default='0.0,3.0',
                            help='高斯模糊sigma范围: min,max')
        parser.add_argument('--jpg_prob', type=float, default=0.5,
                            help='JPEG压缩概率')
        parser.add_argument('--jpg_method', default='cv2,pil',
                            help='JPEG压缩方法，逗号分隔')
        parser.add_argument('--jpg_qual', default='30,100',
                            help='JPEG质量范围: min,max 或完整列表')
        
        # ============ 数据路径参数 ============
        parser.add_argument('--real_list_path', default=None, 
                            help='真实图像列表路径（data_mode=ours时使用）')
        parser.add_argument('--fake_list_path', default=None, 
                            help='伪造图像列表路径（data_mode=ours时使用）')
        parser.add_argument('--wang2020_data_path', default=None, 
                            help='Wang2020数据集路径（data_mode=wang2020时使用）')
        parser.add_argument('--data_mode', default='ours', 
                            choices=['wang2020', 'ours'],
                            help='数据集模式')
        parser.add_argument('--data_label', default='train', 
                            help='数据集标签: train/val/test')
        
        # ============ 训练基础参数 ============
        parser.add_argument('--weight_decay', type=float, default=0.0, 
                            help='L2正则化权重衰减')
        parser.add_argument('--class_bal', action='store_true',
                            help='类别平衡采样')
        parser.add_argument('--batch_size', type=int, default=32,  # 降低默认batch size
                            help='批次大小（建议16-64，根据GPU内存调整）')
        parser.add_argument('--loadSize', type=int, default=256, 
                            help='加载图像尺寸')
        parser.add_argument('--cropSize', type=int, default=224, 
                            help='裁剪尺寸（必须匹配CLIP输入）')
        
        # ============ 系统参数 ============
        parser.add_argument('--gpu_ids', type=str, default='0', 
                            help='GPU ID，逗号分隔: 0 或 0,1,2')
        parser.add_argument('--name', type=str, default='experiment_name', 
                            help='实验名称（用于保存）')
        parser.add_argument('--num_threads', default=8, type=int,  # 增加默认线程数
                            help='数据加载线程数')
        parser.add_argument('--checkpoints_dir', type=str, default='./checkpoints', 
                            help='模型保存目录')
        parser.add_argument('--serial_batches', action='store_true', 
                            help='顺序采样（调试时使用）')
        
        # ============ 数据预处理参数 ============
        parser.add_argument('--resize_or_crop', type=str, default='scale_and_crop', 
                            help='预处理方式: resize_and_crop/crop/scale_width/none')
        parser.add_argument('--no_flip', action='store_true', 
                            help='禁用水平翻转增强')
        
        # ============ 初始化参数 ============
        parser.add_argument('--init_type', type=str, default='normal', 
                            choices=['normal', 'xavier', 'kaiming', 'orthogonal'],
                            help='网络权重初始化方法')
        parser.add_argument('--init_gain', type=float, default=0.02, 
                            help='初始化增益（normal/xavier/orthogonal）')
        parser.add_argument('--suffix', default='', type=str, 
                            help='实验名称后缀')
        
        # ============ UDD (Unbiased Deepfake Detection) 参数 ============
        parser.add_argument('--use_udd', action='store_true',
                            help='✅ 启用UDD (Token Shuffle & Mix) 数据增强')
        
        # Token Shuffle 模块参数
        parser.add_argument('--shuffle_block_size', type=int, default=2,
                            help='块级打乱的块大小 (s×s blocks)，推荐2-4')
        parser.add_argument('--shuffle_min_area', type=float, default=0.3,
                            help='位置编码裁剪的最小面积比例，范围[0.3, 1.0]')
        
        # Token Mix 模块参数
        parser.add_argument('--mix_ratio', type=float, default=0.3,
                            help='Token混合比例 (γ)，范围[0.1, 0.5]')
        parser.add_argument('--mix_layer', type=int, default=12,
                            help='Mix模块插入的层索引（通常在中间层）')
        
        # UDD 损失函数参数
        parser.add_argument('--lambda_con', type=float, default=0.1,
                            help='对比损失权重，范围[0.05, 0.2]')
        parser.add_argument('--lambda_align', type=float, default=0.5,
                            help='对齐损失权重，范围[0.3, 0.7]')
        parser.add_argument('--udd_temperature', type=float, default=0.1,
                            help='对比学习温度参数，范围[0.05, 0.1]')
        parser.add_argument('--udd_proj_dim', type=int, default=256,
                            help='投影头输出维度，推荐128/256/512')
        
        # ✅ 新增：学习率调度器参数
        parser.add_argument('--lr_policy', type=str, default='cosine',
                            choices=['linear', 'step', 'plateau', 'cosine', 'none'],
                            help='学习率调度策略')
        parser.add_argument('--lr_decay_iters', type=int, default=50,
                            help='学习率衰减间隔（step策略）')
        
        self.initialized = True
        return parser

    def gather_options(self):
        if not self.initialized:
            parser = argparse.ArgumentParser(
                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
            parser = self.initialize(parser)

        opt, _ = parser.parse_known_args()
        self.parser = parser

        return parser.parse_args()

    def print_options(self, opt):
        message = ''
        message += '----------------- Options ---------------\n'
        for k, v in sorted(vars(opt).items()):
            comment = ''
            default = self.parser.get_default(k)
            if v != default:
                comment = '\t[default: %s]' % str(default)
            message += '{:>25}: {:<30}{}\n'.format(str(k), str(v), comment)
        message += '----------------- End -------------------'
        print(message)

        # 保存配置到磁盘
        expr_dir = os.path.join(opt.checkpoints_dir, opt.name)
        os.makedirs(expr_dir, exist_ok=True)
        file_name = os.path.join(expr_dir, 'opt.txt')
        with open(file_name, 'wt') as opt_file:
            opt_file.write(message)
            opt_file.write('\n')

    def parse(self, print_options=True):
        opt = self.gather_options()
        opt.isTrain = self.isTrain  # 在子类中设置

        # 处理后缀
        if opt.suffix:
            suffix = ('_' + opt.suffix.format(**vars(opt))) if opt.suffix != '' else ''
            opt.name = opt.name + suffix

        if print_options:
            self.print_options(opt)

        # 设置GPU
        str_ids = opt.gpu_ids.split(',')
        opt.gpu_ids = []
        for str_id in str_ids:
            id = int(str_id)
            if id >= 0:
                opt.gpu_ids.append(id)
        if len(opt.gpu_ids) > 0:
            torch.cuda.set_device(opt.gpu_ids[0])

        # 解析增强参数
        opt.rz_interp = opt.rz_interp.split(',')
        opt.blur_sig = [float(s) for s in opt.blur_sig.split(',')]
        opt.jpg_method = opt.jpg_method.split(',')
        opt.jpg_qual = [int(s) for s in opt.jpg_qual.split(',')]
        if len(opt.jpg_qual) == 2:
            opt.jpg_qual = list(range(opt.jpg_qual[0], opt.jpg_qual[1] + 1))
        elif len(opt.jpg_qual) > 2:
            raise ValueError("--jpg_qual should have at most 2 values.")

        self.opt = opt
        return self.opt