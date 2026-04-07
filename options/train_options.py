"""
Train Options [集成 Within-Domain Augmentation + FSRA 参数]
修复点:
1. ✅ 默认关闭 use_lga_loss
2. ✅ 保持其他UDD论文推荐参数
3. ✅ [新增] Additive Transformation 相关参数
4. ✅ [新增] 训练类别过滤参数
5. ✅✅✅ [新增] AT Fusion 相关参数
6. ✅✅✅ [新增] Centrifugal Transformation 参数（论文 3.3.1）
7. ✅✅✅ [新增] Additive 细粒度控制参数
8. ✅✅✅ [新增] 额外 wang2020 格式数据路径参数
9. ✅✅✅ [新增] FAA 和 LGA 消融开关
10. ✅✅✅ [新增] FSRA (Frequency-Sensitive Residual Adapter) 参数
"""

from .base_options import BaseOptions


class TrainOptions(BaseOptions):
    def initialize(self, parser):
        parser = BaseOptions.initialize(self, parser)
        
        # ============ 早停参数 ============
        parser.add_argument('--earlystop_epoch', type=int, default=15,
                            help='早停的耐心值（连续多少epoch无提升）')
        
        # ============ 数据增强 ============
        parser.add_argument('--data_aug', action='store_true', 
                            help='启用额外数据增强（光度、模糊、JPEG）')
        
        # ============ 优化器参数 ============
        parser.add_argument('--optim', type=str, default='adamw',
                            choices=['sgd', 'adam', 'adamw'],
                            help='优化器类型')
        parser.add_argument('--new_optim', action='store_true', 
                            help='从头初始化优化器（不加载状态）')
        
        parser.add_argument('--lr', type=float, default=5e-4,
                            help='初始学习率（UDD论文推荐: 5e-4）')
        
        parser.add_argument('--beta1', type=float, default=0.9, 
                            help='Adam的beta1参数')
        parser.add_argument('--beta2', type=float, default=0.999,
                            help='Adam的beta2参数')
        
        parser.add_argument('--eps', type=float, default=1e-3,
                            help='Adam/AdamW的epsilon参数（UDD论文推荐1e-3）')
        
        # ============ Warmup参数 ============
        parser.add_argument('--warmup_epochs', type=int, default=3,
                            help='学习率预热的epoch数')
        parser.add_argument('--min_lr', type=float, default=1e-7,
                            help='学习率下界（用于cosine调度）')
        
        # ============ 梯度裁剪 ============
        parser.add_argument('--grad_clip', type=float, default=1.0,
                            help='梯度裁剪阈值（0表示不裁剪）')
        
        # ============ 训练周期参数 ============
        parser.add_argument('--niter', type=int, default=100,
                            help='总训练epoch数（UDD论文推荐: 100）')
        parser.add_argument('--niter_decay', type=int, default=0,
                            help='衰减阶段的epoch数（线性策略）')
        parser.add_argument('--epoch_count', type=int, default=1, 
                            help='起始epoch编号')
        parser.add_argument('--last_epoch', type=int, default=-1, 
                            help='调度器的起始epoch（-1表示从头开始）')
        
        # ============ 数据集划分 ============
        parser.add_argument('--train_split', type=str, default='train', 
                            help='训练集划分名称')
        parser.add_argument('--val_split', type=str, default='val', 
                            help='验证集划分名称')
        
        # ============ 训练类别过滤 ============
        parser.add_argument('--train_classes', type=str, nargs='+', default=None,
                            help='指定训练使用的类别（如 car cat chair horse）。'
                                 '不指定则使用所有类别。')
        
        # ============ ✅✅✅ [新增] 额外 wang2020 格式数据路径 ============
        parser.add_argument('--extra_wang2020_paths', type=str, nargs='+', default=None,
                            help='额外的 wang2020 格式数据路径列表（如 /genimage/genimage1 /genimage/gen1）。'
                                 '每个路径下应包含 train/ 和 val/ 子目录，结构与主数据集相同。')
        
        # ============ 日志和保存频率 ============
        parser.add_argument('--loss_freq', type=int, default=100,
                            help='TensorBoard日志记录频率（每N步）')
        parser.add_argument('--save_epoch_freq', type=int, default=10,
                            help='模型保存频率（每N个epoch）')
        parser.add_argument('--val_freq', type=int, default=1,
                            help='验证频率（每N个epoch）')

        # ============ ✅ 新增：禁用保存权重 ============
        parser.add_argument('--no_save', action='store_true',
                            help='不保存任何模型权重（包含 step/epoch/best 的 checkpoint）。仅记录日志与TensorBoard。')
        
        # ============ ✅✅✅ [新增] FatFormer 模块消融开关 ============
        parser.add_argument('--use_faa', action='store_true',
                            help='启用 FAA (Forgery-aware Adapter) 模块')
        parser.add_argument('--faa_layers', type=int, nargs='+', default=None,
                            help='FAA 模块插入的层索引列表（暂用于消融实验，当前版本FAA按固定间隔插入）')
        parser.add_argument('--use_lga', action='store_true',
                            help='启用 LGA (Language-guided Alignment) 模块')
        parser.add_argument('--lga_layers', type=int, nargs='+', default=None,
                            help='LGA 模块插入的层索引列表（暂用于消融实验，当前版本LGA在encoder最后插入）')
        
        # ✅✅✅ [新增] LGA 单层插入位置（支持整数或 'final'）
        parser.add_argument('--lga_layer', type=str, default='final',
                            help='LGA 插入位置：整数层号(0-23) 或 "final"(encoder结束后，默认)')
        
        # ============ LGA 损失开关 ============
        parser.add_argument('--use_lga_loss', action='store_true',
                            help='[实验性] 使用LGA增强对比损失（需要 --use_lga 启用）')
        
        parser.add_argument('--use_amp', action='store_true',
                            help='启用自动混合精度训练（节省显存）')
        
        # ============ ✅✅✅ [新增] FSRA 参数（替代 LSA-lite / ICA） ============
        # 用法: --use_fsra --fsra_layers 3 5
        # 注意: --use_fsra 优先级最高，启用时自动禁用 LSA-lite 和 ICA
        parser.add_argument('--use_fsra', action='store_true',
                            help='启用 FSRA (Frequency-Sensitive Residual Adapter)，替代 LSA-lite / ICA')
        parser.add_argument('--fsra_layers', type=int, nargs='+', default=[3, 5],
                            help='FSRA 插入的层索引列表（推荐浅层 3-6）')
        parser.add_argument('--fsra_relation_dim', type=int, default=None,
                            help='FSRA 关系建模瓶颈维度（默认 None → dim//4=256）')
        parser.add_argument('--fsra_se_reduction', type=int, default=4,
                            help='FSRA SE 通道门控压缩比')
        parser.add_argument('--fsra_alpha_init', type=float, default=1e-4,
                            help='FSRA 残差缩放因子 alpha 初始值（推荐 1e-4 ~ 1e-3）')
        parser.add_argument('--fsra_alpha_mode', type=str, default='channel',
                            choices=['scalar', 'channel'],
                            help='FSRA alpha 模式: scalar(单标量) / channel(逐通道)')
        parser.add_argument('--fsra_dropout', type=float, default=0.1,
                            help='FSRA Dropout 概率')
        parser.add_argument('--fsra_local_window', type=int, default=3,
                            help='FSRA 局部邻域窗口大小（奇数，默认 3 → 3×3 邻域）')
        
        # ============ [向后兼容] ICA 参数 ============
        parser.add_argument('--use_ica', action='store_true',
                            help='启用 Illumination Consistency Adapter（已不推荐，建议使用 FSRA）')
        parser.add_argument('--ica_layers', type=int, nargs='+', default=[6],
                            help='ICA 插入的层索引列表')
        parser.add_argument('--ica_num_groups', type=int, default=32,
                            help='ICA GroupNorm 的分组数')
        parser.add_argument('--ica_dropout', type=float, default=0.1,
                            help='ICA Dropout 概率')
        parser.add_argument('--ica_use_low_freq', action='store_true', default=True,
                            help='ICA 是否使用低频平滑')
        parser.add_argument('--ica_low_freq_kernel', type=int, default=3,
                            help='ICA 低频平滑的 kernel size')
        
        # ============ [向后兼容] LSA-lite 参数 ============
        parser.add_argument('--use_lsa', action='store_true',
                            help='启用 LSA-lite（已不推荐，建议使用 FSRA）')
        parser.add_argument('--lsa_layers', type=int, nargs='+', default=[3, 5],
                            help='LSA-lite 插入的层索引列表')
        parser.add_argument('--lsa_hp_channels', type=int, default=3,
                            help='LSA-lite 高通滤波器通道数')
        parser.add_argument('--lsa_hp_mode', type=str, default='learnable',
                            choices=['learnable', 'fixed'],
                            help='LSA-lite 高通核模式')
        parser.add_argument('--lsa_se_reduction', type=int, default=4,
                            help='LSA-lite SE 通道门控压缩比')
        parser.add_argument('--lsa_alpha_init', type=float, default=1e-2,
                            help='LSA-lite 残差缩放因子 alpha 初始值')
        parser.add_argument('--lsa_alpha_mode', type=str, default='channel',
                            choices=['scalar', 'channel'],
                            help='LSA-lite alpha 模式')
        parser.add_argument('--lsa_dropout', type=float, default=0.1,
                            help='LSA-lite Dropout 概率')
        
        # ============ UDD Mix Module 参数 ============
        parser.add_argument('--mix_layers', type=int, nargs='+', default=None,
                            help='UDD Mix Module 插入的层列表')
        
        # ============ Within-Domain Augmentation 总开关 ============
        parser.add_argument('--use_additive_transform', action='store_true',
                            help='启用 Within-Domain Augmentation (包含 Centrifugal + Additive)')
        
        # ============ ✅✅✅ [新增] Centrifugal Transformation 参数 (论文 Eq. 2-3) ============
        parser.add_argument('--use_centrifugal', action='store_true', default=True,
                            help='启用 Centrifugal Transformation（离心变换，创造困难样本）')
        parser.add_argument('--centrifugal_beta', type=float, default=0.3,
                            help='Centrifugal β 最大值，实际 β ∈ [0, centrifugal_beta]（推荐 0.2-0.5，默认0.3）')
        parser.add_argument('--centrifugal_mode', type=str, default='direct',
                            choices=['direct', 'indirect', 'both'],
                            help='Centrifugal 模式: '
                                 'direct(远离域中心，Eq.2) / '
                                 'indirect(靠近困难样本，Eq.3) / '
                                 'both(随机选择)')
        parser.add_argument('--centrifugal_weight', type=float, default=1.0,
                            help='Centrifugal 变换权重（与 Additive 加权平均时使用）')
        
        # ============ ✅✅✅ [新增] Additive Transformation 参数 (论文 Eq. 5) ============
        parser.add_argument('--use_additive_noise', action='store_true', default=True,
                            help='启用 Additive Transformation（GMM 噪声增强）')
        parser.add_argument('--gmm_components', type=int, default=3,
                            help='GMM 高斯分量数 G（推荐 2-5，默认3）')
        parser.add_argument('--noise_beta', type=float, default=0.1,
                            help='Additive 噪声 β 最大值，实际 β ∈ [0, noise_beta]（推荐 0.05-0.15，默认0.1）')
        parser.add_argument('--learnable_gmm', action='store_true',
                            help='使用可学习的 GMM 参数（实验性，默认关闭）')
        parser.add_argument('--additive_weight', type=float, default=1.0,
                            help='Additive 变换权重（与 Centrifugal 加权平均时使用）')
        
        # ============ ✅✅✅ AT Fusion 参数 ============
        parser.add_argument('--at_use_fusion', action='store_true', default=True,
                            help='AT 是否使用 Fusion Layer（推荐开启）')
        parser.add_argument('--at_fusion_type', type=str, default='gated',
                            choices=['linear', 'gated', 'residual'],
                            help='Fusion 类型：linear(完整融合) / gated(门控，推荐) / residual(简单残差)')
        
        self.isTrain = True
        return parser
