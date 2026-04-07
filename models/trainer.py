"""
Trainer - 训练器类
优化点:
1. ✅ 修复特征维度自动检测
2. ✅ 完善学习率调度器
3. ✅ 改进梯度裁剪策略
4. ✅ 添加混合精度训练支持
5. ✅ 修复验证时的分支选择问题
6. ✅ [新增] 使用LGA的增强对比损失（论文公式9-10）
7. ✅ [新增] 支持eps参数（UDD论文Table 5推荐1e-3）
8. ✅✅✅ [消融实验] 添加 LGA 损失开关检查
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from models.base_model import BaseModel
from models import get_model
from models.udd_modules import UDDLossModule


class Trainer(BaseModel):
    def __init__(self, opt):
        super(Trainer, self).__init__(opt)
        self.opt = opt
        self.use_udd = getattr(opt, 'use_udd', False)
        
        # ✅✅✅ [修改] 从 opt.use_lga 读取 LGA 损失开关
        self.use_lga_loss = getattr(opt, 'use_lga', False)
        
        # ============ 初始化模型 ============
        print("[Trainer] Initializing model...")
        self.model = get_model(opt.arch, opt)
        self.model.to(self.device)
        
        # ✅ 自动检测特征维度
        self.feature_dim = self.model.embed_dim
        self.text_proj_dim = self.model.text_proj_dim
        print(f"[Trainer] Detected feature dimension: {self.feature_dim}")
        print(f"[Trainer] Detected text projection dimension: {self.text_proj_dim}")
        
        # ============ 损失函数 ============
        self.loss_fn = nn.BCEWithLogitsLoss()
        
        # ============ UDD损失模块 ============
        if self.use_udd:
            print("[Trainer] Initializing UDD loss module...")
            self.udd_loss_module = UDDLossModule(
                temperature=getattr(opt, 'udd_temperature', 0.1),
                proj_dim=getattr(opt, 'udd_proj_dim', 256),
                feature_dim=self.feature_dim  # ✅ 使用自动检测的维度
            )
            self.udd_loss_module.to(self.device)
            
            # 损失权重
            self.lambda_con = getattr(opt, 'lambda_con', 0.1)
            self.lambda_align = getattr(opt, 'lambda_align', 0.5)
            
            print(f"[Trainer] UDD Loss weights: lambda_con={self.lambda_con}, "
                  f"lambda_align={self.lambda_align}")
        
        # ✅✅✅ [修改] LGA损失设置
        if self.use_lga_loss:
            print("[Trainer] Using LGA Augmented Contrastive Loss (Paper Eq. 9-10)")
        else:
            print("[Trainer] LGA loss DISABLED, using standard BCE loss")
        
        # ============ 设置优化器 ============
        self._setup_optimizer()
        
        # ============ 混合精度训练 ============
        self.use_amp = getattr(opt, 'use_amp', False)
        if self.use_amp:
            self.scaler = torch.cuda.amp.GradScaler()
            print("[Trainer] Mixed precision training enabled")
        
        # ============ 学习率属性 ============
        self.lr = self.opt.lr
    
    def _setup_optimizer(self):
        """设置优化器和学习率调度器"""
        # 收集需要训练的参数
        params_to_train = []
        
        # 模型参数
        params_to_train += [p for p in self.model.parameters() if p.requires_grad]
        
        # UDD投影头参数
        if self.use_udd:
            params_to_train += list(self.udd_loss_module.parameters())
        
        # 打印参数统计
        total_params = sum(p.numel() for p in params_to_train)
        print(f"[Trainer] Total trainable parameters: {total_params:,}")
        
        # 选择优化器
        optim_type = getattr(self.opt, 'optim', 'adamw').lower()
        
        # ✅✅✅ [修正] 从opt中获取eps参数（UDD论文Table 5推荐1e-3）
        eps = getattr(self.opt, 'eps', 1e-3)
        
        if optim_type == 'adamw':
            self.optimizer = torch.optim.AdamW(
                params_to_train,
                lr=self.opt.lr,
                betas=(self.opt.beta1, getattr(self.opt, 'beta2', 0.999)),
                weight_decay=self.opt.weight_decay,
                eps=eps  # ✅✅✅ 使用opt中的eps参数
            )
        elif optim_type == 'adam':
            self.optimizer = torch.optim.Adam(
                params_to_train,
                lr=self.opt.lr,
                betas=(self.opt.beta1, getattr(self.opt, 'beta2', 0.999)),
                weight_decay=self.opt.weight_decay,
                eps=eps  # ✅✅✅ 添加eps参数
            )
        elif optim_type == 'sgd':
            self.optimizer = torch.optim.SGD(
                params_to_train,
                lr=self.opt.lr,
                momentum=0.9,
                weight_decay=self.opt.weight_decay
            )
        else:
            raise ValueError(f"Unknown optimizer: {optim_type}")
        
        # ✅✅✅ [修正] 打印优化器信息（包含eps）
        print(f"[Trainer] Optimizer: {optim_type.upper()}, LR: {self.opt.lr}, eps: {eps}")
        
        # ============ 学习率调度器 ============
        self._setup_scheduler()
    
    def _setup_scheduler(self):
        """设置学习率调度器"""
        lr_policy = getattr(self.opt, 'lr_policy', 'cosine')
        
        if lr_policy == 'cosine':
            # Cosine Annealing with (optional) Warmup
            # 注意：当 niter 很小（例如消融实验 niter=3）时，必须避免 T_max<=0 导致的除零错误
            total_epochs = int(getattr(self.opt, 'niter', 0) or 0)
            warmup_epochs = int(getattr(self.opt, 'warmup_epochs', 5) or 0)
            min_lr = getattr(self.opt, 'min_lr', 1e-7)

            # niter<=1 时不使用 scheduler（否则 CosineAnnealingLR 的 closed-form 可能出现异常）
            if total_epochs <= 1:
                self.scheduler = None
                print("[Trainer] Scheduler: disabled (niter<=1)")
                return

            # warmup 不能超过总 epoch；否则会导致主调度器 T_max<=0
            if warmup_epochs >= total_epochs:
                warmup_epochs = 0

            main_tmax = max(1, total_epochs - warmup_epochs)

            # 主调度器
            main_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=main_tmax,
                eta_min=min_lr
            )

            # Warmup调度器
            if warmup_epochs > 0:
                warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
                    self.optimizer,
                    start_factor=0.1,
                    total_iters=warmup_epochs
                )

                self.scheduler = torch.optim.lr_scheduler.SequentialLR(
                    self.optimizer,
                    schedulers=[warmup_scheduler, main_scheduler],
                    milestones=[warmup_epochs]
                )
            else:
                self.scheduler = main_scheduler

            print(f"[Trainer] Scheduler: Cosine (T_max={main_tmax}) with {warmup_epochs} warmup epochs")
        
        elif lr_policy == 'step':
            decay_iters = getattr(self.opt, 'lr_decay_iters', 50)
            self.scheduler = torch.optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=decay_iters,
                gamma=0.1
            )
            print(f"[Trainer] Scheduler: Step (decay every {decay_iters} epochs)")
        
        elif lr_policy == 'plateau':
            self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode='max',
                factor=0.5,
                patience=5,
                verbose=True
            )
            print("[Trainer] Scheduler: ReduceLROnPlateau")
        
        elif lr_policy == 'none':
            self.scheduler = None
            print("[Trainer] No learning rate scheduler")
        
        else:
            raise ValueError(f"Unknown lr_policy: {lr_policy}")
    
    def set_input(self, input_data):
        """设置输入数据"""
        self.input = input_data['image'].to(self.device)
        self.label = input_data['label'].float().to(self.device)
    
    def forward(self):
        """标准前向传播（非UDD模式或推理时使用）"""
        self.output = self.model(self.input)
    
    def forward_udd(self):
        """
        UDD三分支前向传播
        
        Returns:
            features: (feat_orig, feat_shuf, feat_mix)
            logits: (logits_orig, logits_shuf, logits_mix)
            tokens_orig: [B, N+1, dim] 完整tokens（用于LGA损失）
        """
        # ✅✅✅ [MODIFIED] 分支1: 原始流 - 获取完整tokens用于LGA损失
        tokens_orig = self.model(
            self.input,
            labels=self.label,
            return_tokens=True,  # ✅ 返回完整tokens
            branch='original'
        )  # [B, N+1, dim]
        
        feat_orig = tokens_orig[:, 0, :]  # [B, dim] CLS token
        logits_orig = self.model.fc(feat_orig)
        
        # 分支2: 混洗流
        feat_shuf = self.model(
            self.input, 
            labels=self.label,
            return_feature=True, 
            branch='shuffle'
        )
        logits_shuf = self.model.fc(feat_shuf)
        
        # 分支3: 混合流
        feat_mix = self.model(
            self.input, 
            labels=self.label,
            return_feature=True, 
            branch='mix'
        )
        logits_mix = self.model.fc(feat_mix)
        
        features = (feat_orig, feat_shuf, feat_mix)
        logits = (logits_orig, logits_shuf, logits_mix)
        
        return features, logits, tokens_orig
    
    def compute_loss_standard(self):
        """计算标准损失（非UDD模式）"""
        # ✅✅✅ [修改] 只有启用 LGA 时才使用 LGA 损失
        if self.use_lga_loss and hasattr(self.model, 'lga_module') and self.model.lga_module is not None:
            # 获取完整tokens
            tokens = self.model(self.input, return_tokens=True, branch='original')
            text_feats = self.model.get_text_features(tokens.shape[0])
            
            # 使用LGA的增强对比损失
            loss_lga, logits_aug = self.model.lga_module.compute_augmented_contrastive_loss(
                tokens,
                text_feats,
                self.label.long()
            )
            
            # 同时计算分类头损失
            cls_features = tokens[:, 0, :]
            logits = self.model.fc(cls_features)
            loss_ce = self.loss_fn(logits.squeeze(1), self.label)
            
            self.loss = loss_lga + 0.5 * loss_ce
            self.output = logits
            
            self.loss_dict = {
                'loss_lga': loss_lga.item(),
                'loss_ce': loss_ce.item(),
                'loss_total': self.loss.item()
            }
        else:
            # ✅ 原始BCE损失
            self.forward()  # ✅ 确保调用 forward
            self.loss = self.loss_fn(self.output.squeeze(1), self.label)
            self.loss_dict = {'loss_total': self.loss.item()}
        
        return self.loss
    
    def compute_loss_udd(self, features, logits, tokens_orig):
        """
        计算UDD损失
        
        Args:
            features: (feat_orig, feat_shuf, feat_mix)
            logits: (logits_orig, logits_shuf, logits_mix)
            tokens_orig: [B, N+1, dim] 完整tokens（用于LGA损失）
        
        Returns:
            total_loss: 总损失
            loss_dict: 各项损失的字典
        """
        feat_orig, feat_shuf, feat_mix = features
        logits_orig, logits_shuf, logits_mix = logits
        
        # ✅✅✅ [修改] 1. 主分类损失 - 条件使用LGA增强对比损失
        if self.use_lga_loss and hasattr(self.model, 'lga_module') and self.model.lga_module is not None:
            text_feats = self.model.get_text_features(tokens_orig.shape[0])
            loss_lga, logits_aug = self.model.lga_module.compute_augmented_contrastive_loss(
                tokens_orig,  # [B, N+1, dim]
                text_feats,   # [B, 2, text_dim]
                self.label.long()
            )
            # 辅助分类头损失
            loss_ce_aux = self.loss_fn(logits_orig.squeeze(1), self.label)
            loss_ce = loss_lga + 0.5 * loss_ce_aux
        else:
            # 原始BCE损失
            loss_ce = self.loss_fn(logits_orig.squeeze(1), self.label)
        
        # 2. UDD损失（对比损失 + 对齐损失）
        loss_con, loss_align = self.udd_loss_module(
            feat_orig, feat_shuf, feat_mix,
            logits_orig, logits_shuf, logits_mix
        )
        
        # 3. 总损失
        total_loss = loss_ce + self.lambda_con * loss_con + self.lambda_align * loss_align
        
        # 记录各项损失
        loss_dict = {
            'loss_ce': loss_ce.item(),
            'loss_con': loss_con.item(),
            'loss_align': loss_align.item(),
            'loss_total': total_loss.item()
        }
        
        # ✅ 如果使用LGA损失，额外记录
        if self.use_lga_loss and hasattr(self.model, 'lga_module') and self.model.lga_module is not None:
            loss_dict['loss_lga'] = loss_lga.item()
        
        return total_loss, loss_dict
    
    def optimize_parameters(self):
        """优化参数（训练一步）"""
        self.model.train()
        self.optimizer.zero_grad()
        
        # ✅ 混合精度训练
        if self.use_amp:
            with torch.cuda.amp.autocast():
                if not self.use_udd:
                    # 标准训练模式
                    self.forward()
                    self.loss = self.compute_loss_standard()
                else:
                    # UDD三分支训练模式
                    features, logits, tokens_orig = self.forward_udd()
                    self.loss, self.loss_dict = self.compute_loss_udd(features, logits, tokens_orig)
                    self.output = logits[0]  # 保存原始分支的logits
            
            # 反向传播（带混合精度）
            self.scaler.scale(self.loss).backward()
            
            # 梯度裁剪
            if getattr(self.opt, 'grad_clip', 0) > 0:
                self.scaler.unscale_(self.optimizer)
                params_to_clip = list(self.model.parameters())
                if self.use_udd:
                    params_to_clip += list(self.udd_loss_module.parameters())
                torch.nn.utils.clip_grad_norm_(params_to_clip, max_norm=self.opt.grad_clip)
            
            # 优化器步进
            self.scaler.step(self.optimizer)
            self.scaler.update()
        
        else:
            # 标准精度训练
            if not self.use_udd:
                # 标准训练模式
                if self.use_lga_loss:
                    # ✅ 使用LGA损失时，compute_loss_standard会处理forward
                    self.loss = self.compute_loss_standard()
                else:
                    self.forward()
                    self.loss = self.compute_loss_standard()
            else:
                # UDD三分支训练模式
                features, logits, tokens_orig = self.forward_udd()
                self.loss, self.loss_dict = self.compute_loss_udd(features, logits, tokens_orig)
                self.output = logits[0]  # 保存原始分支的logits
            
            # 反向传播
            self.loss.backward()
            
            # 梯度裁剪
            if getattr(self.opt, 'grad_clip', 0) > 0:
                params_to_clip = list(self.model.parameters())
                if self.use_udd:
                    params_to_clip += list(self.udd_loss_module.parameters())
                torch.nn.utils.clip_grad_norm_(params_to_clip, max_norm=self.opt.grad_clip)
            
            # 优化器步进
            self.optimizer.step()
        
        # ✅ 学习率调度（每步更新）
        # 注意：ReduceLROnPlateau需要在validation后手动调用
        if self.scheduler is not None and not isinstance(
            self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau
        ):
            # 获取当前学习率（用于日志）
            self.lr = self.optimizer.param_groups[0]['lr']
    
    def step_scheduler(self, val_metric=None):
        """
        学习率调度器步进（在epoch结束后调用）
        
        Args:
            val_metric: 验证指标（用于ReduceLROnPlateau）
        """
        if self.scheduler is not None:
            if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                if val_metric is not None:
                    self.scheduler.step(val_metric)
            else:
                self.scheduler.step()
            
            # 更新学习率
            self.lr = self.optimizer.param_groups[0]['lr']
    
    def evaluate(self, data_loader):
        """
        评估模型
        
        Args:
            data_loader: 验证/测试数据加载器
        
        Returns:
            metrics: 包含accuracy和loss的字典
        """
        self.model.eval()
        
        total_correct = 0
        total_samples = 0
        total_loss = 0
        
        with torch.no_grad():
            for batch in data_loader:
                self.set_input(batch)
                
                # ✅ 评估时只使用原始分支（不使用UDD增强）
                output = self.model(self.input, branch='original')
                loss = self.loss_fn(output.squeeze(1), self.label)
                
                # 计算准确率
                predictions = (torch.sigmoid(output.squeeze(1)) > 0.5).float()
                correct = (predictions == self.label).sum().item()
                
                total_correct += correct
                total_samples += self.label.size(0)
                total_loss += loss.item() * self.label.size(0)
        
        accuracy = total_correct / total_samples if total_samples > 0 else 0
        avg_loss = total_loss / total_samples if total_samples > 0 else 0
        
        return {'accuracy': accuracy, 'loss': avg_loss}
    
    def get_current_losses(self):
        """返回当前损失（用于日志）"""
        if hasattr(self, 'loss_dict'):
            return self.loss_dict
        else:
            return {'loss_total': self.loss.item() if hasattr(self, 'loss') else 0}
