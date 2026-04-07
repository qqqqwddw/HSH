"""
Early Stopping Module
优化点:
1. ✅ 改进保存逻辑
2. ✅ 添加更详细的日志
3. ✅ 支持保存多个最佳模型
"""

import torch
import numpy as np


class EarlyStopping:
    """
    早停机制
    当验证指标连续patience个epoch没有改善时停止训练
    """
    def __init__(self, patience=7, delta=0, verbose=False, save_multiple=False, no_save=False):
        """
        Args:
            patience: 容忍的epoch数
            delta: 最小改善幅度
            verbose: 是否打印信息
            save_multiple: 是否保存多个最佳模型
            no_save: 是否禁用模型保存（消融实验快速模式）
        """
        self.patience = patience
        self.delta = delta
        self.verbose = verbose
        self.save_multiple = save_multiple
        self.no_save = no_save  # ✅ 新增：禁用保存
        
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_acc_max = -np.Inf
        
        # 用于保存多个最佳模型
        self.best_models = []  # [(score, epoch, path), ...]
        self.max_saved_models = 3
        
        print(f"[EarlyStopping] Initialized with patience={patience}, delta={delta}, no_save={no_save}")
    
    def __call__(self, val_acc, model, epoch=None):
        """
        检查是否应该早停
        
        Args:
            val_acc: 验证准确率
            model: 模型实例（用于保存）
            epoch: 当前epoch（可选）
        """
        score = val_acc
        
        if self.best_score is None:
            # 第一次调用
            self.best_score = score
            self.save_checkpoint(val_acc, model, epoch)
        
        elif score < self.best_score + self.delta:
            # 没有改善
            self.counter += 1
            if self.verbose:
                print(f"[EarlyStopping] Counter: {self.counter}/{self.patience} "
                      f"(Best: {self.best_score:.4f}, Current: {score:.4f})")
            
            if self.counter >= self.patience:
                self.early_stop = True
                if self.verbose:
                    print(f"[EarlyStopping] Triggered! Best score: {self.best_score:.4f}")
        
        else:
            # 有改善
            if self.verbose:
                improvement = score - self.best_score
                print(f"[EarlyStopping] Improved from {self.best_score:.4f} to {score:.4f} "
                      f"(+{improvement:.4f})")
            
            self.best_score = score
            self.save_checkpoint(val_acc, model, epoch)
            self.counter = 0
    
    def save_checkpoint(self, val_acc, model, epoch=None):
        """
        保存模型检查点
        
        Args:
            val_acc: 验证准确率
            model: 模型实例
            epoch: 当前epoch
        """
        # 更新最大准确率
        self.val_acc_max = val_acc
        
        # ✅ 如果禁用保存，只打印日志不保存文件
        if self.no_save:
            if self.verbose:
                print(f"[EarlyStopping] Best Acc: {val_acc:.4f} (no_save=True, skipping checkpoint)")
            return
        
        if self.verbose:
            print(f"[EarlyStopping] Saving model... (Val Acc: {val_acc:.4f})")
        
        # 如果启用多模型保存
        if self.save_multiple and epoch is not None:
            # 保存当前模型
            save_path = f'model_best_epoch_{epoch}_acc_{val_acc:.4f}.pth'
            model.save_networks(save_path)
            
            # 添加到列表
            self.best_models.append((val_acc, epoch, save_path))
            
            # 按准确率排序并保留top-k
            self.best_models.sort(key=lambda x: x[0], reverse=True)
            if len(self.best_models) > self.max_saved_models:
                # 删除最差的模型
                _, _, old_path = self.best_models.pop()
                import os
                full_path = os.path.join(model.save_dir, old_path)
                if os.path.exists(full_path):
                    os.remove(full_path)
                    if self.verbose:
                        print(f"[EarlyStopping] Removed old checkpoint: {old_path}")


class LossTracker:
    """
    损失跟踪器（用于监控训练稳定性）
    """
    def __init__(self, window_size=100):
        """
        Args:
            window_size: 滑动窗口大小
        """
        self.window_size = window_size
        self.losses = []
        self.running_avg = None
    
    def update(self, loss):
        """
        更新损失
        
        Args:
            loss: 当前损失值
        """
        self.losses.append(loss)
        
        # 保持窗口大小
        if len(self.losses) > self.window_size:
            self.losses.pop(0)
        
        # 计算移动平均
        self.running_avg = np.mean(self.losses)
    
    def get_avg(self):
        """获取平均损失"""
        return self.running_avg if self.running_avg is not None else 0.0
    
    def is_diverging(self, threshold=10.0):
        """
        检查损失是否发散
        
        Args:
            threshold: 发散阈值（相对于初始损失）
        
        Returns:
            bool: 是否发散
        """
        if len(self.losses) < 10:
            return False
        
        initial_avg = np.mean(self.losses[:10])
        current_avg = self.running_avg
        
        return current_avg > initial_avg * threshold
