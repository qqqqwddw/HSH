"""
Base Model - 模型基类
优化点:
1. 改进了保存/加载逻辑
2. 添加了更完善的状态管理
3. 支持分布式训练（预留）
"""

import os
import torch
import torch.nn as nn
from torch.nn import init


class BaseModel(nn.Module):
    def __init__(self, opt):
        super(BaseModel, self).__init__()
        self.opt = opt
        self.total_steps = 0
        self.save_dir = os.path.join(opt.checkpoints_dir, opt.name)
        
        # 确保保存目录存在
        os.makedirs(self.save_dir, exist_ok=True)
        
        # 设备配置
        if opt.gpu_ids and len(opt.gpu_ids) > 0:
            self.device = torch.device(f'cuda:{opt.gpu_ids[0]}')
        else:
            self.device = torch.device('cpu')

    def save_networks(self, save_filename):
        """
        保存模型状态
        
        Args:
            save_filename: 文件名（例如 'model_epoch_10.pth'）
        """
        save_path = os.path.join(self.save_dir, save_filename)

        # ✅ 构建完整的状态字典
        state_dict = {
            'model': self.model.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'total_steps': self.total_steps,
        }
        
        # ✅ 保存学习率调度器状态（如果存在）
        if hasattr(self, 'scheduler') and self.scheduler is not None:
            state_dict['scheduler'] = self.scheduler.state_dict()
        
        # ✅ 保存UDD模块状态（如果使用）
        if hasattr(self, 'udd_loss_module'):
            state_dict['udd_loss_module'] = self.udd_loss_module.state_dict()

        torch.save(state_dict, save_path)
        print(f"[BaseModel] Checkpoint saved to: {save_path}")

    def load_networks(self, load_path):
        """
        加载模型状态
        
        Args:
            load_path: 完整的文件路径
        
        Returns:
            loaded_steps: 已训练的步数
        """
        if not os.path.exists(load_path):
            raise FileNotFoundError(f"Checkpoint not found: {load_path}")
        
        print(f"[BaseModel] Loading checkpoint from: {load_path}")
        state_dict = torch.load(load_path, map_location=self.device)
        
        # 加载模型权重
        self.model.load_state_dict(state_dict['model'])
        
        # 加载优化器状态（除非指定new_optim）
        if not self.opt.new_optim:
            if 'optimizer' in state_dict:
                self.optimizer.load_state_dict(state_dict['optimizer'])
                print("[BaseModel] Optimizer state loaded")
        
        # 加载学习率调度器
        if hasattr(self, 'scheduler') and 'scheduler' in state_dict:
            self.scheduler.load_state_dict(state_dict['scheduler'])
            print("[BaseModel] Scheduler state loaded")
        
        # 加载UDD模块
        if hasattr(self, 'udd_loss_module') and 'udd_loss_module' in state_dict:
            self.udd_loss_module.load_state_dict(state_dict['udd_loss_module'])
            print("[BaseModel] UDD module state loaded")
        
        # 恢复训练步数
        self.total_steps = state_dict.get('total_steps', 0)
        
        return self.total_steps

    def eval(self):
        """设置为评估模式"""
        self.model.eval()

    def train(self):
        """设置为训练模式"""
        self.model.train()

    def test(self):
        """测试模式（无梯度计算）"""
        with torch.no_grad():
            self.forward()


def init_weights(net, init_type='normal', gain=0.02):
    """
    初始化网络权重
    
    Args:
        net: 网络模块
        init_type: 初始化方法
        gain: 初始化增益
    """
    def init_func(m):
        classname = m.__class__.__name__
        
        # 对卷积层和全连接层初始化
        if hasattr(m, 'weight') and (classname.find('Conv') != -1 or classname.find('Linear') != -1):
            if init_type == 'normal':
                init.normal_(m.weight.data, 0.0, gain)
            elif init_type == 'xavier':
                init.xavier_normal_(m.weight.data, gain=gain)
            elif init_type == 'kaiming':
                init.kaiming_normal_(m.weight.data, a=0, mode='fan_in')
            elif init_type == 'orthogonal':
                init.orthogonal_(m.weight.data, gain=gain)
            else:
                raise NotImplementedError(f'Initialization method [{init_type}] not implemented')
            
            # 初始化偏置
            if hasattr(m, 'bias') and m.bias is not None:
                init.constant_(m.bias.data, 0.0)
        
        # 对BatchNorm层初始化
        elif classname.find('BatchNorm2d') != -1:
            init.normal_(m.weight.data, 1.0, gain)
            init.constant_(m.bias.data, 0.0)

    print(f'[BaseModel] Initialize network with {init_type}')
    net.apply(init_func)