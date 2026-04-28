import torch
import torch.nn as nn

from mmpretrain.registry import MODELS
from mmpretrain.models.backbones.base_backbone import BaseBackbone

__all__ = ['MaskedGRU']


@MODELS.register_module()
class MaskedGRU(BaseBackbone):
    """
    逐时间步处理的 GRU，支持稀疏观测 mask。
    
    和原 KEDGN BasicBaseline 类似：
    - 逐时间步循环
    - 只在有观测时更新隐状态
    - 使用 lengths 取每个样本的最后有效输出
    
    Args:
        input_size: 输入特征维度
        hidden_size: GRU 隐状态维度
        num_layers: GRU 层数（当前只支持1层）
    """
    
    def __init__(self, input_size, hidden_size, num_layers=1):
        super(MaskedGRU, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        # 使用 GRUCell 进行逐时间步处理
        self.gru_cell = nn.GRUCell(input_size, hidden_size)
        self.ln = nn.LayerNorm(hidden_size)
    
    def forward(self, x, mask, lengths=None):
        """
        Args:
            x: (batch, time, var, input_size) - 输入特征
            mask: (batch, time, var) - 观测 mask，1表示有观测，0表示缺失
            lengths: (batch,) - 每个样本的真实序列长度（可选）
        
        Returns:
            output: (batch, var, hidden_size) - 每个变量的最终隐状态
        """
        batch, time_steps, num_vars, input_size = x.shape
        device = x.device
        
        # 初始化隐状态: (batch, var, hidden_size)
        h = torch.zeros(batch, num_vars, self.hidden_size, device=device)
        
        # 用于存储最终输出
        output = torch.zeros_like(h)
        
        # 如果没有提供 lengths，假设所有样本长度相同
        if lengths is None:
            lengths = torch.full((batch,), time_steps, device=device)
        
        # 逐时间步处理
        for t in range(time_steps):
            # 当前时间步的输入和 mask
            cur_x = x[:, t, :, :]  # (batch, var, input_size)
            cur_mask = mask[:, t, :]  # (batch, var)
            
            # 找到当前时间步有观测的 (batch_idx, var_idx)
            obs_indices = torch.where(cur_mask > 0)
            
            if obs_indices[0].shape[0] > 0:
                # 获取有观测位置的输入和隐状态
                x_obs = cur_x[obs_indices]  # (num_obs, input_size)
                h_obs = h[obs_indices]  # (num_obs, hidden_size)
                
                # GRUCell 更新
                h_new = self.gru_cell(x_obs, h_obs)  # (num_obs, hidden_size)
                
                # 只更新有观测位置的隐状态
                h[obs_indices] = h_new
            
            # 检查哪些样本在当前时间步结束
            # (即 t == lengths - 1)
            end_mask = (t == (lengths - 1))
            if end_mask.any():
                end_batch_indices = torch.where(end_mask)[0]
                output[end_batch_indices] = h[end_batch_indices]
        
        # 对于超过 time_steps 的样本，取最后一步的隐状态
        remaining_mask = (lengths >= time_steps)
        if remaining_mask.any():
            remaining_indices = torch.where(remaining_mask)[0]
            output[remaining_indices] = h[remaining_indices]
        
        # LayerNorm
        output = self.ln(output)
        
        return output
