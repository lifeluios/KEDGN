import torch
import torch.nn as nn

from mmpretrain.registry import MODELS
from mmpretrain.models.backbones.base_backbone import BaseBackbone

__all__ = ['Value_Encoder']


@MODELS.register_module()
class Value_Encoder(BaseBackbone):
    """
    值编码器：将每个变量的标量值编码为向量
    输入: (batch, seq_len, var) 
    输出: (batch, seq_len, var, output_dim)
    """
    def __init__(self, output_dim):
        super(Value_Encoder, self).__init__()
        self.output_dim = output_dim
        self.encoder = nn.Sequential(
            nn.Linear(1, output_dim),
            nn.ReLU()
        )

    def forward(self, x):
        # (b, t, v) -> (b, t, v, 1) -> (b, t, v, output_dim)
        x = x.unsqueeze(-1)
        x = self.encoder(x)
        return x