import torch.nn as nn

from mmpretrain.registry import MODELS
from mmpretrain.models.backbones.base_backbone import BaseBackbone

@MODELS.register_module()
class IndependGRU(BaseBackbone):
    def __init__(self, input_size, hidden_size, num_layers, batch_first=True):
        super(IndependGRU, self).__init__()
        self.gru = nn.GRU(input_size, hidden_size, num_layers, batch_first=batch_first)
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.ln = nn.LayerNorm(hidden_size)

    def forward(self, x):
        """
        输入: (batch, time, var, input_size)
        输出: (batch, time, var, hidden_size)
        """
        if len(x.shape) != 4:
            raise ValueError("Input tensor must have 4 dimensions (batch, time, var, input_size)")

        bs, seq_len, var_num, input_size = x.shape
        # (b, t, v, d) -> (b*v, t, d) 每个变量独立跑GRU
        x = x.permute(0, 2, 1, 3).reshape(bs * var_num, seq_len, input_size)
        output, _ = self.gru(x)
        # (b*v, t, hidden) -> (b, t, v, hidden)
        output = output.view(bs, var_num, seq_len, self.hidden_size).permute(0, 2, 1, 3)
        return output
