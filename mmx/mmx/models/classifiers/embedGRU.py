from typing import List, Optional
import torch
import torch.nn as nn
from einops import repeat
from mmengine.structures import BaseDataElement

from mmpretrain.registry import MODELS
from mmpretrain.models.classifiers.base import BaseClassifier

__all__ = ['EmbedGRU']


@MODELS.register_module()
class EmbedGRU(BaseClassifier):
    """
    基于原论文 KEDGN 的 basic_baseline 消融版本：
    - 只使用 GRU（无图结构、无PLM）
    - Value Encoder + Type Embedding
    - 支持 mask 处理
    """
    def __init__(self, value_encoder, num_of_variables, hidden_dim, gru, head, **kwargs):
        super(EmbedGRU, self).__init__(**kwargs)
        self.num_of_variables = num_of_variables
        self.hidden_dim = hidden_dim
        self.value_encoder = MODELS.build(value_encoder)
        self.type_embed = nn.Embedding(num_of_variables, hidden_dim)
        self.gru = MODELS.build(gru)
        self.head = MODELS.build(head)

    def forward(
        self,
        inputs: torch.Tensor,  # (bs, seq_len, var*2) 前半是数据，后半是mask
        data_samples: Optional[List[BaseDataElement]] = None,
        mode: str = 'tensor',
        # 以下参数来自 KEDGNP12Dataset，basic_baseline 不使用
        static: Optional[torch.Tensor] = None,
        avg_interval: Optional[torch.Tensor] = None,
        length: Optional[torch.Tensor] = None,
        time: Optional[torch.Tensor] = None,
    ):
        feats = self.extract_feat(inputs)

        if mode == 'tensor':
            return self.head(feats)
        elif mode == 'loss':
            return self.head.loss(feats, data_samples)
        elif mode == 'predict':
            return self.head.predict(feats, data_samples)
        else:
            raise RuntimeError(f'Invalid mode "{mode}".')

    def extract_feat(self, inputs: torch.Tensor):
        b, t, total_v = inputs.shape
        v = total_v // 2
        observed_data = inputs[:, :, :v]  # (b, t, v)
        observed_mask = inputs[:, :, v:]  # (b, t, v)

        # Value Encoder: (b, t, v) -> (b, t, v, hidden_dim)
        value_emb = self.value_encoder(observed_data) * observed_mask.unsqueeze(-1)

        # Type Embedding: (v, hidden_dim) -> (b, t, v, hidden_dim)
        type_emb = repeat(self.type_embed.weight, 'v d -> b v d', b=b)
        type_emb = repeat(type_emb, 'b v d -> b t v d', t=t)

        # 组合编码
        structure_input_encoding = (value_emb + type_emb) * observed_mask.unsqueeze(-1)

        # GRU: (b, t, v, hidden) -> (b, t, v, hidden)
        output = self.gru(structure_input_encoding)

        # 取最后时间步并展平
        output = output[:, -1, :, :]  # (b, v, hidden)
        output = output.view(output.shape[0], -1)  # (b, v*hidden)

        return output