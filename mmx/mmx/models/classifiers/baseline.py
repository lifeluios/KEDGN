# Copyright (c) OpenMMLab. All rights reserved.
from typing import List, Optional

import torch
import torch.nn as nn
from mmengine.structures import BaseDataElement

from mmpretrain.registry import MODELS
from mmpretrain.models.classifiers.base import BaseClassifier


@MODELS.register_module()
class Baseline(BaseClassifier):
    def __init__(self, time_embed, var_embed, backbone, head,
                 static_input_size, extended_static_input_size,
                 hidden_size, **kwargs):
        super().__init__(**kwargs)
        self.time_embed = MODELS.build(time_embed)
        self.var_embed = MODELS.build(var_embed)
        self.static_embed = nn.Linear(static_input_size, hidden_size)
        self.extended_static_embed = nn.Linear(extended_static_input_size, hidden_size)
        self.backbone = MODELS.build(backbone)
        self.head = MODELS.build(head)

    def forward(
        self,
        inputs: torch.Tensor, # (bs, seq_len, var)
        time: torch.Tensor,
        static: torch.Tensor,
        extended_static: torch.Tensor,
        data_samples: Optional[List[BaseDataElement]] = None,
        mode: str = 'tensor'
    ):
        feats = self.extract_feat(inputs, time, static, extended_static)

        if mode == 'tensor':
            return self.head(feats)
        elif mode == 'loss':
            return self.head.loss(feats, data_samples)
        elif mode == 'predict':
            return self.head.predict(feats, data_samples)
        else:
            raise RuntimeError(f'Invalid mode "{mode}". Expected one of: tensor, loss, predict.')

    def extract_feat(self,
        inputs: torch.Tensor, # (bs, seq_len, var)
        time: torch.Tensor,
        static: torch.Tensor,
        extended_static: torch.Tensor):
        bs, seq_len, var_num = inputs.shape
        
        static = self.static_embed(static)
        extended_static = self.extended_static_embed(extended_static)

        time_feats = self.time_embed(time)  # (bs, seq_len, 1, embed_dim)
        inputs = self.var_embed(inputs)  # (bs, var, seq_len, embed_dim)

        # 统一转成 (bs, seq_len, var, embed_dim) 顺序
        inputs = inputs.permute(0, 2, 1, 3)  # (bs, seq_len, var, embed_dim)
        time_feats = time_feats.expand(-1, -1, var_num, -1)  # (bs, seq_len, var, embed_dim)

        feats = torch.cat([inputs, time_feats], dim=-1)  # (bs, seq_len, var, 8)

        feats = self.backbone(feats)  # (bs, seq_len, var, hidden)
        feats = feats[:, -1, :, :]  # 取最后时间步 -> (bs, var, hidden)
        feats = feats.view(feats.shape[0], -1)  # 展平 -> (bs, var*hidden)
        feats = torch.cat([feats, static, extended_static], dim=-1)

        return feats