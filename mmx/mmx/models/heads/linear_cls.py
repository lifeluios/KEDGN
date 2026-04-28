from typing import List, Optional

import torch
import torch.nn as nn
from mmengine.model import BaseModule

from mmpretrain.registry import MODELS
from mmpretrain.structures import DataSample


@MODELS.register_module()
class TSLinearClsHead(BaseModule):
    def __init__(
        self,
        hidden_dim: int,
        num_classes: int,
        init_cfg: Optional[dict] = None,
    ):
        super().__init__(init_cfg=init_cfg)
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        self.fc = nn.Linear(hidden_dim, num_classes)
        self.loss_module = nn.CrossEntropyLoss(weight=torch.tensor([1.0, 100.0]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (bs, hidden_dim)
        return: (bs, num_classes)
        """
        if x.dim() != 2:
            raise ValueError(f'Expected x shape (bs, hidden_dim), but got {tuple(x.shape)}')
        return self.fc(x)

    def loss(self, feats: torch.Tensor, data_samples: List[DataSample]) -> dict:
        """
        feats: (bs, hidden_dim)
        data_samples[i].gt_label: 标量类别 id
        """
        logits = self(feats)
        target = torch.cat([sample.gt_label for sample in data_samples]).long().to(logits.device)
        loss = self.loss_module(logits, target)
        return {'loss': loss}

    def predict(self, feats: torch.Tensor, data_samples: Optional[List[DataSample]] = None) -> List[DataSample]:
        logits = self(feats)
        pred_score = torch.softmax(logits, dim=1)
        pred_label = pred_score.argmax(dim=1, keepdim=True)

        if data_samples is None:
            data_samples = [DataSample() for _ in range(logits.size(0))]

        for i, sample in enumerate(data_samples):
            sample.set_pred_score(pred_score[i])
            sample.set_pred_label(pred_label[i])
        return data_samples