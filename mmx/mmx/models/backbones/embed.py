import torch
import torch.nn as nn

from mmpretrain.registry import MODELS
from mmpretrain.models.backbones.base_backbone import BaseBackbone

@MODELS.register_module()
class TimeEmbeding(BaseBackbone):
    def __init__(self, max_time, embed_dim):
        super().__init__()
        self.max_time = max_time
        self.embed_dim = embed_dim
        self.embedding = nn.Embedding(max_time, embed_dim)

    def forward(self, time):
        time = time.long().clamp_(min=0, max=self.max_time - 1)
        return self.embedding(time)

@MODELS.register_module()
class VarEmbeding(nn.Module):
    def __init__(self, var_num, embed_dim):
        super().__init__()
        self.var_num = var_num
        self.embed_dim = embed_dim
        self.embedding = nn.Embedding(var_num, embed_dim)

    def forward(self, arr):
        """
        arr: (bs, time, var)
        return: (bs, var, seq_len, embed_dim)
        """
        if arr.dim() != 3:
            raise ValueError(f"`arr` must be 3D tensor of shape (bs, time, var), but got {arr.shape}")

        bs, seq_len, var_num = arr.shape
        if var_num != self.var_num:
            raise ValueError(f"Input var dim ({var_num}) != self.var_num ({self.var_num})")

        # (var,)
        var_ids = torch.arange(self.var_num, device=arr.device, dtype=torch.long)
        # (var, embed_dim)
        var_embed = self.embedding(var_ids)

        # (bs, var, seq_len, 1)
        arr = arr.permute(0, 2, 1).unsqueeze(-1).float()
        # (1, var, 1, embed_dim)
        var_embed = var_embed.unsqueeze(0).unsqueeze(2)

        # (bs, var, seq_len, embed_dim)
        out = arr * var_embed
        return out