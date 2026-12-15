"""Causal grouped-query attention with rotary positions."""

from torch import nn
from torch.nn import functional as F


class Attention(nn.Module):
    def __init__(self, width, heads, kv_heads):
        super().__init__()
        if width % heads or heads % kv_heads:
            raise ValueError("Width must divide into heads and heads into KV groups")
        self.head_dim = width // heads
        self.kv_width = self.head_dim * kv_heads
        self.qkv = nn.Linear(width, width + 2 * self.kv_width, bias=False)
        self.project = nn.Linear(width, width, bias=False)

    def forward(self, x, rope):
        batch, time, width = x.shape
        q, k, v = self.qkv(x).split((width, self.kv_width, self.kv_width), dim=-1)

        def split_heads(tensor):
            return tensor.view(batch, time, -1, self.head_dim).transpose(1, 2)

        q, k = rope(split_heads(q)), rope(split_heads(k))
        attended = F.scaled_dot_product_attention(
            q, k, split_heads(v), is_causal=True, enable_gqa=True
        )
        return self.project(attended.transpose(1, 2).reshape(batch, time, width))
