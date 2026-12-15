"""Causal grouped-query attention with rotary positions."""

from torch import nn
from torch.nn import functional as F

from .qk_norm import QueryKey


class Attention(nn.Module):
    def __init__(self, width, heads, kv_heads):
        super().__init__()
        if width % heads or heads % kv_heads:
            raise ValueError("Width must divide into heads and heads into KV groups")
        self.head_dim = width // heads
        self.query_key = QueryKey(self.head_dim)
        self.kv_width = self.head_dim * kv_heads
        self.qkv = nn.Linear(width, width + 2 * self.kv_width, bias=False)
        self.project = nn.Linear(width, width, bias=False)

    def forward(self, x, rope):
        batch, time, width = x.shape
        q, k, v = self.qkv(x).split((width, self.kv_width, self.kv_width), dim=-1)

        def split_heads(tensor):
            return tensor.view(batch, time, -1, self.head_dim).transpose(1, 2)

        q, k = self.query_key(split_heads(q), split_heads(k), rope)
        attended = F.scaled_dot_product_attention(
            q, k, split_heads(v), is_causal=True, enable_gqa=True
        )
        return self.project(attended.transpose(1, 2).reshape(batch, time, width))
