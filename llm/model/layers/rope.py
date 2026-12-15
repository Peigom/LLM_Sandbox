"""Rotate adjacent pairs of query and key channels according to position."""

import torch
from torch import nn


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim, context, theta=10000.0):
        super().__init__()
        if head_dim % 2:
            raise ValueError("RoPE needs an even head dimension")
        frequencies = theta ** (-torch.arange(0, head_dim, 2).float() / head_dim)
        angles = torch.outer(torch.arange(context).float(), frequencies)
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)

    def forward(self, x):
        # x has shape [batch, heads, time, head_dim].
        length = x.size(-2)
        cos, sin = self.cos[:length].to(x.dtype), self.sin[:length].to(x.dtype)
        a, b = x[..., ::2], x[..., 1::2]
        return torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1).flatten(-2)
