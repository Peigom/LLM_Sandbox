"""Decoder-only Transformer. Inputs are integer token IDs."""

import torch
from torch import nn
from torch.nn import functional as F

from .layers.qk_norm import QueryKey


# context length, embedding width, attention heads, blocks, feed-forward width
SIZES = {
    "tiny": (64, 64, 4, 2, 256),
    "15m": (256, 384, 6, 8, 1664),
    "120m": (1024, 768, 12, 16, 3072),
}


class Block(nn.Module):
    def __init__(self, width, heads, hidden):
        super().__init__()
        self.heads = heads
        self.query_key = QueryKey(width // heads)
        self.norm1 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.project = nn.Linear(width, width)
        self.norm2 = nn.LayerNorm(width)
        self.mlp = nn.Sequential(nn.Linear(width, hidden), nn.GELU(), nn.Linear(hidden, width))

    def forward(self, x):
        batch, time, width = x.shape
        # Split each token into query, key and value vectors for each head.
        qkv = self.qkv(self.norm1(x)).view(batch, time, 3, self.heads, width // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        q, k = self.query_key(q, k)
        # Position i may only see positions 0 through i.
        attended = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attended = attended.transpose(1, 2).reshape(batch, time, width)
        x = x + self.project(attended)
        return x + self.mlp(self.norm2(x))


class FinnishLM(nn.Module):
    def __init__(self, vocab_size, size="tiny"):
        super().__init__()
        self.context, width, heads, layers, hidden = SIZES[size]
        self.token = nn.Embedding(vocab_size, width)
        self.position = nn.Embedding(self.context, width)
        self.blocks = nn.Sequential(*(Block(width, heads, hidden) for _ in range(layers)))
        self.norm = nn.LayerNorm(width)
        nn.init.normal_(self.token.weight, std=0.02)
        nn.init.normal_(self.position.weight, std=0.02)

    def forward(self, ids):
        positions = torch.arange(ids.size(1), device=ids.device)
        x = self.token(ids) + self.position(positions)
        x = self.norm(self.blocks(x))
        # Share the input embedding matrix with the output classifier.
        return F.linear(x, self.token.weight)

    @torch.no_grad()
    def generate(self, ids, count, *, banned=()):
        for _ in range(count):
            logits = self(ids[:, -self.context:])[:, -1]
            if banned:
                # The plain text corpus contains no special tokens.
                logits[:, list(banned)] = -torch.inf
            next_id = torch.multinomial(logits.softmax(dim=-1), 1)
            ids = torch.cat((ids, next_id), dim=1)
        return ids
