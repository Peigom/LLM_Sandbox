"""Llama-style decoder for the local Finnish vocabulary and training loop."""

from math import sqrt

from torch import nn
from torch.utils.checkpoint import checkpoint

from .layers.attention import Attention
from .layers.rmsnorm import RMSNorm
from .layers.rope import RotaryEmbedding
from .layers.swiglu import SwiGLU


# Context, width, query heads, KV heads, blocks, SwiGLU hidden width.
# Keep the original context and depth for comparisons at similar parameter counts.
SIZES = {
    "tiny": (64, 64, 4, 2, 2, 192),
    "15m": (256, 384, 6, 2, 8, 960),
    "120m": (1024, 768, 12, 4, 16, 2240),
    "300m": (2048, 1024, 16, 4, 24, 3008),
    "500m": (4096, 1280, 20, 5, 28, 3392),
}


class LlamaBlock(nn.Module):
    def __init__(self, width, heads, kv_heads, hidden, *, attention=None):
        super().__init__()
        self.attention_norm = RMSNorm(width)
        self.attention = attention if attention is not None else Attention(width, heads, kv_heads)
        self.gradient_checkpointing = False
        self.ffn_norm = RMSNorm(width)
        self.ffn = SwiGLU(width, hidden)

    def forward(self, x, rope):
        if self.gradient_checkpointing and self.training:
            return checkpoint(self._forward, x, rope, use_reentrant=False)
        return self._forward(x, rope)

    def _forward(self, x, rope):
        x = x + self.attention(self.attention_norm(x), rope)
        return x + self.ffn(self.ffn_norm(x))


class LlamaLM(nn.Module):
    @staticmethod
    def make_block(index, depth, width, heads, kv_heads, hidden):
        return LlamaBlock(width, heads, kv_heads, hidden)

    def __init__(self, vocab_size, size="tiny"):
        super().__init__()
        self.context, width, heads, kv_heads, depth, hidden = SIZES[size]
        self.token = nn.Embedding(vocab_size, width)
        self.rope = RotaryEmbedding(width // heads, self.context)
        self.blocks = nn.ModuleList(
            self.make_block(i, depth, width, heads, kv_heads, hidden) for i in range(depth)
        )
        self.norm = RMSNorm(width)
        self.output = nn.Linear(width, vocab_size, bias=False)

        # Scale the two residual branches per layer as depth grows.
        for module in self.modules():
            if isinstance(module, (nn.Embedding, nn.Linear)):
                nn.init.normal_(module.weight, std=0.02)
        for block in self.blocks:
            for proj in (block.attention.project, block.ffn.down):
                nn.init.normal_(proj.weight, std=0.02 / sqrt(2 * depth))

    def enable_gradient_checkpointing(self):
        for module in self.modules():
            if isinstance(module, LlamaBlock):
                module.gradient_checkpointing = True

    def forward(self, ids):
        if not 0 < ids.size(1) <= self.context:
            raise ValueError(f"Expected between 1 and {self.context} tokens")
        x = self.token(ids)
        for block in self.blocks:
            x = block(x, self.rope)
        return self.output(self.norm(x))
