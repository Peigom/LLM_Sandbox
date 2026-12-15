"""Interleave gated delta memory with full causal grouped-query attention."""

from .llama import LlamaBlock, LlamaLM
from .layers.gated_deltanet import GatedDeltaNet


class HybridLM(LlamaLM):
    @staticmethod
    def make_block(index, depth, width, heads, kv_heads, hidden):
        # Finish even the two-layer tiny preset with full attention.
        if (index + 1) % 4 == 0 or index == depth - 1:
            return LlamaBlock(width, heads, kv_heads, hidden)
        # Each delta layer adds Q/K/V and gating parameters. Reduce its
        # three SwiGLU projections to keep the total budget comparable.
        extra = 3 * width - 2 * (width // heads) * kv_heads
        adjusted = round((hidden - extra / 3) / 32) * 32
        return LlamaBlock(width, heads, kv_heads, adjusted,
                          attention=GatedDeltaNet(width, heads))
