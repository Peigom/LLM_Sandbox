"""Depth recurrence reuses the middle half of the Llama decoder."""

from .llama import LlamaLM
from .layers.recurrent_block import RecurrentBlock


class RecurrentLM(LlamaLM):
    def __init__(self, vocab_size, size="tiny", iterations=2):
        super().__init__(vocab_size, size)
        depth = len(self.blocks)
        start = depth // 4
        stop = depth - start
        self.blocks[start] = RecurrentBlock(self.blocks[start:stop], iterations)
        del self.blocks[start + 1:stop]
        self.effective_depth = depth + (iterations - 1) * (stop - start)
