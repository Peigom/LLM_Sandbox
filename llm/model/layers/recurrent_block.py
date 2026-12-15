"""Execute a shared stack repeatedly without registering duplicate parameters."""

from torch import nn


class RecurrentBlock(nn.Module):
    def __init__(self, blocks, iterations):
        super().__init__()
        if iterations < 1:
            raise ValueError("Iterations must be positive")
        self.blocks = nn.ModuleList(blocks)
        self.iterations = iterations

    def forward(self, x, rope):
        for _ in range(self.iterations):
            for block in self.blocks:
                x = block(x, rope)
        return x
