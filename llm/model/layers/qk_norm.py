"""Optional per-head query/key normalization shared by both attention layouts."""

from torch import nn

from .rmsnorm import RMSNorm


class QueryKey(nn.Module):
    def __init__(self, head_dim):
        super().__init__()
        self.head_dim = head_dim
        self.q_norm = nn.Identity()
        self.k_norm = nn.Identity()

    def enable_norm(self):
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)

    def forward(self, q, k, rope=None):
        q, k = self.q_norm(q), self.k_norm(k)
        if rope is not None:
            q, k = rope(q), rope(k)
        return q, k
