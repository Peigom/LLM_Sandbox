"""Causal gated delta memory with a chunk-parallel PyTorch implementation."""

import torch
from torch import nn
from torch.nn import functional as F

from .rmsnorm import RMSNorm


def delta_scan(q, k, v, beta, log_decay, chunk_size=64):
    """Read after writing. Inputs are [batch, heads, time, channels].

    Each head starts with zero memory. For each token, decay S, then add
    k outer (beta * (v - k @ S)). Solve for these corrections simultaneously
    inside each chunk, propagating only the final state between chunks.
    """
    length = q.size(2)
    chunk = min(length, chunk_size)
    padding = (-length) % chunk

    def split(t):
        return F.pad(t.float(), (0, 0, 0, padding)).unflatten(2, (-1, chunk))

    # The triangular solve and recurrent accumulation need FP32 even under BF16 AMP.
    with torch.autocast(q.device.type, enabled=False):
        queries, keys, values, rate, decay = map(split, (q, k, v, beta, log_decay))
        prefix = decay.cumsum(dim=-2)
        # Restrict differences before exponentiating to avoid overflow above the diagonal.
        relative = (prefix - prefix.transpose(-2, -1)).tril().exp().tril()
        kt = keys.transpose(-2, -1)
        lower = ((keys @ kt) * relative * rate).tril(-1)
        carry = prefix.exp()
        rhs = rate * torch.cat((values, carry * keys), dim=-1)
        solved = torch.linalg.solve_triangular(lower, rhs, upper=False, unitriangular=True)
        writes, reads = solved.split((v.size(-1), k.size(-1)), dim=-1)
        local = (queries @ kt) * relative
        read_state = queries * carry
        end = prefix[..., -1:, :]
        to_end = (keys * (end - prefix).exp()).transpose(-2, -1)
        retention = end.exp()

        state = q.new_zeros(*q.shape[:2], k.size(-1), v.size(-1), dtype=torch.float32)
        outputs = []
        for i in range(writes.size(2)):
            update = writes[:, :, i] - reads[:, :, i] @ state
            outputs.append(read_state[:, :, i] @ state + local[:, :, i] @ update)
            state = retention[:, :, i] * state + to_end[:, :, i] @ update
        return torch.cat(outputs, dim=2)[:, :, :length].to(q.dtype)


class GatedDeltaNet(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.dim = width // heads
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.conv = nn.Conv1d(3 * width, 3 * width, 4, padding=3, groups=3 * width, bias=False)
        self.control = nn.Linear(width, 2 * heads, bias=False)
        self.decay_bias = nn.Parameter(torch.full((heads,), -3.0))
        self.gate = nn.Linear(width, width, bias=False)
        self.norm = RMSNorm(self.dim)
        self.project = nn.Linear(width, width, bias=False)

    def forward(self, x, rope=None):
        # The causal convolution and scan encode order without rotary positions.
        batch, time, width = x.shape
        projected = self.conv(self.qkv(x).transpose(1, 2))[..., :time]
        qkv = F.silu(projected.transpose(1, 2)).reshape(batch, time, 3, self.heads, self.dim)
        q, k, v = qkv.transpose(1, 3).unbind(2)
        q = F.normalize(q.float(), dim=-1) * (self.dim ** -0.5)
        k = F.normalize(k.float(), dim=-1)
        beta, decay = self.control(x).float().chunk(2, dim=-1)
        beta = beta.sigmoid().transpose(1, 2).unsqueeze(-1)
        log_decay = -F.softplus(decay + self.decay_bias).transpose(1, 2).unsqueeze(-1)
        out = delta_scan(q, k, v, beta, log_decay).to(v.dtype)
        out = self.norm(out).transpose(1, 2).reshape(batch, time, width)
        return self.project(out * F.silu(self.gate(x)))
