"""Small, fixed-position validation diagnostics without full attention matrices."""

from contextlib import contextmanager
import math

import torch

from llm.model.layers.qk_norm import QueryKey


def next_bad_probes(score, best, count, tolerance):
    if not math.isfinite(score):
        raise FloatingPointError("Non-finite validation loss")
    return count + 1 if score > best * (1 + tolerance) else 0


@torch.no_grad()
def attention_stats(q, k):
    """Sample up to 32 query positions on the first validation sequence."""
    with torch.autocast(q.device.type, enabled=False):
        length = q.size(2)
        positions = torch.arange(min(length, 32), device=q.device)
        positions = (positions + 1) * length // len(positions) - 1
        queries = q[0, :, positions].float()
        keys = k[0].float().repeat_interleave(q.size(1) // k.size(1), dim=0)
        scores = queries @ keys.transpose(-2, -1) / math.sqrt(q.size(-1))
        scores.masked_fill_(torch.arange(length, device=q.device) > positions[:, None], -torch.inf)
        probs = scores.softmax(-1)
        entropy = -torch.special.xlogy(probs, probs).sum(-1)
        return torch.stack((entropy.mean(), (probs.amax(-1) > 0.99).float().mean(),
                            scores.amax()))


@contextmanager
def collect_attention(model):
    """Observe actual post-normalization Q/K tensors only during a probe forward."""
    rows = []
    handles = []

    def record(module, inputs, output):
        rows.append((module, attention_stats(*output)))

    try:
        for layer in model.modules():
            if isinstance(layer, QueryKey):
                handles.append(layer.register_forward_hook(record))
        yield rows
    finally:
        for handle in handles:
            handle.remove()


@torch.no_grad()
def summarize_attention(model, rows):
    layers = {}
    for name, layer in model.named_modules():
        if isinstance(getattr(layer, "query_key", None), QueryKey):
            width = layer.qkv.in_features
            kv_width = getattr(layer, "kv_width", width)
            q, k, _ = layer.qkv.weight.split((width, kv_width, kv_width))
            layers[layer.query_key] = (name, q.norm(), k.norm())
    # One row per execution, including repeated calls to a shared layer.
    if not rows:
        return []
    metrics = torch.stack([torch.stack((*layers[module][1:], *values.unbind()))
                           for module, values in rows]).tolist()
    keys = ("q_weight_norm", "k_weight_norm", "entropy", "fraction_over_99pct", "max_logit")
    return [dict(layer=layers[module][0], **dict(zip(keys, values)))
            for (module, _), values in zip(rows, metrics)]
