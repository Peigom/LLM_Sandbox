"""Learning rate schedule for both decoder architectures."""

import math


def schedule(step, total, peak, warmup=None):
    """Linear warmup followed by cosine decay to 10% of the peak rate."""
    if warmup is None:
        warmup = max(1, min(800, total // 20))
    if step <= warmup:
        return peak * step / warmup
    fraction = (step - warmup) / (total - warmup)
    return peak * (0.55 + 0.45 * math.cos(math.pi * fraction))
