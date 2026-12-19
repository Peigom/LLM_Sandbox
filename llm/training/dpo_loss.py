"""Standard offline DPO with summed, answer-only log probabilities."""

import torch
from torch.nn import functional as F


def sequence_logps(logits, targets):
    # Prompt and padding are -100. EOS contributes like any other answer token.
    nll = F.cross_entropy(logits.flatten(0, 1).float(), targets.flatten(),
                          reduction="none", ignore_index=-100)
    return -nll.view_as(targets).sum(dim=1)


def dpo_loss(policy, reference, beta):
    """Rows are pairs with chosen first, rejected second."""
    rewards = beta * (policy - reference.detach())
    margins = rewards[:, 0] - rewards[:, 1]
    return -F.logsigmoid(margins).mean(), rewards.detach()
