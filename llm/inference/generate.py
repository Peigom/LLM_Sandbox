"""Shared top-k sampling for the original and Llama-style decoders."""

import torch
from torch.nn import functional as F


@torch.no_grad()
def sample(model, tokenizer, prompt, length=80, seed=1234, *, stop_at_eos=False, bos=False):
    was_training = model.training
    model.eval()
    device = model.token.weight.device
    rng = torch.Generator(device=device).manual_seed(seed)
    ids = torch.tensor([tokenizer.encode(prompt, bos=bos)], device=device)
    banned = [tokenizer.PAD, tokenizer.BOS]
    if not stop_at_eos:
        banned.append(tokenizer.EOS)
    for _ in range(length):
        logits = model(ids[:, -model.context:])[:, -1]
        logits[:, banned] = -torch.inf
        scores, top = logits.topk(40)
        choice = torch.multinomial(F.softmax(scores / 0.8, dim=1), 1, generator=rng)
        next_id = top.gather(1, choice)
        if stop_at_eos and next_id.item() == tokenizer.EOS:
            break
        ids = torch.cat((ids, next_id), dim=1)
    model.train(was_training)
    return tokenizer.decode(ids[0].tolist(), errors="replace")
