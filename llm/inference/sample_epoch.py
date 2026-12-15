"""Generate text from a saved Transformer without loading the corpus."""

import argparse
from pathlib import Path

import torch
from torch.nn import functional as F

from llm.model.model import FinnishLM
from llm.tokenization.tokenizer import Tokenizer


@torch.no_grad()
def sample(model, tokenizer, prompt, length=80, seed=1234):
    model.eval()
    device = model.token.weight.device
    rng = torch.Generator(device=device).manual_seed(seed)
    ids = torch.tensor([tokenizer.encode(prompt)], device=device)
    for _ in range(length):
        logits = model(ids[:, -model.context:])[:, -1]
        logits[:, [tokenizer.PAD, tokenizer.BOS, tokenizer.EOS]] = -torch.inf
        scores, top = logits.topk(40)
        choice = torch.multinomial(F.softmax(scores / 0.8, dim=1), 1, generator=rng)
        ids = torch.cat((ids, top.gather(1, choice)), dim=1)
    model.train()
    return tokenizer.decode(ids[0].tolist(), errors="replace")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt", nargs="?", default="Aamulla metsässä")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/fin-18m-epoch1/best.pt"))
    parser.add_argument("--length", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if not args.prompt or args.length < 1:
        parser.error("Use a nonempty prompt and positive --length")
    saved = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    tokenizer = Tokenizer(saved["tokenizer"]["merges"])
    model = FinnishLM(len(tokenizer.vocab), saved["size"])
    model.load_state_dict(saved["model"])
    model.to(args.device)
    print(sample(model, tokenizer, args.prompt, args.length, args.seed))


if __name__ == "__main__":
    main()
