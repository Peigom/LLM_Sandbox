"""Generate text from a saved one-epoch Transformer without loading the corpus."""

import argparse
from pathlib import Path

import torch

from model import FinnishLM
from tokenizer import Tokenizer
from train_epoch import sample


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
