"""Compare nearest neighbors of a single Finnish BPE token in both models."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from tokenizer import Tokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("token", help="An exact token. Keep the leading space for word starts.")
    parser.add_argument("--out", type=Path, default=Path("checkpoints/embeddings"))
    parser.add_argument("--top", type=int, default=5)
    args = parser.parse_args()
    settings = json.loads((args.out / "config.json").read_text())
    path = Path(settings["tokenizer"])
    if hashlib.sha256(path.read_bytes()).hexdigest() != settings["tokenizer_hash"]:
        parser.error("Tokenizer has changed since training.")
    tokenizer = Tokenizer.load(path)
    ids = tokenizer.encode(args.token)
    if len(ids) != 1:
        pieces = [tokenizer.vocab[i].decode(errors="backslashreplace") for i in ids]
        parser.error(f"Choose one BPE token. Your input splits into {pieces!r}")
    query = ids[0]
    counts = torch.load(args.out / "evaluation.pt", weights_only=True)["counts"]
    if not counts[query] or not 1 <= args.top < int(counts.count_nonzero()):
        parser.error("Use a token seen during training and a valid --top count.")
    print(f"{args.token!r} | token {query} | training occurrences {int(counts[query])}")
    for method in ("cbow", "skipgram"):
        scores = []
        for seed in settings["seeds"]:
            path = args.out / f"{method}-{seed}.pt"
            E = torch.load(path, weights_only=True)["E"]
            # Compare cosines within each run. Vector coordinates differ across seeds.
            unit = F.normalize(E, dim=1)
            scores.append(unit @ unit[query])
        similarity = torch.stack(scores).mean(dim=0)
        similarity[counts == 0] = -torch.inf
        similarity[query] = -torch.inf
        print(method)
        for i in similarity.topk(args.top).indices.tolist():
            label = tokenizer.vocab[i].decode(errors="backslashreplace")
            print(f"  {similarity[i]:.3f}  {label!r}")


if __name__ == "__main__":
    main()
