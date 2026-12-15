"""Train CBOW and Skip-gram on identical windows of Finnish BPE IDs."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F

from llm.training.optimizers import MyAdamW
from llm.tokenization.tokenizer import DEFAULT_TOKENIZER, Tokenizer


def windows(ids, newline, radius):
    """Make [left ... center ... right] rows without crossing blank lines."""
    tokens = torch.tensor(ids, dtype=torch.long)
    width = 2 * radius + 1
    if len(tokens) < width:
        raise ValueError("Text too short for this window")
    rows = tokens.unfold(0, width, 1)
    # A double newline marks a document boundary. Exclude both separators.
    breaks = torch.zeros_like(tokens, dtype=torch.bool)
    adjacent = (tokens[:-1] == newline) & (tokens[1:] == newline)
    breaks[:-1] |= adjacent
    breaks[1:] |= adjacent
    keep = ~breaks.unfold(0, width, 1).any(dim=1)
    if not keep.any():
        raise ValueError("No complete windows within documents")
    return rows[keep]


def dataset(text, tokenizer, radius):
    split = int(len(text) * 0.9)
    # Drop the remaining fragment of the split document from evaluation.
    boundary = text.find("\n\n", split)
    if boundary < 0:
        raise ValueError("Need a blank line in the last tenth of the corpus")
    train = tokenizer.encode(text[:split])
    valid = tokenizer.encode(text[boundary + 2:])
    counts = torch.bincount(torch.tensor(train), minlength=len(tokenizer.vocab))
    return windows(train, 10, radius), windows(valid, 10, radius), counts


def split_window(rows):
    middle = rows.shape[1] // 2
    center = rows[:, middle]
    context = torch.cat((rows[:, :middle], rows[:, middle + 1:]), dim=1)
    return center, context


class WordVectors(nn.Module):
    def __init__(self, vocab_size, dim):
        super().__init__()
        # E and W are separate trainable matrices of shape [vocabulary, dimension].
        self.E = nn.Parameter(torch.randn(vocab_size, dim) * 0.02)
        self.W = nn.Parameter(torch.randn(vocab_size, dim) * 0.02)

    def loss(self, rows, method):
        center, context = split_window(rows)
        if method == "cbow":
            # h = (1 / |C|) Σ E[c] for c in the context C
            # L = −log P(center | C)
            h = self.E[context].mean(dim=1)
            logits = h @ self.W.T
            return F.cross_entropy(logits, center)
        if method == "skipgram":
            # L = −(1 / |C|) Σ log P(c | center)
            # All neighbors share the same center, so compute the softmax once.
            logits = self.E[center] @ self.W.T
            log_probs = F.log_softmax(logits, dim=1)
            return -log_probs.gather(1, context).mean()
        raise ValueError(method)


@torch.no_grad()
def validation_loss(model, rows, method, batch):
    total = torch.zeros((), device=rows.device)
    for part in rows.split(batch):
        total += len(part) * model.loss(part, method)
    return (total / len(rows)).item()


def train_one(args, train, valid, vocab_size, seed, method):
    torch.manual_seed(seed)
    model = WordVectors(vocab_size, args.dim).to(args.device)
    optimizer = MyAdamW(model.parameters(), lr=args.lr)
    shuffle = torch.Generator(device=args.device).manual_seed(seed)
    history = []
    for epoch in range(1, args.epochs + 1):
        if train.is_cuda:
            torch.cuda.synchronize(train.device)
        start = perf_counter()
        order = torch.randperm(len(train), device=args.device, generator=shuffle)
        total = torch.zeros((), device=args.device)
        for indices in order.split(args.batch):
            optimizer.zero_grad(set_to_none=True)
            loss = model.loss(train[indices], method)
            loss.backward()
            optimizer.step()
            total += loss.detach() * len(indices)
        average = (total / len(train)).item()  # Synchronizes GPU before timing ends.
        seconds = perf_counter() - start
        held_out = validation_loss(model, valid, method, args.batch)
        if not (0 <= average < float("inf") and 0 <= held_out < float("inf")):
            raise FloatingPointError("Invalid loss")
        history.append(dict(epoch=epoch, train=average, valid=held_out, seconds=seconds))
        print(f"{method} seed {seed} epoch {epoch}: train {average:.4f}, "
              f"valid {held_out:.4f}, {seconds:.2f} s", flush=True)

    # Keep both tables. Use only input vectors E for the shared evaluations.
    result = dict(method=method, seed=seed, history=history,
                  E=model.E.detach().cpu(), W=model.W.detach().cpu())
    torch.save(result, args.out / f"{method}-{seed}.pt")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", type=Path, default=Path("data/local/suomi.txt"))
    parser.add_argument("--tokenizer", type=Path, default=DEFAULT_TOKENIZER)
    parser.add_argument("--out", type=Path, default=Path("checkpoints/embeddings"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--dim", type=int, default=384)
    parser.add_argument("--radius", type=int, default=5)
    parser.add_argument("--batch", type=int, default=2048)
    parser.add_argument("--lr", type=float, default=0.003)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if min(args.epochs, args.dim, args.radius, args.batch, args.lr) <= 0:
        parser.error("Training settings must be positive")
    if len(set(args.seeds)) != len(args.seeds) or args.out.exists():
        parser.error("Use unique seeds and a new --out directory")
    if args.device.startswith("cuda"):
        print(torch.cuda.get_device_name(args.device))
    tokenizer = Tokenizer.load(args.tokenizer)
    text = args.text.read_text(encoding="utf-8")
    train, valid, counts = dataset(text, tokenizer, args.radius)
    print(f"{len(train):,} training and {len(valid):,} held-out centers", flush=True)
    args.out.mkdir(parents=True)
    config = dict(vars(args), train_centers=len(train), valid_centers=len(valid),
                  text_hash=hashlib.sha256(text.encode()).hexdigest(),
                  tokenizer_hash=hashlib.sha256(args.tokenizer.read_bytes()).hexdigest(),
                  torch_version=torch.__version__)
    (args.out / "config.json").write_text(json.dumps(config, default=str, indent=2) + "\n")
    torch.save({"valid": valid, "counts": counts}, args.out / "evaluation.pt")
    train, valid = train.to(args.device), valid.to(args.device)
    for seed in args.seeds:
        for method in ("cbow", "skipgram"):
            train_one(args, train, valid, len(tokenizer.vocab), seed, method)


if __name__ == "__main__":
    main()
