"""Train a Finnish language model with character IDs or a learned BPE vocabulary."""

import argparse
from pathlib import Path

import torch
from torch.nn import functional as F

from model import FinnishLM, SIZES
from optimizers import MyAdamW, MySGD
from tokenizer import Tokenizer


def make_batch(tokens, context, batch_size, device):
    start = torch.randint(len(tokens) - context, (batch_size, 1))
    window = tokens[start + torch.arange(context + 1)].to(device)
    return window[:, :-1], window[:, 1:]  # "koi" predicts "oir"


def loss_for(model, inputs, targets):
    scores = model(inputs)
    return F.cross_entropy(scores.flatten(0, 1), targets.reshape(-1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", type=Path, default=Path(__file__).with_name("finnish.txt"))
    parser.add_argument("--tokenizer", type=Path, help="BPE JSON file (default: character IDs)")
    parser.add_argument("--size", choices=SIZES, default="tiny")
    parser.add_argument("--optimizer", choices=["sgd", "momentum", "adamw"], default="adamw")
    parser.add_argument("--lr", type=float)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--prompt", default="Koira")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--save", type=Path, help="Optional new checkpoint path")
    args = parser.parse_args()
    if args.batch < 1 or args.steps < 1 or not args.prompt:
        parser.error("Use positive batch and step counts and a nonempty prompt.")
    if args.save and args.save.exists():
        parser.error("Checkpoint already exists. Choose a new path.")

    torch.manual_seed(42)
    text = args.text.read_text(encoding="utf-8")
    # Split before BPE so a token cannot straddle the validation boundary.
    split = int(len(text) * 0.9)
    if args.tokenizer:
        tokenizer = Tokenizer.load(args.tokenizer)
        encode = tokenizer.encode
        vocab_size = len(tokenizer.vocab)
        token_info = {"tokenizer": tokenizer.to_dict()}
        banned = (tokenizer.PAD, tokenizer.BOS, tokenizer.EOS)

        def decode(ids):
            # Sampling can end mid-character or produce invalid byte sequences.
            return tokenizer.decode(ids, errors="replace")
    else:
        alphabet = sorted(set(text))
        index = {char: i for i, char in enumerate(alphabet)}
        if not set(args.prompt).issubset(index):
            parser.error("Use a prompt containing only characters in your text.")
        vocab_size = len(alphabet)
        token_info = {"alphabet": alphabet}
        banned = ()

        def encode(string):
            return [index[c] for c in string]

        def decode(ids):
            return "".join(alphabet[i] for i in ids)

    train = torch.tensor(encode(text[:split]), dtype=torch.long)
    valid = torch.tensor(encode(text[split:]), dtype=torch.long)
    context = SIZES[args.size][0]
    if min(len(train), len(valid)) <= context:
        parser.error(f"Each split needs at least {context + 1} tokens. Use a larger --text file.")
    model = FinnishLM(vocab_size, args.size).to(args.device)
    print(f"{sum(p.numel() for p in model.parameters()):,} parameters on {args.device}")
    print(f"{len(train):,} training tokens, {len(valid):,} validation, {vocab_size:,} symbols")

    if args.optimizer == "adamw":
        lr = args.lr if args.lr is not None else (0.001 if args.size == "tiny" else 0.0003)
        optimizer = MyAdamW(model.parameters(), lr=lr)
    else:
        lr = args.lr if args.lr is not None else 0.03
        optimizer = MySGD(model.parameters(), lr=lr, momentum=0.9 if args.optimizer == "momentum" else 0)

    # Reuse the same windows so the loss readings can be compared over time.
    evaluation = [make_batch(part, context, args.batch, args.device) for part in (train, valid)]
    for step in range(args.steps + 1):
        if step % max(1, args.steps // 5) == 0 or step == args.steps:
            model.eval()
            with torch.no_grad():
                tr, val = [loss_for(model, *pair).item() for pair in evaluation]
            print(f"Step {step:5d}   train {tr:.4f}   validation {val:.4f}")
            model.train()
        if step == args.steps:
            break

        x, y = make_batch(train, context, args.batch, args.device)
        optimizer.zero_grad(set_to_none=True)
        loss = loss_for(model, x, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()

    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        with args.save.open("xb") as file:
            torch.save(dict(model=model.state_dict(), size=args.size, **token_info,
                            optimizer=optimizer.state_dict(), method=args.optimizer, steps=args.steps), file)
    model.eval()
    prompt = torch.tensor([encode(args.prompt)], device=args.device)
    sample = model.generate(prompt, 100, banned=banned)[0].tolist()
    print("\n" + decode(sample))


if __name__ == "__main__":
    main()
