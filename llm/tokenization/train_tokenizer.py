"""Learn a Finnish BPE vocabulary. The final 10% is reserved for evaluation."""

import argparse
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from llm.tokenization.tokenizer import DEFAULT_TOKENIZER, Tokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", type=Path, default=Path("data/local/suomi.txt"))
    parser.add_argument("--vocab-size", type=int, default=8192)
    parser.add_argument("--output", type=Path, default=DEFAULT_TOKENIZER)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new --output path to keep the existing tokenizer.")
    if not args.text.is_file():
        parser.error("Provide --text or run python -m llm.preprocessing.prepare_finnish first.")
    text = args.text.read_text(encoding="utf-8")
    split = int(len(text) * 0.9)
    train, valid = text[:split], text[split:]
    print("Corpus SHA-256:", sha256(text.encode("utf-8")).hexdigest())
    print(f"Training characters: {len(train):,}. Held out: {len(valid):,}.", flush=True)

    start = perf_counter()
    tokenizer = Tokenizer.train(train, args.vocab_size, progress=True)
    print(f"Training time: {perf_counter() - start:.1f} seconds", flush=True)
    ids = tokenizer.encode(valid)
    if tokenizer.decode(ids) != valid:
        raise RuntimeError("Held-out text failed to round-trip")
    print(f"Held out: {len(ids):,} tokens, {len(valid)/len(ids):.2f} characters/token")

    args.output.parent.mkdir(exist_ok=True, parents=True)
    tokenizer.save(args.output)
    restored = Tokenizer.load(args.output)
    if restored.to_dict() != tokenizer.to_dict():
        raise RuntimeError("Saved vocabulary differs from the learned vocabulary")
    print(f"Saved {len(restored.vocab):,} tokens to {args.output}")
    sample = "Koira juoksee metsässä."
    print(sample, restored.encode(sample))


if __name__ == "__main__":
    main()
