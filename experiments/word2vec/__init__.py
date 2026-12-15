"""Utilities shared by the standalone Word2Vec experiments."""

import hashlib
from pathlib import Path

from llm.tokenization.tokenizer import DEFAULT_TOKENIZER, Tokenizer


def checkpoint_tokenizer(config):
    path = Path(config["tokenizer"])
    # Earlier runs recorded the vocabulary at the project root.
    if path == Path("finnish_bpe.json") and not path.exists():
        path = DEFAULT_TOKENIZER
    if hashlib.sha256(path.read_bytes()).hexdigest() != config["tokenizer_hash"]:
        raise ValueError("Tokenizer differs from the training run")
    return Tokenizer.load(path)
