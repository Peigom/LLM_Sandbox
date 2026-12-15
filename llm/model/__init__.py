"""Model selection shared by training and checkpoint-based generation."""

from .llama import LlamaLM
from .model import FinnishLM

ARCHITECTURES = {"transformer": FinnishLM, "llama": LlamaLM}


def build_model(architecture, vocab_size, size):
    if architecture not in ARCHITECTURES:
        raise ValueError(f"Unknown architecture: {architecture}")
    return ARCHITECTURES[architecture](vocab_size, size)
