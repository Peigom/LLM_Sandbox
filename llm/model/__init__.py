"""Model selection shared by training and checkpoint-based generation."""

from .llama import LlamaLM, SIZES as LLAMA_SIZES
from .model import FinnishLM, SIZES as ORIGINAL_SIZES
from .hybrid import HybridLM
from .recurrent import RecurrentLM

ARCHITECTURES = {
    "transformer": FinnishLM, "llama": LlamaLM,
    "hybrid": HybridLM, "recurrent": RecurrentLM,
}


def build_model(architecture, vocab_size, size, *, iterations=None):
    if architecture not in ARCHITECTURES:
        raise ValueError(f"Unknown architecture: {architecture}")
    sizes = ORIGINAL_SIZES if architecture == "transformer" else LLAMA_SIZES
    if size not in sizes:
        raise ValueError(f"Unsupported size {size} for {architecture}")
    if iterations is not None:
        if architecture != "recurrent":
            raise ValueError("Only the recurrent decoder supports iterations")
        return RecurrentLM(vocab_size, size, iterations)
    return ARCHITECTURES[architecture](vocab_size, size)
