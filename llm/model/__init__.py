"""Model selection shared by training and checkpoint-based generation."""

from .llama import LlamaLM, SIZES as LLAMA_SIZES
from .model import FinnishLM, SIZES as ORIGINAL_SIZES
from .hybrid import HybridLM
from .layers.qk_norm import QueryKey
from .recurrent import RecurrentLM

ARCHITECTURES = {
    "transformer": FinnishLM, "llama": LlamaLM,
    "hybrid": HybridLM, "recurrent": RecurrentLM,
}


def build_model(architecture, vocab_size, size, *, iterations=None, qk_norm=False):
    if architecture not in ARCHITECTURES:
        raise ValueError(f"Unknown architecture: {architecture}")
    sizes = ORIGINAL_SIZES if architecture == "transformer" else LLAMA_SIZES
    if size not in sizes:
        raise ValueError(f"Unsupported size {size} for {architecture}")
    if iterations is not None:
        if architecture != "recurrent":
            raise ValueError("Only the recurrent decoder supports iterations")
        model = RecurrentLM(vocab_size, size, iterations)
    else:
        model = ARCHITECTURES[architecture](vocab_size, size)
    if qk_norm:
        for module in model.modules():
            if isinstance(module, QueryKey):
                module.enable_norm()
    return model
