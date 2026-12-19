"""Generate text from a saved Transformer without loading the corpus."""

import argparse
from pathlib import Path

import torch

from llm.inference.generate import sample
from llm.model import build_model
from llm.preprocessing.prepare_instruct import prompt_text
from llm.tokenization.tokenizer import Tokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt", nargs="?", default="Aamulla metsässä")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/fin-18m-epoch1/best.pt"))
    parser.add_argument("--length", type=int, default=100)
    parser.add_argument("--stop-at-eos", action="store_true",
                        help="Allow EOS to end generation before the length limit")
    parser.add_argument("--iterations", type=int, help="Override the saved recurrent pass count")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if not args.prompt or args.length < 1:
        parser.error("Use a nonempty prompt and positive --length")
    saved = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    tokenizer = Tokenizer(saved["tokenizer"]["merges"])
    architecture = saved.get("architecture", "transformer")
    iterations = saved.get("iterations") if args.iterations is None else args.iterations
    if iterations is not None and (iterations < 1 or architecture != "recurrent"):
        parser.error("--iterations needs a recurrent model and a positive count.")
    model = build_model(architecture, len(tokenizer.vocab), saved["size"], iterations=iterations,
                        qk_norm=saved.get("qk_norm", False))
    model.load_state_dict(saved["model"])
    model.to(args.device)
    instruct = saved.get("sft", False)
    prompt = prompt_text(args.prompt) if instruct else args.prompt
    print(sample(model, tokenizer, prompt, args.length, args.seed,
                 stop_at_eos=instruct or args.stop_at_eos, bos=instruct))


if __name__ == "__main__":
    main()
