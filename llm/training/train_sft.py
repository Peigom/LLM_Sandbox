"""Full-parameter Finnish instruction tuning from a pretrained Llama checkpoint."""

import argparse
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from llm.model import build_model
from llm.preprocessing.prepare_instruct import prompt_text
from llm.tokenization.tokenizer import Tokenizer
from llm.training.checkpoint import save_checkpoint, write_json
from llm.training.optimizers import MyAdamW
from llm.training.scheduler import schedule


def load_split(path, tokenizer, context):
    examples = []
    with path.open(encoding="utf-8") as source:
        for index, line in enumerate(source, 1):
            row = json.loads(line)
            ids, start = row["input_ids"], row["answer_start"]
            if not (1 < start < len(ids) - 1 and len(ids) <= context + 1
                    and ids[0] == tokenizer.BOS and ids[-1] == tokenizer.EOS
                    and tokenizer.decode(ids[:start]) == prompt_text(row["question"])
                    and tokenizer.decode(ids[start:]) == row["answer"]):
                raise ValueError(f"{path}:{index} incompatible tokens or answer boundary")
            examples.append((torch.tensor(ids), start))
    if not examples:
        raise ValueError(f"Empty split: {path}")
    return examples


def collate(examples):
    width = max(len(ids) for ids, _ in examples) - 1
    inputs = torch.full((len(examples), width), Tokenizer.PAD)
    targets = torch.full_like(inputs, -100)
    for i, (ids, start) in enumerate(examples):
        inputs[i, :len(ids) - 1] = ids[:-1]
        # The last prompt position predicts the first answer token.
        targets[i, start - 1:len(ids) - 1] = ids[start:]
    return inputs, targets


def loss_for_batch(model, batch, device, bf16):
    inputs, targets = batch
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
        logits = model(inputs.to(device))
        return F.cross_entropy(logits.flatten(0, 1), targets.to(device).flatten(),
                               ignore_index=-100)


@torch.no_grad()
def validate(model, loader, device, bf16):
    model.eval()
    total = tokens = 0
    for batch in loader:
        count = (batch[1] != -100).sum().item()
        total += loss_for_batch(model, batch, device, bf16).item() * count
        tokens += count
    model.train()
    if not math.isfinite(total):
        raise FloatingPointError("Non-finite validation loss")
    return total / tokens


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/llama-120m/final.pt"))
    parser.add_argument("--data", type=Path, default=Path("data/local/instruct-fi"))
    parser.add_argument("--output", type=Path, default=Path("checkpoints/llama-120m-sft"))
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if min(args.epochs, args.batch) < 1 or not (0 < args.lr < math.inf):
        parser.error("Use positive epochs, batch size and finite learning rate")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Output directory is not empty. Choose a fresh --output directory.")
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    saved = torch.load(args.checkpoint, weights_only=True, map_location="cpu", mmap=True)
    if saved["architecture"] != "llama":
        parser.error("Expected a Llama checkpoint")
    tokenizer = Tokenizer(saved["tokenizer"]["merges"])
    model = build_model("llama", len(tokenizer.vocab), saved["size"],
                        qk_norm=saved.get("qk_norm", False))
    model.load_state_dict(saved["model"])
    model.to(device)
    optimizer = MyAdamW(model.parameters(), lr=args.lr)

    def loader(split):
        data = load_split(args.data / f"{split}.jsonl", tokenizer, model.context)
        return DataLoader(data, batch_size=args.batch, shuffle=split == "train", collate_fn=collate)

    print(f"Checking SFT examples against {args.checkpoint}", flush=True)
    train, valid = loader("train"), loader("validation")
    steps = args.epochs * len(train)
    args.output.mkdir(parents=True, exist_ok=True)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(steps=steps, bf16=bf16, train_rows=len(train.dataset),
                  validation_rows=len(valid.dataset))
    write_json(args.output / "config.json", config)
    print(config, flush=True)

    def log(**metrics):
        line = json.dumps(metrics, allow_nan=False)
        print(line, flush=True)
        with (args.output / "metrics.jsonl").open("a") as f:
            print(line, file=f)

    log(epoch=0, step=0, validation=validate(model, valid, device, bf16))
    best = math.inf
    step = 0
    for epoch in range(1, args.epochs + 1):
        total = tokens = 0
        for batch in train:
            step += 1
            lr = schedule(step, steps, args.lr)
            optimizer.param_groups[0]["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            loss = loss_for_batch(model, batch, device, bf16)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            count = (batch[1] != -100).sum().item()
            total += loss.item() * count
            tokens += count
            if step == 1 or step % 50 == 0:
                log(epoch=epoch, step=step, steps=steps, train=total / tokens, lr=lr)

        score = validate(model, valid, device, bf16)
        log(epoch=epoch, step=step, train=total / tokens, validation=score)
        state = dict(architecture="llama", size=saved["size"], tokenizer=saved["tokenizer"],
                     qk_norm=saved.get("qk_norm", False), model=model.state_dict(),
                     step=step, steps=steps, epoch=epoch, validation=score, sft=True)
        if score < best:
            save_checkpoint(args.output / "best.pt", state)
            best = score
        if epoch == args.epochs:
            save_checkpoint(args.output / "final.pt", state)
    print(f"Best SFT validation loss {best:.4f} saved in {args.output / 'best.pt'}")


if __name__ == "__main__":
    main()
