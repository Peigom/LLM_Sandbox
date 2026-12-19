"""Offline DPO from a Finnish SFT checkpoint, with in-memory reference scores."""

import argparse
import json
import math
from pathlib import Path
import random

import torch

from llm.model import build_model
from llm.preprocessing.prepare_dpo import OUTPUT, normalize
from llm.preprocessing.prepare_instruct import prompt_text
from llm.tokenization.tokenizer import Tokenizer
from llm.training.checkpoint import save_checkpoint, write_json
from llm.training.dpo_loss import dpo_loss, sequence_logps
from llm.training.optimizers import MyAdamW
from llm.training.scheduler import schedule
from llm.training.train_sft import collate


def load_pairs(path, tokenizer, context, seen):
    pairs = []
    with path.open(encoding="utf-8") as f:
        for index, line in enumerate(f, 1):
            row = json.loads(line)
            prefix = row["prefix"]
            key = normalize(row["question"])
            if (not key or key in seen or prefix[0] != tokenizer.BOS
                    or tokenizer.decode(prefix) != prompt_text(row["question"])
                    or normalize(row["chosen"]) == normalize(row["rejected"])):
                raise ValueError(f"{path}:{index} invalid or duplicate pair")
            seen.add(key)
            pair = []
            for name in ("chosen", "rejected"):
                answer = row[name + "_ids"]
                if (len(prefix) + len(answer) > context or len(answer) < 2
                        or answer[-1] != tokenizer.EOS or tokenizer.decode(answer) != row[name]):
                    raise ValueError(f"{path}:{index} invalid {name} tokens")
                pair.append((torch.tensor(prefix + answer), len(prefix)))
            pairs.append(pair)
    if not pairs:
        raise ValueError(f"Empty split: {path}")
    return pairs


def score(model, pairs, device, bf16):
    x, y = collate([example for pair in pairs for example in pair])
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
        logits = model(x.to(device))
    return sequence_logps(logits, y.to(device)).reshape(-1, 2)


@torch.no_grad()
def cache_reference(model, pairs, batch, device, bf16):
    # Before any updates the policy is the frozen SFT reference. Keep each
    # batch together so padding and numerical precision match during training.
    model.eval()
    batches = []
    for i in range(0, len(pairs), batch):
        group = pairs[i:i + batch]
        batches.append((group, score(model, group, device, bf16)))
        if (i // batch + 1) % 100 == 0:
            print(f"Reference: {min(i + batch, len(pairs))}/{len(pairs)}", flush=True)
    return batches


def metrics(loss, rewards):
    margin = rewards[:, 0] - rewards[:, 1]
    return dict(loss=loss, chosen=rewards[:, 0].mean().item(),
                rejected=rewards[:, 1].mean().item(), margin=margin.mean().item(),
                accuracy=(margin > 0).float().mean().item())


@torch.no_grad()
def validate(model, batches, device, bf16, beta):
    model.eval()
    total = 0
    rewards = []
    for pairs, ref in batches:
        loss, reward = dpo_loss(score(model, pairs, device, bf16), ref, beta)
        total += loss.item() * len(pairs)
        rewards.append(reward)
    rewards = torch.cat(rewards)
    return metrics(total / len(rewards), rewards)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/llama-120m-sft/best.pt"))
    parser.add_argument("--data", type=Path, default=OUTPUT)
    parser.add_argument("--output", type=Path, default=Path("checkpoints/llama-120m-dpo"))
    parser.add_argument("--batch", type=int, default=8, help="Preference pairs per update")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-6)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if min(args.batch, args.epochs) < 1 or not all(0 < x < math.inf for x in (args.lr, args.beta)):
        parser.error("Use positive batch, epochs, learning rate and beta")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Choose an empty --output directory")
    device = torch.device(args.device)
    bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    saved = torch.load(args.checkpoint, weights_only=True, map_location="cpu", mmap=True)
    if saved["architecture"] != "llama" or not saved.get("sft"):
        parser.error("Expected a Llama SFT checkpoint")
    tokenizer = Tokenizer(saved["tokenizer"]["merges"])
    model = build_model("llama", len(tokenizer.vocab), saved["size"], qk_norm=saved.get("qk_norm", False))
    model.load_state_dict(saved["model"])
    model.to(device)
    seen = set()
    train, valid = [load_pairs(args.data / f"{name}.jsonl", tokenizer, model.context, seen)
                    for name in ("train", "validation")]
    rng.shuffle(train)
    steps = math.ceil(len(train) / args.batch) * args.epochs
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(train_pairs=len(train), validation_pairs=len(valid), bf16=bf16, steps=steps)
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "config.json", config)
    print(config, flush=True)

    def log(**values):
        line = json.dumps(values, allow_nan=False)
        print(line, flush=True)
        with (args.output / "metrics.jsonl").open("a") as f:
            print(line, file=f)

    print("Caching SFT reference scores", flush=True)
    train = cache_reference(model, train, args.batch, device, bf16)
    valid = cache_reference(model, valid, args.batch, device, bf16)
    optimizer = MyAdamW(model.parameters(), lr=args.lr)
    step = 0
    best = math.inf
    for epoch in range(1, args.epochs + 1):
        model.train()
        rng.shuffle(train)
        running = []
        total = count = 0
        for pairs, ref in train:
            step += 1
            lr = schedule(step, steps, args.lr)
            optimizer.param_groups[0]["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            loss, reward = dpo_loss(score(model, pairs, device, bf16), ref, args.beta)
            if step == 1 and not math.isclose(loss.item(), math.log(2), abs_tol=1e-4):
                raise ValueError("Initial policy and reference scores disagree")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            running.append(reward)
            total += loss.item() * len(pairs)
            count += len(pairs)
            if step == 1 or step % 50 == 0 or count == config["train_pairs"]:
                log(epoch=epoch, step=step, lr=lr, train=metrics(total / count, torch.cat(running)))
        result = validate(model, valid, device, bf16, args.beta)
        log(epoch=epoch, step=step, validation=result)
        state = dict(architecture="llama", size=saved["size"], tokenizer=saved["tokenizer"],
                     qk_norm=saved.get("qk_norm", False), model=model.state_dict(), sft=True,
                     dpo=True, epoch=epoch, step=step, steps=steps, validation=result["loss"])
        if result["loss"] < best:
            save_checkpoint(args.output / "best.pt", state)
            best = result["loss"]
        if epoch == args.epochs:
            save_checkpoint(args.output / "final.pt", state)


if __name__ == "__main__":
    main()
