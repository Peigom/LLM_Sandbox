"""Train the existing FinnishLM once through a shuffled, pretokenized corpus."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from model import FinnishLM
from optimizers import MyAdamW
from tokenizer import Tokenizer
from train import loss_for


def load_tokens(directory, name, info, vocab_size):
    """Verify while reading. Store IDs as int16 on GPU, converting batches to long."""
    path = directory / (name + ".bin")
    count = info[name + "_tokens"]
    if path.stat().st_size != count * 2 or vocab_size > 32768:
        raise ValueError(f"Unexpected size for {path}")
    data = torch.empty(count, device="cuda", dtype=torch.int16)
    digest = hashlib.sha256()
    offset = 0
    with path.open("rb") as f:
        while chunk := f.read(16 * 1024**2):
            digest.update(chunk)
            ids = np.frombuffer(chunk, dtype="<u2")
            if ids.max() >= vocab_size:
                raise ValueError("Invalid token ID")
            data[offset:offset + len(ids)] = torch.from_numpy(ids.astype(np.int16))
            offset += len(ids)
    if digest.hexdigest() != info[name + "_sha256"]:
        raise ValueError(f"Checksum failed for {path}")
    return data


def batch_from_blocks(data, blocks, positions):
    """Use each next-token target once. Mask only the incomplete final block."""
    width = positions.numel() - 1
    indices = blocks[:, None] * width + positions
    rows = data[indices.clamp_max(len(data) - 1)].long()
    targets = rows[:, 1:].masked_fill(indices[:, 1:] >= len(data), -100)
    return rows[:, :-1], targets


def schedule(step, total, peak):
    """Linear warmup followed by cosine decay to 10% of the peak rate."""
    warmup = max(1, min(800, total // 20))
    if step <= warmup:
        return peak * step / warmup
    fraction = (step - warmup) / (total - warmup)
    return peak * (0.55 + 0.45 * math.cos(math.pi * fraction))


@torch.no_grad()
def evaluate(model, tokens, blocks, positions, batch):
    model.eval()
    total = torch.zeros((), device=tokens.device, dtype=torch.float64)
    count = torch.zeros((), device=tokens.device, dtype=torch.long)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for chunk in blocks.split(batch):
            x, y = batch_from_blocks(tokens, chunk, positions)
            n = y.ne(-100).sum()
            total += loss_for(model, x, y).double() * n
            count += n
    model.train()
    return (total / count).item(), count.item()


@torch.no_grad()
def sample(model, tokenizer, prompt, length=80, seed=1234):
    model.eval()
    device = model.token.weight.device
    rng = torch.Generator(device=device).manual_seed(seed)
    ids = torch.tensor([tokenizer.encode(prompt)], device=device)
    for _ in range(length):
        logits = model(ids[:, -model.context:])[:, -1]
        logits[:, [tokenizer.PAD, tokenizer.BOS, tokenizer.EOS]] = -torch.inf
        scores, top = logits.topk(40)
        choice = torch.multinomial(F.softmax(scores / 0.8, dim=1), 1, generator=rng)
        ids = torch.cat((ids, top.gather(1, choice)), dim=1)
    model.train()
    return tokenizer.decode(ids[0].tolist(), errors="replace")


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def run(args):
    started = time.monotonic()
    info = json.loads((args.data / "manifest.json").read_text())
    tok_hash = hashlib.sha256(args.tokenizer.read_bytes()).hexdigest()
    if tok_hash != info["tokenizer_sha256"]:
        raise ValueError("Tokenizer differs from the one used for encoding")
    tokenizer = Tokenizer.load(args.tokenizer)
    vocab = len(tokenizer.vocab)
    torch.manual_seed(args.seed)
    model = FinnishLM(vocab, "15m").cuda()
    optimizer = MyAdamW(model.parameters(), lr=args.lr)
    train = load_tokens(args.data, "train", info, vocab)
    valid = load_tokens(args.data, "valid", info, vocab)
    width = model.context
    positions = torch.arange(width + 1, device="cuda")
    nblocks = math.ceil((len(train) - 1) / width)
    steps = math.ceil(nblocks / args.batch)
    # Generate exactly the same order if resuming a saved step.
    rng = torch.Generator(device="cuda").manual_seed(args.seed)
    order = torch.randperm(nblocks, generator=rng, device="cuda")
    dev_order = torch.randperm(math.ceil((len(valid) - 1) / width), generator=rng, device="cuda")
    probe = dev_order[:1024]
    config = dict(model="15m", parameters=sum(p.numel() for p in model.parameters()),
                  epochs=1, context=width, batch=args.batch, steps=steps, peak_lr=args.lr,
                  seed=args.seed, precision="bf16", optimizer="MyAdamW", vocabulary=vocab,
                  corpus=info, device=torch.cuda.get_device_name(), torch=str(torch.__version__))
    start_step, best, elapsed_before = 0, float("inf"), 0.0
    if args.resume:
        if json.loads((args.out / "config.json").read_text()) != config:
            raise ValueError("Resume configuration mismatch")
        saved = torch.load(args.out / "latest.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        start_step, best, elapsed_before = saved["step"], saved["best"], saved["seconds"]
        del saved
    else:
        args.out.mkdir(parents=True)
        write_json(args.out / "config.json", config)

    def report(step, **values):
        entry = dict(step=step, steps=steps, tokens=min(step * args.batch * width, len(train) - 1),
                     seconds=round(elapsed_before + time.monotonic() - started, 2), **values)
        line = json.dumps(entry, allow_nan=False)
        with (args.out / "metrics.jsonl").open("a") as log:
            print(line, file=log)
        print(line, flush=True)
        return entry

    print(json.dumps(config), flush=True)
    if start_step == 0:
        baseline, nv = evaluate(model, valid, probe, positions, args.batch)
        report(0, validation=baseline, validation_tokens=nv)

    interval_loss = torch.zeros((), device="cuda")
    interval_start = time.monotonic()
    last = start_step
    for step in range(start_step + 1, steps + 1):
        block_ids = order[(step - 1) * args.batch:step * args.batch]
        x, y = batch_from_blocks(train, block_ids, positions)
        lr = schedule(step, steps, args.lr)
        optimizer.param_groups[0]["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = loss_for(model, x, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        interval_loss += loss.detach()

        checkpoint = step == steps or step % args.save_every == 0 or step == 500
        if checkpoint or step % 500 == 0 or step == 50:
            avg = interval_loss.item() / (step - last)
            processed = min(step * args.batch * width, len(train) - 1) - last * args.batch * width
            stats = dict(train=avg, lr=lr, tokens_per_second=round(processed / (time.monotonic() - interval_start)))
            if checkpoint:
                score, nv = evaluate(model, valid, probe, positions, args.batch)
                stats.update(validation=score, validation_tokens=nv)
                improved = score < best
                best = min(best, score)
                params = dict(model=model.state_dict(), size="15m", step=step, steps=step,
                              tokenizer=tokenizer.to_dict(), validation=score)
                if improved:
                    torch.save(params, args.out / "best.tmp")
                    (args.out / "best.tmp").replace(args.out / "best.pt")
                torch.save(dict(**params, optimizer=optimizer.state_dict(), best=best,
                                seconds=elapsed_before + time.monotonic() - started), args.out / "latest.tmp")
                (args.out / "latest.tmp").replace(args.out / "latest.pt")
                if step == steps:
                    torch.save(params, args.out / "final.tmp")
                    (args.out / "final.tmp").replace(args.out / "final.pt")
            report(step, **stats)
            interval_loss.zero_()
            last = step
            interval_start = time.monotonic()

    # Evaluate the final state on every held-out next-token target.
    full, count = evaluate(model, valid, dev_order, positions, args.batch)
    assert count == len(valid) - 1
    prompts = ["Suomen pääkaupunki on", "Aamulla metsässä", "Kun koira", "Tänään on"]
    samples = [sample(model, tokenizer, prompt) for prompt in prompts]
    write_json(args.out / "samples.json", samples)
    result = report(steps, full_validation=full, perplexity=math.exp(full), validation_tokens=count,
                    best_probe=best, peak_gpu_bytes=torch.cuda.max_memory_allocated())
    write_json(args.out / "result.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/local/fin-bpe8192"))
    parser.add_argument("--tokenizer", type=Path, default=Path("finnish_bpe.json"))
    parser.add_argument("--out", type=Path, default=Path("checkpoints/fin-18m-epoch1"))
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.0006)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-every", type=int, default=2500)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.batch < 1 or args.save_every < 1 or args.lr <= 0:
        parser.error("Use positive --batch, --lr and --save-every values.")
    if (args.out.exists() and not args.resume) or (args.out / "result.json").exists():
        parser.error("Choose a new --out or resume an interrupted run with --resume.")
    run(args)
