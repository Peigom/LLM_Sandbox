"""Train a decoder over reshuffled passes through a pretokenized corpus."""

import argparse
import gc
from datetime import datetime, timedelta
import hashlib
import json
import math
from pathlib import Path
import signal
import subprocess
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

from llm.inference.generate import sample
from llm.model import ARCHITECTURES, LLAMA_SIZES, ORIGINAL_SIZES, build_model
from llm.tokenization.tokenizer import DEFAULT_TOKENIZER, Tokenizer
from llm.training.checkpoint import check_architecture, load_best, save_checkpoint, write_json
from llm.training.optimizers import MyAdamW
from llm.training.scheduler import schedule
from llm.training.stability import collect_attention, next_bad_probes, summarize_attention


def loss_for(model, inputs, targets):
    scores = model(inputs)
    return F.cross_entropy(scores.flatten(0, 1), targets.reshape(-1))


def load_tokens(directory, name, info, vocab_size, device="cuda", *, mmap=False):
    """Verify uint16 files, then use private CPU mappings or resident device tensors."""
    path = directory / (name + ".bin")
    count = info[name + "_tokens"]
    if path.stat().st_size != count * 2 or vocab_size > 32768:
        raise ValueError(f"Unexpected size for {path}")
    if mmap and sys.byteorder != "little":
        raise ValueError("Mapped uint16 data requires a little-endian host")
    if not mmap:
        data = torch.empty(count, device=device, dtype=torch.int16)
    digest = hashlib.sha256()
    offset = 0
    with path.open("rb") as f:
        while chunk := f.read(16 * 1024**2):
            digest.update(chunk)
            ids = np.frombuffer(chunk, dtype="<u2")
            if ids.max() >= vocab_size:
                raise ValueError("Invalid token ID")
            if not mmap:
                data[offset:offset + len(ids)] = torch.from_numpy(ids.astype(np.int16))
            offset += len(ids)
    if digest.hexdigest() != info[name + "_sha256"]:
        raise ValueError(f"Checksum failed for {path}")
    if mmap:
        return torch.from_file(str(path), shared=False, size=count, dtype=torch.int16)
    return data


def batch_from_blocks(data, blocks, positions):
    """Use each next-token target once. Mask only the incomplete final block."""
    width = positions.numel() - 1
    # Preserve the original device RNG and permutation on resume. Gather
    # only active rows from the CPU mapping before widening on the GPU.
    indices = blocks.to(data.device)[:, None] * width + positions.to(data.device)
    rows = data[indices.clamp_max(len(data) - 1)].to(positions.device).long()
    targets = rows[:, 1:].masked_fill((indices[:, 1:] >= len(data)).to(positions.device), -100)
    return rows[:, :-1], targets


def backward_batch(model, x, y, micro_batch):
    """Accumulate one update, weighting each unmasked target equally."""
    count = y.ne(-100).sum()
    total = torch.zeros((), device=y.device)
    for inputs, targets in zip(x.split(micro_batch), y.split(micro_batch)):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
            scores = model(inputs)
            loss = F.cross_entropy(scores.flatten(0, 1), targets.reshape(-1),
                                   reduction="sum") / count
            del scores
        loss.backward()
        total += loss.detach()
    return total


@torch.no_grad()
def evaluate(model, tokens, blocks, positions, batch, check_stop, diagnostics=None):
    model.eval()
    total = torch.zeros((), device=positions.device, dtype=torch.float64)
    count = torch.zeros((), device=positions.device, dtype=torch.long)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=positions.is_cuda):
        for index, chunk in enumerate(blocks.split(batch)):
            check_stop()
            x, y = batch_from_blocks(tokens, chunk, positions)
            n = y.ne(-100).sum()
            if index == 0 and diagnostics is not None:
                with collect_attention(model) as rows:
                    loss = loss_for(model, x, y)
                diagnostics.extend(summarize_attention(model, rows))
            else:
                loss = loss_for(model, x, y)
            total += loss.double() * n
            count += n
    model.train()
    return (total / count).item(), count.item()


def gpu_temperature():
    try:
        value = subprocess.check_output(
            ["nvidia-smi", "--id=0", "--query-gpu=temperature.gpu",
             "--format=csv,noheader,nounits"], text=True, timeout=3
        )
        return int(value)
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def next_deadline(clock, now):
    hour, minute = map(int, clock.split(":"))
    target = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
    if target <= now:
        target += timedelta(days=1)
    return target


class PauseTraining(Exception):
    """Raised only between complete optimizer steps or during evaluation."""


def run(args):
    started = time.monotonic()
    stop_reason = None

    def request_stop(signum, frame):
        nonlocal stop_reason
        stop_reason = signal.Signals(signum).name

    def check_stop():
        if stop_reason:
            raise PauseTraining(stop_reason)
        if args.stop_at is not None and datetime.now() >= args.stop_at:
            raise PauseTraining("deadline")

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    if args.stop_at:
        print(f"Will pause at {args.stop_at} local time if still running.", flush=True)

    info = json.loads((args.data / "manifest.json").read_text())
    tok_hash = hashlib.sha256(args.tokenizer.read_bytes()).hexdigest()
    if tok_hash != info["tokenizer_sha256"]:
        raise ValueError("Tokenizer differs from the one used for encoding")
    tokenizer = Tokenizer.load(args.tokenizer)
    vocab = len(tokenizer.vocab)
    torch.manual_seed(args.seed)
    device = args.device
    model = build_model(args.architecture, vocab, args.size, iterations=args.iterations,
                        qk_norm=args.qk_norm).to(device)
    if args.gradient_checkpointing:
        model.enable_gradient_checkpointing()
    # Preserve the single optimizer group for legacy checkpoints.
    params = model.parameters()
    if args.qk_norm:
        params = [{"params": [p for p in model.parameters() if p.ndim >= 2]},
                  {"params": [p for p in model.parameters() if p.ndim < 2], "weight_decay": 0.0}]
    optimizer = MyAdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    width = model.context
    nblocks = math.ceil((info["train_tokens"] - 1) / width)
    per_epoch = math.ceil(nblocks / args.batch)
    steps = per_epoch * args.epochs
    warmup = args.warmup if args.warmup is not None else max(1, min(800, steps // 20))
    config = dict(architecture=args.architecture, model=args.size,
                  parameters=sum(p.numel() for p in model.parameters()),
                  epochs=args.epochs, context=width, batch=args.batch, steps=steps,
                  peak_lr=args.lr, warmup=warmup, seed=args.seed,
                  precision="bf16" if device == "cuda" else "fp32",
                  optimizer="MyAdamW", vocabulary=vocab, corpus=info,
                  device=torch.cuda.get_device_name() if device == "cuda" else "cpu",
                  torch=str(torch.__version__))
    config.update(qk_norm=args.qk_norm, weight_decay=args.weight_decay,
                  pause_threshold=args.pause_threshold)
    if args.iterations is not None:
        config["iterations"] = args.iterations
    step, completed, best, elapsed_before = 0, 0, float("inf"), 0.0
    latest = args.out / "latest.pt"
    bad_probes = 0
    if args.from_best:
        step, best = load_best(args.from_best, model, tokenizer, config)
        completed = step // per_epoch
        config.update(from_best=str(args.from_best), schedule_start=step)
        print(f"Starting from {args.from_best} at step {step}/{steps} with fresh optimizer",
              flush=True)
    elif args.resume:
        previous = json.loads((args.out / "config.json").read_text())
        previous.setdefault("architecture", "transformer")
        previous.setdefault("qk_norm", False)
        previous.setdefault("weight_decay", 0.01)
        previous.setdefault("pause_threshold", 0.20)
        previous.setdefault("warmup", max(1, min(800, previous["steps"] // 20)))
        if "from_best" in previous:
            config.update(from_best=previous["from_best"], schedule_start=previous["schedule_start"])
        if previous != config:
            raise ValueError("Resume configuration mismatch")
        if latest.exists():
            saved = torch.load(latest, map_location="cpu", weights_only=True, mmap=True)
            check_architecture(saved, config)
            model.load_state_dict(saved["model"])
            optimizer.load_state_dict(saved["optimizer"])
            step, best, elapsed_before = saved["step"], saved["best"], saved["seconds"]
            completed = saved.get("completed_epochs", 0)
            bad_probes = saved.get("bad_probes", 0)
            del saved
            print(f"Resuming after step {step}/{steps}", flush=True)
        elif "from_best" in config or (args.out / "best.pt").exists():
            raise ValueError("Missing latest.pt with optimizer state")
        else:
            print("No checkpoint yet. Restarting at step 0.", flush=True)

    start = config.get("schedule_start", 0)
    if warmup > steps - start:
        raise ValueError("Warmup exceeds remaining steps")

    # Micro-batching can change on resume without changing the update schedule.
    print(json.dumps(dict(config, mmap=args.mmap, micro_batch=args.micro_batch,
                          gradient_checkpointing=args.gradient_checkpointing)), flush=True)
    train = load_tokens(args.data, "train", info, vocab, device, mmap=args.mmap)
    valid = load_tokens(args.data, "valid", info, vocab, device, mmap=args.mmap)
    positions = torch.arange(width + 1, device=device)
    if not args.resume:
        args.out.mkdir(parents=True)

    # Keep the original first-epoch permutation and fixed validation probe.
    rng = torch.Generator(device=device).manual_seed(args.seed)
    order = torch.randperm(nblocks, generator=rng, device=device)
    dev_order = torch.randperm(math.ceil((len(valid) - 1) / width), generator=rng, device=device)
    probe = dev_order[:1024]

    def token_count(update):
        epochs, partial = divmod(update, per_epoch)
        return epochs * (len(train) - 1) + partial * args.batch * width

    def elapsed():
        return elapsed_before + time.monotonic() - started

    def log_memory(phase, **extra):
        if device != "cuda":
            return
        stats = torch.cuda.memory_stats()
        free, capacity = torch.cuda.mem_get_info()
        allocated = stats["allocated_bytes.all.current"]
        reserved = stats["reserved_bytes.all.current"]
        entry = dict(step=step, seconds=round(elapsed(), 2), phase=phase,
                     allocated_bytes=allocated, reserved_bytes=reserved,
                     unused_reserved_bytes=reserved - allocated,
                     peak_allocated_bytes=stats["allocated_bytes.all.peak"],
                     live_allocations=stats["allocation.all.current"],
                     allocation_retries=stats["num_alloc_retries"],
                     device_free_bytes=free, outside_allocator_bytes=capacity - free - reserved,
                     **extra)
        line = json.dumps(entry)
        with (args.out / "memory.jsonl").open("a") as log:
            print(line, file=log)
        print(line, flush=True)

    def report(**values):
        entry = dict(epoch=epoch, step=step, steps=steps, tokens=token_count(step),
                     seconds=round(elapsed(), 2),
                     gpu_temp_c=gpu_temperature() if device == "cuda" else None, **values)
        line = json.dumps(entry, allow_nan=False)
        with (args.out / "metrics.jsonl").open("a") as log:
            print(line, file=log)
        print(line, flush=True)
        return entry

    def validate_probe():
        diagnostics = []
        score, count = evaluate(model, valid, probe, positions, args.micro_batch,
                                check_stop, diagnostics)
        if not math.isfinite(score):
            raise FloatingPointError("Non-finite validation loss")
        with (args.out / "attention.jsonl").open("a") as log:
            print(json.dumps(dict(step=step, layers=diagnostics), allow_nan=False), file=log)
        return score, count

    def weights(score):
        state = dict(model=model.state_dict(), architecture=args.architecture, qk_norm=args.qk_norm,
                     size=args.size, step=step, steps=step,
                     tokenizer=tokenizer.to_dict(), validation=score)
        if args.iterations is not None:
            state["iterations"] = args.iterations
        return state

    def save_latest(score=None, *, improved=False):
        save_checkpoint(latest, dict(**weights(score), optimizer=optimizer.state_dict(),
                                     best=best, seconds=elapsed(), completed_epochs=completed,
                                     bad_probes=bad_probes))
        # latest.pt is replaced atomically, so links keep the old contents.
        if improved:
            tmp = args.out / "best.link"
            tmp.unlink(missing_ok=True)
            tmp.hardlink_to(latest)
            tmp.replace(args.out / "best.pt")
        if score is not None and step % 10000 == 0:
            (args.out / f"step-{step}.pt").hardlink_to(latest)

    if not args.resume:
        if args.from_best:
            save_latest(best, improved=True)
        write_json(args.out / "config.json", config)

    epoch = completed + 1
    resume_step = step
    phase = "startup"
    try:
        log_memory(phase)
        check_stop()
        if step == 0:
            phase = "baseline"
            baseline, nv = validate_probe()
            report(validation=baseline, validation_tokens=nv)

        for epoch in range(completed + 1, args.epochs + 1):
            # Reconstruct the same order on resume without replaying earlier epochs.
            if epoch > 1:
                rng.manual_seed(args.seed + epoch - 1)
                order = torch.randperm(nblocks, generator=rng, device=device)

            interval_loss = torch.zeros((), device=device)
            grad_sum = torch.zeros((), device=device)
            grad_max = torch.zeros((), device=device)
            interval_start = time.monotonic()
            last = step
            while step < epoch * per_epoch:
                phase = "batch"
                check_stop()
                offset = (step % per_epoch) * args.batch
                x, y = batch_from_blocks(train, order[offset:offset + args.batch], positions)
                lr = schedule(step + 1 - start, steps - start, args.lr, warmup)
                for group in optimizer.param_groups:
                    group["lr"] = lr
                optimizer.zero_grad(set_to_none=True)
                phase = "forward_backward"
                loss = backward_batch(model, x, y, args.micro_batch)
                phase = "optimizer"
                grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                grad_sum += grad
                grad_max = torch.maximum(grad_max, grad)
                optimizer.step()
                step += 1
                interval_loss += loss
                if step == resume_step + 1 or step % 100 == 0:
                    log_memory("after_update")

                checkpoint = (step == epoch * per_epoch or step % args.save_every == 0
                              or step % 10000 == 0 or step == start + 500)
                if checkpoint or step % 500 == 0 or step == start + 50:
                    avg = interval_loss.item() / (step - last)
                    processed = token_count(step) - token_count(last)
                    speed = processed / (time.monotonic() - interval_start)
                    stats = dict(train=avg, lr=lr, tokens_per_second=round(speed),
                                 grad_norm_mean=grad_sum.item() / (step - last),
                                 grad_norm_max=grad_max.item())
                    if checkpoint:
                        phase = "validation"
                        log_memory("before_validation")
                        score, nv = validate_probe()
                        log_memory("after_validation")
                        stats.update(validation=score, validation_tokens=nv)
                        improved = score < best
                        best = min(best, score)
                        if args.qk_norm or start:
                            bad_probes = next_bad_probes(score, best, bad_probes, args.pause_threshold)
                            stats.update(bad_probes=bad_probes, best_probe=best)
                        phase = "checkpoint"
                        save_latest(score, improved=improved)
                        log_memory("after_checkpoint")
                        if device == "cuda":
                            # Measure tensors held by unreachable Python reference cycles.
                            log_memory("after_gc", collected_objects=gc.collect())
                    report(**stats)
                    if checkpoint and bad_probes >= 3:
                        report(paused=f"Three validation losses more than {args.pause_threshold:.1%} above best")
                        return
                    interval_loss.zero_()
                    grad_sum.zero_()
                    grad_max.zero_()
                    last = step
                    interval_start = time.monotonic()

            # Resume here if interrupted after training but before validation finished.
            phase = "full_validation"
            log_memory("before_full_validation")
            full, count = evaluate(model, valid, dev_order, positions, args.micro_batch, check_stop)
            log_memory("after_full_validation")
            phase = "sampling"
            assert count == len(valid) - 1
            samples = []
            prompts = ["Suomen pääkaupunki on", "Aamulla metsässä", "Kun koira", "Tänään on"]
            if info.get("languages") == ["fi", "en"]:
                prompts.extend(["The capital of Finland is", "In the morning sunlight"])
            for prompt in prompts:
                check_stop()
                samples.append(sample(model, tokenizer, prompt))
            log_memory("after_sampling")
            phase = "epoch_save"
            write_json(args.out / f"samples-{epoch}.json", samples)
            result = report(full_validation=full, perplexity=math.exp(full), validation_tokens=count,
                            best_probe=best,
                            peak_gpu_bytes=torch.cuda.max_memory_allocated() if device == "cuda" else 0)
            write_json(args.out / f"epoch-{epoch}.json", result)
            if epoch == args.epochs:
                save_checkpoint(args.out / "final.pt", weights(full))
                write_json(args.out / "samples.json", samples)
                write_json(args.out / "result.json", result)
            else:
                completed = epoch
                save_latest()
    except torch.cuda.OutOfMemoryError:
        if device == "cuda":
            log_memory("oom", failed_phase=phase)
        raise
    except PauseTraining as reason:
        save_latest()
        report(paused=str(reason))


def default_corpus(architecture, size):
    if architecture == "llama" and size == "120m":
        return Path("data/local/fin-bpe16384"), DEFAULT_TOKENIZER.with_name("finnish_bpe16384.json")
    return Path("data/local/fin-bpe8192"), DEFAULT_TOKENIZER


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--architecture", choices=ARCHITECTURES, default="transformer")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--size", choices=LLAMA_SIZES, default="15m")
    parser.add_argument("--iterations", type=int, help="Recurrent stack passes (default 2)")
    parser.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction,
                        help="Recompute decoder blocks during backward (default on for 300m/500m)")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--warmup", type=int, help="Linear warmup steps across the whole run")
    parser.add_argument("--stop-at", metavar="HH:MM", help="Pause at the next local HH:MM")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--mmap", action="store_true", help="Keep token files mapped on CPU")
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--micro-batch", type=int,
                        help="Sequences per pass (1 for 300m/500m, otherwise --batch)")
    parser.add_argument("--qk-norm", action="store_true",
                        help="Apply per-head RMSNorm to queries and keys in full attention")
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--pause-threshold", type=float,
                        help="Fraction above best probe for three consecutive probes (QK or recovery)")
    parser.add_argument("--lr", type=float, default=0.0006)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-every", type=int, default=2500)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--from-best", type=Path,
                      help="Start a new output directory at the saved step with a fresh optimizer")
    args = parser.parse_args()
    data, tokenizer = default_corpus(args.architecture, args.size)
    args.data = args.data or data
    args.tokenizer = args.tokenizer or tokenizer
    if args.pause_threshold is None:
        args.pause_threshold = 0.05 if args.qk_norm else 0.20
    if not math.isfinite(args.weight_decay) or args.weight_decay < 0:
        parser.error("--weight-decay must be finite and nonnegative.")
    if not math.isfinite(args.pause_threshold) or args.pause_threshold <= 0:
        parser.error("--pause-threshold must be finite and positive.")
    large = args.size in ("300m", "500m")
    if args.gradient_checkpointing is None:
        args.gradient_checkpointing = large
    if args.architecture == "transformer" and (args.size not in ORIGINAL_SIZES or args.gradient_checkpointing):
        parser.error("Original Transformer supports tiny, 15m and 120m without gradient checkpointing.")
    if args.architecture == "recurrent" and args.iterations is None:
        args.iterations = 2
    if args.iterations is not None and (args.architecture != "recurrent" or args.iterations < 1):
        parser.error("--iterations requires --architecture recurrent and a positive count.")
    if args.out is None:
        name = f"{args.architecture}-{args.size}"
        if args.iterations is not None:
            name += f"-x{args.iterations}"
        if args.qk_norm:
            name += "-qknorm"
        args.out = (Path("checkpoints") / name if args.architecture != "transformer" or args.qk_norm
                    else Path("checkpoints/fin-18m-epoch1"))
    if args.stop_at is not None:
        try:
            args.stop_at = next_deadline(args.stop_at, datetime.now())
        except ValueError:
            parser.error("Use --stop-at HH:MM in local time.")
    if args.epochs < 1 or (args.warmup is not None and args.warmup < 1):
        parser.error("Use positive --epochs and --warmup values.")
    if args.batch < 1 or args.save_every < 1 or args.lr <= 0:
        parser.error("Use positive --batch, --lr and --save-every values.")
    if args.micro_batch is None:
        args.micro_batch = 1 if large else args.batch
    if not 1 <= args.micro_batch <= args.batch:
        parser.error("--micro-batch must be between 1 and --batch.")
    if (args.out.exists() and not args.resume) or (args.out / "result.json").exists():
        parser.error("Choose a new --out or resume an interrupted run with --resume.")
    run(args)
