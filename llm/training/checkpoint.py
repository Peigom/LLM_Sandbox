"""Atomic saves and compatibility checks for Finnish language models."""

import json
import math

import torch


def check_architecture(saved, config):
    if saved.get("architecture", "transformer") != config.get("architecture", "transformer"):
        raise ValueError("Checkpoint architecture mismatch")
    if saved.get("qk_norm", False) != config.get("qk_norm", False):
        raise ValueError("Checkpoint QK normalization mismatch. Use a fresh output directory.")
    if saved.get("iterations") != config.get("iterations"):
        raise ValueError("Checkpoint recurrent iterations mismatch")


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def save_checkpoint(path, contents):
    # A failed write must leave the previous checkpoint readable.
    tmp = path.with_suffix(".tmp")
    torch.save(contents, tmp)
    tmp.replace(path)


def load_best(path, model, tokenizer, config):
    """Keep the original data position but discard any optimizer history."""
    source = json.loads(path.with_name("config.json").read_text())
    check_architecture(source, config)
    for key in ("model", "context", "batch", "seed", "vocabulary", "corpus"):
        if source[key] != config[key]:
            raise ValueError(f"Source checkpoint mismatch for {key}")
    saved = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    check_architecture(saved, config)
    if saved["size"] != config["model"] or saved["tokenizer"] != tokenizer.to_dict():
        raise ValueError("Source model or tokenizer mismatch")
    step, score = saved["step"], saved["validation"]
    if not 0 < step < config["steps"] or score is None or not math.isfinite(score):
        raise ValueError("Expected a validated checkpoint with training steps remaining")
    model.load_state_dict(saved["model"])
    return step, score
