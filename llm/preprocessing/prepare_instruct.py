"""Prepare a reproducible single-turn Finnish SFT pilot for Llama 120M."""

import argparse
from collections import Counter
from hashlib import file_digest
import json
from pathlib import Path
import random
import unicodedata

from llm.tokenization.tokenizer import Tokenizer


SOURCE = "https://huggingface.co/datasets/Finnish-NLP/dolci-instruct-sft-fi"
REVISION = "416093ef575ab0b654a3222e746236cbea244948"
RAW = Path("data/local/raw/dolci-fi/train.parquet")
BPE = Path("llm/tokenization/finnish_bpe16384.json")
LIMIT = 512
DOMAINS = {"Chat", "Other", "Science", "Precise IF", "Reasoning", "Safety"}


def prompt_text(question):
    return f"Käyttäjä: {question.strip()}\nAvustaja:\n"


def encode_pair(tokenizer, question, answer):
    prefix = tokenizer.encode(prompt_text(question), bos=True)
    target = tokenizer.encode(answer.strip(), eos=True)
    return prefix + target, len(prefix)


def select(rows, tokenizer, count):
    seen = set()
    domains = Counter()
    selected = []
    for row in rows:
        domain = row["domain"]
        if domain not in DOMAINS or (domain == "Safety" and domains[domain] >= count // 20):
            continue
        messages = row["messages"] or []
        if [m["role"] for m in messages] != ["user", "assistant"]:
            continue
        question, answer = [(m["content"] or "").strip() for m in messages]
        key = " ".join(unicodedata.normalize("NFKC", question).casefold().split())
        if not key or not answer or key in seen:
            continue
        ids, start = encode_pair(tokenizer, question, answer)
        if len(ids) > LIMIT:
            continue
        seen.add(key)
        domains[domain] += 1
        selected.append(dict(id=row["id"], domain=domain, question=question,
                             answer=answer, input_ids=ids, answer_start=start))
        if len(selected) == count:
            return selected
    raise ValueError(f"Only {len(selected)} eligible examples for {count} requested")


def main():
    import pyarrow.parquet as pq

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/local/instruct-fi"))
    args = parser.parse_args()
    for path, digest in [
        (RAW, "b4078c65e1b2907a4662c7eae8a98d36f68827ae0b5d78ab6c9a53917327f963"),
        (BPE, "5f52b8cb8dfe470cc4a7cfcfac901f5a80daa03f00c361a22b0b9853670b8671"),
    ]:
        with path.open("rb") as f:
            if file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError(f"Unexpected SHA256 for {path}")

    seed = 42
    rng = random.Random(seed)
    table = pq.read_table(RAW, columns=["id", "domain", "messages"])
    order = list(range(len(table)))
    rng.shuffle(order)
    rows = (row for batch in table.take(order).to_batches(max_chunksize=1024)
            for row in batch.to_pylist())
    examples = select(rows, Tokenizer.load(BPE), 21000)
    rng.shuffle(examples)
    args.output.mkdir(parents=True, exist_ok=True)
    summary = dict(source=SOURCE, revision=REVISION, tokenizer=str(BPE), seed=seed,
                   max_length=LIMIT, source_rows=len(table))
    for name, split in [("train", examples[:20000]), ("validation", examples[20000:])]:
        with (args.output / f"{name}.jsonl").open("w", encoding="utf-8") as f:
            for row in split:
                print(json.dumps(row, ensure_ascii=False), file=f)
        tokens = sum(len(r["input_ids"]) for r in split)
        summary[name] = dict(rows=len(split), tokens=tokens,
                             supervised_tokens=tokens - sum(r["answer_start"] for r in split),
                             domains=Counter(r["domain"] for r in split))
    report = json.dumps(summary, indent=2)
    (args.output / "summary.json").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
