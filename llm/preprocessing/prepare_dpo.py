"""Build Finnish preference pairs from the pinned UltraFeedback translation."""

from collections import Counter
from hashlib import file_digest
import json
from pathlib import Path
import random
import unicodedata

from llm.preprocessing.prepare_instruct import BPE, prompt_text
from llm.tokenization.tokenizer import Tokenizer


RAW = Path("data/local/raw/ultrafeedback-fi/train.parquet")
OUTPUT = Path("data/local/dpo-fi")
SOURCE = ("https://huggingface.co/datasets/Finnish-NLP/ultrafeedback_deepl_sft_dpo_filtered"
          "/resolve/78ab7005e6731281bf662c7f0cfd99ad54ad4f1d/data/train-00000-of-00001.parquet")


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def prepare(rows, tokenizer, seen, counts):
    for index, row in enumerate(rows):
        question, chosen, rejected = [(row[k] or "").strip() for k in
                                      ("instruction", "response_accepted", "response_rejected")]
        key = normalize(question)
        if not key or not chosen or not rejected or normalize(chosen) == normalize(rejected):
            counts["empty_or_equal"] += 1
            continue
        if row["rejected_response_lang"] != "fi":
            counts["non_finnish"] += 1
            continue
        if key in seen:
            counts["duplicate_or_sft"] += 1
            continue
        prefix = tokenizer.encode(prompt_text(question), bos=True)
        good = tokenizer.encode(chosen, eos=True)
        bad = tokenizer.encode(rejected, eos=True)
        if len(prefix) + max(len(good), len(bad)) > 1024:
            counts["over_length"] += 1
            continue
        seen.add(key)
        yield dict(index=index, question=question, chosen=chosen, rejected=rejected,
                   prefix=prefix, chosen_ids=good, rejected_ids=bad)


def main():
    import pyarrow.parquet as pq

    with RAW.open("rb") as f:
        if file_digest(f, "sha256").hexdigest() != "8081b8483beba793b924a5110b863c00bcad49089733ba53b9460c79410eb99d":
            raise ValueError(f"Expected {SOURCE}")
    seen = set()
    for split in ("train", "validation"):
        with Path(f"data/local/instruct-fi/{split}.jsonl").open() as f:
            seen.update(normalize(json.loads(line)["question"]) for line in f)
    table = pq.read_table(RAW, columns=["instruction", "response_accepted", "response_rejected",
                                        "rejected_response_lang"])
    counts = Counter()
    pairs = list(prepare(table.to_pylist(), Tokenizer.load(BPE), seen, counts))
    random.Random(42).shuffle(pairs)
    cut = int(len(pairs) * 0.95)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    stats = dict(source=SOURCE, original=len(table), filtered=counts)
    for name, split in [("train", pairs[:cut]), ("validation", pairs[cut:])]:
        stats[name] = len(split)
        with (OUTPUT / f"{name}.jsonl").open("w", encoding="utf-8") as f:
            for pair in split:
                print(json.dumps(pair, ensure_ascii=False), file=f)
    report = json.dumps(stats, indent=2)
    (OUTPUT / "summary.json").write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
