"""Build a shared byte BPE and document-disjoint Finnish/English token files."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import islice
import json
from multiprocessing import get_context
from pathlib import Path
import unicodedata

from llm.preprocessing import encode_corpus
from llm.preprocessing.fetch_bilingual import ROOT, checksum
from llm.tokenization.tokenizer import BASE_SIZE, PIECE, Tokenizer


# Read Wikipedia first so a shortfall can be filled from the same language.
WEIGHTS = {"fi_wiki": 10, "fi_web": 50, "en_wiki": 10, "en_edu": 30}
DEFAULT_OUT = Path("data/local/fi-en-pilot")


def documents(files):
    import pyarrow.parquet as pq

    for source in files:
        reader = pq.ParquetFile(source["path"])
        for batch in reader.iter_batches(batch_size=512, columns=["text"]):
            for text in batch.column(0).to_pylist():
                text = unicodedata.normalize("NFC", (text or "").strip())
                if len(text) >= 100:
                    key = sha256(" ".join(text.casefold().split()).encode()).digest()
                    # A stable partition across all sources and future corpus sizes.
                    yield key, int.from_bytes(key[:4], "big") % 100 == 0, text


def train_tokenizer(sources, chars, vocab):
    seen = set()
    sample = []
    for name, weight in WEIGHTS.items():
        remaining = chars * weight // 100
        for key, valid, text in documents(sources[name]):
            if valid or key in seen:
                continue
            seen.add(key)
            sample.append(text[:remaining])
            remaining -= len(text)
            if remaining <= 0:
                break
        if remaining > 0:
            raise ValueError(f"Insufficient tokenizer text from {name}")
    return Tokenizer.train("\n".join(sample), vocab, progress=True)


def encode_document(text):
    from array import array
    import sys

    ids = array("H")
    for match in PIECE.finditer(text):
        ids.extend(encode_corpus.encode_word(match[0]))
    ids.append(Tokenizer.EOS)
    if sys.byteorder == "big":
        ids.byteswap()
    return ids.tobytes()


def unique_documents(files, seen):
    for key, valid, text in documents(files):
        if key not in seen:
            seen.add(key)
            yield valid, text


def build(sources, out, budget, workers):
    tokenizer = out / "tokenizer.json"
    info = dict(languages=["fi", "en"], sources=sources, tokenizer_sha256=checksum(tokenizer),
                dtype="<u2", requested_train_tokens=budget, counts={})
    seen = set()
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn"),
                             initializer=encode_corpus.prepare_worker,
                             initargs=(tokenizer,)) as pool, (out / "train.bin").open("xb") as train, \
            (out / "valid.bin").open("xb") as valid:
        remaining = 0
        for name, weight in WEIGHTS.items():
            target = budget * weight // 100 + remaining
            counts = Counter(train=0, valid=0)
            rows = unique_documents(sources[name], seen)
            while counts["train"] < target:
                batch = list(islice(rows, workers * 16))
                if not batch:
                    break
                encoded = pool.map(encode_document, (text for _, text in batch), chunksize=4)
                for (held_out, _), payload in zip(batch, encoded):
                    (valid if held_out else train).write(payload)
                    counts["valid" if held_out else "train"] += len(payload) // 2
                    if counts["train"] >= target:
                        break
            info["counts"][name] = dict(counts)
            print(name, dict(counts), flush=True)
            remaining = max(0, target - counts["train"])
            if remaining and not name.endswith("_wiki"):
                raise ValueError(f"Need {remaining:,} more training tokens from {name}. Fetch more shards.")
    for split in ("train", "valid"):
        path = out / (split + ".bin")
        if path.stat().st_size < 4:
            raise ValueError(f"Empty {split} split. Increase the corpus budget.")
        info[split + "_tokens"] = path.stat().st_size // 2
        info[split + "_sha256"] = checksum(path)
    (out / "manifest.json").write_text(json.dumps(info, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, default=ROOT / "sources.json")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--tokens", type=int, default=10_000_000)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--vocab", type=int, default=32768)
    parser.add_argument("--sample-chars", type=int, default=12_000_000)
    parser.add_argument("--tokenizer", type=Path, help="Reuse a shared BPE from a previous pilot")
    args = parser.parse_args()
    if args.out.exists() or min(args.tokens, args.workers, args.sample_chars) < 1:
        parser.error("Choose a fresh output directory and positive sizes")
    if not BASE_SIZE <= args.vocab <= 32768:
        parser.error("Vocabulary must fit signed int16 and include bytes and special tokens")
    if not args.sources.is_file():
        parser.error("Missing source list. Run python -m llm.preprocessing.fetch_bilingual first.")
    sources = json.loads(args.sources.read_text())
    for name in WEIGHTS:
        for record in sources[name]:
            if checksum(Path(record["path"])) != record["sha256"]:
                raise ValueError(f"Source checksum mismatch: {record['path']}")
    tokenizer = (Tokenizer.load(args.tokenizer) if args.tokenizer else
                 train_tokenizer(sources, args.sample_chars, args.vocab))
    if len(tokenizer.vocab) != args.vocab:
        parser.error("Provided tokenizer does not match --vocab")
    args.out.mkdir(parents=True)
    tokenizer.save(args.out / "tokenizer.json")
    build(sources, args.out, args.tokens, args.workers)


if __name__ == "__main__":
    main()
