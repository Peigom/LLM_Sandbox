"""Stream the raw Finnish corpus into two reusable, little-endian uint16 files."""

import argparse
from array import array
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sys
import time

from llm.tokenization.tokenizer import DEFAULT_TOKENIZER, PIECE, Tokenizer


def prepare_worker(vocab):
    global encode_word
    tokenizer = Tokenizer.load(vocab)
    if len(tokenizer.vocab) > 65536:
        raise ValueError("Vocabulary does not fit in uint16")
    encode_word = lru_cache(maxsize=65536)(tokenizer.encode_piece)


def chunks(path, start, end, size=3 * 1024**2):
    # The tokenizer never merges across a newline. Keep every input byte.
    with path.open("rb") as f:
        f.seek(start)
        while start < end:
            f.seek(min(start + size, end))
            if f.tell() < end:
                f.readline(end - f.tell())
            yield (path, start, f.tell())
            start = f.tell()


def encode_chunk(task):
    path, start, end = task
    with path.open("rb") as f:
        f.seek(start)
        text = f.read(end - start).decode("utf-8")
    ids = array("H")
    for match in PIECE.finditer(text):
        ids.extend(encode_word(match[0]))
    if sys.byteorder == "big":
        ids.byteswap()
    return ids.tobytes()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", type=Path, default=Path("data/local/raw/fin_Latn/train/004_00002.txt"))
    parser.add_argument("--tokenizer", type=Path, default=DEFAULT_TOKENIZER)
    parser.add_argument("--out", type=Path, default=Path("data/local/fin-bpe8192"))
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    size = args.text.stat().st_size
    with args.text.open("rb") as f:
        f.seek(size * 9 // 10)
        while f.readline() not in (b"\n", b""):
            pass
        split = f.tell()
    if split >= size:
        parser.error("No blank line within the last tenth of the file")
    args.out.mkdir(parents=True)
    start = time.monotonic()
    with args.text.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    info = dict(source=str(args.text), source_bytes=size, split_byte=split,
                source_sha256=sha, tokenizer_sha256=hashlib.sha256(args.tokenizer.read_bytes()).hexdigest(),
                dtype="<u2", workers=args.workers)
    manifest = args.text.with_suffix(".manifest.json")
    if manifest.exists() and json.loads(manifest.read_text())["text_sha256"] != sha:
        raise ValueError("Source text checksum mismatch")
    print(f"Verified input, splitting at byte {split:,}. Using {args.workers} workers.", flush=True)

    def report(message):
        line = f"{time.monotonic() - start:.1f}s  {message}"
        print(line, flush=True)
        with (args.out / "progress.log").open("a") as log:
            print(line, file=log)

    with ProcessPoolExecutor(max_workers=args.workers, initializer=prepare_worker,
                             initargs=(args.tokenizer,)) as pool:
        for name, first, last in [("valid", split, size), ("train", 0, split)]:
            parts = list(chunks(args.text, first, last))
            partial = args.out / (name + ".part")
            digest = hashlib.sha256()
            with partial.open("xb") as file:
                # Limit the number of outstanding results if a worker gets a slow piece.
                for base in range(0, len(parts), 96):
                    for payload in pool.map(encode_chunk, parts[base:base + 96]):
                        file.write(payload)
                        digest.update(payload)
                    done = min(base + 96, len(parts))
                    report(f"{name} {done}/{len(parts)} chunks, {file.tell() // 2:,} tokens")
                info[name + "_tokens"] = file.tell() // 2
                info[name + "_sha256"] = digest.hexdigest()
            partial.rename(args.out / (name + ".bin"))
    info["seconds"] = time.monotonic() - start
    (args.out / "manifest.json").write_text(json.dumps(info, indent=2) + "\n")
    report("Tokenization complete")


if __name__ == "__main__":
    main()
