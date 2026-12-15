"""Build a small, reproducible Finnish sample from HuggingFaceFW/fineweb-2.

Source: https://huggingface.co/datasets/HuggingFaceFW/fineweb-2 (ODC-By 1.0).
Cache public rows locally. This script never sends local text to the API.
"""

import argparse
import json
from pathlib import Path
import subprocess
import unicodedata


ROOT = Path("data/local")
URL = ("https://datasets-server.huggingface.co/rows?"
       "dataset=HuggingFaceFW%2Ffineweb-2&config=fin_Latn&split=train")


def read_page(offset):
    cache = ROOT / "fin_Latn" / f"{offset}.json"
    if not cache.exists():
        response = subprocess.run(
            ["curl", "-fsS", "--retry", "2", "--max-time", "30",
             f"{URL}&offset={offset}&length=100"],
            check=True, stdout=subprocess.PIPE,
        )
        page = json.loads(response.stdout)
        if "rows" not in page:
            raise ValueError(f"No records at offset {offset}")
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(response.stdout)
    return json.loads(cache.read_bytes())["rows"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "suomi.txt")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output file or reuse the existing text.")

    # Sample across the training split rather than taking one contiguous crawl.
    documents = {}
    seen = 0
    for page in range(32):
        for item in read_page(page * 900_000):
            seen += 1
            row = item["row"]
            if item["truncated_cells"] or row["language"] != "fin" or row["language_score"] < 0.95:
                continue
            text = unicodedata.normalize("NFC", row["text"]).strip()
            if 300 <= len(text) <= 30_000 and sum(c.isalpha() for c in text) > len(text) / 2:
                documents[text] = None  # Discard exact duplicates, keeping page order.

    if not documents:
        parser.error("No usable Finnish documents.")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x", encoding="utf-8") as file:
        file.write("\n\n".join(documents))
    print(f"{len(documents):,} / {seen:,} documents, {args.output.stat().st_size:,} bytes")
    print(args.output)


if __name__ == "__main__":
    main()
