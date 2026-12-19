"""Cache verified Parquet shards for the Finnish-English pretraining mixture."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from urllib.request import urlopen

ROOT = Path("data/local/raw/bilingual")
WIKI = ("wikimedia/wikipedia", "b04c8d1ceb2f5cd4588862100d08de323dccfbaa")
SOURCES = {
    "fi_web": ("HuggingFaceFW/fineweb-2", "af9c13333eb981300149d5ca60a8e9d659b276b9",
               "data/fin_Latn/train/"),
    "fi_wiki": (*WIKI, "20231101.fi/"),
    "en_edu": ("HuggingFaceFW/fineweb-edu", "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9",
               "data/CC-MAIN-"),
    "en_wiki": (*WIKI, "20231101.en/"),
}


def checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(name, count):
    repo, revision, prefix = SOURCES[name]
    api = f"https://huggingface.co/api/datasets/{repo}/revision/{revision}?blobs=true"
    with urlopen(api, timeout=60) as response:
        files = [r for r in json.load(response)["siblings"]
                 if r["rfilename"].startswith(prefix) and r["rfilename"].endswith(".parquet")]
    # Reuse the Finnish shard already used for the monolingual model.
    local = Path("data/local/raw/fin_Latn/train/004_00002.parquet")
    files.sort(key=lambda r: (r["rfilename"] != prefix + local.name, r["size"], r["rfilename"]))
    if not 1 <= count <= len(files):
        raise ValueError(f"{name}: choose 1 to {len(files)} shards")
    result = []
    for row in files[:count]:
        filename = row["rfilename"]
        path = ROOT / name / filename
        if name == "fi_web" and filename == prefix + local.name and local.exists():
            path = local
        url = f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{filename}"
        digest = row["lfs"]["sha256"]
        print(name, path, row["size"], flush=True)
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            partial = path.with_suffix(".part")
            subprocess.run(["curl", "-fsSL", "--retry", "3", url, "-o", str(partial)], check=True)
            if checksum(partial) != digest:
                raise ValueError(f"Bad download: {url}")
            partial.replace(path)
        elif checksum(path) != digest:
            raise ValueError(f"Checksum mismatch: {path}")
        result.append(dict(path=str(path), url=url, sha256=digest))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in SOURCES:
        parser.add_argument("--" + name.replace("_", "-"), type=int, default=1)
    args = parser.parse_args()
    info = {name: fetch(name, getattr(args, name)) for name in SOURCES}
    ROOT.mkdir(parents=True, exist_ok=True)
    tmp = ROOT / "sources.tmp"
    tmp.write_text(json.dumps(info, indent=2) + "\n")
    tmp.replace(ROOT / "sources.json")


if __name__ == "__main__":
    main()
