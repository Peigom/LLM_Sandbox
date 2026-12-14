"""Project trained token embeddings with UMAP and build an offline explorer."""

import argparse
import hashlib
import json
from pathlib import Path
import warnings

import torch
from torch.nn import functional as F

from evaluate_embeddings import GROUPS, PAIRS
from tokenizer import Tokenizer


def nearest(vectors, k):
    """Cosine on concatenated unit vectors equals mean cosine over runs."""
    # With S seeds, x = [E₁/||E₁||, ..., Eₛ/||Eₛ||] / √S.
    # xᵢ · xⱼ = (cos₁(i,j) + ... + cosₛ(i,j)) / S.
    x = F.normalize(torch.cat([F.normalize(v) for v in vectors], dim=1), dim=1)
    if not torch.isfinite(x).all() or any((v.norm(dim=1) == 0).any() for v in vectors):
        raise ValueError("Invalid input vectors")
    # Use blocks to avoid materializing the full vocabulary-by-vocabulary matrix.
    scores, indices = [], []
    for block in x.split(1024):
        values, rows = (block @ x.T).topk(k)
        indices.append(rows)
        scores.append(values)
    ids = torch.cat(indices)
    if not torch.equal(ids[:, 0], torch.arange(len(x))):
        raise ValueError("Expected distinct nonzero embeddings")
    return x, ids, torch.cat(scores).clamp(-1, 1)


def project(vectors):
    from umap import UMAP

    x, neighbors, scores = nearest(vectors, 20)
    distances = 1 - scores
    distances[:, 0] = 0
    # UMAP expects self at position zero. Provide exact neighbors for this
    # fixed vocabulary. We never transform out-of-sample points.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=r"precomputed_knn\[2\].*")
        mapper = UMAP(n_components=2, metric="cosine", n_neighbors=20,
                      min_dist=0.12, random_state=42, n_jobs=1, compatibility_layout=True,
                      precomputed_knn=(neighbors.int().numpy(), distances.numpy(), None))
        coords = torch.from_numpy(mapper.fit_transform(x.numpy()))
    if not torch.isfinite(coords).all():
        raise ValueError("Non-finite UMAP coordinates")
    # Audit neighborhood preservation before any screen scaling.
    coords = coords.double()  # Avoid cancellation for tightly packed points.
    matches = []
    for start in range(0, len(coords), 512):
        batch = coords[start:start + 512]
        near2 = torch.cdist(batch, coords).topk(11, largest=False).indices[:, 1:]
        near384 = neighbors[start:start + len(batch), 1:11]
        matches.append((near2[:, :, None] == near384[:, None, :]).any(dim=2))
    recall = torch.cat(matches).float().mean().item()
    print(f"Mean top-10 neighbor overlap in 2D: {recall:.1%}", flush=True)
    return dict(xy=coords.tolist(), recall=recall,
                near=neighbors[:, 1:9].tolist(), scores=(scores[:, 1:9] * 10000).round().int().tolist())


def compute(directory):
    config = json.loads((directory / "config.json").read_text())
    path = Path(config["tokenizer"])
    if hashlib.sha256(path.read_bytes()).hexdigest() != config["tokenizer_hash"]:
        raise ValueError("Tokenizer differs from checkpoint")
    tokenizer = Tokenizer.load(path)
    counts = torch.load(directory / "evaluation.pt", weights_only=True, map_location="cpu")["counts"]
    ids = (counts > 0).nonzero().flatten()
    if len(counts) != len(tokenizer.vocab) or len(ids) < 20:
        raise ValueError("Need at least 20 observed tokens and matching counts")
    labels = {" " + w: group for group, words in GROUPS.items() for w in words.split()}
    labels.update({piece: "endings" for pair in PAIRS for piece in pair})
    tokens = []
    for i in ids.tolist():
        text = tokenizer.vocab[i].decode(errors="backslashreplace")
        tokens.append([i, text, counts[i].item(), labels.get(text, "")])
    data = dict(tokens=tokens, seeds=config["seeds"], dim=config["dim"], epochs=config["epochs"])
    for method in ("cbow", "skipgram"):
        print(f"Fitting {method} on {len(ids):,} observed tokens", flush=True)
        vectors = []
        for seed in config["seeds"]:
            run = torch.load(directory / f"{method}-{seed}.pt", map_location="cpu", weights_only=True)
            if (run["method"], run["seed"], len(run["history"])) != (method, seed, config["epochs"]):
                raise ValueError("Checkpoint metadata mismatch")
            if run["E"].shape != (len(counts), config["dim"]):
                raise ValueError("Unexpected embedding shape")
            vectors.append(run["E"][ids])
        data[method] = project(vectors)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("checkpoints/embeddings"),
                        help="Directory holding the trained checkpoints")
    parser.add_argument("--output", type=Path, default=Path("embedding-map.html"))
    parser.add_argument("--reuse", action="store_true", help="Render again from cached coordinates")
    args = parser.parse_args()
    cache = args.out / "umap.json"
    if args.output.suffix.lower() != ".html":
        parser.error("Choose an .html output path")
    if not args.reuse:
        data = compute(args.out)
        cache.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")))
    payload = cache.read_text().replace("<", r"\u003c")
    template = Path(__file__).with_name("embedding-map.template.html").read_text()
    args.output.write_text(template.replace("<!--EMBEDDINGS-->", payload), encoding="utf-8")
    print(args.output.resolve())


if __name__ == "__main__":
    main()
