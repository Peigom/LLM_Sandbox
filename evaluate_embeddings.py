"""Compare frozen input embeddings on the same questions, without fitting a classifier."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev

import torch
from torch.nn import functional as F

from tokenizer import Tokenizer
from train_embeddings import split_window


# Every item is a single word-initial BPE token, including the leading space.
# These hand-selected groups are small diagnostics, not a standardized benchmark.
GROUPS = {
    "cities": "Helsinki Tampere Turku Oulu Joensuu",
    "numbers": "yksi kaksi kolme neljä viisi",
    "time": "tunti päivä viikko kuukausi vuosi",
    "family": "äiti lapsi poika sisko vaimo",
    "body": "käsi pää jalka suu sydän",
    "sports": "peli pelaaja joukkue voitto kilpailu",
    "finance": "raha maksu hinta laina talous",
    "education": "koulu opetta yliopisto koulutus opiskeli",
}
# Test whether each ending retrieves its vowel-harmony counterpart, both ways.
PAIRS = [
    ("ssa", "ssä"), ("sta", "stä"), ("lla", "llä"), ("lta", "ltä"),
    ("na", "nä"), ("tta", "ttä"), ("aan", "ään"), ("vat", "vät"),
    ("maan", "mään"), ("ko", "kö"), ("han", "hän"), ("kaan", "kään"),
]


def retrieval(similarity, token_ids, labels, pieces):
    # Rank all other candidates by cosine, keeping the query itself out.
    matrix = similarity[token_ids][:, token_ids]
    matrix.fill_diagonal_(-torch.inf)
    order = matrix.argsort(dim=1, descending=True)[:, :-1]
    matches = labels[order] == labels[:, None]
    precision = matches.cumsum(dim=1) / torch.arange(1, len(labels))
    average_precision = (precision * matches).sum(dim=1) / matches.sum(dim=1)
    neighbors = {pieces[i]: pieces[j] for i, j in enumerate(order[:, 0].tolist())}
    return dict(correct=int(matches[:, 0].sum()), total=len(labels),
                top1=float(matches[:, 0].float().mean()),
                mean_average_precision=float(average_precision.mean()), nearest=neighbors)


def shared_scores(vectors, valid, groups, endings):
    # cos(i,j) = (E[i] · E[j]) / (||E[i]|| ||E[j]||)
    unit = F.normalize(vectors, dim=1)
    cosine = unit @ unit.T
    center, context = split_window(valid)
    # Shuffle entire context rows to preserve all position-specific frequencies.
    order = torch.randperm(len(context), generator=torch.Generator().manual_seed(101))
    real = cosine[center[:, None], context]
    shuffled = cosine[center[:, None], context[order]]
    comparison = (real > shuffled).float() + 0.5 * (real == shuffled).float()
    return dict(context_preference=comparison.mean().item(),
                semantic=retrieval(cosine, *groups), endings=retrieval(cosine, *endings))


def make_queries(tokenizer, counts):
    words = [" " + word for group in GROUPS.values() for word in group.split()]
    endings = [word for pair in PAIRS for word in pair]

    def ids(pieces):
        indices = [tokenizer.vocab.index(piece.encode()) for piece in pieces]
        if (counts[indices] == 0).any():
            raise ValueError("A query token is missing from training")
        return torch.tensor(indices)

    groups = ids(words), torch.arange(len(GROUPS)).repeat_interleave(5), words
    pairs = ids(endings), torch.arange(len(PAIRS)).repeat_interleave(2), endings
    return groups, pairs


def summarize(results):
    summary = {}
    for method in ("cbow", "skipgram"):
        runs = [r for r in results if r["method"] == method]
        columns = {
            "context": [r["context_preference"] for r in runs],
            "semantic_top1": [r["semantic"]["top1"] for r in runs],
            "semantic_map": [r["semantic"]["mean_average_precision"] for r in runs],
            "endings_top1": [r["endings"]["top1"] for r in runs],
            "endings_mrr": [r["endings"]["mean_average_precision"] for r in runs],
            "training_seconds": [sum(h["seconds"] for h in r["history"]) for r in runs],
        }
        summary[method] = {key: {"mean": mean(values), "std": stdev(values) if len(values) > 1 else None}
                           for key, values in columns.items()}
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("checkpoints/embeddings"))
    args = parser.parse_args()
    config = json.loads((args.out / "config.json").read_text())
    path = Path(config["tokenizer"])
    if hashlib.sha256(path.read_bytes()).hexdigest() != config["tokenizer_hash"]:
        parser.error("The tokenizer differs from the training run.")
    tokenizer = Tokenizer.load(path)
    data = torch.load(args.out / "evaluation.pt", weights_only=True)
    groups, endings = make_queries(tokenizer, data["counts"])
    print("Minimum training occurrences:", int(data["counts"][groups[0]].min()),
          "semantic,", int(data["counts"][endings[0]].min()), "endings")
    results = []
    for seed in config["seeds"]:
        for method in ("cbow", "skipgram"):
            run = torch.load(args.out / f"{method}-{seed}.pt", weights_only=True)
            vectors = run.pop("E")
            run.pop("W")
            if not torch.isfinite(vectors).all():
                raise ValueError("Non-finite embedding")
            run.update(shared_scores(vectors, data["valid"], groups, endings))
            print(method, seed, run["context_preference"], run["semantic"]["correct"],
                  run["endings"]["correct"])
            results.append(run)
    report = dict(summary=summarize(results), runs=results)
    print(json.dumps(report["summary"], indent=2))
    (args.out / "results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
