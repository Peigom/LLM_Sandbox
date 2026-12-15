"""A byte-level BPE tokenizer implemented with the Python standard library."""

from collections import Counter, defaultdict
from functools import lru_cache
import heapq
import json
from pathlib import Path
import re


# A word can include its preceding space. Separate punctuation and short
# number groups. The final alternative preserves everything else, even '\n'.
PIECE = re.compile(r" ?[^\W\d_]+| ?\d{1,3}| ?[^\w\s]+|.", re.DOTALL)
DEFAULT_TOKENIZER = Path(__file__).with_name("finnish_bpe.json")
SPECIAL = ("<PAD>", "<BOS>", "<EOS>")
BASE_SIZE = 256 + len(SPECIAL)


def count_pairs(ids):
    """Count adjacent pairs, including overlapping ones, e.g. aaa has two aa."""
    return Counter(zip(ids, ids[1:]))


def merge_pair(ids, pair, new_id):
    """Replace non-overlapping matches left to right. aaa becomes [aa, a]."""
    result = []
    i = 0
    while i < len(ids):
        if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
            result.append(new_id)
            i += 2
        else:
            result.append(ids[i])
            i += 1
    return result


def learn_merges(text, target, progress=False):
    """Repeatedly merge the most frequent pair in the training text."""
    # A piece occurring 100 times contributes 100 times its pair counts.
    frequencies = Counter(match[0] for match in PIECE.finditer(text))
    weights = list(frequencies.values())
    pieces = [word.encode("utf-8") for word in frequencies]
    del frequencies

    # Keep an index so each step only revisits pieces containing the winner.
    counts = Counter()
    locations = defaultdict(set)
    for i, ids in enumerate(pieces):
        for pair, n in count_pairs(ids).items():
            counts[pair] += n * weights[i]
            locations[pair].add(i)

    # A min-heap of negative counts gives the most frequent pair first.
    # Equal counts are resolved by the smaller pair of integer IDs.
    heap = [(-n, pair) for pair, n in counts.items() if n >= 2]
    heapq.heapify(heap)
    merges = []
    for new_id in range(BASE_SIZE, target):
        while heap:
            negative_count, winner = heapq.heappop(heap)
            if counts[winner] == -negative_count:
                break  # Ignore stale entries from earlier updates.
        else:
            raise ValueError(f"Only {new_id} tokens possible with repeated pairs. "
                             "Use more text or a smaller vocabulary.")

        merges.append(winner)
        changed = set()
        for i in list(locations[winner]):
            old = pieces[i]
            new = merge_pair(old, winner, new_id)
            pieces[i] = new

            # Subtract the old contribution, then add the new one.
            before = count_pairs(old)
            after = count_pairs(new)
            for pair in before.keys() | after.keys():
                delta = after[pair] - before[pair]
                if delta == 0:
                    continue
                counts[pair] += delta * weights[i]
                changed.add(pair)
                if after[pair] == 0:
                    locations[pair].remove(i)
                else:
                    locations[pair].add(i)

        for pair in changed:
            if counts[pair] >= 2:
                heapq.heappush(heap, (-counts[pair], pair))
        if progress and ((new_id + 1) % 1000 == 0 or new_id + 1 == target):
            print(f"{new_id + 1:,} tokens, latest pair count {-negative_count:,}", flush=True)
    return merges


class Tokenizer:
    PAD, BOS, EOS = range(256, BASE_SIZE)

    def __init__(self, merges=()):
        # 0..255 represent every possible byte. Special IDs are never merged.
        self.vocab = [bytes([i]) for i in range(256)] + [b""] * len(SPECIAL)
        self.ranks = {}
        for left, right in merges:
            if any(type(x) is not int or not 0 <= x < len(self.vocab)
                   or 256 <= x < BASE_SIZE for x in (left, right)):
                raise ValueError("Invalid merge reference")
            if (left, right) in self.ranks:
                raise ValueError("Duplicate merge")
            self.ranks[left, right] = len(self.vocab)
            self.vocab.append(self.vocab[left] + self.vocab[right])

    @classmethod
    def train(cls, text, vocab_size=8192, progress=False):
        if vocab_size < BASE_SIZE:
            raise ValueError(f"At least {BASE_SIZE} tokens are required")
        return cls(learn_merges(text, vocab_size, progress))

    def encode_piece(self, word):
        ids = list(word.encode("utf-8"))
        # During encoding the earliest learned applicable merge wins.
        while len(ids) > 1:
            pair = min(zip(ids, ids[1:]), key=lambda p: self.ranks.get(p, len(self.vocab)))
            if pair not in self.ranks:
                break
            ids = merge_pair(ids, pair, self.ranks[pair])
        return ids

    def encode(self, text, *, bos=False, eos=False):
        # Cache repeated words within this call, keeping memory bounded.
        encode_word = lru_cache(maxsize=65_536)(self.encode_piece)
        ids = [self.BOS] if bos else []
        for match in PIECE.finditer(text):
            ids.extend(encode_word(match[0]))
        if eos:
            ids.append(self.EOS)
        return ids

    def decode(self, ids, *, errors="strict"):
        # A single token can end halfway through a UTF-8 character.
        # Assemble bytes before decoding. Special tokens contribute no text.
        data = bytearray()
        for token in ids:
            if not 0 <= token < len(self.vocab):
                raise ValueError(f"Unknown token ID {token}")
            data.extend(self.vocab[token])
        return data.decode("utf-8", errors=errors)

    def to_dict(self):
        return {"format": "finnish-byte-bpe-v1", "special": list(SPECIAL),
                "merges": list(self.ranks)}

    def save(self, path):
        with Path(path).open("x", encoding="utf-8") as file:
            json.dump(self.to_dict(), file)
            file.write("\n")

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data["format"] != "finnish-byte-bpe-v1" or data["special"] != list(SPECIAL):
            raise ValueError("Unsupported tokenizer format")
        return cls(data["merges"])


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Inspect a trained Finnish BPE tokenizer.")
    parser.add_argument("text", nargs="?", default="Koira juoksee metsässä.")
    parser.add_argument("--tokenizer", type=Path, default=DEFAULT_TOKENIZER)
    args = parser.parse_args()
    tokenizer = Tokenizer.load(args.tokenizer)
    ids = tokenizer.encode(args.text)
    print(f"{len(args.text)} characters -> {len(ids)} tokens")
    for token_id in ids:
        piece = tokenizer.vocab[token_id].decode("utf-8", errors="backslashreplace")
        print(f"{token_id:5d}  {piece!r}")
    print("Decoded:", tokenizer.decode(ids))
