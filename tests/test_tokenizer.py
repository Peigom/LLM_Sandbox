"""Reference BPE implementation and checks for the learned Finnish vocabulary."""

from collections import Counter
from pathlib import Path
import tempfile
import unittest

from llm.tokenization.tokenizer import (
    BASE_SIZE, DEFAULT_TOKENIZER, PIECE, Tokenizer, count_pairs, merge_pair,
)


def simple_bpe(text, target):
    """Slow teaching version. Recount every pair from scratch after each merge."""
    words = [list(match[0].encode("utf-8")) for match in PIECE.finditer(text)]
    merges = []
    for new_id in range(BASE_SIZE, target):
        counts = Counter()
        for word in words:
            counts.update(count_pairs(word))
        pair = min(counts, key=lambda p: (-counts[p], p))
        if counts[pair] < 2:
            break
        words = [merge_pair(word, pair, new_id) for word in words]
        merges.append(pair)
    return merges


class TokenizerTests(unittest.TestCase):
    def test_left_to_right(self):
        self.assertEqual(count_pairs([1, 1, 1]), {(1, 1): 2})
        self.assertEqual(merge_pair([1, 1, 1], (1, 1), 259), [259, 1])

    def test_matches_simple_algorithm(self):
        text = "Koira koirat koira koiralla ääääää! aaaaab abababa " * 4
        expected = simple_bpe(text, BASE_SIZE + 18)
        tokenizer = Tokenizer.train(text, BASE_SIZE + len(expected))
        self.assertEqual(list(tokenizer.ranks), expected)
        self.assertEqual(tokenizer.decode(tokenizer.encode(text)), text)

    def test_too_little_text(self):
        with self.assertRaises(ValueError):
            Tokenizer.train("abc", 8192)

    def test_persistence(self):
        tokenizer = Tokenizer.train("koira koira koira koira", BASE_SIZE + 4)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "test.json"
            tokenizer.save(path)
            restored = Tokenizer.load(path)
            self.assertEqual(tokenizer.encode("koira"), restored.encode("koira"))
            with self.assertRaises(FileExistsError):
                tokenizer.save(path)

    def test_finnish_vocabulary(self):
        tokenizer = Tokenizer.load(DEFAULT_TOKENIZER)
        self.assertEqual(len(tokenizer.vocab), 8192)
        self.assertEqual(len(tokenizer.ranks), 7933)
        ordinary = tokenizer.vocab[:256] + tokenizer.vocab[BASE_SIZE:]
        self.assertEqual(len(set(ordinary)), len(ordinary))
        for text in ["", "  Äiti\töljyää suksia.\r\n", "a\u0308 🦊 <BOS> 漢字", "0123456789"]:
            ids = tokenizer.encode(text, bos=True, eos=True)
            self.assertEqual(ids[0], tokenizer.BOS)
            self.assertEqual(ids[-1], tokenizer.EOS)
            self.assertFalse(set(ids[1:-1]) & {tokenizer.PAD, tokenizer.EOS, tokenizer.BOS})
            self.assertEqual(tokenizer.decode(ids), text)


if __name__ == "__main__":
    unittest.main()
