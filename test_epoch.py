"""Verify token boundaries and one-pass coverage without using a GPU."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from encode_corpus import chunks, prepare_worker, encode_chunk
from tokenizer import Tokenizer
from train_epoch import batch_from_blocks, schedule


class EpochTests(unittest.TestCase):
    def test_chunks_preserve_bytes_and_token_ids(self):
        vocab = Path(__file__).with_name("finnish_bpe.json")
        prepare_worker(vocab)
        tokenizer = Tokenizer.load(vocab)
        text = "Kylä  🦊\n\n  Tänään sataa.\r\nJäätynyt järvi."
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.txt"
            path.write_bytes(text.encode())
            blocks = chunks(path, 0, path.stat().st_size, size=6)
            packed = b"".join(encode_chunk(task) for task in blocks)
            ids = np.frombuffer(packed, dtype="<u2").tolist()
            self.assertEqual(ids, tokenizer.encode(text))
            self.assertEqual(tokenizer.decode(ids), text)

    def test_shuffled_targets_once_including_tail(self):
        for size in (2, 5, 6, 8, 9, 10, 25, 27):
            tokens = torch.arange(size, dtype=torch.int16)
            order = torch.randperm((size - 1 + 3) // 4)
            x, y = batch_from_blocks(tokens, order, torch.arange(5))
            real = y != -100
            torch.testing.assert_close(y[real], x[real] + 1)
            self.assertEqual(y[real].sort().values.tolist(), list(range(1, size)))

    def test_warmup_and_decay(self):
        self.assertAlmostEqual(schedule(1, 20000, 1), 1 / 800)
        self.assertAlmostEqual(schedule(800, 20000, 1), 1)
        self.assertAlmostEqual(schedule(20000, 20000, 1), 0.1)


if __name__ == "__main__":
    unittest.main()
