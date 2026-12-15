"""Verify token boundaries and one-pass coverage without using a GPU."""

from datetime import datetime
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from llm.preprocessing.encode_corpus import chunks, prepare_worker, encode_chunk
from llm.model.model import FinnishLM
from llm.tokenization.tokenizer import DEFAULT_TOKENIZER, Tokenizer
from llm.training.train_epoch import (
    backward_batch, batch_from_blocks, load_best, loss_for, next_deadline, schedule,
)


class EpochTests(unittest.TestCase):
    def test_chunks_preserve_bytes_and_token_ids(self):
        vocab = DEFAULT_TOKENIZER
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

    def test_micro_batches_match_full_loss_and_gradients(self):
        model = torch.nn.Embedding(23, 23)
        x, y = batch_from_blocks(torch.arange(18), torch.tensor([2, 4, 0, 3, 1]),
                                 torch.arange(5))
        expected = loss_for(model, x, y)
        expected.backward()
        gradient = model.weight.grad.clone()
        for size in (1, 2, 5, 16):
            with self.subTest(micro_batch=size):
                model.zero_grad()
                actual = backward_batch(model, x, y, size)
                self.assertFalse(actual.requires_grad)
                torch.testing.assert_close(actual, expected.detach())
                torch.testing.assert_close(model.weight.grad, gradient)

    def test_warmup_and_decay(self):
        self.assertAlmostEqual(schedule(1, 20000, 1), 1 / 800)
        self.assertAlmostEqual(schedule(800, 20000, 1), 1)
        self.assertAlmostEqual(schedule(20000, 20000, 1), 0.1)

    def test_overnight_preset(self):
        with torch.device("meta"):
            model = FinnishLM(8192, "120m")
        self.assertEqual(sum(p.numel() for p in model.parameters()), 120_485_376)
        self.assertEqual(model.context, 1024)
        self.assertEqual(len(model.blocks), 16)
        self.assertEqual(model.blocks[0].heads, 12)

    def test_single_schedule_across_epochs(self):
        total = 3 * 45880
        def lr(step):
            return schedule(step, total, 0.0003, 2000)
        self.assertAlmostEqual(lr(1), 0.0003 / 2000)
        self.assertAlmostEqual(lr(2000), 0.0003)
        self.assertLess(lr(45881), lr(45880))
        self.assertAlmostEqual(lr(total), 0.00003)

    def test_best_checkpoint_keeps_data_position(self):
        tok = Tokenizer.load(DEFAULT_TOKENIZER)
        config = dict(model="tiny", context=64, batch=32, seed=42, vocabulary=len(tok.vocab),
                      corpus={"train_tokens": 123456}, steps=137640)
        model = torch.nn.Linear(2, 3)
        original = model.weight.detach().clone()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "best.pt"
            path.with_name("config.json").write_text(json.dumps(config))
            torch.save(dict(model=model.state_dict(), tokenizer=tok.to_dict(), size="tiny",
                            step=30000, validation=2.965), path)
            model.reset_parameters()
            self.assertEqual(load_best(path, model, tok, config), (30000, 2.965))
            torch.testing.assert_close(model.weight, original)
            with self.assertRaisesRegex(ValueError, "batch"):
                load_best(path, model, tok, dict(config, batch=16))
            with self.assertRaisesRegex(ValueError, "remaining"):
                load_best(path, model, tok, dict(config, steps=30000))

    def test_deadline_across_midnight(self):
        expected = datetime(2026, 12, 15, 6, 50)
        self.assertEqual(next_deadline("06:50", datetime(2026, 12, 14, 22)), expected)
        self.assertEqual(next_deadline("06:50", datetime(2026, 12, 15, 1)), expected)
        with self.assertRaises(ValueError):
            next_deadline("24:00", expected)


if __name__ == "__main__":
    unittest.main()
