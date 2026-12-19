import json
from pathlib import Path
import tempfile
import unittest

import torch

from llm.preprocessing.prepare_instruct import encode_pair
from llm.tokenization.tokenizer import Tokenizer
from llm.training.train_sft import collate, load_split


class SFTTest(unittest.TestCase):
    def test_mask_and_padding(self):
        tokenizer = Tokenizer()
        examples = []
        for question, answer in [("A", "Ö"), ("Long question", "Long answer")]:
            ids, start = encode_pair(tokenizer, question, answer)
            examples.append((torch.tensor(ids), start))
        x, y = collate(examples)
        for i, (ids, start) in enumerate(examples):
            self.assertTrue(torch.equal(x[i, :len(ids)-1], ids[:-1]))
            self.assertTrue((x[i, len(ids)-1:] == tokenizer.PAD).all())
            self.assertTrue((y[i, :start-1] == -100).all())
            self.assertTrue(torch.equal(y[i, start-1:len(ids)-1], ids[start:]))
            self.assertEqual(y[i, len(ids)-2], tokenizer.EOS)
            self.assertTrue((y[i, len(ids)-1:] == -100).all())

    def test_reject_wrong_boundary(self):
        tokenizer = Tokenizer()
        ids, start = encode_pair(tokenizer, "A", "ABC")
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "train.jsonl"
            path.write_text(json.dumps(dict(question="A", answer="ABC", input_ids=ids,
                                            answer_start=start + 1)))
            with self.assertRaises(ValueError):
                load_split(path, tokenizer, 64)
