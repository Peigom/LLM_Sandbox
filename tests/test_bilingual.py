import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from llm.preprocessing.prepare_bilingual import WEIGHTS, build, documents, train_tokenizer
from llm.training.train_epoch import batch_from_blocks, load_tokens


class BilingualTest(unittest.TestCase):
    def test_mapped_batches(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = np.array([32767, 8, 11, 12, 0, 1, 21, 2], dtype="<u2").tobytes()
            (root / "train.bin").write_bytes(data)
            info = dict(train_tokens=8, train_sha256=hashlib.sha256(data).hexdigest())
            for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
                resident, mapped = [load_tokens(root, "train", info, 32768, device, mmap=flag)
                                    for flag in (False, True)]
                self.assertEqual(mapped.device.type, "cpu")
                order = torch.tensor([1, 0], device=device)
                positions = torch.arange(5, device=device)
                torch.testing.assert_close(batch_from_blocks(mapped, order, positions),
                                           batch_from_blocks(resident, order, positions))
            with self.assertRaisesRegex(ValueError, "Invalid token"):
                load_tokens(root, "train", info, 8192, mmap=True)
            info["train_sha256"] = "broken"
            with self.assertRaisesRegex(ValueError, "Checksum"):
                load_tokens(root, "train", info, 32768, mmap=True)

    def test_document_splits(self):
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq
        except ImportError:
            self.skipTest("PyArrow is a preparation-only dependency")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sources = {}
            for name in WEIGHTS:
                path = root / (name + ".parquet")
                texts = [f"{name} {i} " + "Metsä forest. " * 10 for i in range(600)]
                pq.write_table(pa.table({"text": texts + texts}), path)
                sources[name] = [dict(path=str(path))]
            tokenizer = train_tokenizer(sources, 2000, 280)
            tokenizer.save(root / "tokenizer.json")
            build(sources, root, 40_000, 1)
            info = json.loads((root / "manifest.json").read_text())
            self.assertGreaterEqual(info["train_tokens"], 40000)
            self.assertEqual(set(info["counts"]), set(WEIGHTS))
            expected = {text: held for files in sources.values() for _, held, text in documents(files)}
            seen = set()
            for split in ("train", "valid"):
                ids = load_tokens(root, split, info, 280, mmap=True).tolist()
                start = 0
                for i, token in enumerate(ids):
                    if token == tokenizer.EOS:
                        text = tokenizer.decode(ids[start:i])
                        self.assertEqual(expected[text], split == "valid")
                        self.assertNotIn(text, seen)
                        seen.add(text)
                        start = i + 1
                self.assertEqual(start, len(ids))
