"""CPU checks for the Llama-style model and checkpoint boundaries."""

import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from llm.inference.generate import sample
from llm.model import build_model, FinnishLM, LlamaLM
from llm.model.layers.attention import Attention
from llm.model.layers.rope import RotaryEmbedding
from llm.model.layers.rmsnorm import RMSNorm
from llm.tokenization.tokenizer import DEFAULT_TOKENIZER, Tokenizer
from llm.training.checkpoint import check_architecture
from llm.training.train_epoch import backward_batch, default_corpus


class LlamaTests(unittest.TestCase):
    def test_preset(self):
        data, path = default_corpus("llama", "120m")
        self.assertEqual(data.name, "fin-bpe16384")
        tokenizer = Tokenizer.load(path)
        self.assertEqual(len(tokenizer.vocab), 16384)
        with torch.device("meta"):
            model = LlamaLM(len(tokenizer.vocab), "120m")
        self.assertEqual(model.context, 1024)
        self.assertEqual(len(model.blocks), 16)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 132_932_352)

    def test_other_presets_keep_original_tokenizer(self):
        for arch, size in [("transformer", "120m"), ("llama", "300m"), ("hybrid", "120m")]:
            data, path = default_corpus(arch, size)
            self.assertEqual(data.name, "fin-bpe8192")
            self.assertEqual(path, DEFAULT_TOKENIZER)

    def test_rmsnorm_and_rotation(self):
        x = torch.randn(2, 4, 7, 16)
        norm = RMSNorm(16)
        torch.testing.assert_close(norm(x), F.rms_norm(x, (16,), eps=1e-5))
        rope = RotaryEmbedding(16, 8)
        y = rope(x)
        torch.testing.assert_close(y[:, :, 0], x[:, :, 0])
        torch.testing.assert_close(y.norm(dim=-1), x.norm(dim=-1))
        # Moving both vectors one position preserves their inner product.
        offset = rope(torch.roll(x, 1, dims=2))
        torch.testing.assert_close((offset[:, :, 1] * offset[:, :, 2]).sum(-1),
                                   (y[:, :, 0] * y[:, :, 1]).sum(-1))

    def test_grouped_heads_match_explicit_repetition(self):
        attention = Attention(32, 4, 2)
        rope = RotaryEmbedding(8, 8)
        x = torch.randn(2, 7, 32)
        q, k, v = attention.qkv(x).split((32, 16, 16), -1)
        q, k, v = [t.reshape(2, 7, -1, 8).transpose(1, 2) for t in (q, k, v)]
        ref = F.scaled_dot_product_attention(
            rope(q), rope(k).repeat_interleave(2, 1), v.repeat_interleave(2, 1),
            is_causal=True
        )
        expected = attention.project(ref.transpose(1, 2).reshape(2, 7, 32))
        torch.testing.assert_close(attention(x, rope), expected)

    def test_causal_and_trainable(self):
        model = build_model("llama", 32, "tiny")
        x = torch.tensor([[1, 2, 3, 4], [1, 2, 5, 6]])
        logits = model(x)
        torch.testing.assert_close(logits[0, :2], logits[1, :2])
        loss = backward_batch(model, x[:, :-1], x[:, 1:], 1)
        self.assertTrue(torch.isfinite(loss))
        for name, param in model.named_parameters():
            self.assertTrue(torch.isfinite(param.grad).all(), name)
            self.assertGreater(param.grad.abs().sum().item(), 0, name)
        with self.assertRaises(ValueError):
            model(torch.zeros(1, model.context + 1, dtype=torch.long))

    def test_legacy_and_cross_architecture(self):
        self.assertIsInstance(build_model("transformer", 32, "tiny"), FinnishLM)
        check_architecture({}, {"architecture": "transformer"})
        with self.assertRaisesRegex(ValueError, "architecture"):
            check_architecture({}, {"architecture": "llama"})

    def test_optional_eos_and_mode(self):
        tok = Tokenizer()
        model = LlamaLM(len(tok.vocab)).eval()
        logits = torch.full((1, 1, len(tok.vocab)), -torch.inf)
        logits[..., tok.EOS] = 1000
        logits[..., ord("a")] = 0
        with patch.object(model, "forward", return_value=logits):
            self.assertEqual(sample(model, tok, "b", 3, stop_at_eos=True), "b")
            self.assertEqual(sample(model, tok, "b", 3), "baaa")
        self.assertFalse(model.training)
