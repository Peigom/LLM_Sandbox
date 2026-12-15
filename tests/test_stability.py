"""Regression checks for query/key normalization and stability monitoring."""

import math
import unittest

import torch

from llm.model import build_model
from llm.model.layers.qk_norm import QueryKey
from llm.training.checkpoint import check_architecture
from llm.training.optimizers import MyAdamW
from llm.training.stability import (
    attention_stats, collect_attention, next_bad_probes, summarize_attention,
)


class StabilityTests(unittest.TestCase):
    def test_scale_and_dtype(self):
        layer = QueryKey(16)
        layer.enable_norm()
        q = torch.full((1, 4, 8, 16), 1e4, dtype=torch.bfloat16)
        k = -q[:, :2]
        qn, kn = layer(q, k)
        torch.testing.assert_close(qn, torch.ones_like(q))
        torch.testing.assert_close(kn, -torch.ones_like(k))

    def test_diagnostics_and_gradients(self):
        for arch, calls in (("transformer", 2), ("llama", 2), ("hybrid", 1), ("recurrent", 4)):
            with self.subTest(arch=arch):
                m = build_model(arch, 32, "tiny", qk_norm=True)
                x = torch.randint(0, 32, (2, 40))
                with collect_attention(m) as rows:
                    y = m(x)
                stats = summarize_attention(m, rows)
                self.assertEqual(len(stats), calls)
                self.assertTrue(all(math.isfinite(s["entropy"]) for s in stats))
                torch.testing.assert_close(m(x), y)
                self.assertEqual(len(rows), calls)
                y.square().mean().backward()
                for mod in m.modules():
                    if isinstance(mod, QueryKey):
                        for norm in (mod.q_norm, mod.k_norm):
                            self.assertTrue(torch.isfinite(norm.weight.grad).all())
                            self.assertGreater(norm.weight.grad.norm(), 0)
                copy = build_model(arch, 32, "tiny", qk_norm=True)
                copy.load_state_dict(m.state_dict())
                torch.testing.assert_close(copy(x), y)

    def test_causal_entropy(self):
        q = torch.zeros(1, 4, 64, 16)
        entropy, concentrated, maximum = attention_stats(q, q[:, :2])
        self.assertAlmostEqual(entropy.item(), sum(math.log(i) for i in range(2, 65, 2)) / 32, places=5)
        self.assertEqual(concentrated.item(), 0)
        self.assertEqual(maximum.item(), 0)

    def test_checkpoint_boundary(self):
        check_architecture({}, {"qk_norm": False})
        with self.assertRaisesRegex(ValueError, "normalization"):
            check_architecture({}, {"qk_norm": True})
        with self.assertRaisesRegex(ValueError, "normalization"):
            check_architecture({"qk_norm": True}, {})

    def test_consecutive_validation_failures(self):
        count = 0
        for score, expected in zip([3.2, 3.2, 3.1, 3.2, 3.3, 3.4], [1, 2, 0, 1, 2, 3]):
            count = next_bad_probes(score, 3., count, 0.05)
            self.assertEqual(count, expected)

    def test_adamw_sustained_updates(self):
        rng = torch.Generator().manual_seed(42)
        a = torch.nn.Parameter(torch.randn(16, 16, generator=rng) * 0.02)
        b = torch.nn.Parameter(a.detach().clone())
        settings = dict(lr=0.0001, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1)
        custom = MyAdamW([a], **settings)
        reference = torch.optim.AdamW([b], **settings)
        for i in range(1000):
            grad = torch.randn(a.shape, generator=rng) * (1., 1e-4, 1e-8)[i % 3]
            a.grad, b.grad = grad, grad.clone()
            custom.step()
            reference.step()
        torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)
