"""Small CPU checks for both kinds of recurrence and the large presets."""

import unittest

import torch
from torch.nn import functional as F

from llm.model import build_model
from llm.model.layers.gated_deltanet import GatedDeltaNet, delta_scan
from llm.model.layers.recurrent_block import RecurrentBlock
from llm.training.checkpoint import check_architecture


def serial_scan(q, k, v, beta, log_decay):
    memory = q.new_zeros(*q.shape[:2], k.size(-1), v.size(-1))
    outputs = []
    for t in range(q.size(2)):
        memory = memory * log_decay[:, :, t].exp().unsqueeze(-1)
        key = k[:, :, t:t + 1]
        delta = beta[:, :, t:t + 1] * (v[:, :, t:t + 1] - key @ memory)
        memory = memory + key.transpose(-2, -1) @ delta
        outputs.append(q[:, :, t:t + 1] @ memory)
    return torch.cat(outputs, dim=2)


class RecurrenceTests(unittest.TestCase):
    def test_chunked_delta_scan_and_gradients(self):
        rng = torch.Generator().manual_seed(7)
        q, k, v, beta, decay = [torch.randn(2, 3, 19, d, generator=rng)
                                 for d in (4, 4, 6, 1, 1)]
        args = [x.requires_grad_() for x in
                (q, F.normalize(k, dim=-1), v, beta.sigmoid(), -F.softplus(decay))]
        expected = serial_scan(*args)
        actual = delta_scan(*args, chunk_size=8)
        torch.testing.assert_close(actual, expected)
        grad = torch.randn(actual.shape, generator=rng)
        torch.testing.assert_close(torch.autograd.grad(actual, args, grad),
                                   torch.autograd.grad(expected, args, grad))

    def test_causality_and_checkpointed_training(self):
        for arch in ("hybrid", "recurrent"):
            with self.subTest(arch=arch):
                m = build_model(arch, 32, "tiny")
                ids = torch.randint(0, 32, (2, 35))
                ids[1, :14] = ids[0, :14]
                logits = m(ids)
                torch.testing.assert_close(logits[0, :14], logits[1, :14])
                logits.square().mean().backward()
                gradients = [p.grad.clone() for p in m.parameters()]
                m.zero_grad(set_to_none=True)
                m.enable_gradient_checkpointing()
                m(ids).square().mean().backward()
                torch.testing.assert_close([p.grad for p in m.parameters()], gradients)

    def test_weight_sharing_and_iteration_guard(self):
        m = build_model("recurrent", 32, "tiny", iterations=3)
        once = build_model("recurrent", 32, "tiny", iterations=1)
        once.load_state_dict(m.state_dict())
        ids = torch.randint(0, 32, (1, 8))
        calls = []
        m.blocks[0].blocks[0].register_forward_hook(lambda *_: calls.append(1))
        self.assertFalse(torch.equal(m(ids), once(ids)))
        self.assertEqual(len(calls), 3)
        with self.assertRaises(ValueError):
            build_model("recurrent", 32, "tiny", iterations=0)
        with self.assertRaisesRegex(ValueError, "iterations"):
            check_architecture(dict(architecture="recurrent", iterations=2),
                               dict(architecture="recurrent", iterations=3))

    def test_large_models_without_allocating_weights(self):
        with torch.device("meta"):
            for size, context, depth, budget in (("300m", 2048, 24, 300_000_000),
                                                  ("500m", 4096, 28, 500_000_000)):
                for arch in ("llama", "hybrid", "recurrent"):
                    model = build_model(arch, 8192, size)
                    self.assertEqual(model.context, context)
                    count = sum(p.numel() for p in model.parameters())
                    self.assertLess(abs(count - budget), budget * 0.01)
                    if arch == "hybrid":
                        for i, block in enumerate(model.blocks):
                            self.assertEqual(isinstance(block.attention, GatedDeltaNet), i % 4 != 3)
                    if arch == "recurrent":
                        self.assertIsInstance(model.blocks[depth // 4], RecurrentBlock)
                        self.assertEqual(model.effective_depth, depth * 3 // 2)
