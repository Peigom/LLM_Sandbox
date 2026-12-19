from collections import Counter
import math
import unittest

import torch

from llm.preprocessing.prepare_dpo import prepare
from llm.tokenization.tokenizer import Tokenizer
from llm.training.dpo_loss import dpo_loss, sequence_logps
from llm.training.train_sft import collate


class DPOTest(unittest.TestCase):
    def test_preference_gradient_and_fixed_reference(self):
        policy = torch.tensor([[-5., -20.], [-7., -4.]], requires_grad=True)
        reference = policy.detach().clone().requires_grad_()
        loss, rewards = dpo_loss(policy, reference, 0.1)
        self.assertAlmostEqual(loss.item(), math.log(2))
        self.assertEqual(rewards.abs().sum().item(), 0)
        loss.backward()
        self.assertIsNone(reference.grad)
        self.assertTrue((policy.grad[:, 0] < 0).all())
        self.assertTrue((policy.grad[:, 1] > 0).all())

    def test_answer_sum_including_eos(self):
        t = Tokenizer()
        batch = [(torch.tensor([t.BOS, 10, 11, t.EOS]), 2),
                 (torch.tensor([t.BOS, 10, 12, 13, t.EOS]), 2)]
        x, y = collate(batch)
        logits = torch.zeros(*x.shape, len(t.vocab), requires_grad=True)
        scores = sequence_logps(logits, y)
        torch.testing.assert_close(scores, -math.log(len(t.vocab)) * torch.tensor([2., 3.]))
        scores.sum().backward()
        self.assertTrue((logits.grad[y == -100] == 0).all())

    def test_filter_pairs(self):
        row = dict(instruction="Mitä?", response_accepted="A", response_rejected="B",
                   rejected_response_lang="fi")
        rows = [dict(row, response_rejected="a"), dict(row, rejected_response_lang="en"),
                dict(row, response_rejected="x" * 1024), row, dict(row, instruction=" MITÄ? ")]
        counts = Counter()
        pairs = list(prepare(rows, Tokenizer(), set(), counts))
        self.assertEqual([p["index"] for p in pairs], [3])
        self.assertEqual(sum(counts.values()), 4)
