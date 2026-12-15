"""Check our updates against PyTorch and verify next-token training."""

import unittest
from copy import deepcopy

import torch

from llm.model.model import FinnishLM
from llm.training.optimizers import MyAdamW, MySGD
from experiments.simple_transformer.train import make_batch


class TrainingTests(unittest.TestCase):
    def compare(self, ours, reference, **options):
        x = torch.nn.Parameter(torch.tensor([0.3, -1.2, 0.0], dtype=torch.float64))
        y = torch.nn.Parameter(x.detach().clone())
        a, b = ours([x], **options), reference([y], **options)
        for i, grad in enumerate([[1, 0, -2], None, [-1, 0.1, 0], [0, 0, 0], [0.2, -0.5, 1]]):
            a.zero_grad(set_to_none=True)
            b.zero_grad(set_to_none=True)
            if grad is not None:
                x.grad = x.new_tensor(grad)
                y.grad = y.new_tensor(grad)
            a.step()
            b.step()
            torch.testing.assert_close(x, y, atol=1e-12, rtol=1e-12)
            if i == 2:
                # Restore state midway. The next steps should still agree.
                state = deepcopy(a.state_dict())
                a = ours([x], **options)
                a.load_state_dict(state)

    def test_sgd(self):
        self.compare(MySGD, torch.optim.SGD, lr=0.3)

    def test_momentum(self):
        self.compare(MySGD, torch.optim.SGD, lr=0.3, momentum=0.9)

    def test_adamw(self):
        self.compare(MyAdamW, torch.optim.AdamW, lr=0.001, betas=(0.9, 0.95),
                     weight_decay=0.1, eps=1e-8)

    def test_next_character(self):
        x, y = make_batch(torch.arange(20), 8, 3, "cpu")
        torch.testing.assert_close(y, x + 1)

    def test_no_looking_ahead(self):
        model = FinnishLM(10).eval()
        inputs = torch.tensor([[0, 1, 2, 3], [0, 1, 8, 9]])
        outputs = model(inputs)
        torch.testing.assert_close(outputs[0, :2], outputs[1, :2])


if __name__ == "__main__":
    unittest.main()
