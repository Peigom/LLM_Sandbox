"""Small CPU checks for windows, objective functions and ranking."""

import unittest

import torch
from torch.nn import functional as F

from experiments.word2vec.evaluate_embeddings import retrieval
from experiments.word2vec.train_embeddings import WordVectors, split_window, windows


class EmbeddingTests(unittest.TestCase):
    def test_document_boundaries_and_center(self):
        rows = windows([1, 2, 3, 10, 10, 4, 5, 6, 7], 10, 1)
        center, context = split_window(rows)
        self.assertEqual(center.tolist(), [2, 5, 6])
        self.assertEqual(context.tolist(), [[1, 3], [4, 6], [5, 7]])

    def test_skipgram_equals_explicit_pair_training(self):
        model = WordVectors(10, 4)
        rows = torch.tensor([[2, 3, 2], [4, 5, 6]])
        loss = model.loss(rows, "skipgram")
        pair_logits = model.E[[3, 3, 5, 5]] @ model.W.T
        reference = F.cross_entropy(pair_logits, torch.tensor([2, 2, 4, 6]))
        torch.testing.assert_close(loss, reference)
        gradients = torch.autograd.grad(loss, (model.E, model.W))
        expected = torch.autograd.grad(reference, (model.E, model.W))
        torch.testing.assert_close(gradients, expected)

    def test_cbow_averages_neighbors_only(self):
        model = WordVectors(7, 3)
        rows = torch.tensor([[1, 2, 3, 4, 5]])
        mean = (model.E[1] + model.E[2] + model.E[4] + model.E[5]) / 4
        expected = F.cross_entropy(mean @ model.W.T, torch.tensor(3))
        torch.testing.assert_close(model.loss(rows, "cbow"), expected)

    def test_retrieval_excludes_self(self):
        vectors = torch.tensor([[1., 0.], [1., 0.1], [0., 1.], [0.1, 1.]])
        unit = F.normalize(vectors)
        scores = retrieval(unit @ unit.T, torch.arange(4), torch.tensor([0, 0, 1, 1]), "abcd")
        self.assertEqual(scores["correct"], 4)
        self.assertEqual(scores["nearest"]["a"], "b")


if __name__ == "__main__":
    unittest.main()
