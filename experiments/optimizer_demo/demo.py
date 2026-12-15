"""Train three scores for the single prompt 'Koira' and inspect every update."""

import argparse

import torch
from torch.nn import functional as F

from llm.training.optimizers import MySGD


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lr", type=float, default=0.3)
    parser.add_argument("--momentum", type=float, default=0.0)
    args = parser.parse_args()

    words = ["haukkuu", "naukuu", "lentää"]
    target = torch.tensor([0])  # Koira haukkuu.
    scores = torch.nn.Parameter(torch.zeros(3))
    optimizer = MySGD([scores], lr=args.lr, momentum=args.momentum)

    print("Prompt: Koira      Candidates:", words)
    torch.set_printoptions(precision=4)
    for step in range(1, 6):
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(scores.unsqueeze(0), target)
        loss.backward()  # PyTorch calculates d(loss)/d(scores).
        print(f"\nStep {step}, loss before update = {loss.item():.4f}")
        print("  scores before ", scores.detach())
        print("  probabilities ", scores.detach().softmax(dim=0))
        print("  gradient      ", scores.grad)
        optimizer.step()  # Our code decides how to change the scores.
        print("  scores after  ", scores.detach())
        print("  probabilities ", scores.detach().softmax(dim=0))


if __name__ == "__main__":
    main()
