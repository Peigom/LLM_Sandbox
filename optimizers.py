"""Educational optimizers for dense gradients. PyTorch handles state and autograd."""

import torch
from torch.optim import Optimizer


# Notation used in both optimizers
# t = update step, θ = parameter tensor, L = loss, η = learning rate (lr)
# gₜ = ∇θ L(θₜ₋₁) is the gradient computed by loss.backward().
# Products, powers, roots and divisions below act on each element separately.


class MySGD(Optimizer):
    """Set momentum=0 for plain stochastic gradient descent."""

    def __init__(self, params, lr=0.1, momentum=0.0):
        if not (lr > 0 and 0 <= momentum < 1):
            raise ValueError("Require lr > 0 and 0 <= momentum < 1")
        super().__init__(params, dict(lr=lr, momentum=momentum))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr = group["lr"]
            momentum = group["momentum"]
            for param in group["params"]:
                gradient = param.grad
                if gradient is None:
                    continue

                # Plain SGD uses dₜ = gₜ.
                direction = gradient
                if momentum > 0:
                    state = self.state[param]
                    if "velocity" not in state:
                        state["velocity"] = torch.zeros_like(param)
                    # Momentum μ, initially v₀ = 0
                    # vₜ = μ vₜ₋₁ + gₜ
                    # dₜ = vₜ
                    velocity = momentum * state["velocity"] + gradient
                    state["velocity"] = velocity
                    direction = velocity

                # θₜ = θₜ₋₁ − η dₜ
                param -= lr * direction


class MyAdamW(Optimizer):
    """Adam with decoupled weight decay. Use float32 model parameters."""

    def __init__(self, params, lr=0.0003, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.01):
        b1, b2 = betas
        if not (lr > 0 and eps > 0 and weight_decay >= 0 and 0 <= b1 < 1 and 0 <= b2 < 1):
            raise ValueError("Invalid AdamW settings")
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr = group["lr"]
            b1, b2 = group["betas"]
            eps = group["eps"]
            weight_decay = group["weight_decay"]
            for param in group["params"]:
                gradient = param.grad
                if gradient is None:
                    continue

                # Each tensor has its own history, saved by optimizer.state_dict().
                state = self.state[param]
                if not state:
                    state["step"] = 0
                    state["m"] = torch.zeros_like(param)
                    state["v"] = torch.zeros_like(param)

                state["step"] = state["step"] + 1
                t = state["step"]

                # First moment (mean gradient), initially m₀ = 0
                # mₜ = β₁ mₜ₋₁ + (1 − β₁) gₜ
                m = b1 * state["m"] + (1 - b1) * gradient

                # Second raw moment (mean squared gradient), initially v₀ = 0
                # vₜ = β₂ vₜ₋₁ + (1 − β₂) gₜ²
                v = b2 * state["v"] + (1 - b2) * gradient ** 2
                state["m"] = m
                state["v"] = v

                # Both averages started at zero. Correct their early bias.
                # m̂ₜ = mₜ / (1 − β₁ᵗ)
                m_hat = m / (1 - b1 ** t)
                # v̂ₜ = vₜ / (1 − β₂ᵗ)
                v_hat = v / (1 - b2 ** t)

                # Decoupled weight decay with coefficient λ
                # θ′ = (1 − η λ) θₜ₋₁
                param *= 1 - lr * weight_decay

                # Adaptive update with ε to prevent division by zero
                # θₜ = θ′ − η m̂ₜ / (√(v̂ₜ) + ε)
                param -= lr * m_hat / (torch.sqrt(v_hat) + eps)
