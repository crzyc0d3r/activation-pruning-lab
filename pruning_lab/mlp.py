"""A minimal fully-connected network in numpy.

The forward pass can return every hidden-layer activation, which is what the
pruning step needs: neuron importance is estimated from the statistics of
these activations over a validation set, not from the weights themselves.
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np


def relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, x)


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


class MLP:
    """ReLU MLP with softmax output, trained with minibatch SGD."""

    def __init__(self, sizes: Sequence[int], seed: int = 0):
        rng = np.random.default_rng(seed)
        self.sizes = list(sizes)
        # He initialization for ReLU layers. W[l] has shape (fan_in, fan_out).
        self.W = [
            rng.normal(0.0, np.sqrt(2.0 / fan_in), size=(fan_in, fan_out))
            for fan_in, fan_out in zip(self.sizes[:-1], self.sizes[1:])
        ]
        self.b = [np.zeros(fan_out) for fan_out in self.sizes[1:]]

    # ------------------------------------------------------------- inference
    def forward(self, X: np.ndarray) -> Tuple[np.ndarray, List[np.ndarray]]:
        """Return (class probabilities, list of hidden activations)."""
        a = X
        hidden: List[np.ndarray] = []
        for W, b in zip(self.W[:-1], self.b[:-1]):
            a = relu(a @ W + b)
            hidden.append(a)
        probs = softmax(a @ self.W[-1] + self.b[-1])
        return probs, hidden

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.forward(X)[0].argmax(axis=1)

    def accuracy(self, X: np.ndarray, y: np.ndarray) -> float:
        return float((self.predict(X) == y).mean())

    def n_params(self) -> int:
        return int(sum(W.size + b.size for W, b in zip(self.W, self.b)))

    # -------------------------------------------------------------- training
    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        epochs: int = 40,
        lr: float = 0.1,
        batch_size: int = 64,
        seed: int = 0,
        verbose: bool = False,
    ) -> "MLP":
        rng = np.random.default_rng(seed)
        Y = np.eye(self.sizes[-1])[y]
        n = len(X)
        for epoch in range(epochs):
            order = rng.permutation(n)
            for start in range(0, n, batch_size):
                idx = order[start : start + batch_size]
                self._sgd_step(X[idx], Y[idx], lr)
            if verbose and (epoch + 1) % 10 == 0:
                print(f"  epoch {epoch + 1:>3}: train acc {self.accuracy(X, y):.4f}")
        return self

    def _sgd_step(self, Xb: np.ndarray, Yb: np.ndarray, lr: float) -> None:
        # Forward pass, caching layer inputs.
        acts = [Xb]  # acts[l] is the input to layer l
        a = Xb
        for W, b in zip(self.W[:-1], self.b[:-1]):
            a = relu(a @ W + b)
            acts.append(a)
        probs = softmax(a @ self.W[-1] + self.b[-1])

        # Backward pass (softmax + cross-entropy gives probs - targets).
        m = len(Xb)
        delta = (probs - Yb) / m
        grads_W: List[np.ndarray] = []
        grads_b: List[np.ndarray] = []
        for layer in range(len(self.W) - 1, -1, -1):
            grads_W.insert(0, acts[layer].T @ delta)
            grads_b.insert(0, delta.sum(axis=0))
            if layer > 0:
                delta = (delta @ self.W[layer].T) * (acts[layer] > 0)

        for W, gW in zip(self.W, grads_W):
            W -= lr * gW
        for b, gb in zip(self.b, grads_b):
            b -= lr * gb
