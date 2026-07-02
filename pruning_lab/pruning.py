"""Activation-based neuron pruning.

A trained network always contains neurons that barely fire regardless of the
input. They contribute almost nothing to the output but still cost memory and
compute. We find them empirically:

1. Pass a validation set through the trained network.
2. For every hidden neuron, record the mean and standard deviation of its
   activation across the whole set (with ReLU, activations are non-negative,
   so a near-zero mean already says a lot; the std catches neurons that are
   silent on average but occasionally spike).
3. Drop every neuron whose mean AND std are both below their thresholds, and
   rebuild a physically smaller network by slicing the weight matrices.

Because pruning neuron j of layer l removes both its incoming weights
(column j of W[l]) and its outgoing weights (row j of W[l+1]), the parameter
savings compound across layers.
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np

from .mlp import MLP


def activation_stats(model: MLP, X_val: np.ndarray) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Per-neuron activation mean and std over the validation set."""
    _, hidden = model.forward(X_val)
    means = [h.mean(axis=0) for h in hidden]
    stds = [h.std(axis=0) for h in hidden]
    return means, stds


def prune(
    model: MLP,
    means: List[np.ndarray],
    stds: List[np.ndarray],
    mean_threshold: float,
    std_threshold: float,
) -> MLP:
    """Return a new, smaller MLP with low-activity neurons removed.

    A neuron survives if its activation mean OR std clears the corresponding
    threshold; it is pruned only when both statistics are near zero.
    """
    keep_masks = []
    for m, s in zip(means, stds):
        keep = (m >= mean_threshold) | (s >= std_threshold)
        if not keep.any():  # never let a layer go empty
            keep = np.zeros_like(keep)
            keep[np.argmax(m)] = True
        keep_masks.append(keep)

    new_sizes = (
        [model.sizes[0]] + [int(k.sum()) for k in keep_masks] + [model.sizes[-1]]
    )
    pruned = MLP(new_sizes)

    prev_keep = np.ones(model.sizes[0], dtype=bool)
    for layer, keep in enumerate(keep_masks):
        pruned.W[layer] = model.W[layer][prev_keep][:, keep].copy()
        pruned.b[layer] = model.b[layer][keep].copy()
        prev_keep = keep
    pruned.W[-1] = model.W[-1][prev_keep].copy()
    pruned.b[-1] = model.b[-1].copy()
    return pruned


def sweep(
    model: MLP,
    X_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    thresholds: Sequence[Tuple[float, float]],
) -> Tuple[float, int, List[Dict]]:
    """Prune at each (mean, std) threshold pair and measure the trade-off."""
    means, stds = activation_stats(model, X_val)
    base_acc = model.accuracy(X_test, y_test)
    base_params = model.n_params()

    rows: List[Dict] = []
    for mean_th, std_th in thresholds:
        p = prune(model, means, stds, mean_th, std_th)
        acc = p.accuracy(X_test, y_test)
        rows.append(
            {
                "mean_th": mean_th,
                "std_th": std_th,
                "hidden": "x".join(str(s) for s in p.sizes[1:-1]),
                "accuracy": acc,
                "acc_drop": base_acc - acc,
                "params": p.n_params(),
                "size_reduction": 1.0 - p.n_params() / base_params,
            }
        )
    return base_acc, base_params, rows
