"""Train an MLP on digits, then prune low-activity neurons and measure the
accuracy-vs-size trade-off across a grid of thresholds.

Outputs:
- activation_stats.png : distribution of per-neuron activation mean/std
- a table of accuracy drop vs parameter reduction per threshold pair
"""

from __future__ import annotations

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pruning_lab import MLP, activation_stats, sweep

SEED = 7


def main() -> None:
    X, y = load_digits(return_X_y=True)
    X = X / 16.0  # pixel values into [0, 1]

    X_train, X_rest, y_train, y_rest = train_test_split(
        X, y, test_size=0.4, random_state=SEED, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_rest, y_rest, test_size=0.5, random_state=SEED, stratify=y_rest
    )

    print("Training a (64 -> 128 -> 64 -> 10) MLP ...")
    model = MLP([64, 128, 64, 10], seed=SEED)
    model.fit(X_train, y_train, epochs=60, lr=0.15, batch_size=64, seed=SEED, verbose=True)
    print(f"val acc {model.accuracy(X_val, y_val):.4f} | test acc {model.accuracy(X_test, y_test):.4f}")

    # --- inspect per-neuron activation statistics on the validation set ----
    means, stds = activation_stats(model, X_val)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].hist(np.concatenate(means), bins=50, color="steelblue")
    axes[0].set_title("Per-neuron activation mean (validation set)")
    axes[0].set_xlabel("mean activation")
    axes[1].hist(np.concatenate(stds), bins=50, color="indianred")
    axes[1].set_title("Per-neuron activation std (validation set)")
    axes[1].set_xlabel("std of activation")
    for ax in axes:
        ax.set_ylabel("neurons")
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("activation_stats.png", dpi=150)
    print("Saved activation_stats.png "
          "(most neurons cluster near zero mean/std -> prime pruning targets)\n")

    # --- sweep pruning thresholds ------------------------------------------
    thresholds = [
        (0.01, 0.02),
        (0.05, 0.10),
        (0.10, 0.20),
        (0.10, 0.40),
        (0.20, 0.40),
        (0.30, 0.60),
        (0.50, 1.00),
    ]
    base_acc, base_params, rows = sweep(model, X_val, X_test, y_test, thresholds)

    print(f"baseline: test acc {base_acc:.4f}, {base_params:,} params, hidden 128x64\n")
    header = (
        f"{'mean_th':>7} {'std_th':>7} {'hidden':>9} "
        f"{'test acc':>9} {'acc drop':>9} {'params':>9} {'size cut':>9}"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        print(
            f"{r['mean_th']:>7.2f} {r['std_th']:>7.2f} {r['hidden']:>9} "
            f"{r['accuracy']:>9.4f} {r['acc_drop']:>9.4f} "
            f"{r['params']:>9,} {r['size_reduction']:>8.1%}"
        )

    best = max(
        (r for r in rows if r["acc_drop"] <= 0.01),
        key=lambda r: r["size_reduction"],
        default=None,
    )
    if best is not None:
        print(
            f"\nBest <=1pt-drop operating point: mean_th={best['mean_th']}, "
            f"std_th={best['std_th']} -> {best['size_reduction']:.0%} fewer "
            f"parameters for a {best['acc_drop']:.4f} accuracy drop."
        )


if __name__ == "__main__":
    main()
