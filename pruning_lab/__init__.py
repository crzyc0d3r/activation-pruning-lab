"""Activation-based neuron pruning for model compression, in pure numpy."""

from .mlp import MLP
from .pruning import activation_stats, prune, sweep

__all__ = ["MLP", "activation_stats", "prune", "sweep"]
