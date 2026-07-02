# activation-pruning-lab

Compress a trained neural network by deleting the neurons that barely fire.

Every trained network carries dead weight: hidden neurons whose activation is
near zero for essentially every input. They contribute almost nothing to the
output, yet each one costs a full column of incoming weights and a full row of
outgoing weights. This lab identifies them *empirically* — from activation
statistics on a validation set, not from weight magnitudes — and physically
removes them, producing a genuinely smaller network rather than a masked one.

The recipe:

1. **Train** a ReLU MLP as usual (pure numpy, backprop included).
2. **Profile** — pass the validation set through the network and record each
   hidden neuron's activation **mean** and **standard deviation**. With ReLU
   the activations are non-negative, so a near-zero mean is already damning;
   the std catches neurons that are quiet on average but occasionally spike.
3. **Prune** every neuron whose mean *and* std are both below threshold, by
   slicing the weight matrices (incoming column + outgoing row), so parameter
   savings compound across layers.
4. **Sweep** a grid of thresholds and plot/tabulate accuracy drop vs size
   reduction, then pick the operating point that fits your budget.

Typical result on the digits dataset: roughly **60–75% of parameters removed
for well under a 1-point accuracy drop** — because most neurons' activation
statistics pile up right next to zero (the demo saves a histogram showing
exactly this).

## Code map

| Path | What it does |
| --- | --- |
| `pruning_lab/mlp.py` | Minimal numpy MLP (He init, ReLU, softmax, minibatch SGD). `forward` exposes all hidden activations. |
| `pruning_lab/pruning.py` | `activation_stats` (per-neuron mean/std), `prune` (rebuilds a smaller MLP by slicing weights), `sweep` (threshold grid → trade-off table). |
| `demo.py` | Trains on digits, saves the activation-statistics histogram, prints the accuracy-vs-size table, reports the best ≤1pt-drop operating point. |
| `requirements.txt` | numpy, scikit-learn (dataset only), matplotlib. |

## Pipeline

```mermaid
flowchart LR
    A[Train MLP<br/>64-128-64-10] --> B[Forward pass<br/>on validation set]
    B --> C[Per-neuron<br/>activation mean + std]
    C --> D{mean &lt; t_m AND<br/>std &lt; t_s ?}
    D -->|yes| E[Delete neuron:<br/>slice W columns + rows]
    D -->|no| F[Keep neuron]
    E --> G[Smaller MLP]
    F --> G
    G --> H[Evaluate on test set<br/>accuracy vs params table]
    H -->|next threshold pair| C
```

## Run it

```bash
pip install -r requirements.txt
python demo.py
```

Takes under a minute on CPU. Outputs `activation_stats.png` plus a table like:

```
mean_th  std_th    hidden  test acc  acc drop    params  size cut
   0.10    0.40     47x23    0.97..    0.00..    ~4,300     ~65%
```

Tune the `thresholds` list in `demo.py` to explore the trade-off curve; the
pruned networks are real `MLP` objects, so you can also fine-tune them with
`pruned.fit(...)` to claw back accuracy after aggressive pruning.
