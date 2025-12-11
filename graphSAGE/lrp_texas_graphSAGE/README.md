# GraphSAGE LRP experiments (Texas dataset)

This workspace contains scripts to train a 2-layer GraphSAGE on the WebKB "Texas" dataset, compute LRP-style relevance scores, and run feature-pruning experiments.

Files
- `lrp_impl.py` : earlier conversion (keeps a direct LRP example).
- `lrp_utils.py` : utility functions to compute LRP relevance for GraphSAGE.
- `train_and_lrp.py` : trains GraphSAGE (n_layers=2), saves checkpoint and original metrics + relevance.
- `prune_features.py` : loads checkpoint, prunes features by dropping lowest-importance features (using original relevance), evaluates and saves metrics, masked inputs, relevance scores, and plots.
- `requirements.txt` : minimal dependencies.

Quick start

1. Install dependencies (recommended inside a virtualenv):

```bash
pip install -r requirements.txt
# You will also need a compatible torch and torch-geometric build for your CUDA/PyTorch version.
```

2. Train and compute original relevance:

```bash
python train_and_lrp.py
```

Outputs (saved under `results/` and `checkpoints/`):
- `checkpoints/graphsage_texas.pth` : model checkpoint.
- `results/original_metrics.json` : original test metrics (accuracy, f1, precision, recall, roc).
- `results/original_relevance.csv` : relevance scores per node x feature.
- `results/original_input.npy` : original input features saved as numpy array.

3. Run pruning experiments:

```bash
python prune_features.py
```

This will produce:
- `results/pruning_results.csv` : metrics per prune percentage.
- `results/masked_input_XX.npy` : masked inputs for each pruning level.
- `results/relevance_masked_XX.csv` : relevance after masking.
- `results/accuracy_vs_prune.png` : plot of accuracy vs pruning percent.

Notes and assumptions
- The LRP implementation here is a simple layerwise redistribution adapted from the original GCN code. It treats the last layer activations (logits) similarly to earlier code; for more precise LRP on GraphSAGE you may want to incorporate neighbor-aggregation contributions explicitly.
- The pruning script chooses features to drop by sorting original relevance summed across nodes and dropping the lowest-importance features. You can change the selection strategy in `prune_features.py`.
- Scripts assume the dataset downloads correctly via `torch_geometric.datasets.WebKB`.

If you'd like, I can run a short dry-run (if dependencies are available) or adjust pruning strategies (top-k, random, per-class importance).
