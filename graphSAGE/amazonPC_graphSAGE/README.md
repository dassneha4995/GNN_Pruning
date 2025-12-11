# GraphSAGE LRP + Feature Pruning

This workspace contains scripts to train a 2-layer GraphSAGE on the Amazon Computers dataset, compute Layer-wise Relevance Propagation (LRP) scores per input feature, and run feature-pruning experiments.

Files:
- `lrp_impl.py`: Modular GraphSAGE and `compute_lrp(model, data)` function. When run directly it computes relevance for the default GraphSAGE (untrained) on the Amazon Computers dataset.
- `train_graphsage.py`: Train GraphSAGE, save checkpoint, evaluate original metrics, and compute/save original relevance scores.
- `prune_features.py`: Load a trained checkpoint, prune input features by relevance percentiles, evaluate model on pruned inputs, recompute relevance, save metrics and plots.

Quick start

1. Install dependencies (see `requirements.txt`):

```bash
python -m pip install -r requirements.txt
```

2. Train model (saves checkpoint and original metrics/relevance):

```bash
python train_graphsage.py --epochs 200 --out-dir output
```

3. Run pruning experiments (use checkpoint saved by training):

```bash
python prune_features.py --ckpt-path output/graphsage_checkpoint.pth --out-dir prune_output --pruning-pcts 0.1 0.2 0.5 0.8
```

Outputs
- `output/graphsage_checkpoint.pth`: model checkpoint
- `output/metrics_original.json`: original metrics (Acc, F1, Precision, Recall, ROC)
- `output/relevance_original.csv`: per-node per-feature relevance scores
- `prune_output/`: contains per-pruning-level modified inputs, relevance CSVs, metrics JSONs, aggregated `pruning_results.json` and `pruning_metrics.png` plot

Notes
- The PyTorch Geometric installation can be platform specific. If you run into import errors for `torch_geometric`, follow the official install guide: https://pytorch-geometric.readthedocs.io
- LRP implementation is approximate for SAGEConv when `lin_l` and `lin_r` exist: the helper averages them to produce a single weight matrix. If you want separate treatment of self vs neighbor transformations in LRP, I can adapt the propagation rules accordingly.
