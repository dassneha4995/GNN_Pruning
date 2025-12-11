# GCN Cora Training, LRP, and Feature Pruning

This workspace contains scripts to train a 2-layer GCN on the Cora dataset, compute Layer-wise Relevance Propagation (LRP) relevance scores for input features, and run a feature-pruning experiment that drops features by relevance and measures performance.

Files
- `train_gcn.py` — Train a 2-layer GCN, save checkpoint(s), compute and save metrics and relevance scores.
- `utils_lrp.py` — Utility functions: weight extraction and a simple LRP implementation for the 2-layer GCN.
- `prune_features.py` — Load the trained checkpoint, drop features by fraction (least relevant first), re-evaluate, save modified inputs, relevance scores, metrics, and plots.
- `lrp_impl.py` — Earlier GAT-based LRP script (kept for reference).

Usage
1. Install requirements (see `requirements.txt`).

```bash
pip install -r requirements.txt
```

2. Train and compute relevance:

```bash
python train_gcn.py
```

This creates an `outputs/` folder with checkpoints, `metrics.json`, `metrics_summary.csv`, and `cora_relevance_scores.csv`.

3. Run pruning experiments:

```bash
python prune_features.py
```

This creates `outputs/pruning/` with modified inputs, relevance CSVs for each pruning ratio, plots, and `pruning_results.json`.

Notes
- The LRP implementation is a simplified, vectorized z-rule for a 2-layer GCN (keeps shapes simple). It expects the model's `forward` to return `(z1, h1, z2, out)`.
- Metrics use scikit-learn for accuracy, macro F1, precision, recall and ROC AUC (OVR multiclass). ROC may be NaN for small class samples.
- If you want to force device selection (e.g., always use CPU), edit `train_gcn.py` and `prune_features.py` and set `device = torch.device('cpu')`.

If you'd like, I can:
- Run the training here and show the outputs.
- Add command-line flags to control epochs, pruning ratios, or pruning strategy (random vs relevance).
- Improve the LRP to explicitly use normalized adjacency and message weights for GCNConv.
