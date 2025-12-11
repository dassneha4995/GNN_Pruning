# GAT Training, LRP-like Relevance and Feature Pruning

This workspace contains scripts to train a 2-layer GAT on the Amazon Computers dataset (alias `amazonpc`), compute per-node feature relevance (gradient * input), save checkpoints and metrics, and run feature-pruning experiments.

Files
- `train_gat.py`: Train a 2-layer GAT (default hidden=64) and save checkpoint, test metrics (JSON), and relevance CSV (gradient * input).
- `prune_features.py`: Load a saved checkpoint and baseline relevance (or compute it), prune features at multiple ratios (drop least-important features), re-evaluate the model, save metrics, modified inputs, relevance, and a metrics plot.
- `requirements.txt`: Python packages used.

Usage

- Train model and compute baseline relevance:
```bash
python train_gat.py --dataset amazonpc --outdir output --epochs 200
```

- Run pruning experiments (example):
```bash
python prune_features.py --checkpoint output/gat_checkpoint.pt --outdir prune_output --ratios 0.0 0.1 0.2 0.3 0.5
```

Notes
- Relevance method: currently uses a simple `gradient * input` per node-feature for the predicted class of each node. This is fast and deterministic; if you want a true LRP implementation for GAT, we can implement an attention-aware propagation.
- Metric calculation uses macro averages for precision/recall/F1 and OVR ROC-AUC when possible.

If you'd like I can:
- Add support for loading a separate trained checkpoint file that was produced externally.
- Replace relevance with an LRP implementation that mirrors the previous GCN-style propagation.
- Add a script to aggregate per-node relevances to per-class or per-community scores.
