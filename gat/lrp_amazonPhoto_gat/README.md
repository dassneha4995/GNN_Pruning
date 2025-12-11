GAT Amazon-Photo training and feature-pruning utilities

Files added:
- `train_gat.py`: Train a 2-layer GAT on the Amazon-Photo dataset. Saves best checkpoint, final model, metrics (Acc, F1, Precision, Recall, ROC AUC if available), and relevance scores (LRP) computed on the original input.
- `prune_features.py`: Load saved checkpoint, compute per-feature importance from relevance scores (mean across nodes), drop a percentage of features (zero them), evaluate model again, save metrics, modified inputs, relevance scores, and plots.
- `requirements.txt`: Python dependencies (see below).

Quick start
1. Install dependencies (prefer a virtualenv):

```bash
pip install -r requirements.txt
```

2. Train the model (uses GPU if available):

```bash
python train_gat.py --epochs 100 --output-dir gat_outputs --checkpoint-path gat_best.ckpt
```

3. Run pruning experiments (example 10%,20%,30%):

```bash
python prune_features.py --checkpoint-path gat_best.ckpt --output-dir gat_outputs --prune-pcts 0.1 0.2 0.3
```

Outputs
- `gat_outputs/metrics.json` — final metrics for train/val/test
- `gat_outputs/relevance_input.npy` and `.csv` — LRP per-node per-feature relevance on original input
- `gat_outputs/prune_<pct>/` — per-experiment results (mask, relevance, metrics)
- `gat_outputs/prune_test_accuracy.png` — plot of test accuracy vs prune percentage

Notes
- The LRP implementation is approximate for GAT and combines linear weights across heads when necessary. The scripts are designed to be runnable and self-contained.
