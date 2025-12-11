# GCN on CiteSeer with LRP and Feature Pruning

This workspace contains scripts to train a 2-layer GCN on the CiteSeer dataset, compute Layerwise Relevance Propagation (LRP) relevance scores, and run feature-pruning experiments.

Files:
- `train_gcn.py`: Train a 2-layer GCN (n_layers=2), save checkpoint to `checkpoints/gcn_citeseer_ckpt.pth`, save original metrics to `results/original_metrics.json`, and save relevance scores to `results/relevance_scores.npy` and `results/relevance_scores_vectorized.csv`.
- `prune_features.py`: Load the saved checkpoint and relevance scores, prune features at several ratios (drop least relevant features globally), evaluate model after masking, save masked inputs and relevance scores under `results/`, and save plots under `results/plots/`.
- `lrp_impl.py`: An earlier LRP implementation used for exploration (kept for reference).

Usage (example):

1. Install dependencies (requires PyTorch, PyTorch Geometric, scikit-learn, matplotlib, pandas):

```
pip install torch torchvision torchaudio
pip install torch-scatter torch-sparse torch-cluster torch-spline-conv torch-geometric
pip install scikit-learn matplotlib pandas
```

2. Train the model and compute relevance scores:

```
python train_gcn.py
```

3. Run pruning experiments (after training completes):

```
python prune_features.py
```

Outputs:
- `checkpoints/gcn_citeseer_ckpt.pth` - saved checkpoint (best validation)
- `results/original_metrics.json` - accuracy, precision, recall, F1, ROC for train/val/test
- `results/relevance_scores.npy` and `results/relevance_scores_vectorized.csv` - relevance per node-feature
- `results/masked_input_rXX.npy` - masked inputs for each pruning ratio
- `results/relevance_rXX.npy` - relevance scores after masking
- `results/prune_metrics.json` - metrics for each pruning ratio
- `results/plots/test_accuracy_vs_pruning.png` - plot of test accuracy vs pruning ratio

Notes:
- The pruning script aggregates relevance across nodes to obtain a global per-feature importance, then drops the least important features. You can modify `prune_features.py` to use random baselines or per-node masks.
- Training and evaluation use the standard train/val/test masks provided with the Planetoid CiteSeer split.
