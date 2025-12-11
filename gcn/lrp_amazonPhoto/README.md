Project: GCN training and feature pruning on Amazon Photo

Files added:
- `train_gcn.py`: Train a 2-layer GCN on the Amazon dataset (Photo by default). Saves checkpoint, test metrics, and LRP relevance scores for the original input.
- `prune_features.py`: Load a saved checkpoint and precomputed relevance scores, prune features by removing the lowest-relevance features at several percentages, re-evaluate the model, compute re-run relevance, and save metrics/plots/modified inputs.

Quick start:
1. Train model (example quick run, 2 epochs for smoke test):

```bash
python train_gcn.py --dataset Photo --epochs 2 --device cpu
```

2. Full training (example):

```bash
python train_gcn.py --dataset Photo --epochs 200 --device cpu
```

Outputs:
- `checkpoints/gcn_photo_ckpt.pth` : saved checkpoint (model + optimizer + metadata)
- `outputs/photo_metrics.json` : test metrics and train history
- `outputs/photo_relevance_scores.csv` and `.pt` : per-node per-feature relevance scores

3. Pruning experiments (example):

```bash
python prune_features.py --dataset Photo --checkpoint_path checkpoints/gcn_photo_ckpt.pth --relevance_pt outputs/photo_relevance_scores.pt --device cpu
```

- `prune_outputs/` contains subfolders for each pruning ratio with `masked_input.pt`, `relevance.csv`, and a summary CSV `prune_metrics_summary.csv` and plot `accuracy_vs_prune.png`.

Notes & assumptions:
- The scripts default the dataset root to the `Amazon_Computers` folder in the workspace. If your Amazon Photo dataset is stored elsewhere, pass `--root /path/to/dataset`.
- LRP implementation focuses relevance on the predicted class per node.
- Pruning removes features globally (same mask applied to all nodes) based on the sum of relevance across nodes (lowest relevance removed first).
- Metrics include Accuracy, Macro F1, Macro Precision, Macro Recall, and ROC AUC (when computable).

If you want me to:
- Run a full training run here (it may take several minutes), I can start it.
- Change the pruning strategy (random, highest-relevance, per-node pruning), tell me which strategy to add.
- Add GPU support suggestions or a requirements file.
