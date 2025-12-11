Project: BA-Shapes GCN training and feature-pruning

Contents
- `train_gcn.py` : Train a 2-layer GCN on the BA-Shapes dataset. Saves checkpoint, original input, metrics, and relevance scores (LRP).
- `prune_features.py` : Load checkpoint and original inputs; for several pruning ratios, drop features by applying a binary mask, re-evaluate the model, recompute relevance scores, and save metrics, modified inputs, and plots.
- `requirements.txt` : Python packages used.

Quickstart

1. Create / activate environment (conda recommended) and install dependencies from `requirements.txt`.

2. Train the model and compute original relevance/matrics:

```bash
python train_gcn.py
```

Outputs will be written to `outputs/`:
- `gcn_ba_shapes_ckpt.pth` : saved checkpoint
- `original_input.npy` : saved node features
- `original_metrics.json` : test metrics
- `relevance_scores.npy` / `relevance_scores.csv` : LRP relevance per node x feature

3. Run pruning experiments:

```bash
python prune_features.py
```

Results will be written to `prune_results/` with subfolders for each pruning ratio, containing `modified_input.npy`, `relevance_scores.npy`, and `metrics.json`. A summary plot `prune_metrics.png` and `summary.json` are also saved.

Notes
- The scripts use the deprecated `BAShapes()` dataset loader from `torch_geometric` (matching your installed version). If you prefer dataset files on disk or the new API (`ExplainerDataset` + `graph_generator.BAGraph`), edit `train_gcn.py` accordingly.
- Relevance is computed using a simple LRP-style propagation implemented inside the scripts; this is a basic implementation adapted to the two-layer GCN used here.
