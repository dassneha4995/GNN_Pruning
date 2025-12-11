# GAT + LRP on CiteSeer

This workspace contains scripts to train a 2-layer GAT on the CiteSeer dataset, compute LRP relevance scores for features, and run feature-pruning experiments.

Files
- `train_gat.py` — Train a 2-layer GAT, save checkpoint, save metrics, and compute/save relevance scores for the original input.
- `prune_features.py` — Load the saved checkpoint and, for several pruning percentages, drop the lowest-relevance features, evaluate the model, save metrics, plots, masked inputs and relevance scores.
- `lrp_impl.py` — earlier LRP exploratory script (kept for reference).
- `requirements.txt` — Recommended Python packages.

Quick start

1. Create and activate a Python environment (example using conda):

```bash
conda create -n gat-lrp python=3.8 -y
conda activate gat-lrp
pip install -r requirements.txt
# Follow torch-geometric installation instructions for your platform; see https://pytorch-geometric.readthedocs.io/
```

2. Train the GAT and compute relevance for the original input:

```bash
python train_gat.py --epochs 200 --out-dir output
```

Outputs written to `output/`:
- `gat_citeseer_ckpt.pth` — saved checkpoint (best val).
- `test_metrics.csv`, `val_metrics.csv`, `train_metrics.csv` — metrics per split.
- `relevance_original.csv` — relevance scores matrix (nodes x features).

3. Run pruning experiments (loads checkpoint):

```bash
python prune_features.py --ckpt output/gat_citeseer_ckpt.pth --out-dir prune_output --pruning 0.0 0.1 0.2 0.5 0.8
```

Outputs under `prune_output/`:
- `pct_<N>/` — folder for each pruning percent containing `mask.npy`, `masked_x.npy`, `relevance_masked.csv`, `test_metrics.csv`, etc.
- `pruning_metrics_summary.csv` — aggregated metrics across pruning levels.
- `test_acc_vs_pruning.png` — plot of test accuracy vs pruning percent.

Notes and extension ideas
- The LRP implementation uses a vectorized, approximate propagation and integrates average attention per target node (coarse). For more faithful LRP along edges (edge-wise redistribution), update the LRP routine to distribute target relevance across incoming edges proportionally using per-edge attention and the contribution C_ij.
- If `torch-scatter` is not installed, attention averaging falls back to uniform attention.
- The scripts run on CPU; change to GPU by setting `.to(device)` accordingly and adjusting `torch.load(..., map_location=device)`.

If you'd like, I can:
- Add an option to prune features by top-k relevance instead of lowest.
- Implement edge-wise LRP redistribution for more precise explanations.
- Add a small unit test or CI job to validate outputs.
