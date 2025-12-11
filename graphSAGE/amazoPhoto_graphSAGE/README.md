# GraphSAGE LRP and Feature Pruning

This workspace contains scripts to train a 2-layer GraphSAGE (n_layers=2) on the Amazon Photo dataset, compute Layer-wise Relevance Propagation (LRP) style relevance scores, and run feature pruning experiments by masking input features.

Files:
- `lrp_utils.py`: helper utilities — build GraphSAGE, compute LRP, compute metrics.
- `train_and_lrp.py`: train GraphSAGE on the Amazon Photo dataset, save checkpoint, original metrics, and relevance scores.
- `feature_pruning.py`: load model checkpoint and, for multiple pruning ratios, zero out the least-relevant features, recompute metrics and relevance scores, and save plots and results.
- `requirements.txt`: Python packages used.

Quick start

1) Install dependencies (follow `torch-geometric` installation instructions for your CUDA / CPU environment):

```bash
python -m pip install -r requirements.txt
```

2) Train model and compute LRP on original input:

```bash
python train_and_lrp.py --root . --epochs 100 --hidden 64 --device cpu --out_dir outputs
```

Outputs written to `outputs/`: checkpoint `graphsage_amazonphoto.pth`, `metrics.json`, `relevance_scores_original.csv`, `probs.npy`, `labels.npy`.

3) Run feature pruning experiments (example ratios 0.0, 0.1, 0.2, 0.5, 0.8):

```bash
python feature_pruning.py --ckpt outputs/graphsage_amazonphoto.pth --root . --ratios 0.0 0.1 0.2 0.5 0.8 --out_dir pruning_results --device cpu
```

Outputs written to `pruning_results/`: `pruning_metrics.csv`, `metrics_vs_pruning.png`, per-ratio modified inputs (`x_mod_ratio_*.npy`) and relevance arrays (`relevance_ratio_*.npy`).

Notes
- The LRP implementation is a simple, layer-wise redistribution of relevance using linear weights from `SAGEConv` and ReLU activations. It is intended as a heuristic for feature importance and may require adaptation for particular LRP rules.
- `torch-geometric` packages (torch-scatter, torch-sparse, etc.) must be installed according to your PyTorch and CUDA versions — use the official installation instructions: https://pytorch-geometric.readthedocs.io/

If you'd like, I can:
- Run the training here (note: may take time and require appropriate packages/CUDA).
- Modify pruning to perform per-node feature drops instead of global feature drops.
- Add CLI options to select how features are ranked (mean relevance, median, per-class, etc.).
