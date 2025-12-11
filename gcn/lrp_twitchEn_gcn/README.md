# GCN training and feature-pruning utilities for Twitch_EN

Files added:

- `train.py` — trains a 2-layer GCN (GCNConv) on the Twitch_EN dataset (or falls back to a synthetic graph if raw data is missing). Saves checkpoint, test metrics, and relevance scores (LRP) to `outputs/` by default.
- `prune.py` — loads the saved checkpoint and runs feature-pruning experiments at multiple ratios. For each pruning ratio the script:
  - drops the least-relevant features (based on LRP) across all nodes,
  - evaluates the model, and
  - saves metrics, masked inputs, and relevance scores per ratio.

Quick usage

1. Train (short example):

```bash
python train.py --epochs 20 --out-dir outputs
```

2. Prune (example):

```bash
python prune.py --ckpt outputs/gcn_ckpt.pth --out-dir prune_outputs --pcts 0.0 0.1 0.2 0.3 0.5
```

Notes

- If you have the Twitch raw `.npz` files in `./Twitch_EN/EN/raw/`, `train.py` will use the real dataset. If that folder is empty, the scripts run on a synthetic graph for quick verification.
- Metrics are saved as `metrics.json`. Relevance scores are saved as `relevance_scores.csv`.
- The pruning script saves a consolidated `prune_results.csv` and a plot `accuracy_vs_prune.png`.

Requirements

- Python 3.8+
- torch, torch_geometric
- scikit-learn, pandas, numpy, matplotlib
