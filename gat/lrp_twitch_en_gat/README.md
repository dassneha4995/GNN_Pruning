Project: GAT training + LRP + Feature pruning

Files added:
- `train_gat.py` - trains a 2-layer GAT on Twitch_EN (or synthetic fallback), saves checkpoint, metrics and relevance.
- `prune_features.py` - loads checkpoint, ranks features by relevance, drops a fraction of features, evaluates and saves results/plots.
- `lrp_utils.py` - LRP computation helper for GATs.
- `requirements.txt` - required packages.

Quick run:

1) Train and compute relevance:

```bash
python3 train_gat.py --out-dir out --epochs 50
```

2) Prune features using the saved checkpoint:

```bash
python3 prune_features.py --checkpoint out/gat_checkpoint.pth --out-dir prune_out --prune-percents 0.1 0.2 0.5
```

Notes:
- Scripts use a synthetic dataset if local Twitch raw files are not present.
- Relevance is computed with a simple LRP-style redistribution using attention coefficients and the linear weights used by `GATConv`.
- Adjust hyperparameters and epochs as needed.
