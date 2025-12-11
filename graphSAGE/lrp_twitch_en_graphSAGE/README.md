# GraphSAGE LRP Training and Feature Pruning

This workspace contains scripts to:

- Train a 2-layer GraphSAGE for node classification on the Twitch-EN dataset.
- Compute approximate Layer-wise Relevance Propagation (LRP) scores for the trained model.
- Run feature pruning experiments by dropping input features (based on LRP importance) and re-evaluating.

Files:

- `lrp_utils.py`: Reusable function `compute_lrp_for_graphsage(model, data, device, save_csv_path)` to compute per-node per-feature relevance matrix.
- `train_lrp.py`: Train GraphSAGE, save checkpoint, compute and save original metrics and relevance scores.
- `prune_features.py`: Load checkpoint and original data, compute base relevance, prune features by percent, re-evaluate, save metrics, plots, and masked inputs.
- `lrp_impl.py`: earlier script (kept for reference). 

Quick usage

1. Install requirements:

```bash
pip install -r requirements.txt
```

2. Train model (saves checkpoint and original relevance):

```bash
python train_lrp.py --epochs 50 --out-dir outputs
```

3. Run pruning experiments (provide the checkpoint from `outputs/graphsage_ckpt.pth`):

```bash
python prune_features.py --ckpt outputs/graphsage_ckpt.pth --out-dir prune_outputs --prune-percents 10 20 50
```

Notes & caveats

- The LRP implementation is an approximation for GraphSAGE: it combines `lin_l` and `lin_r` weights from each `SAGEConv` layer to produce a single weight matrix used for redistribution.
- For larger datasets you may want to use GPU. Add `--force-cpu` to force CPU; otherwise GPU will be used when available.
- The scripts include a synthetic-data fallback so they can run without the full Twitch raw download for quick tests.

If you'd like I can:
- Make the LRP decomposition more exact by separately tracing neighbor-aggregation contributions.
- Add richer plotting / more metrics or stratified sampling for train/val/test splits.
