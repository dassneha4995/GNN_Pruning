# GAT training, LRP relevance, and feature pruning for Texas dataset

This workspace contains scripts to train a 2-layer GAT on the WebKB `Texas` dataset, compute LRP relevance scores for the input features, and run feature-pruning experiments by masking input features and measuring the resulting performance.

Files
- `train_and_lrp.py`: Train a 2-layer GAT (heads=1) on the Texas dataset; saves model checkpoint, metrics, and relevance scores for the original input.
- `prune_features.py`: Load a trained checkpoint and run pruning experiments at specified pruning ratios. Saves masked inputs, relevance scores, metrics, and a summary plot.
- `requirements.txt`: Suggested Python packages to install.

Usage

1. Install dependencies (adjust commands for your environment):

```bash
python3 -m pip install -r requirements.txt
# note: installing torch and torch_geometric may require following PyG install instructions for your CUDA/PyTorch version
```

2. Train and compute relevance:

```bash
python3 train_and_lrp.py
```

Outputs are saved to `outputs/` with timestamped filenames: checkpoint `.pt`, `metrics_*.json`, and `relevance_input_*.npy` / `.csv`.

3. Run pruning experiments:

```bash
python3 prune_features.py --ckpt outputs/gat_texas_ckpt_<timestamp>.pt --ratios 0.0 0.1 0.2 0.3 0.5
```

By default the pruning script will drop the least-relevant features (global ranking by summed relevance across nodes). For each ratio it saves the masked input, the binary mask, the LRP relevance for the masked input, metrics JSON, and an aggregated `prune_results.csv` plus `prune_plot.png`.

Notes & Caveats
- The LRP implementation here is a straightforward adaptation of a standard layer-wise relevance redistribution for dense linear layers applied to the internal linear transforms used by `GATConv`. A more exact LRP for attention would explicitly incorporate attention coefficients per edge.
- Dataset masks (`train_mask`, `val_mask`, `test_mask`) are used when available from PyG's WebKB loader.
- If `torch_geometric` stores GAT linear layers under different attribute names, the scripts will raise a helpful error.

If you want, I can:
- Add GPU support flags explicitly to the scripts.
- Implement an attention-aware LRP that incorporates attention coefficients.
- Run the training here (if you permit script execution in this environment).
