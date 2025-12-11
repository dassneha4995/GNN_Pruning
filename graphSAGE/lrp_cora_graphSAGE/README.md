# GraphSAGE training + feature-pruning (Cora)

This repository contains scripts to train a 2-layer GraphSAGE on the Cora dataset, compute LRP relevance scores for input features, and run a feature-pruning experiment that measures performance degradation as features are removed.

Files added
- `models.py`: GraphSAGE (2-layer) model.
- `train_graphsage.py`: Train GraphSAGE, save checkpoint, original metrics, original input and relevance CSV.
- `lrp_utils.py`: Compute LRP input relevance and save CSV.
- `metrics.py`: Helpers for accuracy, precision, recall, F1 and ROC-AUC.
- `prune_features.py`: Load checkpoint, drop fractions of features based on mean relevance, evaluate and save metrics, modified inputs, relevance CSVs and plots.
- `requirements.txt`: Python dependencies.

Quick start

1. Install dependencies (adjust for your CUDA / torch versions):

```bash
python -m pip install -r requirements.txt
# You may need to install torch and torch-geometric with the appropriate wheels:
# See https://pytorch.org and https://pytorch-geometric.readthedocs.io for platform-specific instructions
```

2. Train GraphSAGE on Cora and compute relevance:

```bash
python train_graphsage.py --root Cora --epochs 200 --out output
```

Outputs written to `output/`:
- `graphsage_checkpoint.pth`: model checkpoint
- `original_metrics.json`: Accuracy/F1/Precision/Recall/ROC for the original input
- `cora_relevance_scores_vectorized.csv`: per-node per-feature relevance matrix
- `original_input.pt`: original node feature matrix

3. Run pruning experiments (loads checkpoint + relevance CSV if present):

```bash
python prune_features.py --ckpt output/graphsage_checkpoint.pth --root Cora --out prune_output --ratios 0.0 0.1 0.2 0.4 0.6 0.8
```

Outputs written to `prune_output/`:
- `pruning_metrics.json`: metrics per pruning ratio
- `input_masked_*.pt`: masked input tensors for each ratio
- `relevance_masked_*.csv`: LRP relevance after applying mask
- `pruning_metrics.png`: aggregated plot of metrics vs pruning ratio

Notes
- The scripts assume the `Cora` folder (Planetoid format) is present at the `--root` path (the repository already includes `Cora/`).
- ROC-AUC for multiclass uses OVR macro averaging; if computation is not possible it will be set to `null`.
- Feature pruning removes the least relevant features according to the mean LRP relevance across nodes.

If you want, I can:
- run the training here and save results to `output/`.
- adjust pruning ratios or the feature selection strategy (e.g., per-node pruning instead of global).
