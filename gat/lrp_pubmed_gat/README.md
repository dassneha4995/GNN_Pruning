Project: GAT LRP on PubMed

Files
- `train_gat.py`: Train a 2-layer GAT on the PubMed dataset, save checkpoint (`gat_pubmed_ckpt.pth`), save test metrics (`gat_pubmed_metrics.json`, `gat_pubmed_metrics.csv`) and compute/save relevance scores (`pubmed_relevance_scores_gat.csv`).
- `prune_features.py`: Load checkpoint and relevance scores, prune features at several ratios by masking the least-relevant features, evaluate model, save masked inputs, metrics (`pruning_results.csv`) and a plot `pruning_accuracy_vs_ratio.png`.
- `lrp_impl.py`: (previous LRP exploration and helper functions).

Usage
1. Create a Python environment with `torch`, `torch_geometric`, `scikit-learn`, `pandas`, `matplotlib` installed.

2. Train the model and compute relevance scores:
```bash
python train_gat.py
```

3. Run pruning evaluations (uses checkpoint and relevance file created above):
```bash
python prune_features.py
```

Outputs
- `gat_pubmed_ckpt.pth` — model checkpoint
- `gat_pubmed_metrics.json` / `.csv` — test set metrics (Accuracy, Precision, Recall, F1, ROC AUC)
- `pubmed_relevance_scores_gat.csv` — per-node per-feature relevance matrix
- `pruning_results.csv` — metrics at each pruning ratio
- `pruning_accuracy_vs_ratio.png` — plot of accuracy vs pruning ratio
- `masked_inputs/` — saved masked input feature arrays for each ratio

Notes
- The scripts assume the `PubMed` dataset is located (or will be downloaded) under `./PubMed` by `torch_geometric`.
- The LRP extraction tries to be robust across `torch_geometric` versions but may need adjustments for multi-head or custom GATConv internals.
