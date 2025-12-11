# GraphSAGE PubMed training and pruning

Files added:
- `train_graphsage.py`: Train GraphSAGE (2 layers) on PubMed, save checkpoint, original metrics and relevance scores.
- `prune_features.py`: Load checkpoint and run feature-pruning experiments by dropping a percentage of features (global mask) based on relevance; save metrics, modified inputs, relevance scores and plots.
- `utils.py`: Helper functions for metrics and LRP computation.
- `requirements.txt`: minimal dependency list.

Quick start (from project root):

Train and compute relevance:
```bash
python train_graphsage.py --epochs 200 --out-dir checkpoints
```

Run pruning experiments (example 0%,10%,20%...90%):
```bash
python prune_features.py --ckpt-path checkpoints/graphsage_pubmed_ckpt.pt --out-dir pruning_results --ratios 0.0,0.1,0.2,0.3,0.4,0.5
```

Outputs:
- `checkpoints/graphsage_pubmed_ckpt.pt`: saved model checkpoint
- `checkpoints/original_metrics.json`: original test metrics
- `checkpoints/pubmed_relevance_scores_vectorized.csv`: original relevance per node-feature
- `pruning_results/`: contains per-ratio modified inputs, relevance CSVs, `pruning_results.csv` summary and a plot `pruning_metrics.png`.
