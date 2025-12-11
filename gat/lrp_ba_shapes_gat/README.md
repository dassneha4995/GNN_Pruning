Project: GAT LRP on BA-Shapes

Overview
- `train_and_lrp.py`: trains a 2-layer GAT (heads=1) on the BA-Shapes dataset, saves checkpoints and original evaluation metrics, computes LRP per-feature relevance and writes `ba_shapes_relevance_scores.csv`.
- `prune_features.py`: loads the trained checkpoint, uses the saved relevance scores to rank features, drops the least important features at various percentages, re-evaluates the model, saves modified inputs, metrics (`pruning_results.csv`) and a plot `prune_accuracy.png`.

Usage
1. Create a Python environment and install dependencies (PyTorch, PyG, scikit-learn, pandas, matplotlib). Example (CPU):

```bash
conda create -n lrp python=3.8 -y
conda activate lrp
conda install pytorch torchvision torchaudio cpuonly -c pytorch
pip install torch-geometric pandas scikit-learn matplotlib
```

2. Train and compute LRP:

```bash
python train_and_lrp.py
```

This produces:
- `gat_final.ckpt` (model state)
- `original_metrics.csv` (accuracy, f1, precision, recall, roc_auc on test set)
- `ba_shapes_relevance_scores.csv` (per-node, per-feature relevance matrix)

3. Run pruning experiments:

```bash
python prune_features.py
```

This produces:
- `pruning_results.csv` (metrics per pruning percentage)
- `pruning_masks.csv` (masks used)
- `modified_input_prune_XX.npy` (modified input arrays)
- `prune_accuracy.png` (accuracy vs prune percent)

Notes
- Scripts assume `BAShapes()` is available from `torch_geometric.datasets`.
- The LRP implementation is a simple layer-wise redistribution using stored linear weights from `GATConv` and may need adjustments to match other LRP variants.
- The pruning script currently avoids recomputing LRP after pruning by default to reduce runtime; an option can be added to recompute if desired.

If you want me to run the training and pruning here and inspect outputs, tell me and I will (I may need to install required packages in this environment).
