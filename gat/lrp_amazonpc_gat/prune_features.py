import argparse
import json
import os
from typing import List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from train_gat import GATNet, map_dataset_name, compute_metrics, compute_relevance_grad_input
from torch_geometric.datasets import Amazon


def load_checkpoint(path, device):
    chk = torch.load(path, map_location=device)
    return chk


def global_feature_importance(relevance: np.ndarray):
    # relevance: (num_nodes, num_features)
    # Return importance per feature as mean absolute relevance
    return np.mean(np.abs(relevance), axis=0)


def apply_mask_and_eval(model, data, mask_feats, device):
    model.eval()
    x = data.x.clone().to(device)
    mask_tensor = torch.tensor(mask_feats, dtype=x.dtype, device=device)
    x_mod = x * mask_tensor.unsqueeze(0)
    edge_index = data.edge_index.to(device)
    y = data.y.to(device)
    test_mask = data.test_mask.to(device) if hasattr(data, 'test_mask') else None

    with torch.no_grad():
        logits = model(x_mod, edge_index)
        metrics = compute_metrics(logits, y, test_mask)

    # compute relevance for modified input (using grad * input)
    data_mod = data.clone()
    data_mod.x = x_mod
    data_mod.edge_index = edge_index
    data_mod.y = y
    if test_mask is not None:
        data_mod.test_mask = test_mask
    relevance = compute_relevance_grad_input(model, data_mod, device).numpy()

    return metrics, x_mod.cpu().numpy(), relevance


def prune(args):
    device = torch.device(args.device if args.device else ('cuda' if torch.cuda.is_available() else 'cpu'))
    dataset_name = map_dataset_name(args.dataset)
    dataset_path = os.path.join(os.getcwd(), f"Amazon{dataset_name}")
    dataset = Amazon(root=dataset_path, name=dataset_name)
    data = dataset[0]

    # Move data to device to avoid cross-device tensor errors
    data = data.to(device)

    # Ensure masks exist (some dataset variants may not provide masks)
    def ensure_masks(data_obj, train_ratio=0.2, val_ratio=0.1, seed=42):
        if hasattr(data_obj, 'test_mask') and getattr(data_obj, 'test_mask') is not None:
            return data_obj

        N = data_obj.num_nodes
        labels = data_obj.y.cpu().numpy()
        idx = np.arange(N)
        np.random.seed(seed)

        train_mask = np.zeros(N, dtype=bool)
        val_mask = np.zeros(N, dtype=bool)

        unique_classes = np.unique(labels)
        for cls in unique_classes:
            cls_idx = idx[labels == cls]
            if cls_idx.size == 0:
                continue
            np.random.shuffle(cls_idx)
            n = cls_idx.size
            n_train = max(1, int(np.floor(train_ratio * n)))
            n_val = max(1, int(np.floor(val_ratio * n)))
            train_idx = cls_idx[:n_train]
            val_idx = cls_idx[n_train:n_train + n_val]
            train_mask[train_idx] = True
            val_mask[val_idx] = True

        test_mask = ~(train_mask | val_mask)

        data_obj.train_mask = torch.from_numpy(train_mask).to(device)
        data_obj.val_mask = torch.from_numpy(val_mask).to(device)
        data_obj.test_mask = torch.from_numpy(test_mask).to(device)
        return data_obj

    data = ensure_masks(data)

    # build model and load ckpt
    model = GATNet(dataset.num_node_features, args.hidden, dataset.num_classes, heads=args.heads, dropout=args.dropout).to(device)
    ckpt = load_checkpoint(args.checkpoint, device)
    model.load_state_dict(ckpt['model_state_dict'])

    out_dir = args.outdir
    os.makedirs(out_dir, exist_ok=True)

    # Load or compute baseline relevance
    if args.relevance is not None and os.path.exists(args.relevance):
        relevance_df = pd.read_csv(args.relevance, index_col=0)
        relevance = relevance_df.values
    else:
        relevance = compute_relevance_grad_input(model, data, device).numpy()
        rel_df = pd.DataFrame(relevance)
        rel_df.index.name = 'node_id'
        rel_df.to_csv(os.path.join(out_dir, 'relevance_baseline.csv'))

    feat_importance = global_feature_importance(relevance)
    num_feats = feat_importance.shape[0]

    ratios = args.ratios
    results = []

    for r in ratios:
        k = int(np.floor(r * num_feats))
        if k <= 0:
            mask = np.ones(num_feats, dtype=float)
        else:
            # drop the least important k features
            drop_idx = np.argsort(feat_importance)[:k]
            mask = np.ones(num_feats, dtype=float)
            mask[drop_idx] = 0.0

        metrics, x_mod, relevance_mod = apply_mask_and_eval(model, data, mask, device)

        save_prefix = os.path.join(out_dir, f'prune_{int(r*100)}')
        # save modified input
        np.save(save_prefix + '_x_mod.npy', x_mod)
        # save relevance
        pd.DataFrame(relevance_mod).to_csv(save_prefix + '_relevance.csv', index=True)
        # save metrics
        with open(save_prefix + '_metrics.json', 'w') as f:
            json.dump(metrics, f, indent=2)

        results.append({'ratio': r, **metrics})
        print(f"Pruned {int(r*100)}% features -> metrics: {metrics}")

    results_df = pd.DataFrame(results)
    results_df.to_csv(os.path.join(out_dir, 'pruning_results.csv'), index=False)

    # plot metrics vs ratio
    plt.figure(figsize=(8, 5))
    plt.plot(results_df['ratio'] * 100, results_df['accuracy'], marker='o', label='Accuracy')
    plt.plot(results_df['ratio'] * 100, results_df['f1'], marker='o', label='F1')
    plt.plot(results_df['ratio'] * 100, results_df['precision'], marker='o', label='Precision')
    plt.plot(results_df['ratio'] * 100, results_df['recall'], marker='o', label='Recall')
    plt.xlabel('Pruning percentage (%)')
    plt.ylabel('Metric')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'pruning_metrics.png'))
    plt.close()

    print('\nPruning complete. Results saved to', out_dir)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='amazonpc')
    parser.add_argument('--checkpoint', type=str, required=False, default=None, help='Path to model checkpoint (optional). If omitted the script will try to locate a checkpoint in `output/` or the working directory.')
    parser.add_argument('--outdir', type=str, default='prune_output')
    parser.add_argument('--ratios', type=float, nargs='+', default=[0.0, 0.1, 0.2, 0.3, 0.5])
    parser.add_argument('--hidden', type=int, default=64)
    parser.add_argument('--heads', type=int, default=4)
    parser.add_argument('--dropout', type=float, default=0.6)
    parser.add_argument('--device', type=str, default=None)
    parser.add_argument('--relevance', type=str, default=None, help='Optional path to baseline relevance CSV')

    args = parser.parse_args()

    # Auto-discover checkpoint if not provided
    if args.checkpoint is None:
        # common default locations
        candidates = [
            os.path.join('output', 'gat_checkpoint.pt'),
            os.path.join('output', 'checkpoint.pt'),
            os.path.join('output', 'model.pt'),
            'gat_checkpoint.pt',
            'checkpoint.pt',
            'model.pt',
        ]
        found = None
        for c in candidates:
            if os.path.exists(c):
                found = c
                break

        # search recursively for any *gat*checkpoint*.pt
        if found is None:
            import glob
            glob_hits = glob.glob(os.path.join('**', '*gat*checkpoint*.pt'), recursive=True)
            if glob_hits:
                found = glob_hits[0]

        if found is None:
            print('Error: no checkpoint provided and none found in default locations. Please provide --checkpoint PATH')
            raise SystemExit(2)

        print(f"Auto-discovered checkpoint: {found}")
        args.checkpoint = found

    prune(args)
