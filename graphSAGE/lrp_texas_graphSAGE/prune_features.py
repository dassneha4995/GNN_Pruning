import os
import json
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from torch_geometric.datasets import WebKB
from torch_geometric.nn import SAGEConv
from lrp_utils import compute_lrp_graphsage


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class GraphSAGE(torch.nn.Module):
    def __init__(self, in_feats, hidden, out_feats):
        super().__init__()
        self.conv1 = SAGEConv(in_feats, hidden)
        self.conv2 = SAGEConv(hidden, out_feats)

    def forward(self, x, edge_index, mask=None):
        if mask is None:
            x_masked = x
        else:
            x_masked = x * mask
        z1 = self.conv1(x_masked, edge_index)
        h1 = F.relu(z1)
        z2 = self.conv2(h1, edge_index)
        out = z2
        return z1, h1, z2, out


def eval_metrics_from_logits(logits, y_true, mask):
    logits = logits.cpu()
    preds = logits.argmax(dim=1)
    def _normalize_mask(m):
        if isinstance(m, torch.Tensor):
            m = m.cpu()
            if m.dim() == 1:
                return m.bool()
            return m.any(dim=1).bool()
        else:
            arr = np.array(m)
            if arr.ndim == 1:
                return torch.tensor(arr, dtype=torch.bool)
            return torch.tensor(arr.any(axis=1), dtype=torch.bool)

    mask_idx = _normalize_mask(mask)
    y_true_masked = y_true[mask_idx]
    preds_masked = preds[mask_idx]
    acc = accuracy_score(y_true_masked.numpy(), preds_masked.numpy())
    f1 = f1_score(y_true_masked.numpy(), preds_masked.numpy(), average='macro', zero_division=0)
    prec = precision_score(y_true_masked.numpy(), preds_masked.numpy(), average='macro', zero_division=0)
    rec = recall_score(y_true_masked.numpy(), preds_masked.numpy(), average='macro', zero_division=0)
    try:
        y_bin = np.eye(int(logits.size(1)))[y_true_masked.numpy()]
        y_score = logits[mask_idx].numpy()
        roc = roc_auc_score(y_bin, y_score, average='macro', multi_class='ovr')
    except Exception:
        roc = float('nan')
    return dict(accuracy=acc, f1=f1, precision=prec, recall=rec, roc=roc)


def prune_experiments(prune_percents=None):
    if prune_percents is None:
        # default pruning percentages: 10% .. 80%
        prune_percents = [i / 100.0 for i in range(10, 90, 10)]

    dataset_path = os.path.join(os.getcwd(), "Texas")
    dataset = WebKB(root=dataset_path, name="Texas")
    data = dataset[0]
    save_dir = os.path.join(os.getcwd(), 'results')
    ckpt_dir = os.path.join(os.getcwd(), 'checkpoints')
    os.makedirs(save_dir, exist_ok=True)

    # load model
    model = GraphSAGE(dataset.num_node_features, 64, dataset.num_classes).to(device)
    ckpt = torch.load(os.path.join(ckpt_dir, 'graphsage_texas.pth'), map_location=device)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()

    # load original relevance and input
    rel_path = os.path.join(save_dir, 'original_relevance.csv')
    R_input = pd.read_csv(rel_path, index_col=0).values  # nodes x features
    feature_importance = R_input.sum(axis=0)  # importance per feature
    feature_order = np.argsort(feature_importance)  # ascending

    results = []

    for pct in prune_percents:
        k = int(np.floor(pct * data.num_node_features))
        drop_idx = feature_order[:k]
        mask = np.ones(data.num_node_features, dtype=float)
        mask[drop_idx] = 0.0
        mask_tensor = torch.tensor(mask, dtype=torch.float32)

        # apply mask to input and run model
        data_masked = data.clone()
        data_masked.x = data_masked.x * mask_tensor.unsqueeze(0)

        with torch.no_grad():
            _, _, logits, _ = model(data_masked.x.to(device), data_masked.edge_index.to(device))

        metrics = eval_metrics_from_logits(logits, data.y, data.test_mask)
        metrics['prune_pct'] = pct
        results.append(metrics)

        # save modified input
        np.save(os.path.join(save_dir, f'masked_input_{int(pct*100)}.npy'), data_masked.x.cpu().numpy())

        # recompute relevance on masked input
        R_masked = compute_lrp_graphsage(model, data_masked.to(device), device=device)
        pd.DataFrame(R_masked.numpy()).to_csv(os.path.join(save_dir, f'relevance_masked_{int(pct*100)}.csv'))

    # save results (full metrics)
    results_df = pd.DataFrame(results)
    results_df.to_csv(os.path.join(save_dir, 'pruning_results.csv'), index=False)

    # save a simple CSV with prune_pct and accuracy only (10%..80%)
    acc_df = results_df[['prune_pct', 'accuracy']].copy()
    acc_df.to_csv(os.path.join(save_dir, 'prune_accuracy_10_80.csv'), index=False)

    # plot accuracy vs prune pct
    plt.figure()
    plt.plot(results_df['prune_pct'] * 100, results_df['accuracy'], marker='o')
    plt.xlabel('Prune percent (%)')
    plt.ylabel('Test Accuracy')
    plt.grid(True)
    plt.savefig(os.path.join(save_dir, 'accuracy_vs_prune.png'))

    print('Pruning experiments finished. Results saved to', save_dir)


if __name__ == '__main__':
    prune_experiments()
