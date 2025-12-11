import argparse
import json
import os
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from torch_geometric.datasets import Amazon
from torch_geometric.nn import GATConv


def map_dataset_name(name: str):
    name_lower = name.lower()
    if name_lower in ("amazonpc", "amazon_pc", "computers", "computer"):
        return "Computers"
    if name_lower in ("amazonphoto", "photo", "photos"):
        return "Photo"
    return name


class GATNet(torch.nn.Module):
    def __init__(self, in_feats, hidden, out_feats, heads=4, dropout=0.6):
        super().__init__()
        self.conv1 = GATConv(in_feats, hidden // heads, heads=heads, concat=True, dropout=dropout)
        self.conv2 = GATConv(hidden, out_feats, heads=1, concat=False, dropout=dropout)
        self.dropout = dropout

    def forward(self, x, edge_index):
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv1(x, edge_index)
        x = F.elu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv2(x, edge_index)
        return x


def compute_metrics(logits, labels, mask):
    probs = F.softmax(logits, dim=1).cpu().numpy()
    y_true = labels.cpu().numpy()
    idx = mask.cpu().numpy().astype(bool)
    y_pred = np.argmax(probs, axis=1)

    y_true_masked = y_true[idx]
    y_pred_masked = y_pred[idx]
    probs_masked = probs[idx]

    acc = accuracy_score(y_true_masked, y_pred_masked)
    prec = precision_score(y_true_masked, y_pred_masked, average='macro', zero_division=0)
    rec = recall_score(y_true_masked, y_pred_masked, average='macro', zero_division=0)
    f1 = f1_score(y_true_masked, y_pred_masked, average='macro', zero_division=0)

    # ROC AUC (one-vs-rest) -- works when num_classes>1
    try:
        y_onehot = np.zeros_like(probs_masked)
        for i, lab in enumerate(y_true_masked):
            y_onehot[i, lab] = 1
        roc = roc_auc_score(y_onehot, probs_masked, average='macro', multi_class='ovr')
    except Exception:
        roc = float('nan')

    return {
        'accuracy': float(acc),
        'precision': float(prec),
        'recall': float(rec),
        'f1': float(f1),
        'roc_auc': float(roc)
    }


def compute_relevance_grad_input(model, data, device):
    # gradient * input per node-feature for the predicted class of each node
    model.eval()
    x = data.x.clone().detach().to(device)
    x.requires_grad_(True)
    edge_index = data.edge_index.to(device)
    logits = model(x, edge_index)

    preds = logits.argmax(dim=1)
    selected = logits[torch.arange(logits.size(0), device=device), preds]

    grads = torch.autograd.grad(selected.sum(), x, retain_graph=False)[0]
    # relevance = input * gradient
    relevance = (x * grads).detach()
    return relevance.cpu()


def train(args):
    dataset_name = map_dataset_name(args.dataset)
    dataset_path = os.path.join(os.getcwd(), f"Amazon{dataset_name}")
    dataset = Amazon(root=dataset_path, name=dataset_name)
    data = dataset[0]

    # Ensure train/val/test masks exist. Some datasets may not provide them.
    def ensure_masks(data_obj, train_ratio=0.2, val_ratio=0.1, seed=42):
        if hasattr(data_obj, 'train_mask') and getattr(data_obj, 'train_mask') is not None:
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

        data_obj.train_mask = torch.from_numpy(train_mask)
        data_obj.val_mask = torch.from_numpy(val_mask)
        data_obj.test_mask = torch.from_numpy(test_mask)
        return data_obj

    data = ensure_masks(data)

    device = torch.device(args.device if args.device else ('cuda' if torch.cuda.is_available() else 'cpu'))

    model = GATNet(dataset.num_node_features, args.hidden, dataset.num_classes, heads=args.heads, dropout=args.dropout).to(device)
    data = data.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = torch.nn.CrossEntropyLoss()

    best_val = 0.0
    out_dir = args.outdir
    os.makedirs(out_dir, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad()
        out = model(data.x, data.edge_index)
        loss = loss_fn(out[data.train_mask], data.y[data.train_mask])
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            logits = model(data.x, data.edge_index)
            # compute val f1 as selection metric
            metrics_val = compute_metrics(logits, data.y, data.val_mask)

        if metrics_val['f1'] > best_val:
            best_val = metrics_val['f1']
            ckpt_path = os.path.join(out_dir, 'gat_checkpoint.pt')
            torch.save({'model_state_dict': model.state_dict(), 'args': vars(args)}, ckpt_path)

        if epoch % args.log_every == 0 or epoch == args.epochs:
            print(f"Epoch {epoch:03d}  Loss: {loss.item():.4f}  Val F1: {metrics_val['f1']:.4f}")

    # Final evaluation on test set
    model.load_state_dict(torch.load(os.path.join(out_dir, 'gat_checkpoint.pt'))['model_state_dict'])
    model.eval()
    with torch.no_grad():
        logits = model(data.x, data.edge_index)
        metrics_test = compute_metrics(logits, data.y, data.test_mask)

    # compute relevance (gradient * input)
    relevance = compute_relevance_grad_input(model, data, device)

    # Save outputs
    timestamp = datetime.utcnow().strftime('%Y%m%dT%H%M%SZ')
    metrics_path = os.path.join(out_dir, f'metrics_test_{timestamp}.json')
    with open(metrics_path, 'w') as f:
        json.dump(metrics_test, f, indent=2)

    # Save checkpoint path already saved in out_dir
    # Save relevance as CSV
    rel_df = pd.DataFrame(relevance.numpy())
    rel_df.index.name = 'node_id'
    rel_csv = os.path.join(out_dir, f'relevance_{timestamp}.csv')
    rel_df.to_csv(rel_csv)

    print('\nTraining complete')
    print('Checkpoint:', os.path.join(out_dir, 'gat_checkpoint.pt'))
    print('Test metrics saved to:', metrics_path)
    print('Relevance CSV saved to:', rel_csv)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='amazonpc')
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--hidden', type=int, default=64)
    parser.add_argument('--heads', type=int, default=4)
    parser.add_argument('--dropout', type=float, default=0.6)
    parser.add_argument('--lr', type=float, default=0.005)
    parser.add_argument('--weight-decay', type=float, default=5e-4)
    parser.add_argument('--outdir', type=str, default='output')
    parser.add_argument('--device', type=str, default=None)
    parser.add_argument('--log-every', type=int, default=10)

    args = parser.parse_args()
    train(args)
