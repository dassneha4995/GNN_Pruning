import os
import json
import time
import argparse

import torch
import torch.nn.functional as F
from torch_geometric.datasets import Amazon
from torch_geometric.data import Data
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.preprocessing import label_binarize
import numpy as np
import pandas as pd

from lrp_impl import GraphSAGE, compute_lrp


def evaluate(model, data, mask, device):
    model.eval()
    data = data.to(device)
    with torch.no_grad():
        _, _, _, out = model(data.x, data.edge_index)
        logits = out
        preds = logits.argmax(dim=1).cpu().numpy()
        labels = data.y.cpu().numpy()

    mask = mask.cpu().numpy()
    y_true = labels[mask]
    y_pred = preds[mask]

    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average='macro', zero_division=0)
    rec = recall_score(y_true, y_pred, average='macro', zero_division=0)
    f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)

    # ROC AUC: try micro/macro for multiclass
    try:
        probs = F.softmax(torch.from_numpy(logits.cpu().numpy()), dim=1).numpy()
        n_classes = probs.shape[1]
        y_true_bin = label_binarize(y_true, classes=list(range(n_classes)))
        if y_true_bin.shape[1] == 1:
            roc = roc_auc_score(y_true, probs[mask, 1])
        else:
            roc = roc_auc_score(y_true_bin, probs[mask], average='macro', multi_class='ovr')
    except Exception:
        roc = float('nan')

    return {'acc': float(acc), 'precision': float(prec), 'recall': float(rec), 'f1': float(f1), 'roc_auc': float(roc)}


def train(args):
    device = torch.device('cpu') if not torch.cuda.is_available() else torch.device('cuda')

    dataset_path = os.path.join(os.getcwd(), 'AmazonComputers')
    dataset = Amazon(root=dataset_path, name='Computers')
    data = dataset[0]

    # Ensure train/val/test masks exist. Some PyG dataset versions don't provide them.
    if not hasattr(data, 'train_mask') or data.train_mask is None:
        # Reproducible split
        torch.manual_seed(42)
        num_nodes = data.num_nodes
        perm = torch.randperm(num_nodes)
        n_train = int(num_nodes * 0.6)
        n_val = int(num_nodes * 0.2)
        train_idx = perm[:n_train]
        val_idx = perm[n_train:n_train + n_val]
        test_idx = perm[n_train + n_val:]

        train_mask = torch.zeros(num_nodes, dtype=torch.bool)
        val_mask = torch.zeros(num_nodes, dtype=torch.bool)
        test_mask = torch.zeros(num_nodes, dtype=torch.bool)
        train_mask[train_idx] = True
        val_mask[val_idx] = True
        test_mask[test_idx] = True

        data.train_mask = train_mask
        data.val_mask = val_mask
        data.test_mask = test_mask
        print(f"Created train/val/test masks: {n_train}/{n_val}/{num_nodes - n_train - n_val} nodes")

    model = GraphSAGE(dataset.num_node_features, args.hidden, dataset.num_classes).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_loss = float('inf')
    histories = {'train_loss': [], 'val_loss': []}

    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad()
        z1, h1, z2, out = model(data.x.to(device), data.edge_index.to(device))
        loss = F.cross_entropy(out[data.train_mask], data.y.to(device)[data.train_mask])
        loss.backward()
        optimizer.step()

        # validation loss
        model.eval()
        with torch.no_grad():
            _, _, _, outv = model(data.x.to(device), data.edge_index.to(device))
            val_loss = F.cross_entropy(outv[data.val_mask], data.y.to(device)[data.val_mask]).item()

        histories['train_loss'].append(loss.item())
        histories['val_loss'].append(val_loss)

        if epoch % args.log_every == 0:
            print(f"Epoch {epoch}/{args.epochs}  Train Loss: {loss.item():.4f}  Val Loss: {val_loss:.4f}")

    # Save checkpoint
    os.makedirs(args.out_dir, exist_ok=True)
    ckpt = {
        'model_state_dict': model.state_dict(),
        'num_features': dataset.num_node_features,
        'num_classes': dataset.num_classes,
        'hidden': args.hidden
    }
    ckpt_path = os.path.join(args.out_dir, 'graphsage_checkpoint.pth')
    torch.save(ckpt, ckpt_path)

    # Evaluate on test set
    metrics = evaluate(model, data, data.test_mask, device)

    # Save metrics
    metrics_path = os.path.join(args.out_dir, 'metrics_original.json')
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)

    # Save training history
    hist_path = os.path.join(args.out_dir, 'train_history.json')
    with open(hist_path, 'w') as f:
        json.dump(histories, f, indent=2)

    # Compute relevance scores for original input and save
    rel_path = os.path.join(args.out_dir, 'relevance_original.csv')
    R_input, info = compute_lrp(model, data, device=device, save_csv_path=rel_path)

    # Save checkpoint metadata and info
    info_path = os.path.join(args.out_dir, 'lrp_info.json')
    with open(info_path, 'w') as f:
        json.dump(info, f, indent=2)

    print('\nSaved checkpoint to:', ckpt_path)
    print('Saved original metrics to:', metrics_path)
    print('Saved relevance scores to:', rel_path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--lr', type=float, default=0.01)
    parser.add_argument('--weight-decay', type=float, default=5e-4)
    parser.add_argument('--hidden', type=int, default=64)
    parser.add_argument('--out-dir', type=str, default='output')
    parser.add_argument('--log-every', type=int, default=10)
    args = parser.parse_args()

    train(args)
