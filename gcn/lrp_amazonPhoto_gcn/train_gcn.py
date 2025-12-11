import os
import argparse
import json
from datetime import datetime

import torch
import torch.nn.functional as F
import numpy as np
from sklearn.model_selection import train_test_split
from torch_geometric.datasets import Amazon
from torch_geometric.nn import GCNConv
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.preprocessing import label_binarize
import pandas as pd


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


class GCN(torch.nn.Module):
    def __init__(self, in_feats, hidden, out_feats):
        super().__init__()
        self.conv1 = GCNConv(in_feats, hidden)
        self.conv2 = GCNConv(hidden, out_feats)

    def forward(self, x, edge_index, mask=None):
        if mask is None:
            x_masked = x
        else:
            mask = mask.to(x.device)
            if mask.dim() == 1 and mask.shape[0] == x.shape[1]:
                x_masked = x * mask
            else:
                x_masked = x * mask

        z1 = self.conv1(x_masked, edge_index)
        h1 = F.relu(z1)
        z2 = self.conv2(h1, edge_index)
        out = F.relu(z2)
        return z1, h1, z2, out


def compute_metrics(y_true, logits):
    y_pred = logits.argmax(dim=1).cpu().numpy()
    y_true_np = y_true.cpu().numpy()
    acc = accuracy_score(y_true_np, y_pred)
    f1 = f1_score(y_true_np, y_pred, average='macro', zero_division=0)
    prec = precision_score(y_true_np, y_pred, average='macro', zero_division=0)
    rec = recall_score(y_true_np, y_pred, average='macro', zero_division=0)

    # ROC AUC (one-vs-rest). For binary/multiclass handle properly
    num_classes = logits.shape[1]
    try:
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        if num_classes == 2:
            # sklearn expects shape (n_samples,) or (n_samples, n_classes)
            roc = roc_auc_score(y_true_np, probs[:, 1])
        else:
            y_bin = label_binarize(y_true_np, classes=list(range(num_classes)))
            roc = roc_auc_score(y_bin, probs, average='macro', multi_class='ovr')
    except Exception:
        roc = None

    return {
        'accuracy': float(acc),
        'f1_macro': float(f1),
        'precision_macro': float(prec),
        'recall_macro': float(rec),
        'roc_auc': None if roc is None else float(roc)
    }


def lrp_relevance(model, data, device, eps=1e-6):
    model.eval()
    data = data.to(device)
    with torch.no_grad():
        z1, h1, z2, out = model(data.x, data.edge_index)

    # choose predicted class per node and build R_out focused on that class
    logits = z2
    probs = torch.softmax(logits, dim=1)
    preds = probs.argmax(dim=1)
    R_out = torch.zeros_like(logits)
    R_out[torch.arange(logits.size(0)), preds] = probs[torch.arange(logits.size(0)), preds]

    # weights
    W1 = model.conv1.lin.weight.detach().to(device)
    W2 = model.conv2.lin.weight.detach().to(device)

    # Layer 2
    delta2 = (z2 > 0).float()
    z2_activated = z2 * delta2
    Z2 = z2_activated + eps * torch.ones_like(z2)
    C2 = h1.unsqueeze(1) * W2.unsqueeze(0)
    R_hidden_raw = ((C2 / Z2.unsqueeze(-1)) * R_out.unsqueeze(-1) * delta2.unsqueeze(-1)).sum(dim=1)
    scale_factor2 = R_out.sum() / (R_hidden_raw.sum() + eps)
    R_hidden = R_hidden_raw * scale_factor2

    # Layer 1
    delta1 = (z1 > 0).float()
    z1_activated = z1 * delta1
    Z1 = z1_activated + eps * torch.ones_like(z1)
    C1 = data.x.unsqueeze(1) * W1.unsqueeze(0)
    R_input_raw = ((C1 / Z1.unsqueeze(-1)) * R_hidden.unsqueeze(-1) * delta1.unsqueeze(-1)).sum(dim=1)
    scale_factor1 = R_hidden.sum() / (R_input_raw.sum() + eps)
    R_input = R_input_raw * scale_factor1

    # Normalize per node preserve total relevance
    node_sums = R_input.sum(dim=1, keepdim=True)
    total_rel = R_input.sum()
    R_input = R_input / (node_sums + eps)
    R_input = R_input * (total_rel / (R_input.sum() + eps))

    return R_input.cpu(), logits.cpu(), probs.cpu()


def train(args):
    device = torch.device(args.device if torch.cuda.is_available() or args.device == 'cpu' else 'cpu')
    dataset = Amazon(root=args.root, name=args.dataset)
    data = dataset[0]

    # Ensure train/val/test masks exist; if not, create stratified splits
    def ensure_masks(data, train_frac=0.2, val_frac=0.1, seed=42):
        if hasattr(data, 'train_mask') and getattr(data, 'train_mask') is not None:
            return data

        y = data.y.cpu().numpy()
        n = y.shape[0]
        idx = np.arange(n)

        # first split off the training set
        train_idx, rest_idx = train_test_split(idx, stratify=y, test_size=(1.0 - train_frac), random_state=seed)

        # then split rest into val and test according to val_frac proportion of total
        if (1.0 - train_frac) <= 0:
            val_idx = np.array([], dtype=int)
            test_idx = rest_idx
        else:
            # val_frac relative to the rest
            val_frac_rel = val_frac / (1.0 - train_frac)
            if val_frac_rel <= 0:
                val_idx = np.array([], dtype=int)
                test_idx = rest_idx
            else:
                val_idx, test_idx = train_test_split(rest_idx, stratify=y[rest_idx], test_size=(1.0 - val_frac_rel), random_state=seed)

        train_mask = torch.zeros(n, dtype=torch.bool)
        val_mask = torch.zeros(n, dtype=torch.bool)
        test_mask = torch.zeros(n, dtype=torch.bool)
        train_mask[train_idx] = True
        val_mask[val_idx] = True
        test_mask[test_idx] = True

        data.train_mask = train_mask
        data.val_mask = val_mask
        data.test_mask = test_mask
        return data

    data = ensure_masks(data, train_frac=0.2, val_frac=0.1)
    data = data.to(device)

    model = GCN(dataset.num_node_features, args.hidden, dataset.num_classes).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_val = 0.0
    best_state = None
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad()
        z1, h1, z2, out = model(data.x, data.edge_index)
        logits = z2
        loss = F.cross_entropy(logits[data.train_mask], data.y[data.train_mask])
        loss.backward()
        optimizer.step()

        # eval on val
        model.eval()
        with torch.no_grad():
            _, _, val_logits, _ = model(data.x, data.edge_index)
            val_logits = val_logits
            val_pred = val_logits[data.val_mask].argmax(dim=1)
            val_acc = (val_pred == data.y[data.val_mask]).sum().item() / data.val_mask.sum().item()

        history.append({'epoch': epoch, 'loss': float(loss.item()), 'val_acc': float(val_acc)})

        if val_acc > best_val:
            best_val = val_acc
            best_state = {
                'model_state': model.state_dict(),
                'optimizer_state': optimizer.state_dict(),
                'epoch': epoch,
                'val_acc': val_acc
            }

        if epoch % args.log_every == 0 or epoch == 1:
            print(f"Epoch {epoch}/{args.epochs}  Loss: {loss.item():.4f}  Val Acc: {val_acc:.4f}")

    # save checkpoint
    ensure_dir(args.checkpoint_dir)
    ckpt_path = os.path.join(args.checkpoint_dir, f"gcn_{args.dataset.lower()}_ckpt.pth")
    torch.save(best_state, ckpt_path)
    print(f"Saved checkpoint to {ckpt_path}")

    # evaluate on test set using best model
    model.load_state_dict(best_state['model_state'])
    model.eval()
    with torch.no_grad():
        _, _, test_logits, _ = model(data.x, data.edge_index)

    test_mask = data.test_mask
    metrics = compute_metrics(data.y[test_mask], test_logits[test_mask])

    # compute LRP relevance for original input
    R_input, logits_all, probs_all = lrp_relevance(model, data, device)

    # save relevance CSV and torch tensor
    ensure_dir(args.output_dir)
    rel_csv = os.path.join(args.output_dir, f"{args.dataset.lower()}_relevance_scores.csv")
    pd.DataFrame(R_input.numpy()).to_csv(rel_csv, index=True)
    torch.save(R_input, os.path.join(args.output_dir, f"{args.dataset.lower()}_relevance_scores.pt"))

    # save metrics
    metrics_out = {
        'dataset': args.dataset,
        'timestamp': datetime.utcnow().isoformat(),
        'checkpoint': ckpt_path,
        'metrics_test': metrics,
        'train_history': history
    }
    with open(os.path.join(args.output_dir, f"{args.dataset.lower()}_metrics.json"), 'w') as f:
        json.dump(metrics_out, f, indent=2)

    print("Test metrics:", metrics)
    print(f"Relevance scores saved to {rel_csv}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=str, default=os.path.join(os.getcwd(), 'Amazon_Computers'))
    parser.add_argument('--dataset', type=str, default='Photo', help='Amazon dataset name: Photo or Computers')
    parser.add_argument('--hidden', type=int, default=64)
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--lr', type=float, default=0.01)
    parser.add_argument('--weight_decay', type=float, default=5e-4)
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints')
    parser.add_argument('--output_dir', type=str, default='outputs')
    parser.add_argument('--device', type=str, default='cpu')
    parser.add_argument('--log_every', type=int, default=10)
    args = parser.parse_args()

    train(args)
