import os
import argparse
import json
import torch
import torch.nn.functional as F
from torch_geometric.datasets import Twitch
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.preprocessing import label_binarize
from sklearn.model_selection import train_test_split
import numpy as np
import pandas as pd


class GCN(torch.nn.Module):
    def __init__(self, in_feats, hidden, out_feats):
        super().__init__()
        self.conv1 = GCNConv(in_feats, hidden)
        self.conv2 = GCNConv(hidden, out_feats)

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


def load_dataset(root_dir):
    # Use local raw file if present; otherwise fallback to synthetic small graph
    dataset_path = os.path.join(root_dir, "Twitch_EN")
    raw_dir = os.path.join(dataset_path, "EN", "raw")
    use_synthetic = False
    if not os.path.exists(raw_dir):
        use_synthetic = True
    else:
        try:
            if len(os.listdir(raw_dir)) == 0:
                use_synthetic = True
        except Exception:
            use_synthetic = True

    if use_synthetic:
        print("Using synthetic dataset (no local Twitch raw data found)")
        num_nodes = 200
        num_features = 32
        num_classes = 4
        x = torch.randn(num_nodes, num_features)
        row = torch.arange(0, num_nodes - 1, dtype=torch.long)
        col = torch.arange(1, num_nodes, dtype=torch.long)
        edge_index = torch.stack([torch.cat([row, col]), torch.cat([col, row])], dim=0)
        y = torch.randint(0, num_classes, (num_nodes,), dtype=torch.long)
        data = Data(x=x, edge_index=edge_index, y=y)
        return data, num_features, num_classes
    else:
        dataset = Twitch(root=dataset_path, name="EN")
        data = dataset[0]
        return data, dataset.num_features, dataset.num_classes


def compute_metrics(preds, labels):
    preds_np = preds.cpu().numpy()
    labels_np = labels.cpu().numpy()
    acc = accuracy_score(labels_np, preds_np)
    f1 = f1_score(labels_np, preds_np, average='macro', zero_division=0)
    prec = precision_score(labels_np, preds_np, average='macro', zero_division=0)
    rec = recall_score(labels_np, preds_np, average='macro', zero_division=0)
    # ROC AUC (macro) - requires binarized labels
    try:
        labels_b = label_binarize(labels_np, classes=np.unique(labels_np))
        preds_prob = None
        # if preds is integer labels, ROC can't be computed; attempt to handle outside caller
        roc = None
    except Exception:
        roc = None
    return dict(accuracy=acc, f1=f1, precision=prec, recall=rec, roc_auc=roc)


def compute_lrp(model, data, device, eps=1e-6):
    model.eval()
    with torch.no_grad():
        z1, h1, z2, out = model(data.x.to(device), data.edge_index.to(device))
    W1 = model.conv1.lin.weight.detach().to(device)
    W2 = model.conv2.lin.weight.detach().to(device)

    R_out = out.clone().detach()

    delta2 = (z2 > 0).float()
    z2_activated = z2 * delta2
    Z2 = z2_activated + eps * torch.ones_like(z2)
    C2 = h1.unsqueeze(1) * W2.unsqueeze(0)

    R_hidden_raw = ((C2 / Z2.unsqueeze(-1)) * R_out.unsqueeze(-1) * delta2.unsqueeze(-1)).sum(dim=1)
    scale_factor2 = R_out.sum() / (R_hidden_raw.sum() + eps)
    R_hidden = R_hidden_raw * scale_factor2

    delta1 = (z1 > 0).float()
    z1_activated = z1 * delta1
    Z1 = z1_activated + eps * torch.ones_like(z1)
    C1 = data.x.unsqueeze(1).to(device) * W1.unsqueeze(0)

    R_input_raw = ((C1 / Z1.unsqueeze(-1)) * R_hidden.unsqueeze(-1) * delta1.unsqueeze(-1)).sum(dim=1)
    scale_factor1 = R_hidden.sum() / (R_input_raw.sum() + eps)
    R_input = R_input_raw * scale_factor1

    # Normalize per node but keep total relevance
    node_sums = R_input.sum(dim=1, keepdim=True)
    total_relevance = R_input.sum()
    R_input = R_input / (node_sums + eps)
    R_input = R_input * (total_relevance / (R_input.sum() + eps))

    return R_input.cpu()


def train(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    data, num_features, num_classes = load_dataset(os.getcwd())

    # Prepare splits
    num_nodes = data.num_nodes
    if hasattr(data, 'train_mask') and data.train_mask is not None:
        train_mask = data.train_mask
        val_mask = data.val_mask if hasattr(data, 'val_mask') else None
        test_mask = data.test_mask if hasattr(data, 'test_mask') else None
    else:
        idx = np.arange(num_nodes)
        train_idx, test_idx = train_test_split(idx, test_size=0.2, random_state=42, stratify=data.y.numpy())
        train_idx, val_idx = train_test_split(train_idx, test_size=0.2, random_state=42, stratify=data.y.numpy()[train_idx])
        train_mask = torch.zeros(num_nodes, dtype=torch.bool)
        val_mask = torch.zeros(num_nodes, dtype=torch.bool)
        test_mask = torch.zeros(num_nodes, dtype=torch.bool)
        train_mask[train_idx] = True
        val_mask[val_idx] = True
        test_mask[test_idx] = True

    model = GCN(num_features, args.hidden, num_classes).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=5e-4)
    data = data.to(device)

    best_val = -1
    best_state = None
    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad()
        z1, h1, z2, out = model(data.x, data.edge_index)
        logits = out
        loss = F.cross_entropy(logits[train_mask], data.y[train_mask])
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            _, _, _, out_eval = model(data.x, data.edge_index)
            preds = out_eval.argmax(dim=1)
            # compute val metrics
            val_preds = preds[val_mask]
            val_labels = data.y[val_mask]
            val_acc = accuracy_score(val_labels.cpu(), val_preds.cpu())
            if val_acc > best_val:
                best_val = val_acc
                best_state = model.state_dict()

        if epoch % max(1, args.epochs // 10) == 0 or epoch == 1:
            print(f"Epoch {epoch}/{args.epochs} Loss: {loss.item():.4f} ValAcc: {val_acc:.4f}")

    # Save best checkpoint
    os.makedirs(args.out_dir, exist_ok=True)
    ckpt_path = os.path.join(args.out_dir, 'gcn_ckpt.pth')
    torch.save({'model_state_dict': best_state, 'num_features': num_features, 'num_classes': num_classes}, ckpt_path)
    print(f"Saved checkpoint to {ckpt_path}")

    # Evaluate on test set using best model
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        _, _, _, out_final = model(data.x, data.edge_index)
        preds_final = out_final.argmax(dim=1)

    metrics = compute_metrics(preds_final[test_mask], data.y[test_mask])
    metrics_path = os.path.join(args.out_dir, 'metrics.json')
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f"Saved metrics to {metrics_path}")

    # Compute and save relevance scores
    R_input = compute_lrp(model, data, device)
    rel_df = pd.DataFrame(R_input.numpy())
    rel_path = os.path.join(args.out_dir, 'relevance_scores.csv')
    rel_df.to_csv(rel_path, index=True)
    print(f"Saved relevance scores to {rel_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--lr', type=float, default=0.01)
    parser.add_argument('--hidden', type=int, default=64)
    parser.add_argument('--out-dir', type=str, default='outputs')
    args = parser.parse_args()
    train(args)
