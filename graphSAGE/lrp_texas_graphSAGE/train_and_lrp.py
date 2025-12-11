import os
import json
import torch
import torch.nn.functional as F
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from torch_geometric.datasets import WebKB
from torch_geometric.nn import SAGEConv
from torch_geometric.loader import DataLoader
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
        out = z2  # raw logits
        return z1, h1, z2, out


def evaluate(model, data, mask):
    model.eval()
    def _norm_mask(m):
        if isinstance(m, torch.BoolTensor) or isinstance(m, torch.ByteTensor) or isinstance(m, torch.Tensor):
            m = m.cpu()
            if m.dim() == 1:
                return m.bool()
            # collapse per-class mask to per-node mask
            return m.any(dim=1).bool()
        return torch.tensor(m, dtype=torch.bool)

    with torch.no_grad():
        _, _, logits, _ = model(data.x.to(device), data.edge_index.to(device))
    logits = logits.cpu()
    preds = logits.argmax(dim=1)
    y_true = data.y.cpu()
    mask_idx = _norm_mask(mask)
    y_true_masked = y_true[mask_idx]
    preds_masked = preds[mask_idx]
    acc = accuracy_score(y_true_masked.numpy(), preds_masked.numpy())
    f1 = f1_score(y_true_masked.numpy(), preds_masked.numpy(), average='macro', zero_division=0)
    prec = precision_score(y_true_masked.numpy(), preds_masked.numpy(), average='macro', zero_division=0)
    rec = recall_score(y_true_masked.numpy(), preds_masked.numpy(), average='macro', zero_division=0)
    # ROC AUC: compute one-vs-rest if >2 classes
    try:
        y_bin = np.eye(int(logits.size(1)))[y_true_masked.numpy()]
        y_score = logits[mask_idx].numpy()
        roc = roc_auc_score(y_bin, y_score, average='macro', multi_class='ovr')
    except Exception:
        roc = float('nan')
    return dict(accuracy=acc, f1=f1, precision=prec, recall=rec, roc=roc)


def normalize_mask(m):
    """Return a 1D boolean mask from various mask shapes (tensor or numpy)."""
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


def train():
    dataset_path = os.path.join(os.getcwd(), "Texas")
    dataset = WebKB(root=dataset_path, name="Texas")
    data = dataset[0]
    data = data.to(device)

    model = GraphSAGE(dataset.num_node_features, 64, dataset.num_classes).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
    epochs = 200

    best_val = 0.0
    save_dir = os.path.join(os.getcwd(), "results")
    os.makedirs(save_dir, exist_ok=True)
    ckpt_dir = os.path.join(os.getcwd(), "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        z1, h1, z2, logits = model(data.x, data.edge_index)
        train_mask = normalize_mask(data.train_mask)
        loss = F.cross_entropy(logits[train_mask], data.y[train_mask])
        loss.backward()
        optimizer.step()

        if epoch % 20 == 0 or epoch == 1:
            val_metrics = evaluate(model, data, data.val_mask)
            print(f"Epoch {epoch} loss={loss.item():.4f} val_acc={val_metrics['accuracy']:.4f}")
            if val_metrics['accuracy'] > best_val:
                best_val = val_metrics['accuracy']
                torch.save({'model_state_dict': model.state_dict()}, os.path.join(ckpt_dir, 'graphsage_texas.pth'))

    # Load best checkpoint
    ckpt = torch.load(os.path.join(ckpt_dir, 'graphsage_texas.pth'), map_location=device)
    model.load_state_dict(ckpt['model_state_dict'])

    # Evaluate on test set
    test_metrics = evaluate(model, data, data.test_mask)
    print("Test metrics:", test_metrics)

    # Save metrics
    metrics_path = os.path.join(save_dir, 'original_metrics.json')
    with open(metrics_path, 'w') as fh:
        json.dump(test_metrics, fh, indent=2)

    # Compute relevance on original input and save
    R_input = compute_lrp_graphsage(model, data, device=device)
    df = pd.DataFrame(R_input.numpy())
    rel_path = os.path.join(save_dir, 'original_relevance.csv')
    df.to_csv(rel_path, index=True)

    # Also save a numpy copy of the input features
    np.save(os.path.join(save_dir, 'original_input.npy'), data.x.cpu().numpy())

    print(f"Saved checkpoint, metrics, and relevance to {save_dir}")


if __name__ == '__main__':
    train()
