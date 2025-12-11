import os
import json
import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.datasets import Planetoid
from torch_geometric.nn import GATConv
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score
import pandas as pd

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class GAT(torch.nn.Module):
    def __init__(self, in_feats, hidden, out_feats, heads=1):
        super().__init__()
        self.conv1 = GATConv(in_feats, hidden, heads=heads, concat=False)
        self.conv2 = GATConv(hidden, out_feats, heads=heads, concat=False)

    def forward(self, x, edge_index):
        z1 = self.conv1(x, edge_index)
        h1 = F.relu(z1)
        z2 = self.conv2(h1, edge_index)
        return z1, h1, z2


def compute_metrics(logits, labels):
    probs = torch.softmax(logits, dim=1).cpu().numpy()
    preds = probs.argmax(axis=1)
    y = labels.cpu().numpy()
    acc = float(accuracy_score(y, preds))
    prec, recall, f1, _ = precision_recall_fscore_support(y, preds, average='macro', zero_division=0)
    # multiclass ROC AUC (one-vs-rest)
    try:
        y_onehot = np.eye(probs.shape[1])[y]
        roc = float(roc_auc_score(y_onehot, probs, average='macro', multi_class='ovr'))
    except Exception:
        roc = None
    return {'accuracy': acc, 'precision': float(prec), 'recall': float(recall), 'f1': float(f1), 'roc_auc': roc}


def _get_gat_weight(conv, expected_in=None, expected_out=None):
    def _maybe_fix_shape(tensor):
        if expected_out is None or expected_in is None:
            return tensor
        a, b = tensor.shape
        if a == expected_out and b == expected_in:
            return tensor
        if a == expected_in and b == expected_out:
            return tensor.t()
        return None

    sd = getattr(conv, 'state_dict', lambda: {})()
    for k, v in sd.items():
        if isinstance(v, torch.Tensor) and v.dim() == 2:
            fixed = _maybe_fix_shape(v)
            if fixed is not None:
                return fixed.detach().to(device)

    for name, param in conv.named_parameters(recurse=True):
        if param.dim() == 2:
            fixed = _maybe_fix_shape(param)
            if fixed is not None:
                return fixed.detach().to(device)

    candidates = ["lin_l", "lin_src", "lin", "lin_weight", "weight"]
    for name in candidates:
        if hasattr(conv, name):
            attr = getattr(conv, name)
            if isinstance(attr, torch.nn.Linear):
                fixed = _maybe_fix_shape(attr.weight)
                if fixed is not None:
                    return fixed.detach().to(device)
            if isinstance(attr, torch.nn.Parameter) or torch.is_tensor(attr):
                fixed = _maybe_fix_shape(attr)
                if fixed is not None:
                    return fixed.detach().to(device)
            try:
                first = attr[0]
                if isinstance(first, torch.nn.Linear):
                    fixed = _maybe_fix_shape(first.weight)
                    if fixed is not None:
                        return fixed.detach().to(device)
                if isinstance(first, torch.nn.Parameter) or torch.is_tensor(first):
                    fixed = _maybe_fix_shape(first)
                    if fixed is not None:
                        return fixed.detach().to(device)
            except Exception:
                pass

    for name, param in conv.named_parameters(recurse=True):
        if param.dim() == 2:
            a, b = param.shape
            if expected_in is not None and b == expected_in:
                return param.detach().to(device)
            if expected_in is not None and a == expected_in:
                return param.t().detach().to(device)
            return param.detach().to(device)

    raise AttributeError("Cannot find a suitable 2D linear weight in conv")


def compute_relevance(model, data):
    model.eval()
    data = data.to(device)
    with torch.no_grad():
        z1, h1, z2 = model(data.x, data.edge_index)

    W1 = _get_gat_weight(model.conv1, expected_in=data.num_node_features, expected_out=h1.shape[1])
    W2 = _get_gat_weight(model.conv2, expected_in=h1.shape[1], expected_out=z2.shape[1])

    R_out = F.softmax(z2, dim=1)
    eps = 1e-9

    C2 = h1.unsqueeze(1) * W2.unsqueeze(0)
    C2_pos = torch.clamp(C2, min=0.0)
    Z2 = C2_pos.sum(dim=2) + eps
    R_hidden_raw = ((C2_pos / Z2.unsqueeze(-1)) * R_out.unsqueeze(-1)).sum(dim=1)
    scale2 = R_out.sum() / (R_hidden_raw.sum() + eps)
    R_hidden = R_hidden_raw * scale2

    C1 = data.x.unsqueeze(1) * W1.unsqueeze(0)
    C1_pos = torch.clamp(C1, min=0.0)
    Z1 = C1_pos.sum(dim=2) + eps
    R_input_raw = ((C1_pos / Z1.unsqueeze(-1)) * R_hidden.unsqueeze(-1)).sum(dim=1)
    scale1 = R_hidden.sum() / (R_input_raw.sum() + eps)
    R_input = R_input_raw * scale1

    node_sums = R_input.sum(dim=1, keepdim=True)
    total = R_input.sum()
    R_input = R_input / (node_sums + eps)
    R_input = R_input * (total / (R_input.sum() + eps))

    return R_input.cpu().numpy()


def train():
    dataset_path = os.path.join(os.getcwd(), "PubMed")
    dataset = Planetoid(root=dataset_path, name="PubMed")
    data = dataset[0]

    model = GAT(dataset.num_node_features, 64, dataset.num_classes).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005, weight_decay=5e-4)

    best_val = 0.0
    best_state = None

    for epoch in range(1, 201):
        model.train()
        optimizer.zero_grad()
        z1, h1, z2 = model(data.x.to(device), data.edge_index.to(device))
        loss = F.cross_entropy(z2[data.train_mask], data.y.to(device)[data.train_mask])
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            _, _, logits = model(data.x.to(device), data.edge_index.to(device))
            val_logits = logits[data.val_mask]
            val_labels = data.y[data.val_mask]
            metrics = compute_metrics(val_logits, val_labels.to(device))
            val_acc = metrics['accuracy']
        if val_acc > best_val:
            best_val = val_acc
            best_state = {'model_state': model.state_dict(), 'epoch': epoch}

    # Save checkpoint
    ckpt_path = 'gat_pubmed_ckpt.pth'
    torch.save(best_state, ckpt_path)

    # Evaluate on test set and save metrics
    model.load_state_dict(best_state['model_state'])
    model.eval()
    with torch.no_grad():
        _, _, test_logits = model(data.x.to(device), data.edge_index.to(device))
    test_metrics = compute_metrics(test_logits[data.test_mask], data.y[data.test_mask].to(device))

    metrics_path = 'gat_pubmed_metrics.json'
    with open(metrics_path, 'w') as f:
        json.dump(test_metrics, f, indent=2)

    # Save CSV
    pd.DataFrame([test_metrics]).to_csv('gat_pubmed_metrics.csv', index=False)

    # Compute and save relevance scores
    R = compute_relevance(model, data)
    pd.DataFrame(R).to_csv('pubmed_relevance_scores_gat.csv', index=True)

    print('Training complete. Checkpoint, metrics and relevance saved.')


if __name__ == '__main__':
    train()
