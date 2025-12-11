import os
import time
import json
import torch
import torch.nn.functional as F
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.preprocessing import label_binarize
from torch_geometric.datasets import WebKB
from torch_geometric.nn import GATConv


class GAT(torch.nn.Module):
    def __init__(self, in_feats, hidden, out_feats, heads1=1, heads2=1):
        super().__init__()
        self.conv1 = GATConv(in_feats, hidden, heads=heads1, concat=False)
        self.conv2 = GATConv(hidden, out_feats, heads=heads2, concat=False)

    def forward(self, x, edge_index):
        z1 = self.conv1(x, edge_index)
        h1 = F.relu(z1)
        z2 = self.conv2(h1, edge_index)
        out = z2  # logits
        return z1, h1, z2, out


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _get_lin_weight(conv, device):
    lin = getattr(conv, 'lin', None) or getattr(conv, 'lin_src', None)
    if lin is None:
        raise RuntimeError('Unable to find linear layer on GATConv; check torch_geometric version')
    return lin.weight.detach().to(device)


def train(model, data, device, epochs=200, lr=0.005, weight_decay=5e-4):
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = torch.nn.CrossEntropyLoss()

    best_val = 0.0
    best_state = None

    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()
        z1, h1, z2, out = model(data.x, data.edge_index)
        # support both 1D masks and 2D class-wise masks by reducing to per-node boolean
        train_mask = data.train_mask
        if isinstance(train_mask, torch.Tensor) and train_mask.dim() > 1:
            train_mask = train_mask.any(dim=1)
        loss = loss_fn(out[train_mask], data.y[train_mask])
        loss.backward()
        optimizer.step()

        # Validation
        model.eval()
        with torch.no_grad():
            _, _, _, logits = model(data.x, data.edge_index)
            preds = logits.argmax(dim=1)
            val_mask = data.val_mask
            if isinstance(val_mask, torch.Tensor) and val_mask.dim() > 1:
                val_mask = val_mask.any(dim=1)
            val_acc = accuracy_score(data.y[val_mask].cpu(), preds[val_mask].cpu())
        model.train()

        if val_acc > best_val:
            best_val = val_acc
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.to(device)
    model.eval()
    return model


def compute_metrics(model, data, mask, device):
    model.eval()
    with torch.no_grad():
        _, _, _, logits = model(data.x, data.edge_index)
        probs = F.softmax(logits, dim=1)
        preds = logits.argmax(dim=1).cpu().numpy()

    # Support masks that are either 1D or 2D (per-class). Reduce 2D masks to per-node boolean.
    mask_t = mask
    if isinstance(mask_t, torch.Tensor) and mask_t.dim() > 1:
        mask_t = mask_t.any(dim=1)
    # ensure mask_t is a CPU boolean numpy array for indexing preds
    if isinstance(mask_t, torch.Tensor):
        mask_idx = mask_t.cpu().numpy()
    else:
        mask_idx = np.asarray(mask_t)

    y_true = data.y[mask_idx].cpu().numpy()
    y_pred = preds[mask_idx]

    metrics = {}
    metrics['accuracy'] = float(accuracy_score(y_true, y_pred))
    metrics['f1_macro'] = float(f1_score(y_true, y_pred, average='macro', zero_division=0))
    metrics['precision_macro'] = float(precision_score(y_true, y_pred, average='macro', zero_division=0))
    metrics['recall_macro'] = float(recall_score(y_true, y_pred, average='macro', zero_division=0))

    # ROC AUC (one-vs-rest macro) - requires binarized labels and predicted probabilities
    try:
        classes = np.unique(data.y.cpu().numpy())
        y_score = probs[mask].cpu().numpy()
        y_true_b = label_binarize(y_true, classes=classes)
        if y_true_b.shape[1] == 1:
            # binary
            metrics['roc_auc'] = float(roc_auc_score(y_true_b, y_score[:, 1]))
        else:
            metrics['roc_auc'] = float(roc_auc_score(y_true_b, y_score, average='macro', multi_class='ovr'))
    except Exception:
        metrics['roc_auc'] = None

    return metrics


def compute_relevance(model, data, device, eps=1e-6):
    model.eval()
    with torch.no_grad():
        z1, h1, z2, out = model(data.x, data.edge_index)

    W1 = _get_lin_weight(model.conv1, device)
    W2 = _get_lin_weight(model.conv2, device)

    R_out = F.relu(out).clone().detach()  # use positive part as relevance

    # Layer 2 -> hidden
    delta2 = (z2 > 0).float()
    Z2 = (z2 * delta2) + eps * torch.ones_like(z2)
    C2 = h1.unsqueeze(1) * W2.unsqueeze(0)
    R_hidden_raw = ((C2 / Z2.unsqueeze(-1)) * R_out.unsqueeze(-1) * delta2.unsqueeze(-1)).sum(dim=1)
    scale_factor2 = R_out.sum() / (R_hidden_raw.sum() + eps)
    R_hidden = R_hidden_raw * scale_factor2

    # Layer 1 -> input
    delta1 = (z1 > 0).float()
    Z1 = (z1 * delta1) + eps * torch.ones_like(z1)
    C1 = data.x.unsqueeze(1) * W1.unsqueeze(0)
    R_input_raw = ((C1 / Z1.unsqueeze(-1)) * R_hidden.unsqueeze(-1) * delta1.unsqueeze(-1)).sum(dim=1)
    scale_factor1 = R_hidden.sum() / (R_input_raw.sum() + eps)
    R_input = R_input_raw * scale_factor1

    # Normalize per node
    node_sums = R_input.sum(dim=1, keepdim=True)
    total_relevance = R_input.sum()
    R_input = R_input / (node_sums + eps)
    if R_input.sum() > 0:
        R_input = R_input * (total_relevance / R_input.sum())

    return R_input.cpu().numpy()


def main():
    device = get_device()
    dataset_path = os.path.join(os.getcwd(), 'Texas')
    dataset = WebKB(root=dataset_path, name='Texas')
    data = dataset[0].to(device)

    out_dir = os.path.join(os.getcwd(), 'outputs')
    os.makedirs(out_dir, exist_ok=True)

    model = GAT(data.num_node_features, 64, dataset.num_classes, heads1=1, heads2=1).to(device)

    print('Training model...')
    model = train(model, data, device)

    ts = int(time.time())
    ckpt_path = os.path.join(out_dir, f'gat_texas_ckpt_{ts}.pt')
    torch.save(model.state_dict(), ckpt_path)
    print('Saved checkpoint to', ckpt_path)

    # Evaluate on test set
    test_metrics = compute_metrics(model, data, data.test_mask, device)
    val_metrics = compute_metrics(model, data, data.val_mask, device)
    train_metrics = compute_metrics(model, data, data.train_mask, device)

    metrics = {'train': train_metrics, 'val': val_metrics, 'test': test_metrics}
    metrics_path = os.path.join(out_dir, f'metrics_{ts}.json')
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    print('Saved metrics to', metrics_path)

    # Compute relevance on original input
    R_input = compute_relevance(model, data, device)
    rel_path = os.path.join(out_dir, f'relevance_input_{ts}.npy')
    np.save(rel_path, R_input)
    # also CSV
    pd.DataFrame(R_input).to_csv(os.path.join(out_dir, f'relevance_input_{ts}.csv'), index=True)
    print('Saved relevance scores to', rel_path)

    print('\nDone.')


if __name__ == '__main__':
    main()
