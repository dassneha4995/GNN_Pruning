import os
import torch
import torch.nn.functional as F
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from torch_geometric.datasets import BAShapes
from torch_geometric.nn import GATConv


def extract_linear_weight(conv, device):
    candidates = ['lin', 'lin_l', 'lin_src', 'lin_fc', 'lin_proj', 'lin_dst', 'fc']
    for name in candidates:
        if hasattr(conv, name):
            attr = getattr(conv, name)
            if isinstance(attr, torch.nn.Linear):
                return attr.weight.detach().to(device)
            if isinstance(attr, torch.Tensor):
                return attr.detach().to(device)
    for pname, p in conv.named_parameters(recurse=True):
        if p.dim() == 2:
            return p.detach().to(device)
    raise AttributeError(f"No linear weight found on {conv}")


class GAT(torch.nn.Module):
    def __init__(self, in_feats, hidden, out_feats, heads=1):
        super().__init__()
        self.conv1 = GATConv(in_feats, hidden, heads=heads, concat=False)
        self.conv2 = GATConv(hidden, out_feats, heads=heads, concat=False)

    def forward(self, x, edge_index, mask=None):
        if mask is not None:
            x = x * mask
        z1 = self.conv1(x, edge_index)
        h1 = F.relu(z1)
        z2 = self.conv2(h1, edge_index)
        out = z2  # raw logits
        return z1, h1, z2, out


def compute_metrics(logits, labels, mask):
    probs = torch.softmax(logits, dim=1).cpu().numpy()
    y_true = labels[mask].cpu().numpy()
    y_pred = probs.argmax(axis=1)[mask.cpu().numpy()]
    # For multi-class ROC AUC use one-vs-rest
    try:
        roc = roc_auc_score(pd.get_dummies(y_true), probs[mask.cpu().numpy()], average='macro', multi_class='ovr')
    except Exception:
        roc = float('nan')
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
    prec = precision_score(y_true, y_pred, average='macro', zero_division=0)
    rec = recall_score(y_true, y_pred, average='macro', zero_division=0)
    return {'acc': acc, 'f1': f1, 'precision': prec, 'recall': rec, 'roc_auc': roc}


def lrp_from_model(model, data, device, eps=1e-6):
    model.eval()
    with torch.no_grad():
        z1, h1, z2, out = model(data.x.to(device), data.edge_index.to(device))

    # initialize R_out as post-activation relevance (use positive part of logits)
    R_out = F.relu(out).detach()

    # extract weights
    W1 = extract_linear_weight(model.conv1, device)
    W2 = extract_linear_weight(model.conv2, device)

    # ensure shapes: (out, in)
    in_dim = data.x.shape[1]
    hidden_dim = z1.shape[1]
    out_dim = z2.shape[1]

    def ensure_shape(W, o, i):
        if W.shape[0] == o and W.shape[1] == i:
            return W
        if W.shape[0] == i and W.shape[1] == o:
            return W.t()
        return W

    W1 = ensure_shape(W1, hidden_dim, in_dim)
    W2 = ensure_shape(W2, out_dim, hidden_dim)

    # Layer 2 LRP
    delta2 = (z2 > 0).float()
    z2_activated = z2 * delta2
    Z2 = z2_activated + eps * torch.ones_like(z2)
    C2 = h1.unsqueeze(1) * W2.unsqueeze(0)
    R_hidden_raw = ((C2 / Z2.unsqueeze(-1)) * R_out.unsqueeze(-1) * delta2.unsqueeze(-1)).sum(dim=1)
    scale_factor2 = R_out.sum() / (R_hidden_raw.sum() + eps)
    R_hidden = R_hidden_raw * scale_factor2

    # Layer 1 LRP
    delta1 = (z1 > 0).float()
    z1_activated = z1 * delta1
    Z1 = z1_activated + eps * torch.ones_like(z1)
    C1 = data.x.unsqueeze(1).to(device) * W1.unsqueeze(0)
    R_input_raw = ((C1 / Z1.unsqueeze(-1)) * R_hidden.unsqueeze(-1) * delta1.unsqueeze(-1)).sum(dim=1)
    scale_factor1 = R_hidden.sum() / (R_input_raw.sum() + eps)
    R_input = R_input_raw * scale_factor1

    # normalize per node while preserving total relevance
    node_sums = R_input.sum(dim=1, keepdim=True)
    total_relevance = R_input.sum()
    R_input = R_input / (node_sums + eps)
    R_input = R_input * (total_relevance / R_input.sum())

    return R_input.cpu().numpy()


def main():
    device = torch.device('cpu')
    dataset = BAShapes()
    data = dataset[0]

    model = GAT(dataset.num_node_features, 64, dataset.num_classes, heads=1).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
    best_val = 0.0
    best_state = None

    train_mask = getattr(data, 'train_mask', None)
    val_mask = getattr(data, 'val_mask', None)
    test_mask = getattr(data, 'test_mask', None)
    if train_mask is None:
        # create a simple split: 60/20/20
        n = data.num_nodes
        idx = np.random.permutation(n)
        t = int(0.6 * n)
        v = int(0.8 * n)
        train_mask = torch.zeros(n, dtype=torch.bool)
        val_mask = torch.zeros(n, dtype=torch.bool)
        test_mask = torch.zeros(n, dtype=torch.bool)
        train_mask[idx[:t]] = True
        val_mask[idx[t:v]] = True
        test_mask[idx[v:]] = True

    y = data.y.to(device)
    edge_index = data.edge_index.to(device)
    x = data.x.to(device)

    epochs = 200
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        z1, h1, z2, out = model(x, edge_index)
        loss = F.cross_entropy(out[train_mask], y[train_mask])
        loss.backward()
        optimizer.step()

        if val_mask is not None:
            model.eval()
            with torch.no_grad():
                _, _, _, logits = model(x, edge_index)
                metrics = compute_metrics(logits, y, val_mask)
                if metrics['acc'] > best_val:
                    best_val = metrics['acc']
                    best_state = model.state_dict()

    # save final checkpoint (best if available)
    ckpt_path = 'gat_checkpoint.pt'
    if best_state is not None:
        torch.save({'model_state': best_state}, ckpt_path)
    else:
        torch.save({'model_state': model.state_dict()}, ckpt_path)

    # evaluate on test set
    model.load_state_dict(torch.load(ckpt_path)['model_state'])
    model.eval()
    with torch.no_grad():
        _, _, _, logits = model(x, edge_index)
    test_metrics = compute_metrics(logits, y, test_mask)
    print('Test metrics:', test_metrics)

    # Save metrics
    metrics_df = pd.DataFrame([test_metrics])
    metrics_df.to_csv('original_metrics.csv', index=False)

    # compute relevance scores and save
    R_input = lrp_from_model(model, data, device)
    pd.DataFrame(R_input).to_csv('ba_shapes_relevance_scores.csv', index=True)

    # Save also the final model state and metadata
    meta = {'num_nodes': int(data.num_nodes), 'num_features': int(data.num_node_features), 'num_classes': int(dataset.num_classes)}
    torch.save({'model_state': model.state_dict(), 'meta': meta}, 'gat_final.ckpt')

    print('Saved checkpoint gat_final.ckpt, relevance csv, and original_metrics.csv')


if __name__ == '__main__':
    main()
