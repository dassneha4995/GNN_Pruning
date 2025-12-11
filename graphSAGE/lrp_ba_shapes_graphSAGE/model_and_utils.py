import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import SAGEConv


class GraphSAGE(nn.Module):
    def __init__(self, in_feats, hidden, out_feats):
        super().__init__()
        self.conv1 = SAGEConv(in_feats, hidden)
        self.conv2 = SAGEConv(hidden, out_feats)

    def forward(self, x, edge_index):
        z1 = self.conv1(x, edge_index)
        h1 = F.relu(z1)
        z2 = self.conv2(h1, edge_index)
        return z1, h1, z2, z2


def neighbor_mean(x, edge_index):
    # fallback to simple mean aggregation using index_add_
    row, col = edge_index
    out = torch.zeros_like(x)
    deg = torch.zeros(x.size(0), device=x.device)
    out.index_add_(0, row, x[col])
    deg.index_add_(0, row, torch.ones_like(row, dtype=x.dtype))
    deg = deg.clamp(min=1.0)
    out = out / deg.unsqueeze(1)
    return out


def _get_lin_weights(conv):
    # SAGEConv has lin_l and lin_r; fallback otherwise
    W_l = None
    W_r = None
    if hasattr(conv, 'lin_l') and hasattr(conv, 'lin_r'):
        W_l = conv.lin_l.weight.data.clone()
        W_r = conv.lin_r.weight.data.clone()
    elif hasattr(conv, 'lin'):
        W = conv.lin.weight.data.clone()
        W_l = W.clone()
        W_r = W.clone()
    else:
        raise RuntimeError('Cannot extract linear weights from SAGEConv')
    return W_l, W_r


def compute_relevance(model, data, device=torch.device('cpu'), eps=1e-6):
    model = model.to(device)
    x = data.x.to(device)
    edge_index = data.edge_index.to(device)

    z1, h1, z2, out = model(x, edge_index)

    # get weights
    W1_l, W1_r = _get_lin_weights(model.conv1)
    W2_l, W2_r = _get_lin_weights(model.conv2)

    W1_l = W1_l.to(device)
    W1_r = W1_r.to(device)
    W2_l = W2_l.to(device)
    W2_r = W2_r.to(device)

    # Layer 2 relevance (output to h1)
    R_out = out.clone()
    # z2 = lin_l(h1_self) + lin_r(agg_neigh(h1)) we approximate
    h1_agg = neighbor_mean(h1, edge_index)

    # contributions
    C_self_2 = h1.unsqueeze(1) @ W2_l.t().unsqueeze(0)
    C_neigh_2 = h1_agg.unsqueeze(1) @ W2_r.t().unsqueeze(0)

    denom = C_self_2 + C_neigh_2 + eps
    S_self = (C_self_2 / denom) * R_out.unsqueeze(1)
    S_neigh = (C_neigh_2 / denom) * R_out.unsqueeze(1)

    R_h1_self = S_self.sum(dim=2)
    R_h1_neigh = S_neigh.sum(dim=2)

    R_h1 = R_h1_self + R_h1_neigh

    # Now propagate to input x through conv1
    x_agg = neighbor_mean(x, edge_index)

    C_self_1 = x.unsqueeze(1) @ W1_l.t().unsqueeze(0)
    C_neigh_1 = x_agg.unsqueeze(1) @ W1_r.t().unsqueeze(0)

    denom1 = C_self_1 + C_neigh_1 + eps
    S1_self = (C_self_1 / denom1) * R_h1.unsqueeze(1)
    S1_neigh = (C_neigh_1 / denom1) * R_h1.unsqueeze(1)

    R_x = S1_self.sum(dim=2) + S1_neigh.sum(dim=2)

    # Normalize per-node to preserve total relevance
    R_x = R_x / (R_x.sum(dim=1, keepdim=True) + eps)

    return R_x


def compute_metrics(y_true, logits):
    import numpy as np
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score

    y_pred = logits.argmax(dim=1).cpu().numpy()
    y_true = y_true.cpu().numpy()

    acc = float(accuracy_score(y_true, y_pred))
    prec, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='macro', zero_division=0)
    try:
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        roc = float(roc_auc_score(y_true, probs, multi_class='ovr'))
    except Exception:
        roc = float('nan')

    return {'accuracy': acc, 'precision': float(prec), 'recall': float(recall), 'f1': float(f1), 'roc_auc': roc}
import torch
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score


def neighbor_mean(x, edge_index):
    row, col = edge_index
    num_nodes = x.size(0)
    agg = torch.zeros_like(x)
    agg = agg.index_add_(0, col, x[row])
    deg = torch.zeros((num_nodes,), device=x.device)
    deg = deg.index_add_(0, col, torch.ones(row.size(0), device=x.device))
    deg = deg.clamp(min=1).unsqueeze(-1)
    return agg / deg


class GraphSAGE(torch.nn.Module):
    def __init__(self, in_feats, hidden, out_feats):
        super().__init__()
        self.conv1 = SAGEConv(in_feats, hidden)
        self.conv2 = SAGEConv(hidden, out_feats)

    def forward(self, x, edge_index):
        z1 = self.conv1(x, edge_index)
        h1 = F.relu(z1)
        z2 = self.conv2(h1, edge_index)
        out = z2
        return z1, h1, z2, out


def _get_lin_weights(conv):
    # SAGEConv has lin_l and lin_r in most versions
    if hasattr(conv, 'lin_l') and hasattr(conv.lin_l, 'weight'):
        W_l = conv.lin_l.weight
    elif hasattr(conv, 'lin') and hasattr(conv.lin, 'weight'):
        W_l = conv.lin.weight
    else:
        raise AttributeError('Could not find linear left weights in conv')

    if hasattr(conv, 'lin_r') and hasattr(conv.lin_r, 'weight'):
        W_r = conv.lin_r.weight
    elif hasattr(conv, 'lin') and hasattr(conv.lin, 'weight'):
        W_r = conv.lin.weight
    else:
        raise AttributeError('Could not find linear right weights in conv')

    return W_l, W_r


def compute_relevance(model, data, device=torch.device('cpu'), eps=1e-6):
    model = model.to(device)
    model.eval()
    x = data.x.to(device)
    edge_index = data.edge_index.to(device)

    with torch.no_grad():
        z1, h1, z2, out = model(x, edge_index)

    R_out = out.clone().detach()

    # Layer 2
    delta2 = (z2 > 0).float()
    z2_activated = z2 * delta2
    Z2 = z2_activated + eps * torch.ones_like(z2)

    W2_l, W2_r = _get_lin_weights(model.conv2)
    agg2 = neighbor_mean(h1, edge_index)

    C2_self = h1.unsqueeze(1) * W2_l.unsqueeze(0)
    C2_neigh = agg2.unsqueeze(1) * W2_r.unsqueeze(0)
    C2 = C2_self + C2_neigh

    R_hidden_raw = ((C2 / Z2.unsqueeze(-1)) * R_out.unsqueeze(-1) * delta2.unsqueeze(-1)).sum(dim=1)
    scale_factor2 = R_out.sum() / (R_hidden_raw.sum() + eps)
    R_hidden = R_hidden_raw * scale_factor2

    # Layer 1
    delta1 = (z1 > 0).float()
    z1_activated = z1 * delta1
    Z1 = z1_activated + eps * torch.ones_like(z1)

    W1_l, W1_r = _get_lin_weights(model.conv1)
    agg1 = neighbor_mean(x, edge_index)

    C1_self = x.unsqueeze(1) * W1_l.unsqueeze(0)
    C1_neigh = agg1.unsqueeze(1) * W1_r.unsqueeze(0)
    C1 = C1_self + C1_neigh

    R_input_raw = ((C1 / Z1.unsqueeze(-1)) * R_hidden.unsqueeze(-1) * delta1.unsqueeze(-1)).sum(dim=1)
    scale_factor1 = R_hidden.sum() / (R_input_raw.sum() + eps)
    R_input = R_input_raw * scale_factor1

    # Normalize per node while preserving total relevance
    node_sums = R_input.sum(dim=1, keepdim=True)
    total_relevance = R_input.sum()
    R_input = R_input / (node_sums + eps)
    R_input = R_input * (total_relevance / (R_input.sum() + eps))

    return R_input.cpu()


def compute_metrics(y_true, logits, average='macro'):
    y_true = y_true.cpu().numpy()
    probs = torch.softmax(logits, dim=1).cpu().numpy()
    y_pred = probs.argmax(axis=1)

    metrics = {
        'accuracy': float(accuracy_score(y_true, y_pred)),
        'precision': float(precision_score(y_true, y_pred, average=average, zero_division=0)),
        'recall': float(recall_score(y_true, y_pred, average=average, zero_division=0)),
        'f1': float(f1_score(y_true, y_pred, average=average, zero_division=0)),
    }
    try:
        if probs.shape[1] == 2:
            metrics['roc_auc'] = float(roc_auc_score(y_true, probs[:, 1]))
        else:
            from sklearn.preprocessing import label_binarize
            y_bin = label_binarize(y_true, classes=list(range(probs.shape[1])))
            metrics['roc_auc'] = float(roc_auc_score(y_bin, probs, average='macro', multi_class='ovr'))
    except Exception:
        metrics['roc_auc'] = None

    return metrics
