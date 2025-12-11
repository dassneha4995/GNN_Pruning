import os
import torch
import torch.nn.functional as F
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

def build_graphsage(in_feats, hidden, out_feats):
    from torch_geometric.nn import SAGEConv
    import torch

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
            out = z2  # logits
            return z1, h1, z2, out

    return GraphSAGE(in_feats, hidden, out_feats)


def _get_sage_linear_weight(conv, device='cpu'):
    # Try common attributes for SAGEConv
    if hasattr(conv, 'lin_l') and hasattr(conv, 'lin_r'):
        W = conv.lin_l.weight.detach() + conv.lin_r.weight.detach()
    elif hasattr(conv, 'lin'):
        W = conv.lin.weight.detach()
    else:
        weights = []
        for name, p in conv.named_parameters():
            if 'weight' in name and p.dim() == 2:
                weights.append(p.detach())
        if len(weights) == 0:
            raise RuntimeError('Cannot find linear weights for SAGEConv')
        W = sum(weights)
    return W.to(device)


def compute_lrp_sage(model, data, device=torch.device('cpu'), eps=1e-6):
    """Compute simple LRP-like relevance scores for a 2-layer GraphSAGE model.

    Returns: R_input tensor of shape (num_nodes, num_features)
    """
    model.eval()
    data = data.to(device)

    with torch.no_grad():
        z1, h1, z2, out = model(data.x, data.edge_index)

    W1 = _get_sage_linear_weight(model.conv1, device)
    W2 = _get_sage_linear_weight(model.conv2, device)

    R_out = out.clone().detach()

    # Layer 2: output -> hidden
    delta2 = (z2 > 0).float()
    z2_activated = z2 * delta2
    Z2 = z2_activated + eps * torch.ones_like(z2)
    C2 = h1.unsqueeze(1) * W2.unsqueeze(0)
    R_hidden_raw = ((C2 / Z2.unsqueeze(-1)) * R_out.unsqueeze(-1) * delta2.unsqueeze(-1)).sum(dim=1)
    scale_factor2 = R_out.sum() / (R_hidden_raw.sum() + eps)
    R_hidden = R_hidden_raw * scale_factor2

    # Layer 1: hidden -> input features
    delta1 = (z1 > 0).float()
    z1_activated = z1 * delta1
    Z1 = z1_activated + eps * torch.ones_like(z1)
    C1 = data.x.unsqueeze(1) * W1.unsqueeze(0)
    R_input_raw = ((C1 / Z1.unsqueeze(-1)) * R_hidden.unsqueeze(-1) * delta1.unsqueeze(-1)).sum(dim=1)
    scale_factor1 = R_hidden.sum() / (R_input_raw.sum() + eps)
    R_input = R_input_raw * scale_factor1

    # Normalize per node
    node_sums = R_input.sum(dim=1, keepdim=True)
    total_relevance = R_input.sum()
    R_input = R_input / (node_sums + eps)
    R_input = R_input * (total_relevance / (R_input.sum() + eps))

    return R_input.cpu()


def compute_metrics(y_true, y_prob, labels=None):
    # y_true: 1d numpy or tensor of ints
    # y_prob: numpy array of shape (n_samples, n_classes)
    y_true = np.array(y_true)
    y_prob = np.array(y_prob)
    y_pred = np.argmax(y_prob, axis=1)

    metrics = {}
    metrics['accuracy'] = float(accuracy_score(y_true, y_pred))
    metrics['f1_macro'] = float(f1_score(y_true, y_pred, average='macro'))
    metrics['precision_macro'] = float(precision_score(y_true, y_pred, average='macro', zero_division=0))
    metrics['recall_macro'] = float(recall_score(y_true, y_pred, average='macro', zero_division=0))

    # ROC AUC
    try:
        # If binary or multiclass, use one-vs-rest
        if y_prob.shape[1] == 1:
            metrics['roc_auc'] = float(roc_auc_score(y_true, y_prob.ravel()))
        else:
            metrics['roc_auc'] = float(roc_auc_score(y_true, y_prob, multi_class='ovr', average='macro'))
    except Exception:
        metrics['roc_auc'] = float('nan')

    return metrics


def ensure_masks(data, train_ratio=0.2, val_ratio=0.1, seed=42):
    """Ensure `data` has boolean `train_mask`, `val_mask`, `test_mask` attributes.

    If masks are absent, create random splits with the given ratios.
    """
    import torch
    import numpy as np

    # If masks already present, do nothing
    if hasattr(data, 'train_mask') and hasattr(data, 'val_mask') and hasattr(data, 'test_mask'):
        return data

    num_nodes = data.num_nodes
    rng = np.random.RandomState(seed)
    idx = np.arange(num_nodes)
    rng.shuffle(idx)

    n_train = int(np.floor(train_ratio * num_nodes))
    n_val = int(np.floor(val_ratio * num_nodes))
    n_test = num_nodes - n_train - n_val

    train_idx = idx[:n_train]
    val_idx = idx[n_train:n_train + n_val]
    test_idx = idx[n_train + n_val:]

    train_mask = torch.zeros(num_nodes, dtype=torch.bool)
    val_mask = torch.zeros(num_nodes, dtype=torch.bool)
    test_mask = torch.zeros(num_nodes, dtype=torch.bool)

    train_mask[train_idx] = True
    val_mask[val_idx] = True
    test_mask[test_idx] = True

    data.train_mask = train_mask
    data.val_mask = val_mask
    data.test_mask = test_mask

    return data
