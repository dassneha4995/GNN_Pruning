import torch
import torch.nn.functional as F
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.preprocessing import label_binarize
from torch_geometric.nn import GCNConv


class GCN(torch.nn.Module):
    def __init__(self, in_feats, hidden, out_feats):
        super().__init__()
        self.conv1 = GCNConv(in_feats, hidden)
        self.conv2 = GCNConv(hidden, out_feats)

    def forward(self, x, edge_index, mask=None):
        if mask is None:
            x_masked = x
        else:
            try:
                mask = mask.to(x.device)
            except Exception:
                pass
            if mask.dim() == 1 and mask.shape[0] == x.shape[1]:
                x_masked = x * mask
            else:
                x_masked = x * mask
        z1 = self.conv1(x_masked, edge_index)
        h1 = F.relu(z1)
        z2 = self.conv2(h1, edge_index)
        out = z2  # keep raw logits for training
        return z1, h1, z2, out


def compute_LRP(model, data, eps=1e-6):
    model.eval()
    with torch.no_grad():
        z1, h1, z2, out = model(data.x, data.edge_index)
        W1 = model.conv1.lin.weight.detach()
        W2 = model.conv2.lin.weight.detach()
        # Use positive-only rule (alpha=1, beta=0) — only positive contributions pass relevance
        # R_out: start from output logits but only keep positive part per-class
        R_out = torch.clamp(out, min=0.0)

        # Layer 2 -> hidden: compute contribution via positive weights and positive activations
        # shape: [num_nodes, num_classes]
        # Expand h1: [num_nodes, 1, hidden], W2: [num_classes, hidden] -> [num_nodes, num_classes, hidden]
        h1_pos = torch.clamp(h1, min=0.0)
        W2_pos = torch.clamp(W2, min=0.0)
        Z2 = (h1_pos.unsqueeze(1) * W2_pos.unsqueeze(0)).sum(dim=2) + eps  # [num_nodes, num_classes]
        # distribute R_out to hidden units proportionally
        contrib2 = (h1_pos.unsqueeze(1) * W2_pos.unsqueeze(0)) / Z2.unsqueeze(-1)  # [N, C, H]
        R_h = (contrib2 * R_out.unsqueeze(-1)).sum(dim=1)  # [N, H]

        # Layer 1 -> input: similarly use positive parts
        x_pos = torch.clamp(data.x, min=0.0)
        W1_pos = torch.clamp(W1, min=0.0)
        Z1 = (x_pos.unsqueeze(1) * W1_pos.unsqueeze(0)).sum(dim=2) + eps  # [N, H]
        contrib1 = (x_pos.unsqueeze(1) * W1_pos.unsqueeze(0)) / Z1.unsqueeze(-1)  # [N, H, F]
        R_in = (contrib1 * R_h.unsqueeze(-1)).sum(dim=1)  # [N, F]

        # Normalize per-node and rescale to total relevance at output
        per_node = R_in.sum(dim=1, keepdim=True)
        total_R_out = R_out.sum()
        R_in_norm = R_in / (per_node + eps)
        R_in_norm = R_in_norm * (total_R_out / (R_in_norm.sum() + eps))

        return R_in_norm


def prune_low_relevance_features(features, relevance_scores, threshold_percentile=10):
    # Use robust aggregation (median across nodes) to rank features
    med_relevance = relevance_scores.median(dim=0).values
    # Also compute mean for tie-breaking
    mean_relevance = relevance_scores.mean(dim=0)
    # Default: simply use median ranking
    total = med_relevance.shape[0]
    keep = int(np.ceil(total * (100 - threshold_percentile) / 100.0))
    order = torch.argsort(med_relevance, descending=True)
    keep_idx = order[:keep]
    mask = torch.zeros(total, dtype=torch.bool)
    mask[keep_idx] = True
    pruned = features.clone()
    # Instead of zeroing features, replace pruned features with their global mean
    feat_means = features.mean(dim=0, keepdim=True)
    pruned[:, ~mask] = feat_means[:, ~mask]
    return pruned, mask, med_relevance, mean_relevance


def aggregate_feature_scores(relevance_scores, data):
    """Aggregate per-feature relevance using node degree weighting and class-aware means.
    Returns a per-feature score tensor (higher is more important).
    """
    device = relevance_scores.device
    N, F = relevance_scores.shape
    # compute node degrees (undirected): count both edge directions
    edge_index = data.edge_index
    deg = torch.zeros(data.num_nodes, device=device)
    if edge_index is not None:
        deg = torch.bincount(edge_index[0], minlength=data.num_nodes).float().to(device)
        deg = deg + torch.bincount(edge_index[1], minlength=data.num_nodes).float().to(device)
    deg = deg + 1.0  # avoid zeros
    deg = deg / (deg.mean() + 1e-9)

    # degree-weighted mean relevance per feature
    weighted_rel = (relevance_scores * deg.unsqueeze(1)).mean(dim=0)

    # class-aware mean relevance
    classes = torch.unique(data.y)
    class_means = []
    for c in classes:
        mask_nodes = (data.y == c).to(device)
        if mask_nodes.sum() > 0:
            class_means.append(relevance_scores[mask_nodes].mean(dim=0))
    if len(class_means) > 0:
        class_rel = torch.stack(class_means, dim=0).mean(dim=0)
    else:
        class_rel = relevance_scores.mean(dim=0)

    # combine degree-weighted and class-aware signals
    scores = 0.6 * weighted_rel + 0.4 * class_rel
    return scores


def evaluate_metrics(model, features, edge_index, labels, mask):
    model.eval()
    with torch.no_grad():
        _, _, _, out = model(features, edge_index)
        probs = torch.softmax(out, dim=1).cpu().numpy()
        preds = probs.argmax(axis=1)
        y_true = labels.cpu().numpy()

    sel = mask.cpu().numpy()
    if sel.sum() == 0:
        return {'accuracy': 0.0, 'precision': 0.0, 'recall': 0.0, 'f1': 0.0, 'roc_auc': 0.0}

    y_true_sel = y_true[sel]
    preds_sel = preds[sel]
    probs_sel = probs[sel]

    acc = accuracy_score(y_true_sel, preds_sel)
    prec = precision_score(y_true_sel, preds_sel, average='macro', zero_division=0)
    rec = recall_score(y_true_sel, preds_sel, average='macro', zero_division=0)
    f1 = f1_score(y_true_sel, preds_sel, average='macro', zero_division=0)

    classes = np.unique(y_true)
    try:
        y_bin = label_binarize(y_true_sel, classes=classes)
        roc = roc_auc_score(y_bin, probs_sel, average='macro', multi_class='ovr')
    except Exception:
        roc = 0.0

    return {'accuracy': acc, 'precision': prec, 'recall': rec, 'f1': f1, 'roc_auc': roc}
