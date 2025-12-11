import os
import torch
import torch.nn.functional as F
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score


def compute_metrics(logits, labels, mask=None):
    """Compute Acc, F1, Precision, Recall, ROC AUC (macro) for masked nodes.

    logits: torch.Tensor [N, C]
    labels: torch.LongTensor [N]
    mask: boolean/index tensor to select nodes (optional)
    """
    if mask is not None:
        logits = logits[mask]
        labels = labels[mask]

    probs = F.softmax(logits, dim=1).cpu().numpy()
    preds = probs.argmax(axis=1)
    y_true = labels.cpu().numpy()

    metrics = {}
    metrics['accuracy'] = float(accuracy_score(y_true, preds))
    metrics['f1_macro'] = float(f1_score(y_true, preds, average='macro', zero_division=0))
    metrics['precision_macro'] = float(precision_score(y_true, preds, average='macro', zero_division=0))
    metrics['recall_macro'] = float(recall_score(y_true, preds, average='macro', zero_division=0))

    # ROC AUC: handle multiclass with one-vs-rest
    try:
        # If there is only one class present in y_true, roc_auc_score will fail
        y_onehot = np.zeros_like(probs)
        for i, c in enumerate(y_true):
            y_onehot[i, c] = 1
        metrics['roc_auc_macro'] = float(roc_auc_score(y_onehot, probs, average='macro', multi_class='ovr'))
    except Exception:
        metrics['roc_auc_macro'] = float('nan')

    return metrics


def compute_lrp(model, data_x, edge_index, device, out_csv_path=None, eps=1e-9):
    """Compute Layer-wise Relevance Propagation (LRP) for a 2-layer GraphSAGE model.

    Returns relevance matrix R_input [N, F] as numpy array and saves CSV if out_csv_path provided.
    """
    model = model.to(device)
    model.eval()

    x = data_x.to(device)
    edge_index = edge_index.to(device)

    # Run layers manually to access intermediate activations
    with torch.no_grad():
        # conv1
        z1 = model.conv1(x, edge_index)  # [N, hidden]
        h1 = F.relu(z1)
        # conv2
        z2 = model.conv2(h1, edge_index)  # [N, out]

        R_out = F.softmax(z2, dim=1)  # [N, out]

    W1 = model.conv1.lin_l.weight.detach()  # [hidden, in]
    W2 = model.conv2.lin_l.weight.detach()  # [out, hidden]

    # Layer2: output -> hidden
    C2 = h1.unsqueeze(1) * W2.unsqueeze(0)  # [N, out, hidden]
    C2_pos = torch.clamp(C2, min=0.0)
    Z2 = C2_pos.sum(dim=2) + eps  # [N, out]
    R_hidden_raw = ((C2_pos / Z2.unsqueeze(-1)) * R_out.unsqueeze(-1)).sum(dim=1)  # [N, hidden]
    # normalize
    scale2 = R_out.sum() / (R_hidden_raw.sum() + eps)
    R_hidden = R_hidden_raw * scale2

    # Layer1: hidden -> input
    C1 = x.unsqueeze(1) * W1.unsqueeze(0)  # [N, hidden, in]
    C1_pos = torch.clamp(C1, min=0.0)
    Z1 = C1_pos.sum(dim=2) + eps  # [N, hidden]
    R_input_raw = ((C1_pos / Z1.unsqueeze(-1)) * R_hidden.unsqueeze(-1)).sum(dim=1)  # [N, in]
    scale1 = R_hidden.sum() / (R_input_raw.sum() + eps)
    R_input = R_input_raw * scale1

    # Normalize per-node while preserving total relevance
    node_sums = R_input.sum(dim=1, keepdim=True)
    total_relevance = R_input.sum()
    R_input = R_input / (node_sums + eps)
    R_input = R_input * (total_relevance / (R_input.sum() + eps))

    R_np = R_input.cpu().numpy()

    if out_csv_path is not None:
        df = pd.DataFrame(R_np)
        df.to_csv(out_csv_path, index=True)

    return R_np
