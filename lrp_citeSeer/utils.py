import os
import json
import torch
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score
from sklearn.preprocessing import label_binarize


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def save_json(obj, path):
    ensure_dir(os.path.dirname(path) or '.')
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f, indent=2)


def compute_metrics(pred_logits, labels, mask=None, average='macro'):
    # pred_logits: numpy array [N, C]
    # labels: numpy array [N]
    if mask is None:
        mask = np.ones(labels.shape[0], dtype=bool)
    mask = mask.astype(bool)
    y_true = labels[mask]
    logits = pred_logits[mask]
    y_pred = logits.argmax(axis=1)

    acc = float(accuracy_score(y_true, y_pred))
    prec, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average=average, zero_division=0)

    # ROC AUC (one-vs-rest, macro). Need binarized labels
    classes = np.unique(labels)
    try:
        y_true_b = label_binarize(y_true, classes=classes)
        probs = torch.softmax(torch.from_numpy(logits), dim=1).numpy()
        probs_masked = probs[: y_true.shape[0]]
        # If only one class present in mask, roc_auc_score will fail
        if y_true_b.shape[1] == 1:
            roc = float('nan')
        else:
            roc = float(roc_auc_score(y_true_b, probs_masked, average='macro', multi_class='ovr'))
    except Exception:
        roc = float('nan')

    return {
        'accuracy': acc,
        'precision': float(prec),
        'recall': float(recall),
        'f1': float(f1),
        'roc_auc': roc,
    }


def save_tensor(path, tensor):
    ensure_dir(os.path.dirname(path) or '.')
    torch.save(tensor, path)


def load_tensor(path, map_location=None):
    return torch.load(path, map_location=map_location)
