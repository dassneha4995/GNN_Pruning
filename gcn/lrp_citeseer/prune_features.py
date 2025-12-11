#!/usr/bin/env python3
import os
import json
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from torch_geometric.datasets import Planetoid
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score
from sklearn.preprocessing import label_binarize


ROOT = os.path.join(os.getcwd(), "CiteSeer")
CKPT_DIR = os.path.join(os.getcwd(), "checkpoints")
RESULTS_DIR = os.path.join(os.getcwd(), "results")
PLOTS_DIR = os.path.join(RESULTS_DIR, "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_checkpoint(path):
    ckpt = torch.load(path, map_location=DEVICE)
    return ckpt


def evaluate_logits(logits, labels, mask=None):
    if mask is None:
        mask = torch.ones(labels.size(0), dtype=torch.bool)
    probs = F.softmax(logits, dim=1).cpu().numpy()
    preds = probs.argmax(axis=1)
    y_true = labels.cpu().numpy()
    mask = mask.cpu().numpy()

    acc = accuracy_score(y_true[mask], preds[mask])
    prec, recall, f1, _ = precision_recall_fscore_support(y_true[mask], preds[mask], average='macro', zero_division=0)

    try:
        classes = np.arange(probs.shape[1])
        y_bin = label_binarize(y_true[mask], classes=classes)
        roc = roc_auc_score(y_bin, probs[mask], average='macro', multi_class='ovr')
    except Exception:
        roc = None

    return {
        'accuracy': float(acc),
        'precision_macro': float(prec),
        'recall_macro': float(recall),
        'f1_macro': float(f1),
        'roc_auc_macro': None if roc is None else float(roc),
    }


def compute_lrp_relevance(model, data, eps=1e-6):
    model.eval()
    x = data.x.to(DEVICE)
    edge_index = data.edge_index.to(DEVICE)

    with torch.no_grad():
        z1 = model.conv1(x, edge_index)
        h1 = F.relu(z1)
        z2 = model.conv2(h1, edge_index)
        out = F.relu(z2)

    W1 = model.conv1.lin.weight.detach()
    W2 = model.conv2.lin.weight.detach()
    R_out = out.detach()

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
    C1 = x.unsqueeze(1) * W1.unsqueeze(0)
    R_input_raw = ((C1 / Z1.unsqueeze(-1)) * R_hidden.unsqueeze(-1) * delta1.unsqueeze(-1)).sum(dim=1)
    scale_factor1 = R_hidden.sum() / (R_input_raw.sum() + eps)
    R_input = R_input_raw * scale_factor1

    node_sums = R_input.sum(dim=1, keepdim=True)
    total_relevance = R_input.sum()
    R_input = R_input / (node_sums + eps)
    R_input = R_input * (total_relevance / (R_input.sum() + eps))

    return R_input.cpu().numpy()


def main():
    dataset = Planetoid(root=ROOT, name='CiteSeer')
    data = dataset[0]

    ckpt_path = os.path.join(CKPT_DIR, 'gcn_citeseer_ckpt.pth')
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found at {ckpt_path}. Run train_gcn.py first.")

    ckpt = load_checkpoint(ckpt_path)

    # build a compatible model
    from train_gcn import GCN
    model = GCN(dataset.num_node_features, 64, dataset.num_classes).to(DEVICE)
    model.load_state_dict(ckpt['model_state'])
    model.eval()

    # load original relevance scores if available
    rel_npy = os.path.join(RESULTS_DIR, 'relevance_scores.npy')
    if os.path.exists(rel_npy):
        R = np.load(rel_npy)
    else:
        R = compute_lrp_relevance(model, data)
        np.save(rel_npy, R)

    # aggregate relevance per feature (sum across nodes)
    feature_importance = R.sum(axis=0)
    num_features = feature_importance.shape[0]

    # pruning ratios to try
    ratios = [0.0, 0.1, 0.2, 0.4, 0.6, 0.8]
    records = []

    for r in ratios:
        print(f"Pruning ratio: {r}")
        k = int(np.floor(r * num_features))

        if k == 0:
            mask = np.ones(num_features, dtype=float)
        else:
            # drop least important features (lowest aggregated relevance)
            least_idx = np.argsort(feature_importance)[:k]
            mask = np.ones(num_features, dtype=float)
            mask[least_idx] = 0.0

        mask_t = torch.tensor(mask, dtype=torch.float32)

        # apply mask to input features (same mask for all nodes)
        x_masked = data.x.clone()
        x_masked = x_masked * mask_t.unsqueeze(0)

        # save modified input
        masked_path = os.path.join(RESULTS_DIR, f'masked_input_r{int(r*100)}.npy')
        np.save(masked_path, x_masked.numpy())

        # forward pass
        with torch.no_grad():
            logits = model(x_masked.to(DEVICE), data.edge_index.to(DEVICE))

        m_train = evaluate_logits(logits, data.y, data.train_mask)
        m_val = evaluate_logits(logits, data.y, data.val_mask)
        m_test = evaluate_logits(logits, data.y, data.test_mask)

        # compute relevance on masked input
        R_masked = compute_lrp_relevance(model, data.__class__(**{ 'x': x_masked, 'edge_index': data.edge_index, 'y': data.y, 'train_mask': data.train_mask, 'val_mask': data.val_mask, 'test_mask': data.test_mask })) if False else compute_lrp_relevance(model, type('D', (), {'x': x_masked, 'edge_index': data.edge_index}))

        rel_masked_path = os.path.join(RESULTS_DIR, f'relevance_r{int(r*100)}.npy')
        np.save(rel_masked_path, R_masked)

        record = {
            'ratio': r,
            'k_dropped': k,
            'train': m_train,
            'val': m_val,
            'test': m_test,
            'masked_input': masked_path,
            'relevance': rel_masked_path,
        }
        records.append(record)

        print(f"Saved masked input and relevance for ratio {r}")

    # save metrics and create plots
    metrics_path = os.path.join(RESULTS_DIR, 'prune_metrics.json')
    with open(metrics_path, 'w') as fh:
        json.dump(records, fh, indent=2)

    # plot test accuracy vs ratio
    ratios_list = [r['ratio'] for r in records]
    test_acc = [r['test']['accuracy'] for r in records]
    plt.figure()
    plt.plot(ratios_list, test_acc, marker='o')
    plt.xlabel('Pruning Ratio')
    plt.ylabel('Test Accuracy')
    plt.title('Test Accuracy vs Feature Pruning Ratio')
    plt.grid(True)
    plot_path = os.path.join(PLOTS_DIR, 'test_accuracy_vs_pruning.png')
    plt.savefig(plot_path)
    print(f"Saved plot to {plot_path}")


if __name__ == '__main__':
    main()
