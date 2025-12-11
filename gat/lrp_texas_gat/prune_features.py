import os
import time
import json
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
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
        out = z2
        return z1, h1, z2, out


def _get_lin_weight(conv, device):
    lin = getattr(conv, 'lin', None) or getattr(conv, 'lin_src', None)
    if lin is None:
        raise RuntimeError('Unable to find linear layer on GATConv; check torch_geometric version')
    return lin.weight.detach().to(device)


def compute_metrics(model, data, mask):
    model.eval()
    with torch.no_grad():
        _, _, _, logits = model(data.x, data.edge_index)
        probs = F.softmax(logits, dim=1)
        preds = logits.argmax(dim=1).cpu().numpy()

    # Support masks that are either 1D or 2D (per-class). Reduce 2D masks to per-node boolean.
    mask_t = mask
    if isinstance(mask_t, torch.Tensor) and mask_t.dim() > 1:
        mask_t = mask_t.any(dim=1)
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

    try:
        classes = np.unique(data.y.cpu().numpy())
        y_score = probs[mask_idx].cpu().numpy()
        y_true_b = label_binarize(y_true, classes=classes)
        if y_true_b.shape[1] == 1:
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

    R_out = F.relu(out).clone().detach()

    delta2 = (z2 > 0).float()
    Z2 = (z2 * delta2) + eps * torch.ones_like(z2)
    C2 = h1.unsqueeze(1) * W2.unsqueeze(0)
    R_hidden_raw = ((C2 / Z2.unsqueeze(-1)) * R_out.unsqueeze(-1) * delta2.unsqueeze(-1)).sum(dim=1)
    scale_factor2 = R_out.sum() / (R_hidden_raw.sum() + eps)
    R_hidden = R_hidden_raw * scale_factor2

    delta1 = (z1 > 0).float()
    Z1 = (z1 * delta1) + eps * torch.ones_like(z1)
    C1 = data.x.unsqueeze(1) * W1.unsqueeze(0)
    R_input_raw = ((C1 / Z1.unsqueeze(-1)) * R_hidden.unsqueeze(-1) * delta1.unsqueeze(-1)).sum(dim=1)
    scale_factor1 = R_hidden.sum() / (R_input_raw.sum() + eps)
    R_input = R_input_raw * scale_factor1

    node_sums = R_input.sum(dim=1, keepdim=True)
    total_relevance = R_input.sum()
    R_input = R_input / (node_sums + eps)
    if R_input.sum() > 0:
        R_input = R_input * (total_relevance / R_input.sum())

    return R_input.cpu().numpy()


def load_model_ckpt(ckpt_path, device, num_features, num_classes):
    model = GAT(num_features, 64, num_classes, heads1=1, heads2=1).to(device)
    state = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state)
    model.eval()
    return model


def run_pruning(ckpt_path, ratios, out_dir=None):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    dataset = WebKB(root=os.path.join(os.getcwd(), 'Texas'), name='Texas')
    data = dataset[0].to(device)

    model = load_model_ckpt(ckpt_path, device, data.num_node_features, dataset.num_classes)

    # Load original relevance if present, else compute
    try:
        # try to find a relevance file in same folder
        rel_files = [f for f in os.listdir(os.path.dirname(ckpt_path)) if 'relevance_input' in f and f.endswith('.npy')]
        if rel_files:
            rel_path = os.path.join(os.path.dirname(ckpt_path), rel_files[-1])
            R_input = np.load(rel_path)
        else:
            R_input = compute_relevance(model, data, device)
    except Exception:
        R_input = compute_relevance(model, data, device)

    # Compute global feature importance by summing relevance across nodes
    feature_importance = R_input.sum(axis=0)
    feature_order = np.argsort(feature_importance)  # ascending: least important first

    if out_dir is None:
        out_dir = os.path.join(os.path.dirname(ckpt_path), 'prune_outputs')
    os.makedirs(out_dir, exist_ok=True)

    results = []

    for ratio in ratios:
        k = int(np.floor(ratio * data.num_node_features))
        drop_idx = feature_order[:k]

        mask = np.ones(data.num_node_features, dtype=float)
        mask[drop_idx] = 0.0
        mask_t = torch.tensor(mask, dtype=data.x.dtype, device=device)

        data_masked = data.clone()
        data_masked.x = data.x * mask_t

        metrics = compute_metrics(model, data_masked, data_masked.test_mask)

        # compute relevance for masked input
        R_masked = compute_relevance(model, data_masked, device)

        ts = int(time.time())
        # Save modified input, mask, relevance, metrics
        np.save(os.path.join(out_dir, f'masked_input_ratio_{int(ratio*100)}_{ts}.npy'), data_masked.x.cpu().numpy())
        np.save(os.path.join(out_dir, f'mask_ratio_{int(ratio*100)}_{ts}.npy'), mask)
        np.save(os.path.join(out_dir, f'relevance_masked_ratio_{int(ratio*100)}_{ts}.npy'), R_masked)
        with open(os.path.join(out_dir, f'metrics_masked_ratio_{int(ratio*100)}_{ts}.json'), 'w') as f:
            json.dump(metrics, f, indent=2)

        results.append({'ratio': ratio, 'k_dropped': k, 'metrics': metrics})

    # Save aggregated CSV
    df = pd.DataFrame([{'ratio': r['ratio'], 'k_dropped': r['k_dropped'],
                        **r['metrics']} for r in results])
    df.to_csv(os.path.join(out_dir, 'prune_results.csv'), index=False)

    # Plot accuracy and f1 vs ratio
    ratios_list = df['ratio'].tolist()
    accs = df['accuracy'].tolist()
    f1s = df['f1_macro'].tolist()

    plt.figure()
    plt.plot(ratios_list, accs, marker='o', label='Accuracy')
    plt.plot(ratios_list, f1s, marker='x', label='F1 Macro')
    plt.xlabel('Pruned Ratio')
    plt.ylabel('Score')
    plt.legend()
    plt.title('Pruning results')
    plt.grid(True)
    plt.savefig(os.path.join(out_dir, 'prune_plot.png'))
    plt.close()

    print('Pruning experiments saved to', out_dir)


if __name__ == '__main__':
    # Example usage: adjust ratios as desired
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt', required=False, default=None, help='Path to checkpoint .pt file. If omitted, the script will try to find the latest checkpoint in `outputs/`.')
    parser.add_argument('--ratios', nargs='+', type=float, default=[0.0, 0.1, 0.2, 0.3, 0.5],
                        help='Pruning ratios (fraction of features to drop)')
    parser.add_argument('--out', default=None, help='Output directory')
    args = parser.parse_args()

    ckpt = args.ckpt
    if ckpt is None:
        # try to locate latest checkpoint in ./outputs
        outputs_dir = os.path.join(os.getcwd(), 'outputs')
        if os.path.exists(outputs_dir):
            cands = [os.path.join(outputs_dir, f) for f in os.listdir(outputs_dir) if f.startswith('gat_texas_ckpt_') and f.endswith('.pt')]
            if cands:
                # pick most recently modified
                cands.sort(key=lambda p: os.path.getmtime(p), reverse=True)
                ckpt = cands[0]
                print('No --ckpt provided. Using latest checkpoint:', ckpt)
        if ckpt is None:
            parser.error('No checkpoint provided and none found in ./outputs. Please provide --ckpt <path-to-ckpt>.')

    run_pruning(ckpt, args.ratios, out_dir=args.out)
