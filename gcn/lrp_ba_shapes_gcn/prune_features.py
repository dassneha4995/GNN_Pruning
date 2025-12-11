import os
import json
import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.datasets import BAShapes
from torch_geometric.nn import GCNConv
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score
import matplotlib.pyplot as plt


class GCN(torch.nn.Module):
    def __init__(self, in_feats, hidden, out_feats):
        super().__init__()
        self.conv1 = GCNConv(in_feats, hidden)
        self.conv2 = GCNConv(hidden, out_feats)

    def forward(self, x, edge_index):
        z1 = self.conv1(x, edge_index)
        h1 = F.relu(z1)
        z2 = self.conv2(h1, edge_index)
        out = z2
        return z1, h1, z2, out


def compute_metrics(y_true, logits):
    probs = torch.softmax(torch.tensor(logits), dim=1).numpy()
    y_pred = probs.argmax(axis=1)
    acc = accuracy_score(y_true, y_pred)
    prec, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='macro', zero_division=0)
    try:
        y_true_onehot = np.eye(probs.shape[1])[y_true]
        roc = roc_auc_score(y_true_onehot, probs, average='macro', multi_class='ovr')
    except Exception:
        roc = float('nan')
    return dict(accuracy=float(acc), precision=float(prec), recall=float(recall), f1=float(f1), roc=float(roc))


def lrp_relevance(model, data, eps=1e-6):
    model.eval()
    device = next(model.parameters()).device
    x = data.x.to(device)
    edge_index = data.edge_index.to(device)

    with torch.no_grad():
        z1, h1, z2, out = model(x, edge_index)

    W1 = model.conv1.lin.weight.detach().to(device)
    W2 = model.conv2.lin.weight.detach().to(device)

    R_out = out.clone().detach()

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


def prune_and_evaluate(out_dir='outputs', results_dir='prune_results', ratios=None, mode='least'):
    os.makedirs(results_dir, exist_ok=True)
    # Default to 10%..80% pruning ratios (as requested)
    if ratios is None:
        ratios = [i / 10.0 for i in range(1, 9)]  # 0.1,0.2,...,0.8

    ckpt_path = os.path.join(out_dir, 'gcn_ba_shapes_ckpt.pth')
    assert os.path.exists(ckpt_path), 'Checkpoint not found. Run training first.'

    ckpt = torch.load(ckpt_path, map_location='cpu')
    dataset = BAShapes()
    data = dataset[0]

    model = GCN(dataset.num_node_features, 64, dataset.num_classes)
    model.load_state_dict(ckpt['model_state'])

    original_x = np.load(os.path.join(out_dir, 'original_input.npy'))
    relevance = np.load(os.path.join(out_dir, 'relevance_scores.npy'))

    # mean relevance per feature
    feat_scores = relevance.mean(axis=0)
    num_feats = original_x.shape[1]
    sorted_idx = np.argsort(feat_scores)
    if mode == 'most':
        sorted_idx = sorted_idx[::-1]

    metrics_by_ratio = []

    device = torch.device('cpu')
    data = data.to(device)
    num_nodes = data.num_nodes

    # Build test split same as in training: simply reuse random split deterministically
    torch.manual_seed(42)
    perm = torch.randperm(num_nodes)
    n_train = int(0.2 * num_nodes)
    n_val = int(0.1 * num_nodes)
    test_idx = perm[n_train + n_val:]
    test_labels = data.y[test_idx].cpu().numpy()

    for r in ratios:
        k = int(r * num_feats)
        drop_idx = sorted_idx[:k]
        mask = np.ones(num_feats, dtype=float)
        mask[drop_idx] = 0.0

        x_mod = original_x.copy() * mask[np.newaxis, :]
        # create a modified data object
        data_mod = data.clone()
        data_mod.x = torch.tensor(x_mod, dtype=torch.float)

        model.eval()
        with torch.no_grad():
            _, _, _, out_all = model(data_mod.x, data_mod.edge_index)
            logits = out_all[test_idx].cpu().numpy()
            metrics = compute_metrics(test_labels, logits)

        # compute relevance for modified input
        R_input_mod = lrp_relevance(model, data_mod)

        # save
        subdir = os.path.join(results_dir, f'prune_{int(r*100)}')
        os.makedirs(subdir, exist_ok=True)
        np.save(os.path.join(subdir, 'modified_input.npy'), x_mod)
        np.save(os.path.join(subdir, 'relevance_scores.npy'), R_input_mod)
        with open(os.path.join(subdir, 'metrics.json'), 'w') as f:
            json.dump(metrics, f, indent=2)

        metrics_by_ratio.append((r, metrics))
        print(f'Ratio {r:.2f} -> Acc {metrics["accuracy"]:.4f} F1 {metrics["f1"]:.4f}')

    # plot accuracy and f1 vs ratio
    ratios_list = [r for r, _ in metrics_by_ratio]
    accs = [m['accuracy'] for _, m in metrics_by_ratio]
    f1s = [m['f1'] for _, m in metrics_by_ratio]

    plt.figure()
    plt.plot(ratios_list, accs, marker='o', label='Accuracy')
    plt.plot(ratios_list, f1s, marker='o', label='F1')
    plt.xlabel('Pruning ratio')
    plt.ylabel('Score')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(results_dir, 'prune_metrics.png'))

    # Save summary
    summary = {str(r): m for r, m in metrics_by_ratio}
    with open(os.path.join(results_dir, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)

    print('Pruning results saved to', results_dir)


if __name__ == '__main__':
    prune_and_evaluate()
