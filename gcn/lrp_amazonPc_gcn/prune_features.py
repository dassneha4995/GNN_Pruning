import os
import torch
import torch.nn.functional as F
from torch_geometric.datasets import Amazon
from torch_geometric.nn import GCNConv
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
import pandas as pd
import numpy as np
import argparse
import matplotlib.pyplot as plt


class GCN(torch.nn.Module):
    def __init__(self, in_feats, hidden, out_feats):
        super().__init__()
        self.conv1 = GCNConv(in_feats, hidden)
        self.conv2 = GCNConv(hidden, out_feats)

    def forward(self, x, edge_index, mask=None):
        if mask is None:
            x_masked = x
        else:
            mask = mask.to(x.device)
            x_masked = x * mask

        z1 = self.conv1(x_masked, edge_index)
        h1 = F.relu(z1)
        z2 = self.conv2(h1, edge_index)
        out = z2  # logits
        return z1, h1, z2, out


def compute_metrics(y_true, logits):
    probs = torch.softmax(logits, dim=1).cpu().numpy()
    preds = probs.argmax(axis=1)
    y_true = y_true.cpu().numpy()

    metrics = {}
    metrics['accuracy'] = float(accuracy_score(y_true, preds))
    metrics['f1_macro'] = float(f1_score(y_true, preds, average='macro'))
    metrics['precision_macro'] = float(precision_score(y_true, preds, average='macro', zero_division=0))
    metrics['recall_macro'] = float(recall_score(y_true, preds, average='macro', zero_division=0))
    try:
        metrics['roc_auc'] = float(roc_auc_score(y_true, probs, multi_class='ovr'))
    except Exception:
        metrics['roc_auc'] = None
    return metrics


def load_ckpt(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location=device)
    return ckpt


def compute_lrp_for_model(model, data, device, eps=1e-6):
    model.eval()
    with torch.no_grad():
        z1, h1, z2, out = model(data.x.to(device), data.edge_index.to(device))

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
    C1 = data.x.to(device).unsqueeze(1) * W1.unsqueeze(0)
    R_input_raw = ((C1 / Z1.unsqueeze(-1)) * R_hidden.unsqueeze(-1) * delta1.unsqueeze(-1)).sum(dim=1)
    scale_factor1 = R_hidden.sum() / (R_input_raw.sum() + eps)
    R_input = R_input_raw * scale_factor1

    node_sums = R_input.sum(dim=1, keepdim=True)
    total_relevance = R_input.sum()
    R_input = R_input / (node_sums + eps)
    R_input = R_input * (total_relevance / (R_input.sum() + eps))

    return R_input.cpu(), out.cpu()


def run_pruning(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    dataset_path = os.path.join(os.getcwd(), 'AmazonComputers')
    dataset = Amazon(root=dataset_path, name='Computers')
    data = dataset[0]

    # Ensure train/val/test masks exist. If not, create a deterministic random split.
    if not hasattr(data, 'train_mask') or data.train_mask is None:
        num_nodes = data.num_nodes
        torch.manual_seed(42)
        perm = torch.randperm(num_nodes)
        # default split: 10% train, 10% val, 80% test
        n_train = max(1, int(0.1 * num_nodes))
        n_val = max(1, int(0.1 * num_nodes))
        train_idx = perm[:n_train]
        val_idx = perm[n_train:n_train + n_val]
        test_idx = perm[n_train + n_val:]

        train_mask = torch.zeros(num_nodes, dtype=torch.bool)
        val_mask = torch.zeros(num_nodes, dtype=torch.bool)
        test_mask = torch.zeros(num_nodes, dtype=torch.bool)
        train_mask[train_idx] = True
        val_mask[val_idx] = True
        test_mask[test_idx] = True

        data.train_mask = train_mask
        data.val_mask = val_mask
        data.test_mask = test_mask

    data = data.to(device)

    # Load checkpoint
    ckpt = load_ckpt(args.ckpt, device)
    model = GCN(ckpt.get('num_node_features', dataset.num_node_features), args.hidden, ckpt.get('num_classes', dataset.num_classes)).to(device)
    model.load_state_dict(ckpt['model_state_dict'])

    # Load or compute relevance
    rel_path = os.path.join('relevance', 'amazon_computers_relevance_scores.pt')
    if os.path.exists(rel_path):
        R_input = torch.load(rel_path)
        print('Loaded relevance from', rel_path)
    else:
        print('Relevance file not found, computing LRP with trained model')
        R_input, _ = compute_lrp_for_model(model, data, device)
        os.makedirs('relevance', exist_ok=True)
        torch.save(R_input, rel_path)

    # Aggregate feature importance across nodes
    feature_importance = R_input.abs().mean(dim=0).numpy()  # (num_features,)
    num_features = feature_importance.shape[0]

    os.makedirs('pruning_results', exist_ok=True)
    results = []

    for pct in args.pruning_pcts:
        k = int(np.floor(pct * num_features))
        if k <= 0:
            mask = torch.ones(num_features)
        else:
            # indices of least important features
            drop_idx = np.argsort(feature_importance)[:k]
            mask = torch.ones(num_features)
            mask[drop_idx] = 0.0

        mask = mask.unsqueeze(0)  # to broadcast over nodes: 1 x F

        # Move mask to same device/dtype as data.x before applying
        mask = mask.to(device=data.x.device, dtype=data.x.dtype)

        # Apply mask to data.x (create modified copy)
        x_masked = data.x.clone() * mask

        # Evaluate model with masked input
        model.eval()
        with torch.no_grad():
            _, _, _, logits = model(x_masked.to(device), data.edge_index.to(device))

        test_mask = data.test_mask
        metrics = compute_metrics(data.y[test_mask], logits[test_mask])

        # Compute new relevance scores for masked input
        data_masked = data.clone()
        data_masked.x = x_masked
        R_masked, _ = compute_lrp_for_model(model, data_masked, device)

        # Save outputs
        subdir = os.path.join('pruning_results', f'pct_{int(pct*100)}')
        os.makedirs(subdir, exist_ok=True)
        torch.save(x_masked.cpu(), os.path.join(subdir, 'x_masked.pt'))
        torch.save(R_masked, os.path.join(subdir, 'relevance_masked.pt'))
        with open(os.path.join(subdir, 'metrics.json'), 'w') as f:
            json = pd.Series(metrics).to_json()
            f.write(json)

        results.append({'pct': pct, 'k': k, **metrics})
        print(f'Pruned {int(pct*100)}% -> dropped {k} features; metrics: {metrics}')

    # Save consolidated metrics
    df = pd.DataFrame(results)
    df.to_csv(os.path.join('pruning_results', 'pruning_summary.csv'), index=False)

    # Plot accuracy & f1 vs pruning pct
    plt.figure()
    plt.plot(df['pct'] * 100, df['accuracy'], marker='o', label='accuracy')
    plt.plot(df['pct'] * 100, df['f1_macro'], marker='o', label='f1_macro')
    plt.xlabel('Pruning (%)')
    plt.ylabel('Score')
    plt.title('Model metrics vs feature pruning')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join('pruning_results', 'metrics_vs_pruning.png'))
    print('Saved pruning summary and plots to pruning_results/')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt', type=str, default='checkpoints/gcn_amazon_computers_ckpt.pth')
    parser.add_argument('--hidden', type=int, default=64)
    parser.add_argument('--pruning_pcts', nargs='+', type=float, default=[0.0, 0.1, 0.2, 0.3, 0.5, 0.7])
    args = parser.parse_args()
    # ensure pruning_pcts sorted and in [0,1]
    args.pruning_pcts = sorted([max(0.0, min(1.0, p)) for p in args.pruning_pcts])
    run_pruning(args)
