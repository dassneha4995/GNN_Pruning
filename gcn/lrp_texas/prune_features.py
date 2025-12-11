import os
import argparse
import json
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from torch_geometric.datasets import WebKB
from torch_geometric.nn import GCNConv
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score


class GCN(torch.nn.Module):
    def __init__(self, in_feats, hidden, out_feats, dropout=0.5):
        super().__init__()
        self.conv1 = GCNConv(in_feats, hidden)
        self.conv2 = GCNConv(hidden, out_feats)
        self.dropout = dropout

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv2(x, edge_index)
        return x


def evaluate_logits(logits, labels, mask):
    preds = logits.argmax(dim=1).cpu().numpy()
    labels = labels.cpu().numpy()
    # Normalize mask to 1D boolean per-node mask. Some dataset variants provide
    # masks as 2D (node x class). Reduce to per-node mask.
    if hasattr(mask, 'dim') and mask.dim() > 1:
        mask = mask.any(dim=1)
    # If mask is a tensor, convert to numpy; if already numpy, handle dims
    if hasattr(mask, 'cpu'):
        mask = mask.cpu().numpy()
    elif isinstance(mask, np.ndarray) and mask.ndim > 1:
        mask = mask.any(axis=1)

    mask = mask.astype(bool)
    preds_masked = preds[mask]
    labels_masked = labels[mask]
    metrics = {}
    metrics['accuracy'] = float(accuracy_score(labels_masked, preds_masked))
    metrics['f1_macro'] = float(f1_score(labels_masked, preds_masked, average='macro'))
    metrics['precision_macro'] = float(precision_score(labels_masked, preds_masked, average='macro', zero_division=0))
    metrics['recall_macro'] = float(recall_score(labels_masked, preds_masked, average='macro', zero_division=0))
    try:
        probs = F.softmax(logits, dim=1).cpu().numpy()
        if probs.shape[1] == 2:
            metrics['roc_auc'] = float(roc_auc_score(labels_masked, probs[mask, 1]))
        else:
            metrics['roc_auc'] = float(roc_auc_score(labels_masked, probs[mask, :], multi_class='ovr'))
    except Exception:
        metrics['roc_auc'] = None
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', default='data')
    parser.add_argument('--ckpt', default='outputs/gcn_texas_ckpt.pt')
    parser.add_argument('--relevance', default='outputs/relevance_scores.npy')
    parser.add_argument('--out_dir', default='outputs/prune')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--ratios', nargs='+', type=float, default=[0.0, 0.1, 0.2, 0.5, 0.8])
    parser.add_argument('--method', choices=['relevance', 'random'], default='relevance')
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device(args.device)

    dataset = WebKB(root=args.root, name='Texas')
    data = dataset[0]
    data = data.to(device)

    # Load checkpoint
    ckpt = torch.load(args.ckpt, map_location=args.device)
    model_args = ckpt.get('args', {})
    model = GCN(dataset.num_node_features, model_args.get('hidden', 64), dataset.num_classes).to(device)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()

    # Load relevance or compute fallback
    if args.method == 'relevance' and os.path.exists(args.relevance):
        relevance = np.load(args.relevance)
    else:
        # compute simple relevance: mean absolute weights from first conv as fallback
        with torch.no_grad():
            W1 = model.conv1.lin.weight.detach().cpu().numpy()
        relevance = np.abs(W1).mean(axis=0)[None, :]
        relevance = np.repeat(relevance, data.num_nodes, axis=0)

    # Aggregate relevance across nodes to rank features
    feature_scores = np.abs(relevance).mean(axis=0)
    feature_indices_sorted = np.argsort(feature_scores)  # ascending: least relevant first

    results = []
    accuracies = []

    for ratio in args.ratios:
        k = int(np.floor(data.num_node_features * ratio))
        if k == 0:
            mask = np.ones(data.num_node_features, dtype=float)
        else:
            if args.method == 'random':
                drop_idx = np.random.choice(data.num_node_features, size=k, replace=False)
            else:
                drop_idx = feature_indices_sorted[:k]
            mask = np.ones(data.num_node_features, dtype=float)
            mask[drop_idx] = 0.0

        # Apply mask to input features
        x_pruned = data.x.cpu().numpy() * mask[None, :]
        # Save modified input
        mod_input_path = os.path.join(args.out_dir, f'modified_input_ratio_{ratio:.3f}.npy')
        np.save(mod_input_path, x_pruned)

        # Evaluate model with pruned input
        x_tensor = torch.from_numpy(x_pruned).to(device).type_as(data.x)
        with torch.no_grad():
            logits = model(x_tensor, data.edge_index)
        metrics = evaluate_logits(logits, data.y, data.test_mask)
        metrics['ratio'] = ratio
        results.append(metrics)
        accuracies.append(metrics['accuracy'])

        # Compute relevance for pruned input (optional): reuse previous LRP-like approach
        try:
            # small inline LRP same as train script but local
            with torch.no_grad():
                z1 = model.conv1(x_tensor, data.edge_index)
                h1 = F.relu(z1)
                z2 = model.conv2(h1, data.edge_index)
                out = F.relu(z2)
                R_out = out.detach().clone()
                eps = 1e-6
                delta2 = (z2 > 0).float()
                z2_activated = z2 * delta2
                Z2 = z2_activated + eps * torch.ones_like(z2)
                W2 = model.conv2.lin.weight.detach().to(device)
                C2 = h1.unsqueeze(1) * W2.unsqueeze(0)
                R_hidden_raw = ((C2 / Z2.unsqueeze(-1)) * R_out.unsqueeze(-1) * delta2.unsqueeze(-1)).sum(dim=1)
                scale_factor2 = R_out.sum() / (R_hidden_raw.sum() + eps)
                R_hidden = R_hidden_raw * scale_factor2
                delta1 = (z1 > 0).float()
                z1_activated = z1 * delta1
                Z1 = z1_activated + eps * torch.ones_like(z1)
                W1 = model.conv1.lin.weight.detach().to(device)
                C1 = x_tensor.unsqueeze(1) * W1.unsqueeze(0)
                R_input_raw = ((C1 / Z1.unsqueeze(-1)) * R_hidden.unsqueeze(-1) * delta1.unsqueeze(-1)).sum(dim=1)
                scale_factor1 = R_hidden.sum() / (R_input_raw.sum() + eps)
                R_input = R_input_raw * scale_factor1
                node_sums = R_input.sum(dim=1, keepdim=True)
                total_relevance = R_input.sum()
                R_input = R_input / (node_sums + eps)
                R_input = R_input * (total_relevance / (R_input.sum() + eps))
                rel_path = os.path.join(args.out_dir, f'relevance_ratio_{ratio:.3f}.npy')
                np.save(rel_path, R_input.detach().cpu().numpy())
        except Exception:
            pass

    # Save results to JSON and CSV-like structure
    json_path = os.path.join(args.out_dir, 'prune_results.json')
    with open(json_path, 'w') as f:
        json.dump(results, f, indent=2)

    # Plot
    plt.figure()
    plt.plot(args.ratios, accuracies, marker='o')
    plt.xlabel('Prune ratio')
    plt.ylabel('Test accuracy')
    plt.title('Accuracy vs Prune Ratio')
    plt.grid(True)
    plot_path = os.path.join(args.out_dir, 'accuracy_vs_prune.png')
    plt.savefig(plot_path)
    print(f"Saved pruning results to {args.out_dir}")


if __name__ == '__main__':
    main()
