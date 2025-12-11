import os
import json
import argparse
import torch
import torch.nn.functional as F
from torch_geometric.datasets import Amazon
from torch_geometric.nn import GATConv
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
import numpy as np
import pandas as pd


def ensure_masks(data, num_train_per_class=20, num_val=500, seed=42):
    """
    Ensure `data` has `train_mask`, `val_mask`, and `test_mask` attributes.
    If missing, create Planetoid-like splits: `num_train_per_class` per class
    for training, `num_val` for validation, rest for testing.
    """
    try:
        _ = data.train_mask
        return data
    except Exception:
        pass

    np.random.seed(seed)
    y = data.y.cpu().numpy()
    num_nodes = data.num_nodes
    train_idx = []
    classes = np.unique(y)
    for c in classes:
        idx_c = np.where(y == c)[0]
        if len(idx_c) < num_train_per_class:
            raise ValueError(f"Not enough nodes for class {c} to sample {num_train_per_class} training examples")
        chosen = np.random.choice(idx_c, num_train_per_class, replace=False)
        train_idx.extend(chosen.tolist())

    remaining = np.setdiff1d(np.arange(num_nodes), np.array(train_idx))
    if len(remaining) < num_val:
        val_idx = remaining.tolist()
        test_idx = []
    else:
        val_idx = np.random.choice(remaining, num_val, replace=False).tolist()
        test_idx = np.setdiff1d(remaining, np.array(val_idx)).tolist()

    train_mask = torch.zeros(num_nodes, dtype=torch.bool)
    val_mask = torch.zeros(num_nodes, dtype=torch.bool)
    test_mask = torch.zeros(num_nodes, dtype=torch.bool)

    train_mask[torch.tensor(train_idx, dtype=torch.long)] = True
    val_mask[torch.tensor(val_idx, dtype=torch.long)] = True
    test_mask[torch.tensor(test_idx, dtype=torch.long)] = True

    data.train_mask = train_mask
    data.val_mask = val_mask
    data.test_mask = test_mask
    return data



class GAT(torch.nn.Module):
    def __init__(self, in_feats, hidden, out_feats, heads=8, out_heads=1):
        super().__init__()
        self.conv1 = GATConv(in_feats, hidden, heads=heads, concat=True)
        self.conv2 = GATConv(hidden * heads, out_feats, heads=out_heads, concat=False)
        self.heads = heads
        self.out_heads = out_heads

    def forward(self, x, edge_index, return_attention_weights=False):
        if return_attention_weights:
            z1, (edge_index1, alpha1) = self.conv1(x, edge_index, return_attention_weights=True)
        else:
            z1 = self.conv1(x, edge_index)
            alpha1 = None
        h1 = F.elu(z1)

        if return_attention_weights:
            z2, (edge_index2, alpha2) = self.conv2(h1, edge_index, return_attention_weights=True)
        else:
            z2 = self.conv2(h1, edge_index)
            alpha2 = None
        out = F.elu(z2)

        if return_attention_weights:
            return z1, h1, z2, out, alpha1, alpha2
        return z1, h1, z2, out


def device_choice():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def evaluate(out, labels, mask):
    preds = out.argmax(dim=1).cpu().numpy()
    y_true = labels.cpu().numpy()
    mask = mask.cpu().numpy().astype(bool)
    y_true_m = y_true[mask]
    y_pred_m = preds[mask]
    metrics = {}
    metrics['accuracy'] = float(accuracy_score(y_true_m, y_pred_m))
    metrics['f1_macro'] = float(f1_score(y_true_m, y_pred_m, average='macro', zero_division=0))
    metrics['precision_macro'] = float(precision_score(y_true_m, y_pred_m, average='macro', zero_division=0))
    metrics['recall_macro'] = float(recall_score(y_true_m, y_pred_m, average='macro', zero_division=0))
    # try multi-class ROC AUC (one-vs-rest)
    try:
        probs = F.softmax(out, dim=1).cpu().numpy()[mask]
        # One-hot true
        from sklearn.preprocessing import label_binarize
        classes = np.unique(y_true)
        y_bin = label_binarize(y_true_m, classes=classes)
        if y_bin.shape[1] == probs.shape[1]:
            metrics['roc_auc_ovr'] = float(roc_auc_score(y_bin, probs, average='macro', multi_class='ovr'))
        else:
            metrics['roc_auc_ovr'] = None
    except Exception:
        metrics['roc_auc_ovr'] = None
    return metrics


def _get_gat_linear_weight(conv, device):
    if hasattr(conv, 'lin_src'):
        W = conv.lin_src.weight.detach()
    elif hasattr(conv, 'lin_l'):
        W = conv.lin_l.weight.detach()
    elif hasattr(conv, 'lin'):
        W = conv.lin.weight.detach()
    else:
        weights = []
        for name, p in conv.named_parameters():
            if 'weight' in name and p.dim() == 2 and 'att' not in name:
                weights.append(p.detach())
        if len(weights) == 0:
            raise RuntimeError('Cannot find linear weights for GATConv')
        W = weights[0]
    return W.to(device)


def compute_lrp(model, data, device, eps=1e-6):
    model.eval()
    with torch.no_grad():
        z1, h1, z2, out, alpha1, alpha2 = model(data.x, data.edge_index, return_attention_weights=True)

    # Extract weights
    W1 = _get_gat_linear_weight(model.conv1, device)
    W2 = _get_gat_linear_weight(model.conv2, device)

    R_out = out.clone().detach()

    # Layer 2 -> hidden
    delta2 = (z2 > 0).float()
    z2_activated = z2 * delta2
    Z2 = z2_activated + eps * torch.ones_like(z2)
    C2 = h1.unsqueeze(1) * W2.unsqueeze(0)
    R_hidden_raw = ((C2 / Z2.unsqueeze(-1)) * R_out.unsqueeze(-1) * delta2.unsqueeze(-1)).sum(dim=1)
    scale_factor2 = R_out.sum() / (R_hidden_raw.sum() + eps)
    R_hidden = R_hidden_raw * scale_factor2

    # Layer 1 -> input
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

    return {
        'R_input': R_input.cpu(),
        'R_hidden': R_hidden.cpu(),
        'R_out': R_out.cpu(),
        'alpha1': alpha1,
        'alpha2': alpha2
    }


def main(args):
    device = device_choice()
    print('Using device:', device)

    dataset_path = os.path.join(os.getcwd(), args.dataset_dir)
    dataset = Amazon(root=dataset_path, name='Photo')
    data = dataset[0].to(device)
    # Ensure dataset has train/val/test masks; create Planetoid-like split if missing
    data = ensure_masks(data)

    model = GAT(dataset.num_node_features, args.hidden, dataset.num_classes, heads=args.heads, out_heads=1).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_val = 0.0
    history = {'train': [], 'val': [], 'test': []}

    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad()
        z1, h1, z2, out = model(data.x, data.edge_index)
        loss = F.cross_entropy(out[data.train_mask], data.y[data.train_mask])
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            _, _, _, out_eval = model(data.x, data.edge_index)
        train_metrics = evaluate(out_eval, data.y, data.train_mask)
        val_metrics = evaluate(out_eval, data.y, data.val_mask)
        test_metrics = evaluate(out_eval, data.y, data.test_mask)
        history['train'].append(train_metrics)
        history['val'].append(val_metrics)
        history['test'].append(test_metrics)

        if epoch % args.log_interval == 0:
            print(f'Epoch {epoch}: loss={loss.item():.4f} val_acc={val_metrics["accuracy"]:.4f} test_acc={test_metrics["accuracy"]:.4f}')

        if val_metrics['accuracy'] > best_val:
            best_val = val_metrics['accuracy']
            # save best checkpoint
            ckpt = {
                'model_state': model.state_dict(),
                'args': vars(args),
                'num_node_features': dataset.num_node_features,
                'num_classes': dataset.num_classes
            }
            torch.save(ckpt, args.checkpoint_path)

    # Final evaluation using best model (we saved best state during training)
    ckpt = torch.load(args.checkpoint_path, map_location=device)
    model.load_state_dict(ckpt['model_state'])
    model.eval()
    with torch.no_grad():
        _, _, _, out_final = model(data.x, data.edge_index)

    final_metrics = {
        'train': evaluate(out_final, data.y, data.train_mask),
        'val': evaluate(out_final, data.y, data.val_mask),
        'test': evaluate(out_final, data.y, data.test_mask)
    }

    # Save metrics
    os.makedirs(args.output_dir, exist_ok=True)
    metrics_path = os.path.join(args.output_dir, 'metrics.json')
    with open(metrics_path, 'w') as f:
        json.dump(final_metrics, f, indent=2)

    # Compute relevance scores on original input and save
    lrp_res = compute_lrp(model, data, device)
    R_input = lrp_res['R_input'].numpy()
    rpath = os.path.join(args.output_dir, 'relevance_input.npy')
    np.save(rpath, R_input)
    # Also save CSV
    pd.DataFrame(R_input).to_csv(os.path.join(args.output_dir, 'relevance_input.csv'), index=True)

    # Save checkpoint info (already saved best model), save final model copy
    torch.save({'model_state': model.state_dict(), 'args': vars(args)}, os.path.join(args.output_dir, 'final_model.pt'))

    print('Training complete. Metrics saved to', metrics_path)
    print('Relevance scores saved to', rpath)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset-dir', type=str, default='Amazon_Photo')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--hidden', type=int, default=8)
    parser.add_argument('--heads', type=int, default=8)
    parser.add_argument('--lr', type=float, default=0.005)
    parser.add_argument('--weight-decay', type=float, default=5e-4)
    parser.add_argument('--checkpoint-path', type=str, default='gat_best.ckpt')
    parser.add_argument('--output-dir', type=str, default='gat_outputs')
    parser.add_argument('--log-interval', type=int, default=10)
    args = parser.parse_args()
    main(args)
