import os
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from torch_geometric.datasets import BAShapes
from torch_geometric.nn import GATConv


def extract_linear_weight(conv, device):
    candidates = ['lin', 'lin_l', 'lin_src', 'lin_fc', 'lin_proj', 'lin_dst', 'fc']
    for name in candidates:
        if hasattr(conv, name):
            attr = getattr(conv, name)
            if isinstance(attr, torch.nn.Linear):
                return attr.weight.detach().to(device)
            if isinstance(attr, torch.Tensor):
                return attr.detach().to(device)
    for pname, p in conv.named_parameters(recurse=True):
        if p.dim() == 2:
            return p.detach().to(device)
    raise AttributeError(f"No linear weight found on {conv}")


class GAT(torch.nn.Module):
    def __init__(self, in_feats, hidden, out_feats, heads=1):
        super().__init__()
        self.conv1 = GATConv(in_feats, hidden, heads=heads, concat=False)
        self.conv2 = GATConv(hidden, out_feats, heads=heads, concat=False)

    def forward(self, x, edge_index, mask=None):
        if mask is not None:
            x = x * mask
        z1 = self.conv1(x, edge_index)
        h1 = F.relu(z1)
        z2 = self.conv2(h1, edge_index)
        out = z2
        return z1, h1, z2, out


def compute_metrics(logits, labels, mask):
    probs = torch.softmax(logits, dim=1).cpu().numpy()
    y_true = labels[mask].cpu().numpy()
    y_pred = probs.argmax(axis=1)[mask.cpu().numpy()]
    try:
        roc = roc_auc_score(pd.get_dummies(y_true), probs[mask.cpu().numpy()], average='macro', multi_class='ovr')
    except Exception:
        roc = float('nan')
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
    prec = precision_score(y_true, y_pred, average='macro', zero_division=0)
    rec = recall_score(y_true, y_pred, average='macro', zero_division=0)
    return {'acc': acc, 'f1': f1, 'precision': prec, 'recall': rec, 'roc_auc': roc}


def lrp_from_model(model, data, device, eps=1e-6):
    model.eval()
    with torch.no_grad():
        z1, h1, z2, out = model(data.x.to(device), data.edge_index.to(device))
    R_out = F.relu(out).detach()
    W1 = extract_linear_weight(model.conv1, device)
    W2 = extract_linear_weight(model.conv2, device)
    in_dim = data.x.shape[1]
    hidden_dim = z1.shape[1]
    out_dim = z2.shape[1]

    def ensure_shape(W, o, i):
        if W.shape[0] == o and W.shape[1] == i:
            return W
        if W.shape[0] == i and W.shape[1] == o:
            return W.t()
        return W

    W1 = ensure_shape(W1, hidden_dim, in_dim)
    W2 = ensure_shape(W2, out_dim, hidden_dim)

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
    C1 = data.x.unsqueeze(1).to(device) * W1.unsqueeze(0)
    R_input_raw = ((C1 / Z1.unsqueeze(-1)) * R_hidden.unsqueeze(-1) * delta1.unsqueeze(-1)).sum(dim=1)
    scale_factor1 = R_hidden.sum() / (R_input_raw.sum() + eps)
    R_input = R_input_raw * scale_factor1
    node_sums = R_input.sum(dim=1, keepdim=True)
    total_relevance = R_input.sum()
    R_input = R_input / (node_sums + eps)
    R_input = R_input * (total_relevance / R_input.sum())
    return R_input.cpu().numpy()


def main():
    device = torch.device('cpu')
    dataset = BAShapes()
    data = dataset[0]
    ckpt = torch.load('gat_final.ckpt')
    model = GAT(dataset.num_node_features, 64, dataset.num_classes, heads=1).to(device)
    model.load_state_dict(ckpt['model_state'])

    # Recompute or load relevance
    if os.path.exists('ba_shapes_relevance_scores.csv'):
        R_input = pd.read_csv('ba_shapes_relevance_scores.csv', index_col=0).values
    else:
        R_input = lrp_from_model(model, data, device)
        pd.DataFrame(R_input).to_csv('ba_shapes_relevance_scores.csv', index=True)

    # compute feature importance by summing relevance across nodes
    feat_importance = R_input.sum(axis=0)
    num_features = data.num_node_features

    # pruning ratios to test
    pruning_pcts = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]

    results = []
    masks_saved = {}

    y = data.y
    edge_index = data.edge_index
    test_mask = getattr(data, 'test_mask', None)
    if test_mask is None:
        n = data.num_nodes
        idx = np.random.permutation(n)
        t = int(0.6 * n)
        v = int(0.8 * n)
        train_mask = torch.zeros(n, dtype=torch.bool)
        val_mask = torch.zeros(n, dtype=torch.bool)
        test_mask = torch.zeros(n, dtype=torch.bool)
        train_mask[idx[:t]] = True
        val_mask[idx[t:v]] = True
        test_mask[idx[v:]] = True

    for pct in pruning_pcts:
        k = int(np.floor(num_features * pct))
        # indices to drop: least important
        drop_idx = np.argsort(feat_importance)[:k]
        mask = np.ones(num_features, dtype=float)
        mask[drop_idx] = 0.0
        masks_saved[pct] = mask

        mask_tensor = torch.tensor(mask, dtype=torch.float).unsqueeze(0)
        mask_per_node = mask_tensor.repeat(data.num_nodes, 1)

        model.eval()
        with torch.no_grad():
            _, _, _, logits = model(data.x * mask_per_node, edge_index)

        metrics = compute_metrics(logits, y, test_mask)
        metrics['prune_pct'] = pct
        metrics['dropped_features'] = k
        results.append(metrics)

        # save modified input and relevance (after pruning we can compute new relevance if desired)
        modified_x = (data.x * mask_per_node).cpu().numpy()
        np.save(f'modified_input_prune_{int(pct*100)}.npy', modified_x)

        # compute and save relevance after pruning
        R_after = lrp_from_model(model, data.__class__.from_dict(data.to_dict()), device) if False else None
        # computing LRP on modified input would require replacing data.x; skip heavy recompute by default
        if R_after is not None:
            pd.DataFrame(R_after).to_csv(f'relevance_after_prune_{int(pct*100)}.csv', index=True)

    # save results and masks
    results_df = pd.DataFrame(results)
    results_df.to_csv('pruning_results.csv', index=False)
    pd.DataFrame(masks_saved).to_csv('pruning_masks.csv')

    # plot accuracy vs prune pct
    try:
        plt.figure()
        plt.plot(results_df['prune_pct'], results_df['acc'], marker='o')
        plt.xlabel('Prune percent')
        plt.ylabel('Accuracy')
        plt.savefig('prune_accuracy.png')
        plt.close()
    except Exception:
        pass

    print('Pruning experiments complete. Results saved to pruning_results.csv and plots.')


if __name__ == '__main__':
    main()
