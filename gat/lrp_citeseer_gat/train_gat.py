import os
import torch
import torch.nn.functional as F
from torch_geometric.datasets import Planetoid
from torch_geometric.nn import GATConv
import pandas as pd
import numpy as np
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
import argparse


class GAT(torch.nn.Module):
    def __init__(self, in_feats, hidden, out_feats, heads1=1, heads2=1):
        super().__init__()
        self.conv1 = GATConv(in_feats, hidden, heads=heads1, concat=True)
        conv1_out_dim = hidden * heads1
        self.conv2 = GATConv(conv1_out_dim, out_feats, heads=heads2, concat=False)

    def forward(self, x, edge_index, return_attn=False):
        try:
            z1, (edge_index1, alpha1) = self.conv1(x, edge_index, return_attention_weights=True)
        except TypeError:
            z1 = self.conv1(x, edge_index)
            edge_index1, alpha1 = None, None
        h1 = F.relu(z1)
        try:
            z2, (edge_index2, alpha2) = self.conv2(h1, edge_index, return_attention_weights=True)
        except TypeError:
            z2 = self.conv2(h1, edge_index)
            edge_index2, alpha2 = None, None
        out = F.relu(z2)
        if return_attn:
            return z1, h1, z2, out, edge_index1, alpha1, edge_index2, alpha2
        return z1, h1, z2, out


def extract_lin_weight(conv):
    W = None
    if hasattr(conv, 'lin'):
        try:
            W = conv.lin.weight.detach()
        except Exception:
            W = None
    if W is None:
        for name, param in conv.named_parameters():
            if 'weight' in name and param.dim() == 2:
                W = param.detach()
                break
    if W is None:
        raise RuntimeError('Could not extract linear weights from GATConv')
    return W


def compute_relevance(model, data, eps=1e-6):
    model.eval()
    with torch.no_grad():
        z1, h1, z2, out, edge_index1, alpha1, edge_index2, alpha2 = model(data.x, data.edge_index, return_attn=True)

    W1 = extract_lin_weight(model.conv1).to(data.x.device)
    W2 = extract_lin_weight(model.conv2).to(data.x.device)

    R_out = out.clone().detach()

    # Helper for attention averaging
    try:
        from torch_scatter import scatter_add
    except Exception:
        scatter_add = None

    def average_attention_per_target(alpha, edge_index, num_nodes):
        if alpha is None or scatter_add is None or edge_index is None:
            return torch.ones((num_nodes,), device=data.x.device)
        if alpha.dim() > 1:
            alpha = alpha.mean(dim=1)
        alpha = alpha.view(-1)
        target = edge_index[1]
        if alpha.numel() != target.numel():
            n = min(alpha.numel(), target.numel())
            alpha = alpha[:n]
            target = target[:n]
        alpha_sum = scatter_add(alpha, target, dim=0, dim_size=num_nodes)
        deg = scatter_add(torch.ones_like(alpha), target, dim=0, dim_size=num_nodes)
        deg = deg + eps
        return alpha_sum / deg

    # Layer 2: out -> hidden
    delta2 = (z2 > 0).float()
    z2_activated = z2 * delta2
    Z2 = z2_activated + eps * torch.ones_like(z2)
    C2 = h1.unsqueeze(1) * W2.unsqueeze(0)
    alpha2_avg = average_attention_per_target(alpha2, edge_index2, data.num_nodes).unsqueeze(1)
    C2 = C2 * alpha2_avg.unsqueeze(-1)
    R_hidden_raw = ((C2 / Z2.unsqueeze(-1)) * R_out.unsqueeze(-1) * delta2.unsqueeze(-1)).sum(dim=1)
    scale_factor2 = R_out.sum() / (R_hidden_raw.sum() + eps)
    R_hidden = R_hidden_raw * scale_factor2

    # Layer 1: hidden -> input
    delta1 = (z1 > 0).float()
    z1_activated = z1 * delta1
    Z1 = z1_activated + eps * torch.ones_like(z1)
    C1 = data.x.unsqueeze(1) * W1.unsqueeze(0)
    alpha1_avg = average_attention_per_target(alpha1, edge_index1, data.num_nodes).unsqueeze(1)
    C1 = C1 * alpha1_avg.unsqueeze(-1)
    R_input_raw = ((C1 / Z1.unsqueeze(-1)) * R_hidden.unsqueeze(-1) * delta1.unsqueeze(-1)).sum(dim=1)
    scale_factor1 = R_hidden.sum() / (R_input_raw.sum() + eps)
    R_input = R_input_raw * scale_factor1

    # Normalize per node
    node_sums = R_input.sum(dim=1, keepdim=True)
    total_relevance = R_input.sum()
    R_input = R_input / (node_sums + eps)
    R_input = R_input * (total_relevance / (R_input.sum() + eps))

    return R_input.cpu().numpy(), {
        'R_out_sum': float(R_out.sum().item()),
        'R_in_sum': float(R_input.sum().item())
    }


def evaluate_logits(logits, labels, mask=None):
    probs = torch.softmax(logits, dim=1).cpu().numpy()
    preds = probs.argmax(axis=1)
    labels = labels.cpu().numpy()
    if mask is not None:
        mask = mask.cpu().numpy()
        idx = mask.nonzero()[0]
        preds = preds[idx]
        labels = labels[idx]
        probs = probs[idx]
    acc = accuracy_score(labels, preds)
    f1 = f1_score(labels, preds, average='macro', zero_division=0)
    prec = precision_score(labels, preds, average='macro', zero_division=0)
    rec = recall_score(labels, preds, average='macro', zero_division=0)
    try:
        roc = roc_auc_score(pd.get_dummies(labels), probs, average='macro', multi_class='ovr')
    except Exception:
        roc = float('nan')
    return {'acc': acc, 'f1': f1, 'prec': prec, 'rec': rec, 'roc_auc': roc}


def train(args):
    device = torch.device('cpu')
    dataset_path = os.path.join(os.getcwd(), 'CiteSeer')
    dataset = Planetoid(root=dataset_path, name='CiteSeer')
    data = dataset[0].to(device)

    model = GAT(dataset.num_node_features, args.hidden, dataset.num_classes, heads1=1, heads2=1).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    best_val = 0.0
    best_state = None

    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad()
        z1, h1, z2, out = model(data.x, data.edge_index)
        # Use logits from z2 (before final ReLU might be applied in forward)
        logits = z2
        loss = F.cross_entropy(logits[data.train_mask], data.y[data.train_mask])
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            z1, h1, z2, out = model(data.x, data.edge_index)
            logits = z2
            val_metrics = evaluate_logits(logits, data.y, data.val_mask)
            test_metrics = evaluate_logits(logits, data.y, data.test_mask)

        if val_metrics['acc'] > best_val:
            best_val = val_metrics['acc']
            best_state = {
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'epoch': epoch
            }

        if epoch % args.log_every == 0 or epoch == args.epochs:
            print(f'Epoch {epoch:03d}  Loss: {loss.item():.4f}  Val Acc: {val_metrics["acc"]:.4f}  Test Acc: {test_metrics["acc"]:.4f}')

    # Save checkpoint
    ckpt_dir = args.out_dir
    os.makedirs(ckpt_dir, exist_ok=True)
    ckpt_path = os.path.join(ckpt_dir, 'gat_citeseer_ckpt.pth')
    torch.save(best_state, ckpt_path)

    # Evaluate final on test set and save metrics
    model.load_state_dict(best_state['model_state_dict'])
    model.eval()
    with torch.no_grad():
        z1, h1, z2, out = model(data.x, data.edge_index)
        logits = z2
    train_m = evaluate_logits(logits, data.y, data.train_mask)
    val_m = evaluate_logits(logits, data.y, data.val_mask)
    test_m = evaluate_logits(logits, data.y, data.test_mask)

    metrics = {'train': train_m, 'val': val_m, 'test': test_m}
    pd.Series({k: v for k, v in test_m.items()}).to_csv(os.path.join(ckpt_dir, 'test_metrics.csv'))
    pd.Series({k: v for k, v in val_m.items()}).to_csv(os.path.join(ckpt_dir, 'val_metrics.csv'))
    pd.Series({k: v for k, v in train_m.items()}).to_csv(os.path.join(ckpt_dir, 'train_metrics.csv'))

    # Compute relevance for original input and save
    R_input, rinfo = compute_relevance(model, data)
    rel_path = os.path.join(ckpt_dir, 'relevance_original.csv')
    pd.DataFrame(R_input).to_csv(rel_path, index=True)

    print('\nSaved checkpoint to', ckpt_path)
    print('Saved relevance matrix to', rel_path)
    print('Test metrics:', test_m)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--lr', type=float, default=0.005)
    parser.add_argument('--hidden', type=int, default=64)
    parser.add_argument('--weight-decay', type=float, default=5e-4)
    parser.add_argument('--out-dir', type=str, default='output')
    parser.add_argument('--log-every', type=int, default=10)
    args = parser.parse_args()
    train(args)
