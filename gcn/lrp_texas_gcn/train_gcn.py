import os
import argparse
import json
import numpy as np
import torch
import torch.nn.functional as F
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


def evaluate(model, data, mask, device):
    model.eval()
    with torch.no_grad():
        logits = model(data.x.to(device), data.edge_index.to(device))
        preds = logits.argmax(dim=1).cpu().numpy()
    labels = data.y.cpu().numpy()
    # Ensure mask is a 1D boolean mask over nodes. Some dataset variants provide
    # masks as 2D arrays (node x class). Reduce to a per-node mask.
    if hasattr(mask, 'dim') and mask.dim() > 1:
        mask = mask.any(dim=1)
    mask = mask.cpu().numpy()
    preds_masked = preds[mask]
    labels_masked = labels[mask]
    metrics = {}
    metrics['accuracy'] = float(accuracy_score(labels_masked, preds_masked))
    metrics['f1_macro'] = float(f1_score(labels_masked, preds_masked, average='macro'))
    metrics['precision_macro'] = float(precision_score(labels_masked, preds_masked, average='macro', zero_division=0))
    metrics['recall_macro'] = float(recall_score(labels_masked, preds_masked, average='macro', zero_division=0))
    # ROC AUC: handle binary or multiclass
    try:
        probs = F.softmax(model(data.x.to(device), data.edge_index.to(device)), dim=1).cpu().numpy()
        if probs.shape[1] == 2:
            metrics['roc_auc'] = float(roc_auc_score(labels_masked, probs[mask, 1]))
        else:
            metrics['roc_auc'] = float(roc_auc_score(labels_masked, probs[mask, :], multi_class='ovr'))
    except Exception:
        metrics['roc_auc'] = None
    return metrics


def compute_lrp_like(model, data, device, eps=1e-6):
    # A vectorized LRP-style redistribution based on the earlier lrp_impl approach
    model.eval()
    x = data.x.to(device)
    edge_index = data.edge_index.to(device)

    # Forward but capture intermediate tensors
    z1 = model.conv1(x, edge_index)
    h1 = F.relu(z1)
    z2 = model.conv2(h1, edge_index)
    out = F.relu(z2)

    R_out = out.detach().clone()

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
    C1 = x.unsqueeze(1) * W1.unsqueeze(0)

    R_input_raw = ((C1 / Z1.unsqueeze(-1)) * R_hidden.unsqueeze(-1) * delta1.unsqueeze(-1)).sum(dim=1)
    scale_factor1 = R_hidden.sum() / (R_input_raw.sum() + eps)
    R_input = R_input_raw * scale_factor1

    # Normalize per-node and return numpy
    node_sums = R_input.sum(dim=1, keepdim=True)
    total_relevance = R_input.sum()
    R_input = R_input / (node_sums + eps)
    R_input = R_input * (total_relevance / (R_input.sum() + eps))
    return R_input.detach().cpu().numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', default='data', help='dataset root')
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--hidden', type=int, default=64)
    parser.add_argument('--lr', type=float, default=0.01)
    parser.add_argument('--weight_decay', type=float, default=5e-4)
    parser.add_argument('--out_dir', default='outputs')
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()

    device = torch.device(args.device)
    os.makedirs(args.out_dir, exist_ok=True)

    dataset = WebKB(root=args.root, name='Texas')
    data = dataset[0]
    data = data.to(device)

    model = GCN(dataset.num_node_features, args.hidden, dataset.num_classes).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_val = 0.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        opt.zero_grad()
        out = model(data.x, data.edge_index)
        # Normalize train mask to 1D in case it's provided as node x class
        train_mask = data.train_mask
        if hasattr(train_mask, 'dim') and train_mask.dim() > 1:
            train_mask = train_mask.any(dim=1)
        loss = F.cross_entropy(out[train_mask], data.y[train_mask])
        loss.backward()
        opt.step()

        if epoch % 20 == 0 or epoch == args.epochs:
            metrics_val = evaluate(model, data, data.val_mask, device)
            print(f"Epoch {epoch:03d}  Loss: {loss.item():.4f}  Val Acc: {metrics_val['accuracy']:.4f}")

    # Save checkpoint
    ckpt_path = os.path.join(args.out_dir, 'gcn_texas_ckpt.pt')
    torch.save({'model_state_dict': model.state_dict(), 'args': vars(args)}, ckpt_path)
    print(f"Saved checkpoint to {ckpt_path}")

    # Evaluate on test and save metrics
    test_metrics = evaluate(model, data, data.test_mask, device)
    metrics_path = os.path.join(args.out_dir, 'original_metrics.json')
    with open(metrics_path, 'w') as f:
        json.dump(test_metrics, f, indent=2)
    print(f"Saved test metrics to {metrics_path}")

    # Save original input
    orig_x_path = os.path.join(args.out_dir, 'original_input.npy')
    np.save(orig_x_path, data.x.cpu().numpy())
    print(f"Saved original input features to {orig_x_path}")

    # Compute LRP-style relevance
    try:
        relevance = compute_lrp_like(model, data, device)
        rel_path = os.path.join(args.out_dir, 'relevance_scores.npy')
        np.save(rel_path, relevance)
        print(f"Saved relevance scores to {rel_path}")
    except Exception as e:
        print('LRP computation failed:', e)


if __name__ == '__main__':
    main()
