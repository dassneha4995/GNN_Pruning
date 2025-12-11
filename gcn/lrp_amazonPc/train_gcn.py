import os
import json
import torch
import torch.nn.functional as F
from torch_geometric.datasets import Amazon
from torch_geometric.nn import GCNConv
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
import pandas as pd
import argparse


def get_device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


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

    # ROC AUC (multiclass handled with ovR)
    try:
        metrics['roc_auc'] = float(roc_auc_score(y_true, probs, multi_class='ovr'))
    except Exception:
        metrics['roc_auc'] = None

    return metrics


def compute_lrp(model, data, device, eps=1e-6):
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

    # Per-node normalization similar to previous implementation
    node_sums = R_input.sum(dim=1, keepdim=True)
    total_relevance = R_input.sum()
    R_input = R_input / (node_sums + eps)
    R_input = R_input * (total_relevance / (R_input.sum() + eps))

    return R_input.cpu(), {'z1': z1.cpu(), 'h1': h1.cpu(), 'z2': z2.cpu(), 'out': out.cpu()}


def train(args):
    device = get_device()
    dataset_path = os.path.join(os.getcwd(), 'AmazonComputers')
    dataset = Amazon(root=dataset_path, name='Computers')
    data = dataset[0]

    # Ensure train/val/test masks exist. If not, create a random split.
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

    model = GCN(dataset.num_node_features, args.hidden, dataset.num_classes).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    model.train()
    for epoch in range(1, args.epochs + 1):
        optimizer.zero_grad()
        z1, h1, z2, out = model(data.x, data.edge_index)
        loss = F.cross_entropy(out[data.train_mask], data.y[data.train_mask])
        loss.backward()
        optimizer.step()

        if epoch % args.log_every == 0 or epoch == 1:
            model.eval()
            with torch.no_grad():
                _, _, _, logits = model(data.x, data.edge_index)
                train_metrics = compute_metrics(data.y[data.train_mask], logits[data.train_mask])
                val_metrics = compute_metrics(data.y[data.val_mask], logits[data.val_mask])
            print(f"Epoch {epoch} Loss: {loss.item():.4f} Train Acc: {train_metrics['accuracy']:.4f} Val Acc: {val_metrics['accuracy']:.4f}")
            model.train()

    # Save checkpoint
    ckpt = {'model_state_dict': model.state_dict(), 'num_node_features': dataset.num_node_features, 'num_classes': dataset.num_classes}
    os.makedirs('checkpoints', exist_ok=True)
    ckpt_path = os.path.join('checkpoints', 'gcn_amazon_computers_ckpt.pth')
    torch.save(ckpt, ckpt_path)
    print('\nSaved checkpoint to', ckpt_path)

    # Evaluate on test
    model.eval()
    with torch.no_grad():
        _, _, _, logits = model(data.x.to(device), data.edge_index.to(device))

    test_metrics = compute_metrics(data.y[data.test_mask], logits[data.test_mask])
    print('\nTest metrics:', test_metrics)

    os.makedirs('metrics', exist_ok=True)
    metrics_path = os.path.join('metrics', 'original_metrics.json')
    with open(metrics_path, 'w') as f:
        json.dump(test_metrics, f, indent=2)
    print('Saved metrics to', metrics_path)

    # Save logits/preds CSV for inspection
    probs = torch.softmax(logits, dim=1).cpu().numpy()
    preds = probs.argmax(axis=1)
    df = pd.DataFrame(probs)
    df['pred'] = preds
    df['label'] = data.y.cpu().numpy()
    df.to_csv('metrics/predictions_with_probs.csv', index=True)

    # Compute LRP relevance scores on original input and save
    R_input, intermediates = compute_lrp(model, data, device)
    os.makedirs('relevance', exist_ok=True)
    rel_csv = os.path.join('relevance', 'amazon_computers_relevance_scores.csv')
    pd.DataFrame(R_input.numpy()).to_csv(rel_csv, index=True)
    torch.save(R_input, os.path.join('relevance', 'amazon_computers_relevance_scores.pt'))
    print('Saved relevance scores to', rel_csv)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--hidden', type=int, default=64)
    parser.add_argument('--lr', type=float, default=0.01)
    parser.add_argument('--weight_decay', type=float, default=5e-4)
    parser.add_argument('--log_every', type=int, default=20)
    args = parser.parse_args()
    train(args)
