import os
import json
import torch
import torch.nn.functional as F
from torch_geometric.datasets import BAShapes
from torch_geometric.nn import GCNConv
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score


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
    # ROC AUC (multiclass)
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
    C1 = x.unsqueeze(1) * W1.unsqueeze(0)
    R_input_raw = ((C1 / Z1.unsqueeze(-1)) * R_hidden.unsqueeze(-1) * delta1.unsqueeze(-1)).sum(dim=1)
    scale_factor1 = R_hidden.sum() / (R_input_raw.sum() + eps)
    R_input = R_input_raw * scale_factor1

    # Normalize per node while preserving total relevance
    node_sums = R_input.sum(dim=1, keepdim=True)
    total_relevance = R_input.sum()
    R_input = R_input / (node_sums + eps)
    R_input = R_input * (total_relevance / (R_input.sum() + eps))

    return R_input.cpu().numpy()


def main(out_dir='outputs', epochs=200, lr=0.01, seed=42):
    os.makedirs(out_dir, exist_ok=True)
    torch.manual_seed(seed)

    dataset = BAShapes()
    data = dataset[0]

    device = torch.device('cpu')
    model = GCN(dataset.num_node_features, 64, dataset.num_classes).to(device)

    # Create simple random splits for node classification
    num_nodes = data.num_nodes
    perm = torch.randperm(num_nodes)
    n_train = int(0.2 * num_nodes)
    n_val = int(0.1 * num_nodes)
    train_idx = perm[:n_train]
    val_idx = perm[n_train:n_train + n_val]
    test_idx = perm[n_train + n_val:]

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    best_val = -1.0
    best_state = None

    data = data.to(device)

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        _, _, _, out = model(data.x, data.edge_index)
        loss = F.cross_entropy(out[train_idx], data.y[train_idx])
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            _, _, _, out_all = model(data.x, data.edge_index)
            val_logits = out_all[val_idx].cpu().numpy()
            val_labels = data.y[val_idx].cpu().numpy()
            metrics = compute_metrics(val_labels, val_logits)
            if metrics['accuracy'] > best_val:
                best_val = metrics['accuracy']
                best_state = model.state_dict()

        if epoch % 50 == 0:
            print(f"Epoch {epoch:03d} Loss: {loss.item():.4f} Val Acc: {metrics['accuracy']:.4f}")

    # Save checkpoint
    ckpt_path = os.path.join(out_dir, 'gcn_ba_shapes_ckpt.pth')
    torch.save({'model_state': best_state, 'num_node_features': dataset.num_node_features,
                'num_classes': dataset.num_classes}, ckpt_path)

    # Evaluate on test set using best model
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        _, _, _, out_all = model(data.x, data.edge_index)
        test_logits = out_all[test_idx].cpu().numpy()
        test_labels = data.y[test_idx].cpu().numpy()
        test_metrics = compute_metrics(test_labels, test_logits)

    # Save original inputs and metrics
    np.save(os.path.join(out_dir, 'original_input.npy'), data.x.cpu().numpy())
    with open(os.path.join(out_dir, 'original_metrics.json'), 'w') as f:
        json.dump({'test': test_metrics}, f, indent=2)

    # Compute and save relevance scores
    R_input = lrp_relevance(model, data)
    np.save(os.path.join(out_dir, 'relevance_scores.npy'), R_input)
    # Also save CSV
    import pandas as pd
    df = pd.DataFrame(R_input)
    df.to_csv(os.path.join(out_dir, 'relevance_scores.csv'), index=True)

    print('Saved checkpoint to', ckpt_path)
    print('Saved metrics and relevance scores to', out_dir)


if __name__ == '__main__':
    main()
