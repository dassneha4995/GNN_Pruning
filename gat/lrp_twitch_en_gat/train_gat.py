import os
import torch
import torch.nn.functional as F
from torch_geometric.nn import GATConv
from torch_geometric.data import Data
from torch_geometric.datasets import Twitch
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score
import json
import argparse
from lrp_utils import compute_lrp_gat, get_lin_weight


class GAT(torch.nn.Module):
    def __init__(self, in_feats, hidden, out_feats):
        super().__init__()
        self.conv1 = GATConv(in_feats, hidden, heads=1, concat=False)
        self.conv2 = GATConv(hidden, out_feats, heads=1, concat=False)

    def forward(self, x, edge_index):
        z1 = self.conv1(x, edge_index)
        h1 = F.relu(z1)
        z2 = self.conv2(h1, edge_index)
        out = z2  # raw logits
        return z1, h1, z2, out


def load_dataset(root):
    raw_exists = os.path.exists(os.path.join(root, "EN", "raw"))
    if raw_exists:
        dataset = Twitch(root=root, name="EN")
        data = dataset[0]
        return data

    # Synthetic fallback
    print("Warning: Twitch EN raw not found; using synthetic data for training.")
    num_nodes = 100
    num_features = 16
    num_classes = 3
    x = torch.randn(num_nodes, num_features)
    row = torch.arange(0, num_nodes - 1, dtype=torch.long)
    col = torch.arange(1, num_nodes, dtype=torch.long)
    edge_index = torch.stack([torch.cat([row, col]), torch.cat([col, row])], dim=0)
    y = torch.randint(0, num_classes, (num_nodes,), dtype=torch.long)
    data = Data(x=x, edge_index=edge_index, y=y)
    # create train/val/test masks
    perm = torch.randperm(num_nodes)
    ntrain = int(0.6 * num_nodes)
    nval = int(0.2 * num_nodes)
    train_mask = torch.zeros(num_nodes, dtype=torch.bool)
    val_mask = torch.zeros(num_nodes, dtype=torch.bool)
    test_mask = torch.zeros(num_nodes, dtype=torch.bool)
    train_mask[perm[:ntrain]] = True
    val_mask[perm[ntrain:ntrain + nval]] = True
    test_mask[perm[ntrain + nval:]] = True
    data.train_mask = train_mask
    data.val_mask = val_mask
    data.test_mask = test_mask
    return data


def evaluate_logits(logits, y_true, mask):
    preds = logits[mask].argmax(dim=1).cpu().numpy()
    y = y_true[mask].cpu().numpy()
    acc = accuracy_score(y, preds)
    prec, rec, f1, _ = precision_recall_fscore_support(y, preds, average='macro', zero_division=0)

    # ROC AUC macro (one-vs-rest)
    try:
        probs = torch.nn.functional.softmax(logits[mask], dim=1).cpu().numpy()
        y_onehot = np.eye(logits.shape[1])[y]
        roc = roc_auc_score(y_onehot, probs, average='macro', multi_class='ovr')
    except Exception:
        roc = float('nan')

    return dict(accuracy=float(acc), precision=float(prec), recall=float(rec), f1=float(f1), roc_auc=float(roc))


def train(args):
    device = torch.device('cuda' if torch.cuda.is_available() and not args.force_cpu else 'cpu')
    data = load_dataset(args.data_root)
    data = data.to(device)

    model = GAT(data.num_features, args.hidden, int(data.y.max().item()) + 1 if hasattr(data, 'y') else args.num_classes)
    model = model.to(device)

    # If dataset has num_classes attribute use it
    if hasattr(data, 'y'):
        num_classes = int(data.y.max().item()) + 1
    else:
        num_classes = args.num_classes

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.wd)

    train_mask = getattr(data, 'train_mask', None)
    val_mask = getattr(data, 'val_mask', None)
    test_mask = getattr(data, 'test_mask', None)
    if train_mask is None:
        n = data.num_nodes
        perm = torch.randperm(n)
        train_mask = torch.zeros(n, dtype=torch.bool)
        val_mask = torch.zeros(n, dtype=torch.bool)
        test_mask = torch.zeros(n, dtype=torch.bool)
        ntrain = int(0.6 * n)
        nval = int(0.2 * n)
        train_mask[perm[:ntrain]] = True
        val_mask[perm[ntrain:ntrain + nval]] = True
        test_mask[perm[ntrain + nval:]] = True

    best_val = -1e9
    best_state = None
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad()
        _, _, _, logits = model(data.x, data.edge_index)
        loss = F.cross_entropy(logits[train_mask], data.y[train_mask])
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            _, _, _, logits = model(data.x, data.edge_index)
            tr_metrics = evaluate_logits(logits, data.y, train_mask)
            val_metrics = evaluate_logits(logits, data.y, val_mask)

        history.append({'epoch': epoch, 'train': tr_metrics, 'val': val_metrics, 'loss': float(loss.item())})

        if val_metrics['f1'] > best_val:
            best_val = val_metrics['f1']
            best_state = model.state_dict()

        if epoch % args.log_every == 0:
            print(f"Epoch {epoch}: loss={loss.item():.4f} val_f1={val_metrics['f1']:.4f}")

    # Save checkpoint
    ckpt = {'model_state': best_state, 'args': vars(args)}
    os.makedirs(args.out_dir, exist_ok=True)
    ckpt_path = os.path.join(args.out_dir, 'gat_checkpoint.pth')
    torch.save(ckpt, ckpt_path)
    print("Saved checkpoint to", ckpt_path)

    # Evaluate on test set using best_state
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        _, _, _, logits = model(data.x, data.edge_index)
        test_metrics = evaluate_logits(logits, data.y, test_mask)

    # Save metrics and history
    metrics_path = os.path.join(args.out_dir, 'metrics.json')
    out_data = {'test': test_metrics, 'history': history}
    with open(metrics_path, 'w') as f:
        json.dump(out_data, f, indent=2)
    print("Saved metrics to", metrics_path)

    # Compute relevance scores on original input and save
    R_input = compute_lrp_gat(model, data, device=device)
    torch.save({'R_input': R_input.cpu(), 'nodes': data.num_nodes, 'features': data.num_features}, os.path.join(args.out_dir, 'relevance.pt'))
    print("Saved relevance to relevance.pt")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', type=str, default=os.path.join(os.getcwd(), 'Twitch_EN'))
    parser.add_argument('--out-dir', type=str, default='out')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--hidden', type=int, default=64)
    parser.add_argument('--lr', type=float, default=0.005)
    parser.add_argument('--wd', type=float, default=5e-4)
    parser.add_argument('--num-classes', type=int, default=3)
    parser.add_argument('--log-every', type=int, default=5)
    parser.add_argument('--force-cpu', action='store_true')
    args = parser.parse_args()
    train(args)
