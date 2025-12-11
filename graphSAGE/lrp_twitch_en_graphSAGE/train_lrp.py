import os
import torch
import torch.nn.functional as F
from torch_geometric.datasets import Twitch
from torch_geometric.data import Data
from torch_geometric.nn import SAGEConv
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
import numpy as np
import pandas as pd
import argparse
from lrp_utils import compute_lrp_for_graphsage


class GraphSAGENet(torch.nn.Module):
    def __init__(self, in_feats, hidden, out_feats):
        super().__init__()
        self.conv1 = SAGEConv(in_feats, hidden)
        self.conv2 = SAGEConv(hidden, out_feats)

    def forward(self, x, edge_index, mask=None):
        if mask is None:
            x_masked = x
        else:
            try:
                mask = mask.to(x.device)
            except:
                pass
            x_masked = x * mask
        z1 = self.conv1(x_masked, edge_index)
        h1 = F.relu(z1)
        z2 = self.conv2(h1, edge_index)
        out = F.relu(z2)
        return z1, h1, z2, out


def evaluate(model, data, mask_idx, device):
    model.eval()
    data = data.to(device)
    with torch.no_grad():
        _, _, _, out = model(data.x, data.edge_index)
        logits = out
        preds = logits.argmax(dim=1).cpu().numpy()
    y = data.y.cpu().numpy()
    mask = mask_idx
    y_true = y[mask]
    y_pred = preds[mask]

    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
    prec = precision_score(y_true, y_pred, average='macro', zero_division=0)
    rec = recall_score(y_true, y_pred, average='macro', zero_division=0)
    try:
        roc = roc_auc_score(y_true, F.one_hot(torch.tensor(logits[mask].cpu().numpy()), num_classes=logits.shape[1]).numpy(), average='macro', multi_class='ovr')
    except Exception:
        roc = float('nan')

    return {'accuracy': acc, 'f1': f1, 'precision': prec, 'recall': rec, 'roc_auc': roc}


def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() and not args.force_cpu else 'cpu')
    dataset_path = os.path.join(os.getcwd(), 'Twitch_EN')

    # Load dataset or fallback
    use_synthetic = False
    if not os.path.exists(os.path.join(dataset_path, 'EN', 'raw')):
        use_synthetic = True
    else:
        try:
            if len(os.listdir(os.path.join(dataset_path, 'EN', 'raw'))) == 0:
                use_synthetic = True
        except Exception:
            use_synthetic = True

    if use_synthetic:
        print('Using synthetic data')
        num_nodes = 500
        num_features = 16
        num_classes = 3
        x = torch.randn(num_nodes, num_features)
        row = torch.arange(0, num_nodes - 1, dtype=torch.long)
        col = torch.arange(1, num_nodes, dtype=torch.long)
        edge_index = torch.stack([torch.cat([row, col]), torch.cat([col, row])], dim=0)
        y = torch.randint(0, num_classes, (num_nodes,), dtype=torch.long)
        data = Data(x=x, edge_index=edge_index, y=y)
    else:
        dataset = Twitch(root=dataset_path, name='EN')
        data = dataset[0]
        num_features = dataset.num_features
        num_classes = dataset.num_classes

    N = data.num_nodes
    labels = data.y.cpu().numpy()

    # create train/val/test splits (stratified)
    idx = np.arange(N)
    train_idx, temp_idx, y_train, y_temp = train_test_split(idx, labels, test_size=0.4, stratify=labels, random_state=42)
    val_idx, test_idx, y_val, y_test = train_test_split(temp_idx, y_temp, test_size=0.5, stratify=y_temp, random_state=42)

    model = GraphSAGENet(data.num_features if not use_synthetic else num_features, args.hidden, data.y.max().item() + 1 if not use_synthetic else num_classes)
    model = model.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_val = -1
    best_state = None

    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad()
        z1, h1, z2, out = model(data.x.to(device), data.edge_index.to(device))
        # using cross-entropy on per-node logits
        loss = F.cross_entropy(out[train_idx], data.y[train_idx].to(device))
        loss.backward()
        optimizer.step()

        if epoch % args.eval_every == 0:
            val_metrics = evaluate(model, data, val_idx, device)
            print(f"Epoch {epoch} loss={loss.item():.4f} val_acc={val_metrics['accuracy']:.4f} f1={val_metrics['f1']:.4f}")
            if val_metrics['accuracy'] > best_val:
                best_val = val_metrics['accuracy']
                best_state = model.state_dict()

    # Save checkpoint
    ckpt = {
        'model_state_dict': best_state if best_state is not None else model.state_dict(),
        'num_features': data.num_features if not use_synthetic else num_features,
        'num_classes': data.y.max().item() + 1 if not use_synthetic else num_classes,
        'args': vars(args)
    }
    os.makedirs(args.out_dir, exist_ok=True)
    ckpt_path = os.path.join(args.out_dir, 'graphsage_ckpt.pth')
    torch.save(ckpt, ckpt_path)
    print('Saved checkpoint to', ckpt_path)

    # Evaluate on test set and save original metrics
    model.load_state_dict(ckpt['model_state_dict'])
    test_metrics = evaluate(model, data, test_idx, device)
    metrics_path = os.path.join(args.out_dir, 'original_metrics.json')
    pd.Series(test_metrics).to_json(metrics_path)
    print('Saved original metrics to', metrics_path)

    # Compute relevance scores on original input
    r_csv = os.path.join(args.out_dir, 'original_relevance.csv')
    R_input, R_out = compute_lrp_for_graphsage(model, data, device=device, save_csv_path=r_csv)
    print('Saved original relevance to', r_csv)

    # Save a small summary CSV for quick reference
    summary = {
        'checkpoint': ckpt_path,
        'metrics': metrics_path,
        'relevance_csv': r_csv
    }
    pd.Series(summary).to_json(os.path.join(args.out_dir, 'run_summary.json'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--lr', type=float, default=0.01)
    parser.add_argument('--weight-decay', type=float, default=5e-4)
    parser.add_argument('--hidden', type=int, default=64)
    parser.add_argument('--eval-every', type=int, default=5)
    parser.add_argument('--out-dir', type=str, default='outputs')
    parser.add_argument('--force-cpu', action='store_true')
    args = parser.parse_args()
    main(args)
