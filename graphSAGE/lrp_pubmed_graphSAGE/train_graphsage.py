import os
import argparse
import json
import torch
import torch.nn.functional as F
from torch_geometric.datasets import Planetoid
from torch_geometric.nn import SAGEConv
from torch_geometric.utils import to_undirected
from utils import compute_metrics, compute_lrp


class GraphSAGE(torch.nn.Module):
    def __init__(self, in_feats, hidden, out_feats):
        super().__init__()
        self.conv1 = SAGEConv(in_feats, hidden)
        self.conv2 = SAGEConv(hidden, out_feats)

    def forward(self, x, edge_index):
        z1 = self.conv1(x, edge_index)
        h1 = F.relu(z1)
        z2 = self.conv2(h1, edge_index)
        return z2


def train(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    dataset = Planetoid(root=args.data_root, name='PubMed')
    data = dataset[0]
    data = data.to(device)

    model = GraphSAGE(dataset.num_node_features, args.hidden, dataset.num_classes).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.wd)

    best_val = 0.0
    best_state = None

    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad()
        out = model(data.x, data.edge_index)
        loss = F.cross_entropy(out[data.train_mask], data.y[data.train_mask])
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            logits = model(data.x, data.edge_index)
            val_metrics = compute_metrics(logits, data.y, mask=data.val_mask)
            val_acc = val_metrics['accuracy']

        if val_acc > best_val:
            best_val = val_acc
            best_state = {
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'epoch': epoch
            }

        if epoch % args.log_every == 0 or epoch == args.epochs:
            train_metrics = compute_metrics(logits, data.y, mask=data.train_mask)
            test_metrics = compute_metrics(logits, data.y, mask=data.test_mask)
            print(f"Epoch {epoch}: loss={loss.item():.4f} val_acc={val_acc:.4f} test_acc={test_metrics['accuracy']:.4f}")

    # Save checkpoint
    os.makedirs(args.out_dir, exist_ok=True)
    ckpt_path = os.path.join(args.out_dir, 'graphsage_pubmed_ckpt.pt')
    torch.save(best_state, ckpt_path)

    # Evaluate best model state
    model.load_state_dict(best_state['model_state_dict'])
    model.eval()
    with torch.no_grad():
        logits = model(data.x, data.edge_index)
        test_metrics = compute_metrics(logits, data.y, mask=data.test_mask)

    # Save metrics
    metrics_path = os.path.join(args.out_dir, 'original_metrics.json')
    with open(metrics_path, 'w') as f:
        json.dump(test_metrics, f, indent=2)

    # Compute and save relevance scores
    rel_path = os.path.join(args.out_dir, 'pubmed_relevance_scores_vectorized.csv')
    compute_lrp(model, data.x, data.edge_index, device, out_csv_path=rel_path)

    print(f"Saved checkpoint to {ckpt_path}")
    print(f"Saved metrics to {metrics_path}")
    print(f"Saved relevance scores to {rel_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', type=str, default=os.path.join(os.getcwd(), 'PubMed'))
    parser.add_argument('--out-dir', type=str, default=os.path.join(os.getcwd(), 'checkpoints'))
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--hidden', type=int, default=64)
    parser.add_argument('--lr', type=float, default=0.01)
    parser.add_argument('--wd', type=float, default=5e-4)
    parser.add_argument('--log-every', type=int, default=10)
    args = parser.parse_args()

    train(args)
