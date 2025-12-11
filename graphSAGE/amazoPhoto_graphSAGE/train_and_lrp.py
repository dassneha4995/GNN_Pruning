import os
import argparse
import torch
import torch.nn.functional as F
from torch_geometric.datasets import Amazon
from torch_geometric.loader import DataLoader
import pandas as pd
import json
import numpy as np

from lrp_utils import build_graphsage, compute_lrp_sage, compute_metrics
from lrp_utils import ensure_masks


def train(model, data, device, epochs=100, lr=0.01, weight_decay=5e-4):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    model.train()
    x, edge_index = data.x, data.edge_index
    for epoch in range(epochs):
        optimizer.zero_grad()
        z1, h1, z2, out = model(x, edge_index)
        loss = F.cross_entropy(out[data.train_mask], data.y[data.train_mask])
        loss.backward()
        optimizer.step()
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{epochs} Loss: {loss.item():.4f}")


def evaluate(model, data, device):
    model.eval()
    data = data.to(device)
    with torch.no_grad():
        z1, h1, z2, out = model(data.x, data.edge_index)
        logits = out.cpu().numpy()
        probs = torch.softmax(out, dim=1).cpu().numpy()
        y_true = data.y.cpu().numpy()

    metrics_train = compute_metrics(y_true[data.train_mask.cpu().numpy()], probs[data.train_mask.cpu().numpy()])
    metrics_val = compute_metrics(y_true[data.val_mask.cpu().numpy()], probs[data.val_mask.cpu().numpy()])
    metrics_test = compute_metrics(y_true[data.test_mask.cpu().numpy()], probs[data.test_mask.cpu().numpy()])

    return metrics_train, metrics_val, metrics_test, probs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=str, default=os.getcwd(), help='workspace root')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--hidden', type=int, default=64)
    parser.add_argument('--lr', type=float, default=0.01)
    parser.add_argument('--device', type=str, default='cpu')
    parser.add_argument('--out_dir', type=str, default='outputs')
    args = parser.parse_args()

    device = torch.device(args.device)
    dataset_path = os.path.join(args.root, 'Amazon_Photo')
    dataset = Amazon(root=dataset_path, name='Photo')
    data = dataset[0]
    # ensure masks exist (some dataset versions don't provide masks)
    data = ensure_masks(data, train_ratio=0.2, val_ratio=0.1, seed=42)

    model = build_graphsage(dataset.num_node_features, args.hidden, dataset.num_classes)
    model = model.to(device)

    print('Starting training...')
    train(model, data, device, epochs=args.epochs, lr=args.lr)

    print('Evaluating...')
    metrics_train, metrics_val, metrics_test, probs = evaluate(model, data, device)

    os.makedirs(args.out_dir, exist_ok=True)
    ckpt_path = os.path.join(args.out_dir, 'graphsage_amazonphoto.pth')
    torch.save({'model_state_dict': model.state_dict(), 'num_features': dataset.num_node_features}, ckpt_path)

    # Save metrics
    metrics = {'train': metrics_train, 'val': metrics_val, 'test': metrics_test}
    with open(os.path.join(args.out_dir, 'metrics.json'), 'w') as f:
        json.dump(metrics, f, indent=2)

    # Compute and save LRP relevance scores on original input
    R_input = compute_lrp_sage(model, data, device=device)
    df = pd.DataFrame(R_input.numpy())
    df.to_csv(os.path.join(args.out_dir, 'relevance_scores_original.csv'), index=True)

    # Also save predictions and probs
    np.save(os.path.join(args.out_dir, 'probs.npy'), probs)
    np.save(os.path.join(args.out_dir, 'labels.npy'), data.y.cpu().numpy())

    print('Saved checkpoint, metrics, probs, and relevance scores to', args.out_dir)


if __name__ == '__main__':
    main()
