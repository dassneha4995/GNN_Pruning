import os
import argparse
import sys
import torch
import numpy as np
import pandas as pd
import json
import matplotlib.pyplot as plt
from torch_geometric.datasets import Amazon

from lrp_utils import build_graphsage, compute_lrp_sage, compute_metrics
from lrp_utils import ensure_masks


def load_checkpoint(ckpt_path, device='cpu'):
    ckpt = torch.load(ckpt_path, map_location=device)
    return ckpt


def run_pruning(ckpt_path, root, ratios, out_dir='pruning_results', device='cpu'):
    os.makedirs(out_dir, exist_ok=True)
    dataset = Amazon(root=os.path.join(root, 'Amazon_Photo'), name='Photo')
    data = dataset[0]
    data = ensure_masks(data, train_ratio=0.2, val_ratio=0.1, seed=42)

    model = build_graphsage(dataset.num_node_features, 64, dataset.num_classes)
    model = model.to(device)

    ckpt = load_checkpoint(ckpt_path, device=device)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()

    # Compute original relevance and metrics
    R_original = compute_lrp_sage(model, data, device=device).numpy()
    feat_scores = np.mean(np.abs(R_original), axis=0)  # global feature importance
    np.save(os.path.join(out_dir, 'relevance_original.npy'), R_original)

    results = []

    for r in ratios:
        pct = float(r)
        k = int(np.floor(pct * data.num_node_features))
        # find features to drop: lowest importance
        drop_idx = np.argsort(feat_scores)[:k]
        mask = np.ones(data.num_node_features, dtype=np.float32)
        mask[drop_idx] = 0.0

        x_mod = data.x.clone()
        x_mod = x_mod * torch.tensor(mask, dtype=x_mod.dtype)

        # run model
        with torch.no_grad():
            z1, h1, z2, out = model(x_mod.to(device), data.edge_index.to(device))
            probs = torch.softmax(out, dim=1).cpu().numpy()
            y_true = data.y.cpu().numpy()

        metrics_test = compute_metrics(y_true[data.test_mask.cpu().numpy()], probs[data.test_mask.cpu().numpy()])

        # compute relevance on modified input
        data_mod = data.clone()
        data_mod.x = x_mod
        R_mod = compute_lrp_sage(model, data_mod, device=device).numpy()

        # save modified input and relevance
        np.save(os.path.join(out_dir, f'x_mod_ratio_{pct:.3f}.npy'), x_mod.cpu().numpy())
        np.save(os.path.join(out_dir, f'relevance_ratio_{pct:.3f}.npy'), R_mod)

        results.append({'ratio': pct, 'dropped_features': k, 'metrics_test': metrics_test})

        print(f'Pruning ratio {pct:.3f}: dropped {k} features; test acc={metrics_test.get("accuracy"):.4f}')

    # Save results table
    df_rows = []
    for r in results:
        row = {'ratio': r['ratio'], 'dropped_features': r['dropped_features']}
        row.update({f'test_{k}': v for k, v in r['metrics_test'].items()})
        df_rows.append(row)
    df = pd.DataFrame(df_rows)
    df.to_csv(os.path.join(out_dir, 'pruning_metrics.csv'), index=False)

    # plots
    plt.figure(figsize=(8, 5))
    plt.plot(df['ratio'], df['test_accuracy'], marker='o', label='Accuracy')
    plt.plot(df['ratio'], df['test_f1_macro'], marker='o', label='F1-macro')
    plt.xlabel('Pruning ratio')
    plt.ylabel('Metric')
    plt.title('Metrics vs Pruning Ratio')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'metrics_vs_pruning.png'))

    with open(os.path.join(out_dir, 'pruning_results.json'), 'w') as f:
        json.dump(results, f, indent=2)

    print('Pruning run complete. Results saved to', out_dir)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt', type=str, default=os.path.join('outputs', 'graphsage_amazonphoto.pth'),
                        help='path to model checkpoint (default: outputs/graphsage_amazonphoto.pth)')
    parser.add_argument('--root', type=str, default=os.getcwd())
    parser.add_argument('--ratios', type=float, nargs='+', default=[0.0, 0.1, 0.2, 0.5, 0.8])
    parser.add_argument('--out_dir', type=str, default='pruning_results')
    parser.add_argument('--device', type=str, default='cpu')
    args = parser.parse_args()

    if not os.path.exists(args.ckpt):
        print(f"Checkpoint not found at '{args.ckpt}'.\nPlease run `train_and_lrp.py` first or provide --ckpt pointing to a valid checkpoint.")
        sys.exit(1)

    run_pruning(args.ckpt, args.root, args.ratios, out_dir=args.out_dir, device=args.device)


if __name__ == '__main__':
    main()
