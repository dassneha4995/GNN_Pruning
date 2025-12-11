import os
import argparse
import json
import numpy as np
import torch
import matplotlib.pyplot as plt
from torch_geometric.datasets import Planetoid
from train_graphsage import GraphSAGE
from utils import compute_metrics, compute_lrp


def parse_ratios(s):
    parts = [p.strip() for p in s.split(',') if p.strip()]
    return [float(p) for p in parts]


def run_pruning(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    dataset = Planetoid(root=args.data_root, name='PubMed')
    data = dataset[0].to(device)

    num_features = dataset.num_node_features

    # Load checkpoint
    ckpt = torch.load(args.ckpt_path, map_location=device)
    model = GraphSAGE(num_features, args.hidden, dataset.num_classes).to(device)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()

    # Compute original relevance scores
    orig_rel_path = os.path.join(args.out_dir, 'orig_relevance.csv')
    os.makedirs(args.out_dir, exist_ok=True)
    R_orig = compute_lrp(model, data.x, data.edge_index, device, out_csv_path=orig_rel_path)
    # aggregate importance per feature
    feat_scores = R_orig.mean(axis=0)  # [F]

    ratios = parse_ratios(args.ratios)

    results = []

    for pct in ratios:
        drop = float(pct)
        drop_count = int(num_features * drop)
        if drop_count <= 0:
            mask = torch.ones(num_features, dtype=torch.float32, device=device)
        else:
            # Drop lowest-importance features
            drop_idx = np.argsort(feat_scores)[:drop_count]
            mask = torch.ones(num_features, dtype=torch.float32, device=device)
            mask[drop_idx] = 0.0

        # Apply mask to features (broadcast over nodes)
        X_masked = data.x * mask

        # Save modified input
        in_path = os.path.join(args.out_dir, f'modified_input_drop_{int(drop*100)}pct.pt')
        torch.save(X_masked.cpu(), in_path)

        # Evaluate model
        with torch.no_grad():
            logits = model(X_masked.to(device), data.edge_index)
            test_metrics = compute_metrics(logits, data.y, mask=data.test_mask)

        # Compute relevance on masked input
        rel_path = os.path.join(args.out_dir, f'relevance_drop_{int(drop*100)}pct.csv')
        R_masked = compute_lrp(model, X_masked, data.edge_index, device, out_csv_path=rel_path)

        results.append({
            'drop_pct': drop,
            'drop_count': drop_count,
            **test_metrics
        })

        print(f"Drop {int(drop*100)}%: test_acc={test_metrics['accuracy']:.4f} f1={test_metrics['f1_macro']:.4f}")

    # Save results CSV
    import pandas as pd
    df = pd.DataFrame(results)
    results_path = os.path.join(args.out_dir, 'pruning_results.csv')
    df.to_csv(results_path, index=False)

    # Plot metrics vs drop_pct
    plt.figure()
    plt.plot(df['drop_pct'] * 100, df['accuracy'], marker='o', label='Accuracy')
    plt.plot(df['drop_pct'] * 100, df['f1_macro'], marker='x', label='F1 Macro')
    plt.xlabel('Feature Drop (%)')
    plt.ylabel('Metric')
    plt.title('Pruning Performance')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plot_path = os.path.join(args.out_dir, 'pruning_metrics.png')
    plt.savefig(plot_path)

    # Save feature importance ranking
    ranking_path = os.path.join(args.out_dir, 'feature_importance.npy')
    np.save(ranking_path, feat_scores)

    print(f"Saved pruning results to {results_path} and plot to {plot_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', type=str, default=os.path.join(os.getcwd(), 'PubMed'))
    parser.add_argument('--ckpt-path', type=str, default=os.path.join(os.getcwd(), 'checkpoints', 'graphsage_pubmed_ckpt.pt'))
    parser.add_argument('--out-dir', type=str, default=os.path.join(os.getcwd(), 'pruning_results'))
    parser.add_argument('--ratios', type=str, default=','.join([str(x/10) for x in range(0, 10)]),
                        help='Comma-separated drop ratios between 0 and 1, e.g. 0.0,0.1,0.2')
    parser.add_argument('--hidden', type=int, default=64)
    args = parser.parse_args()

    run_pruning(args)
