import os
import argparse
import torch
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from train import GCN, load_dataset, compute_lrp, compute_metrics


def load_checkpoint(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location=device)
    return ckpt


def apply_mask_and_eval(model, data, mask, device):
    model.eval()
    data_masked = data.clone()
    data_masked.x = (data_masked.x.to(device) * mask.to(device))
    with torch.no_grad():
        _, _, _, out = model(data_masked.x.to(device), data_masked.edge_index.to(device))
        preds = out.argmax(dim=1)
    return preds


def run_pruning(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    data, num_features, num_classes = load_dataset(os.getcwd())
    ckpt = load_checkpoint(args.ckpt, device)

    model = GCN(num_features, args.hidden, num_classes).to(device)
    model.load_state_dict(ckpt['model_state_dict'])

    # prepare masks (train/val/test) as in train.py
    if hasattr(data, 'test_mask') and data.test_mask is not None:
        test_mask = data.test_mask
    else:
        # replicate the small split logic: use last 20% as test
        n = data.num_nodes
        test_mask = torch.zeros(n, dtype=torch.bool)
        test_mask[int(0.8 * n):] = True

    # compute original predictions/metrics
    model.eval()
    with torch.no_grad():
        _, _, _, out_orig = model(data.x.to(device), data.edge_index.to(device))
        preds_orig = out_orig.argmax(dim=1)
    metrics_orig = compute_metrics(preds_orig[test_mask], data.y[test_mask])

    results = []
    os.makedirs(args.out_dir, exist_ok=True)
    # compute original relevance
    R_orig = compute_lrp(model, data, device)
    feat_importance = R_orig.abs().sum(axis=0).numpy()  # sum relevance across nodes per feature

    for pct in args.pcts:
        k = int(round(pct * num_features))
        if k <= 0:
            mask_arr = np.ones(num_features, dtype=float)
        else:
            # drop least important k features
            drop_idx = np.argsort(feat_importance)[:k]
            mask_arr = np.ones(num_features, dtype=float)
            mask_arr[drop_idx] = 0.0

        mask = torch.tensor(mask_arr, dtype=torch.float32)
        preds = apply_mask_and_eval(model, data, mask, device)
        metrics = compute_metrics(preds[test_mask], data.y[test_mask])

        # compute relevance on modified input
        data_masked = data.clone()
        data_masked.x = data_masked.x * mask
        R_masked = compute_lrp(model, data_masked, device)

        out_dir_pct = os.path.join(args.out_dir, f"prune_{int(pct*100)}")
        os.makedirs(out_dir_pct, exist_ok=True)
        # save metrics
        with open(os.path.join(out_dir_pct, 'metrics.json'), 'w') as f:
            json.dump(metrics, f, indent=2)
        # save masked input
        np.save(os.path.join(out_dir_pct, 'masked_input.npy'), data_masked.x.cpu().numpy())
        # save relevance
        pd.DataFrame(R_masked.numpy()).to_csv(os.path.join(out_dir_pct, 'relevance_scores.csv'), index=True)

        results.append({'pct': pct, 'k_features_dropped': int(k), **metrics})

    # save consolidated results and plot
    results_df = pd.DataFrame(results)
    results_df.to_csv(os.path.join(args.out_dir, 'prune_results.csv'), index=False)

    plt.figure()
    plt.plot(results_df['pct'] * 100, results_df['accuracy'], marker='o')
    plt.xlabel('Percent Features Dropped')
    plt.ylabel('Accuracy')
    plt.grid(True)
    plt.savefig(os.path.join(args.out_dir, 'accuracy_vs_prune.png'))
    print(f"Saved pruning results to {args.out_dir}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run feature-pruning experiments using a saved GCN checkpoint.')
    parser.add_argument('--ckpt', type=str, default=None, help='Path to checkpoint (.pth). If omitted the script will try `outputs/gcn_ckpt.pth` or any .pth in `outputs/`.')
    parser.add_argument('--out-dir', type=str, default='prune_outputs')
    parser.add_argument('--pcts', type=float, nargs='+', default=[0.0, 0.1, 0.2, 0.3, 0.5])
    parser.add_argument('--hidden', type=int, default=64)
    args = parser.parse_args()

    # Auto-detect checkpoint if not provided
    if args.ckpt is None:
        default_ckpt = os.path.join('outputs', 'gcn_ckpt.pth')
        if os.path.exists(default_ckpt):
            args.ckpt = default_ckpt
        else:
            # look for any .pth in outputs/
            if os.path.isdir('outputs'):
                pths = [os.path.join('outputs', f) for f in os.listdir('outputs') if f.endswith('.pth')]
                if len(pths) > 0:
                    # pick the most recently modified
                    pths.sort(key=lambda p: os.path.getmtime(p), reverse=True)
                    args.ckpt = pths[0]

    # Final existence check
    if args.ckpt is None or not os.path.exists(args.ckpt):
        print('\nERROR: No checkpoint found.')
        print('Provide a checkpoint with `--ckpt PATH` or run `python train.py` to create one.')
        print('Searched default: outputs/gcn_ckpt.pth')
        raise SystemExit(2)

    # normalize pcts
    args.pcts = [float(p) for p in args.pcts]
    run_pruning(args)
