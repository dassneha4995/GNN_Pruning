import os
import torch
import numpy as np
import json
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score
from torch_geometric.datasets import Twitch
from torch_geometric.data import Data
from train_gat import GAT, load_dataset, evaluate_logits
from lrp_utils import compute_lrp_gat
import argparse


def load_checkpoint(path, device):
    d = torch.load(path, map_location=device)
    return d


def apply_mask_and_eval(model, data, mask_feat, device):
    x_masked = data.x.clone()
    x_masked = x_masked * mask_feat.unsqueeze(0).to(x_masked.device)
    with torch.no_grad():
        _, _, _, logits = model(x_masked, data.edge_index)
    metrics = evaluate_logits(logits, data.y, data.test_mask if hasattr(data, 'test_mask') else torch.ones(data.num_nodes, dtype=torch.bool))
    return metrics, logits


def prune(args):
    device = torch.device('cuda' if torch.cuda.is_available() and not args.force_cpu else 'cpu')
    data = load_dataset(args.data_root)
    data = data.to(device)

    ckpt = load_checkpoint(args.checkpoint, device)
    model = GAT(data.num_features, args.hidden, int(data.y.max().item()) + 1)
    model.load_state_dict(ckpt['model_state'])
    model = model.to(device)
    model.eval()

    # Load original relevance to rank features if available, otherwise compute
    rel_path = os.path.join(os.path.dirname(args.checkpoint), 'relevance.pt')
    if os.path.exists(rel_path):
        rel = torch.load(rel_path)
        R = rel['R_input'].to(device)
    else:
        R = compute_lrp_gat(model, data, device=device)
        torch.save({'R_input': R.cpu()}, rel_path)

    # Feature importance: sum relevance across nodes for each feature
    feat_imp = R.sum(dim=0).cpu().numpy()
    ranks = np.argsort(feat_imp)  # ascending (least important first)

    results = {}
    os.makedirs(args.out_dir, exist_ok=True)

    for pct in args.prune_percents:
        k = int(np.floor(len(ranks) * pct))
        drop_idx = ranks[:k]
        mask = np.ones(len(ranks), dtype=float)
        mask[drop_idx] = 0.0
        mask_t = torch.tensor(mask, dtype=data.x.dtype, device=device)

        metrics, logits = apply_mask_and_eval(model, data, mask_t, device)

        # compute new relevance on masked input
        R_new = compute_lrp_gat(model, Data(x=data.x * mask_t.unsqueeze(0), edge_index=data.edge_index, y=data.y), device=device)

        results[pct] = {'metrics': metrics, 'dropped': int(k)}

        # Save masked input and relevance
        torch.save({'mask': mask, 'R_input': R_new.cpu()}, os.path.join(args.out_dir, f'mask_{int(pct*100)}.pt'))

        # Save a small plot
        plt.figure()
        plt.bar(np.arange(len(feat_imp)), feat_imp)
        plt.title(f'Feature importance (pct dropped {pct:.2f})')
        plt.xlabel('feature')
        plt.ylabel('importance')
        plt.savefig(os.path.join(args.out_dir, f'feat_imp_{int(pct*100)}.png'))
        plt.close()

    # Save results
    with open(os.path.join(args.out_dir, 'prune_results.json'), 'w') as f:
        json.dump(results, f, indent=2)
    print('Pruning results saved to', args.out_dir)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str, required=False, default=None,
                        help='Path to checkpoint. If omitted, the script will try to locate a checkpoint in common locations (e.g. out/gat_checkpoint.pth).')
    parser.add_argument('--data-root', type=str, default=os.path.join(os.getcwd(), 'Twitch_EN'))
    parser.add_argument('--out-dir', type=str, default='prune_out')
    parser.add_argument('--prune-percents', type=float, nargs='+', default=[0.1, 0.2, 0.5])
    parser.add_argument('--hidden', type=int, default=64)
    parser.add_argument('--force-cpu', action='store_true')
    args = parser.parse_args()

    # Auto-locate checkpoint if not provided
    if args.checkpoint is None:
        import glob
        candidates = []
        # common out location
        candidates.append(os.path.join(os.getcwd(), 'out', 'gat_checkpoint.pth'))
        # any .pth in out/
        candidates.extend(glob.glob(os.path.join(os.getcwd(), 'out', '*.pth')))
        # any .pth in cwd
        candidates.extend(glob.glob(os.path.join(os.getcwd(), '*.pth')))
        # unique
        candidates = [c for i, c in enumerate(candidates) if c and c not in candidates[:i]]
        found = None
        for c in candidates:
            if os.path.exists(c):
                found = c
                break
        if found is None:
            parser.error('No checkpoint provided and none found in common locations. Please provide --checkpoint PATH')
        print(f'Auto-located checkpoint: {found}')
        args.checkpoint = found

    prune(args)
