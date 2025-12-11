import os
import json
import argparse
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from torch_geometric.datasets import Amazon
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.preprocessing import label_binarize

from lrp_impl import GraphSAGE, compute_lrp


def evaluate_logits(logits, labels, mask):
    preds = logits.argmax(dim=1).cpu().numpy()
    y_true = labels.cpu().numpy()[mask.cpu().numpy()]
    y_pred = preds[mask.cpu().numpy()]

    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average='macro', zero_division=0)
    rec = recall_score(y_true, y_pred, average='macro', zero_division=0)
    f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)

    # ROC AUC
    try:
        probs = F.softmax(logits, dim=1).cpu().numpy()
        n_classes = probs.shape[1]
        y_true_bin = label_binarize(y_true, classes=list(range(n_classes)))
        if y_true_bin.shape[1] == 1:
            roc = roc_auc_score(y_true, probs[mask.cpu().numpy(), 1])
        else:
            roc = roc_auc_score(y_true_bin, probs[mask.cpu().numpy()], average='macro', multi_class='ovr')
    except Exception:
        roc = float('nan')

    return {'acc': float(acc), 'precision': float(prec), 'recall': float(rec), 'f1': float(f1), 'roc_auc': float(roc)}


def run_pruning(args):
    device = torch.device('cpu') if not torch.cuda.is_available() else torch.device('cuda')
    dataset_path = os.path.join(os.getcwd(), 'AmazonComputers')
    dataset = Amazon(root=dataset_path, name='Computers')
    data = dataset[0]

    # Ensure train/val/test masks exist. Some PyG dataset versions don't provide them.
    if not hasattr(data, 'train_mask') or data.train_mask is None:
        torch.manual_seed(42)
        num_nodes = data.num_nodes
        perm = torch.randperm(num_nodes)
        n_train = int(num_nodes * 0.6)
        n_val = int(num_nodes * 0.2)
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
        print(f"Created train/val/test masks: {n_train}/{n_val}/{num_nodes - n_train - n_val} nodes")

    # load checkpoint
    ckpt = torch.load(args.ckpt_path, map_location=device)
    model = GraphSAGE(ckpt['num_features'], ckpt.get('hidden', 64), ckpt['num_classes']).to(device)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()

    # compute or load original relevance
    if args.relevance_csv is not None and os.path.exists(args.relevance_csv):
        R = np.loadtxt(args.relevance_csv, delimiter=',', skiprows=1)
        # first column may be index column; handle if shape mismatch
        if R.shape[1] > ckpt['num_features']:
            R = R[:, -ckpt['num_features']:]
        R_tensor = torch.from_numpy(R)
    else:
        R_tensor, info = compute_lrp(model, data, device=device, save_csv_path=None)

    feature_scores = R_tensor.abs().sum(dim=0).cpu().numpy()  # global importance per feature
    sorted_idx = np.argsort(feature_scores)  # ascending: least important first

    os.makedirs(args.out_dir, exist_ok=True)
    results = []

    for pct in args.pruning_pcts:
        k = int(np.ceil(pct * ckpt['num_features']))
        drop_idx = sorted_idx[:k]
        mask = np.ones(ckpt['num_features'], dtype=float)
        mask[drop_idx] = 0.0
        mask_tensor = torch.from_numpy(mask).float().to(device)

        # apply mask to input features
        x_pruned = data.x.clone()
        x_pruned = x_pruned * mask_tensor.unsqueeze(0)

        # evaluate model on pruned input
        with torch.no_grad():
            _, _, _, out = model(x_pruned.to(device), data.edge_index.to(device))
        metrics = evaluate_logits(out, data.y, data.test_mask)
        print(f"Prune {int(pct*100)}% -> metrics: {metrics}")

        # compute new relevance on pruned input
        data_pruned = data.clone()
        data_pruned.x = x_pruned
        R_pruned, info_pruned = compute_lrp(model, data_pruned, device=device, save_csv_path=None)

        # save modified input, relevance, and metrics
        prefix = f"prune_{int(pct*100)}"
        np.save(os.path.join(args.out_dir, f"{prefix}_x.npy"), x_pruned.cpu().numpy())
        np.savetxt(os.path.join(args.out_dir, f"{prefix}_relevance.csv"), R_pruned.cpu().numpy(), delimiter=',')
        with open(os.path.join(args.out_dir, f"{prefix}_metrics.json"), 'w') as f:
            json.dump(metrics, f, indent=2)

        results.append({'pct': pct, 'k': k, 'metrics': metrics, 'lrp_info': info_pruned})

    # save aggregated results and plot
    results_path = os.path.join(args.out_dir, 'pruning_results.json')
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)

    # Save a compact CSV summary (pruning_pct, accuracy)
    summary_csv = os.path.join(args.out_dir, 'pruning_summary.csv')
    with open(summary_csv, 'w') as f:
        f.write('pruning_pct,accuracy\n')
        for r in results:
            pct_str = f"{int(r['pct']*100)}%"
            acc = r['metrics'].get('acc', float('nan'))
            f.write(f"{pct_str},{acc}\n")

    # plot accuracy vs pct
    pcts = [r['pct'] * 100 for r in results]
    accs = [r['metrics']['acc'] for r in results]
    f1s = [r['metrics']['f1'] for r in results]

    plt.figure()
    plt.plot(pcts, accs, marker='o', label='Accuracy')
    plt.plot(pcts, f1s, marker='x', label='F1')
    plt.xlabel('Pruned features (%)')
    plt.ylabel('Metric')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(args.out_dir, 'pruning_metrics.png'))
    plt.close()

    print('Pruning experiments saved to', args.out_dir)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt-path', type=str, required=False, default=None,
                        help='Path to checkpoint .pth file. If omitted, the script will try to auto-find a checkpoint in `output/` or the current directory.')
    parser.add_argument('--out-dir', type=str, default='prune_output')
    parser.add_argument('--relevance-csv', type=str, default=None)
    parser.add_argument('--pruning-pcts', type=float, nargs='+', default=[0.1, 0.2, 0.5, 0.8])
    args = parser.parse_args()

    # Auto-find checkpoint if not provided
    if args.ckpt_path is None:
        # common candidate locations
        candidates = []
        candidates.append(os.path.join('output', 'graphsage_checkpoint.pth'))
        candidates.append(os.path.join('output', 'graphsage_checkpoint_latest.pth'))
        # any .pth in output/
        import glob
        candidates.extend(glob.glob(os.path.join('output', '*.pth')))
        # any .pth in cwd
        candidates.extend(glob.glob('*.pth'))

        found = None
        for c in candidates:
            if c and os.path.exists(c):
                found = c
                break

        if found is None:
            msg = ("No checkpoint found. Provide one with --ckpt-path or place a checkpoint in `output/`\n"
                   "Common names: output/graphsage_checkpoint.pth\n"
                   "Example: python prune_features.py --ckpt-path output/graphsage_checkpoint.pth")
            parser.error(msg)
        else:
            args.ckpt_path = found
            print(f"Auto-found checkpoint: {args.ckpt_path}")

    run_pruning(args)
