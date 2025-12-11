import os
import argparse
import json
import torch
import torch.nn.functional as F
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from torch_geometric.datasets import Amazon
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.preprocessing import label_binarize
from sklearn.model_selection import train_test_split

from train_gcn import GCN, lrp_relevance


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def compute_metrics(y_true, logits):
    y_pred = logits.argmax(dim=1).cpu().numpy()
    y_true_np = y_true.cpu().numpy()
    acc = accuracy_score(y_true_np, y_pred)
    f1 = f1_score(y_true_np, y_pred, average='macro', zero_division=0)
    prec = precision_score(y_true_np, y_pred, average='macro', zero_division=0)
    rec = recall_score(y_true_np, y_pred, average='macro', zero_division=0)

    num_classes = logits.shape[1]
    try:
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        if num_classes == 2:
            roc = roc_auc_score(y_true_np, probs[:, 1])
        else:
            y_bin = label_binarize(y_true_np, classes=list(range(num_classes)))
            roc = roc_auc_score(y_bin, probs, average='macro', multi_class='ovr')
    except Exception:
        roc = None

    return {
        'accuracy': float(acc),
        'f1_macro': float(f1),
        'precision_macro': float(prec),
        'recall_macro': float(rec),
        'roc_auc': None if roc is None else float(roc)
    }


def prune_experiments(args):
    device = torch.device(args.device if torch.cuda.is_available() or args.device == 'cpu' else 'cpu')
    dataset = Amazon(root=args.root, name=args.dataset)
    data = dataset[0]

    # Ensure train/val/test masks exist; if not, create stratified splits
    def ensure_masks(data, train_frac=0.2, val_frac=0.1, seed=42):
        if hasattr(data, 'test_mask') and getattr(data, 'test_mask') is not None:
            return data

        y = data.y.cpu().numpy()
        n = y.shape[0]
        idx = np.arange(n)

        train_idx, rest_idx = train_test_split(idx, stratify=y, test_size=(1.0 - train_frac), random_state=seed)

        if (1.0 - train_frac) <= 0:
            val_idx = np.array([], dtype=int)
            test_idx = rest_idx
        else:
            val_frac_rel = val_frac / (1.0 - train_frac)
            if val_frac_rel <= 0:
                val_idx = np.array([], dtype=int)
                test_idx = rest_idx
            else:
                val_idx, test_idx = train_test_split(rest_idx, stratify=y[rest_idx], test_size=(1.0 - val_frac_rel), random_state=seed)

        train_mask = torch.zeros(n, dtype=torch.bool)
        val_mask = torch.zeros(n, dtype=torch.bool)
        test_mask = torch.zeros(n, dtype=torch.bool)
        train_mask[train_idx] = True
        val_mask[val_idx] = True
        test_mask[test_idx] = True

        data.train_mask = train_mask
        data.val_mask = val_mask
        data.test_mask = test_mask
        return data

    data = ensure_masks(data, train_frac=0.2, val_frac=0.1)
    data = data.to(device)

    # load checkpoint
    ckpt = torch.load(args.checkpoint_path, map_location=device)
    model = GCN(dataset.num_node_features, args.hidden, dataset.num_classes).to(device)
    model.load_state_dict(ckpt['model_state'])
    model.eval()

    # load original relevance scores
    rel_pt = torch.load(args.relevance_pt)
    # global relevance per feature
    feat_relevance = rel_pt.sum(dim=0).numpy()

    results = []
    masks = {}
    ensure_dir(args.output_dir)

    for pct in args.prune_pcts:
        k = int(np.floor(pct * data.num_node_features))
        if k == 0:
            mask = torch.ones(data.num_node_features)
        else:
            # get indices of lowest relevance
            idxs = np.argsort(feat_relevance)[:k]
            mask = torch.ones(data.num_node_features)
            mask[idxs] = 0.0
        masks[pct] = mask

        # apply mask to input
        masked_x = data.x.clone()
        masked_x = masked_x * mask.to(device)

        # forward
        with torch.no_grad():
            _, _, logits, _ = model(masked_x, data.edge_index)

        # compute metrics on test mask
        m = compute_metrics(data.y[data.test_mask], logits[data.test_mask])
        print(f"Prune {pct:.2f}: dropped {int(pct*100)}% features -> acc {m['accuracy']:.4f}")

        # compute relevance for masked input (call LRP but need to prepare a temporary data copy)
        data_masked = data.clone()
        data_masked.x = masked_x
        R_input, logits_all, probs_all = lrp_relevance(model, data_masked, device)

        # save masked input and relevance
        prune_dir = os.path.join(args.output_dir, f"prune_{int(pct*100)}")
        ensure_dir(prune_dir)
        torch.save(masked_x.cpu(), os.path.join(prune_dir, 'masked_input.pt'))
        pd.DataFrame(R_input.numpy()).to_csv(os.path.join(prune_dir, 'relevance.csv'), index=True)

        # store metrics
        rec = {'prune_pct': float(pct), 'dropped_features': int(k)}
        rec.update(m)
        results.append(rec)

    # save metrics summary
    df = pd.DataFrame(results)
    df.to_csv(os.path.join(args.output_dir, 'prune_metrics_summary.csv'), index=False)

    # plot accuracy vs prune
    plt.figure()
    plt.plot(df['prune_pct'] * 100, df['accuracy'], marker='o')
    plt.xlabel('Pruned % of features')
    plt.ylabel('Accuracy')
    plt.title('Accuracy vs Feature Pruning')
    plt.grid(True)
    plt.savefig(os.path.join(args.output_dir, 'accuracy_vs_prune.png'))

    print(f"Pruning results saved to {args.output_dir}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=str, default=os.path.join(os.getcwd(), 'Amazon_Computers'))
    parser.add_argument('--dataset', type=str, default='Photo')
    parser.add_argument('--checkpoint_path', type=str, default=None,
                        help='Path to model checkpoint. If omitted, will look in `checkpoints/gcn_{dataset_lower}_ckpt.pth`.')
    parser.add_argument('--relevance_pt', type=str, default=None,
                        help='Path to relevance .pt file. If omitted, will look in `outputs/{dataset_lower}_relevance_scores.pt`.')
    parser.add_argument('--hidden', type=int, default=64)
    parser.add_argument('--prune_pcts', type=float, nargs='+', default=[0.0, 0.1, 0.2, 0.4, 0.6, 0.8])
    parser.add_argument('--output_dir', type=str, default='prune_outputs')
    parser.add_argument('--device', type=str, default='cpu')
    args = parser.parse_args()

    # provide sensible defaults if user omitted paths
    ds_lower = args.dataset.lower()
    if args.checkpoint_path is None:
        default_ckpt = os.path.join('checkpoints', f"gcn_{ds_lower}_ckpt.pth")
        if os.path.exists(default_ckpt):
            args.checkpoint_path = default_ckpt
        else:
            parser.error(f"--checkpoint_path not provided and default not found at {default_ckpt}")

    if args.relevance_pt is None:
        default_rel = os.path.join('outputs', f"{ds_lower}_relevance_scores.pt")
        if os.path.exists(default_rel):
            args.relevance_pt = default_rel
        else:
            parser.error(f"--relevance_pt not provided and default not found at {default_rel}")

    prune_experiments(args)
