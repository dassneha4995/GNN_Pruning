import os
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from train_gat import GAT, extract_lin_weight, compute_relevance
from torch_geometric.datasets import Planetoid
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score


def evaluate_logits(logits, labels, mask=None):
    probs = torch.softmax(logits, dim=1).cpu().numpy()
    preds = probs.argmax(axis=1)
    labels = labels.cpu().numpy()
    if mask is not None:
        mask = mask.cpu().numpy()
        idx = mask.nonzero()[0]
        preds = preds[idx]
        labels = labels[idx]
        probs = probs[idx]
    acc = accuracy_score(labels, preds)
    f1 = f1_score(labels, preds, average='macro', zero_division=0)
    prec = precision_score(labels, preds, average='macro', zero_division=0)
    rec = recall_score(labels, preds, average='macro', zero_division=0)
    try:
        from pandas import get_dummies
        roc = roc_auc_score(get_dummies(labels), probs, average='macro', multi_class='ovr')
    except Exception:
        roc = float('nan')
    return {'acc': acc, 'f1': f1, 'prec': prec, 'rec': rec, 'roc_auc': roc}


def load_ckpt(ckpt_path, device='cpu'):
    ckpt = torch.load(ckpt_path, map_location=device)
    return ckpt


def run_pruning(ckpt_path, out_dir='prune_output', pruning_percents=None):
    if pruning_percents is None:
        pruning_percents = [0.0, 0.1, 0.2, 0.5, 0.8]

    os.makedirs(out_dir, exist_ok=True)
    dataset = Planetoid(root=os.path.join(os.getcwd(), 'CiteSeer'), name='CiteSeer')
    data = dataset[0]

    model = GAT(dataset.num_node_features, 64, dataset.num_classes, heads1=1, heads2=1)
    ckpt = load_ckpt(ckpt_path)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()

    # Compute original relevance (if not provided). Use compute_relevance from train_gat
    R_input, _ = compute_relevance(model, data)
    # Aggregate relevance per feature globally (sum over nodes)
    feat_relevance = R_input.sum(axis=0)
    num_features = data.x.shape[1]

    metrics_list = []

    for pct in pruning_percents:
        k = int(np.floor(num_features * pct))
        if k == 0:
            mask = np.ones((num_features,), dtype=np.float32)
        else:
            # Drop the k lowest-relevance features
            lowest_idx = np.argsort(feat_relevance)[:k]
            mask = np.ones((num_features,), dtype=np.float32)
            mask[lowest_idx] = 0.0

        masked_x = data.x.clone()
        masked_x = masked_x * torch.from_numpy(mask).to(masked_x.dtype)

        # Evaluate
        with torch.no_grad():
            z1, h1, z2, out = model(masked_x, data.edge_index)
            logits = z2
        train_m = evaluate_logits(logits, data.y, data.train_mask)
        val_m = evaluate_logits(logits, data.y, data.val_mask)
        test_m = evaluate_logits(logits, data.y, data.test_mask)

        # Compute relevance on masked input
        # create a temporary data object with masked x
        temp = data.clone()
        temp.x = masked_x
        R_masked, _ = compute_relevance(model, temp)

        # Save masked input, relevance, metrics
        pct_dir = os.path.join(out_dir, f'pct_{int(pct*100)}')
        os.makedirs(pct_dir, exist_ok=True)
        np.save(os.path.join(pct_dir, 'mask.npy'), mask)
        np.save(os.path.join(pct_dir, 'masked_x.npy'), masked_x.cpu().numpy())
        pd.DataFrame(R_masked).to_csv(os.path.join(pct_dir, 'relevance_masked.csv'))
        pd.Series(test_m).to_csv(os.path.join(pct_dir, 'test_metrics.csv'))
        pd.Series(val_m).to_csv(os.path.join(pct_dir, 'val_metrics.csv'))
        pd.Series(train_m).to_csv(os.path.join(pct_dir, 'train_metrics.csv'))

        metrics_list.append({'pct': pct, 'train': train_m, 'val': val_m, 'test': test_m})

    # Save aggregated metrics and plots
    records = []
    for entry in metrics_list:
        pct = entry['pct']
        rec = {'pct': pct}
        for k, v in entry['test'].items():
            rec['test_' + k] = v
        for k, v in entry['val'].items():
            rec['val_' + k] = v
        for k, v in entry['train'].items():
            rec['train_' + k] = v
        records.append(rec)
    df = pd.DataFrame.from_records(records)
    df.to_csv(os.path.join(out_dir, 'pruning_metrics_summary.csv'), index=False)

    # Plot test acc vs pct
    plt.figure()
    plt.plot(df['pct'] * 100, df['test_acc'], marker='o')
    plt.xlabel('Pruned Features (%)')
    plt.ylabel('Test Accuracy')
    plt.grid(True)
    plt.savefig(os.path.join(out_dir, 'test_acc_vs_pruning.png'))
    plt.close()

    print('Pruning experiments completed. Results in', out_dir)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt', type=str, default='output/gat_citeseer_ckpt.pth')
    parser.add_argument('--out-dir', type=str, default='prune_output')
    parser.add_argument('--pruning', type=float, nargs='+', default=[0.0, 0.1, 0.2, 0.5, 0.8])
    args = parser.parse_args()
    run_pruning(args.ckpt, out_dir=args.out_dir, pruning_percents=args.pruning)
