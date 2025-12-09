import os
import pandas as pd
import numpy as np
import torch
from torch_geometric.datasets import Planetoid
from lrp_utils import GCN, evaluate_metrics

def random_prune_eval(model, data, keep_count, repeats=20):
    vals = []
    tests = []
    num_features = data.num_node_features
    for r in range(repeats):
        idx = np.random.choice(num_features, size=keep_count, replace=False)
        mask = torch.zeros(num_features, dtype=torch.bool)
        mask[idx] = True
        pruned = data.x.clone()
        pruned[:, ~mask] = 0
        mval = evaluate_metrics(model, pruned, data.edge_index, data.y, data.val_mask)
        mtest = evaluate_metrics(model, pruned, data.edge_index, data.y, data.test_mask)
        vals.append(mval['accuracy'])
        tests.append(mtest['accuracy'])
    return np.mean(vals), np.std(vals), np.mean(tests), np.std(tests)


def main():
    if not os.path.exists('pruning_metrics.csv'):
        raise SystemExit('pruning_metrics.csv not found; run prune_features.py first')

    df = pd.read_csv('pruning_metrics.csv')
    dataset = Planetoid(root='Cora', name='Cora')
    data = dataset[0]
    model = GCN(data.num_node_features, 16, dataset.num_classes)
    model.load_state_dict(torch.load('gcn_cora_ckpt.pt'))
    model.eval()

    rows = []
    for _, row in df.iterrows():
        p = int(row['prune_percent'])
        kept = int(row['features_kept'])
        lrp_val = row.get('val_accuracy', row.get('val_accuracy', None))
        lrp_test = row.get('test_accuracy', row.get('test_accuracy', None))
        # If pruning_metrics.csv uses different column names, try alternatives
        if lrp_val is None and 'val_accuracy' not in row:
            # try val_accuracy after pruning pattern
            lrp_val = row.get('val_accuracy', None)
        # compute random baseline
        rand_val_mean, rand_val_std, rand_test_mean, rand_test_std = random_prune_eval(model, data, keep_count=kept, repeats=20)
        rows.append({
            'prune_percent': p,
            'features_total': data.num_node_features,
            'features_kept': kept,
            'lrp_val_acc': float(row.get('val_accuracy', row.get('val_f1', 0))) if 'val_accuracy' in row or 'val_f1' in row else 0.0,
            'lrp_test_acc': float(row.get('test_accuracy', row.get('test_f1', 0))) if 'test_accuracy' in row or 'test_f1' in row else 0.0,
            'rand_val_acc_mean': float(rand_val_mean),
            'rand_val_acc_std': float(rand_val_std),
            'rand_test_acc_mean': float(rand_test_mean),
            'rand_test_acc_std': float(rand_test_std)
        })

    outdf = pd.DataFrame(rows)
    outdf.to_csv('compare_pruning_random_vs_lrp.csv', index=False)
    print('Saved compare_pruning_random_vs_lrp.csv')

if __name__ == '__main__':
    main()
