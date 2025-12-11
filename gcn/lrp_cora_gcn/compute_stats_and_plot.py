import os
import pandas as pd
import numpy as np
import torch
from torch_geometric.datasets import Planetoid
from lrp_utils import GCN, evaluate_metrics, compute_LRP
import matplotlib.pyplot as plt


def random_repeats(model, data, keep_count, repeats=100):
    vals = []
    tests = []
    vals_f1 = []
    tests_f1 = []
    num_features = data.num_node_features
    for r in range(repeats):
        idx = np.random.choice(num_features, size=keep_count, replace=False)
        mask = torch.zeros(num_features, dtype=torch.bool)
        mask[idx] = True
        pruned = data.x.clone()
        pruned[:, ~mask] = 0
        mval = evaluate_metrics(model, pruned, data.edge_index, data.y, data.val_mask)
        mtest = evaluate_metrics(model, pruned, data.edge_index, data.y, data.test_mask)
        vals.append(mval.get('accuracy', 0.0))
        tests.append(mtest.get('accuracy', 0.0))
        vals_f1.append(mval.get('f1', 0.0))
        tests_f1.append(mtest.get('f1', 0.0))
    return np.array(vals), np.array(tests), np.array(vals_f1), np.array(tests_f1)


def main():
    # load compare CSV produced earlier
    if not os.path.exists('compare_pruning_random_vs_lrp.csv'):
        raise SystemExit('Run make_compare_from_pruning.py first')

    base = pd.read_csv('compare_pruning_random_vs_lrp.csv')
    dataset = Planetoid(root='Cora', name='Cora')
    data = dataset[0]
    model = GCN(data.num_node_features, 16, dataset.num_classes)
    model.load_state_dict(torch.load('gcn_cora_ckpt.pt'))
    model.eval()

    results = []
    all_rand_vals = {}
    all_rand_tests = {}
    repeats = 150
    for _, row in base.iterrows():
        p = int(row['prune_percent'])
        kept = int(row['features_kept'])

        # Try to obtain LRP relevance per-feature from a saved file first
        rel_file = f'relevance_{p}.csv'
        if os.path.exists(rel_file):
            rel_df = pd.read_csv(rel_file)
            # assume relevance per feature in first column or 'relevance'
            if 'relevance' in rel_df.columns:
                rel = rel_df['relevance'].values
            else:
                rel = rel_df.iloc[:, 0].values
        else:
            # compute LRP relevance for inputs
            R = compute_LRP(model, data)
            # average relevance across nodes to get per-feature
            rel = R.mean(axis=0)

        # compute LRP pruned metrics (accuracy + f1)
        top_idx = np.argsort(rel)[::-1][:kept]
        mask = torch.zeros(data.num_node_features, dtype=torch.bool)
        mask[top_idx] = True
        pruned = data.x.clone()
        pruned[:, ~mask] = 0
        lrp_val_metrics = evaluate_metrics(model, pruned, data.edge_index, data.y, data.val_mask)
        lrp_test_metrics = evaluate_metrics(model, pruned, data.edge_index, data.y, data.test_mask)
        lrp_val = float(lrp_val_metrics.get('accuracy', 0.0))
        lrp_test = float(lrp_test_metrics.get('accuracy', 0.0))
        lrp_val_f1 = float(lrp_val_metrics.get('f1', 0.0))
        lrp_test_f1 = float(lrp_test_metrics.get('f1', 0.0))

        rand_vals, rand_tests, rand_vals_f1, rand_tests_f1 = random_repeats(model, data, kept, repeats=repeats)
        # empirical p-value: proportion of random >= lrp (one-sided)
        p_val = (np.sum(rand_vals >= lrp_val) + 1) / (repeats + 1)
        p_test = (np.sum(rand_tests >= lrp_test) + 1) / (repeats + 1)
        p_val_f1 = (np.sum(rand_vals_f1 >= lrp_val_f1) + 1) / (repeats + 1)
        p_test_f1 = (np.sum(rand_tests_f1 >= lrp_test_f1) + 1) / (repeats + 1)

        results.append({
            'prune_percent': p,
            'features_kept': kept,
            'lrp_val_acc': lrp_val,
            'lrp_test_acc': lrp_test,
            'lrp_val_f1': lrp_val_f1,
            'lrp_test_f1': lrp_test_f1,
            'rand_val_mean': rand_vals.mean(),
            'rand_val_std': rand_vals.std(ddof=1),
            'rand_test_mean': rand_tests.mean(),
            'rand_test_std': rand_tests.std(ddof=1),
            'rand_val_f1_mean': rand_vals_f1.mean(),
            'rand_val_f1_std': rand_vals_f1.std(ddof=1),
            'rand_test_f1_mean': rand_tests_f1.mean(),
            'rand_test_f1_std': rand_tests_f1.std(ddof=1),
            'p_value_val': p_val,
            'p_value_test': p_test,
            'p_value_val_f1': p_val_f1,
            'p_value_test_f1': p_test_f1
        })
        all_rand_vals[p] = rand_vals
        all_rand_tests[p] = rand_tests

    out = pd.DataFrame(results)
    out.to_csv('compare_pruning_random_vs_lrp_with_stats.csv', index=False)
    print('Saved compare_pruning_random_vs_lrp_with_stats.csv')

    # make annotated plots
    df = out
    x = df['prune_percent']

    plt.figure(figsize=(8,5))
    plt.plot(x, df['lrp_val_acc'], marker='o', label='LRP - val')
    plt.plot(x, df['rand_val_mean'], marker='s', label='Random mean - val')
    plt.fill_between(x, df['rand_val_mean'] - df['rand_val_std'], df['rand_val_mean'] + df['rand_val_std'], color='gray', alpha=0.2)
    # annotate stars for p < 0.05
    for xi, pv in zip(x, df['p_value_val']):
        if pv < 0.01:
            plt.text(xi, df.loc[df['prune_percent']==xi, 'lrp_val_acc'].values[0]+0.01, '**', ha='center')
        elif pv < 0.05:
            plt.text(xi, df.loc[df['prune_percent']==xi, 'lrp_val_acc'].values[0]+0.01, '*', ha='center')
    plt.xlabel('Pruning percent')
    plt.ylabel('Validation Accuracy')
    plt.title('Validation Accuracy vs Pruning % (LRP vs Random)')
    plt.grid(alpha=0.4, linestyle='--')
    plt.legend()
    plt.savefig('random_vs_lrp_val_stat.png', dpi=200)
    print('Saved random_vs_lrp_val_stat.png')
    plt.close()

    plt.figure(figsize=(8,5))
    plt.plot(x, df['lrp_test_acc'], marker='o', label='LRP - test')
    plt.plot(x, df['rand_test_mean'], marker='s', label='Random mean - test')
    plt.fill_between(x, df['rand_test_mean'] - df['rand_test_std'], df['rand_test_mean'] + df['rand_test_std'], color='gray', alpha=0.2)
    for xi, pv in zip(x, df['p_value_test']):
        if pv < 0.01:
            plt.text(xi, df.loc[df['prune_percent']==xi, 'lrp_test_acc'].values[0]+0.01, '**', ha='center')
        elif pv < 0.05:
            plt.text(xi, df.loc[df['prune_percent']==xi, 'lrp_test_acc'].values[0]+0.01, '*', ha='center')
    plt.xlabel('Pruning percent')
    plt.ylabel('Test Accuracy')
    plt.title('Test Accuracy vs Pruning % (LRP vs Random)')
    plt.grid(alpha=0.4, linestyle='--')
    plt.legend()
    plt.savefig('random_vs_lrp_test_stat.png', dpi=200)
    print('Saved random_vs_lrp_test_stat.png')


if __name__ == '__main__':
    main()
