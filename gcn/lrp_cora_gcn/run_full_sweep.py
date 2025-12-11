import torch
import numpy as np
import pandas as pd
from torch_geometric.datasets import Planetoid
from lrp_utils import GCN, compute_LRP, aggregate_feature_scores, prune_low_relevance_features, evaluate_metrics

def random_baseline(model, data, keep, repeats=100):
    accs = []
    f1s = []
    F = data.num_node_features
    for _ in range(repeats):
        idx = np.random.choice(F, size=keep, replace=False)
        mask = torch.zeros(F, dtype=torch.bool)
        mask[idx] = True
        pr = data.x.clone()
        feat_means = data.x.mean(dim=0, keepdim=True)
        pr[:, ~mask] = feat_means[:, ~mask]
        mval = evaluate_metrics(model, pr, data.edge_index, data.y, data.val_mask)
        mtest = evaluate_metrics(model, pr, data.edge_index, data.y, data.test_mask)
        accs.append(mtest['accuracy'])
        f1s.append(mtest['f1'])
    return np.mean(accs), np.std(accs, ddof=1), np.mean(f1s), np.std(f1s, ddof=1)

def main():
    dataset = Planetoid(root='Cora', name='Cora')
    data = dataset[0]
    model = GCN(data.num_node_features, 16, dataset.num_classes)
    model.load_state_dict(torch.load('gcn_cora_ckpt.pt'))
    model.eval()

    rows = []
    R = compute_LRP(model, data)
    scores = aggregate_feature_scores(R, data)
    F = data.num_node_features

    for p in range(10, 100, 10):
        keep = int(np.ceil(F * (100 - p) / 100.0))
        # select top features by scores
        _, order = torch.sort(scores, descending=True)
        keep_idx = order[:keep]
        mask = torch.zeros(F, dtype=torch.bool)
        mask[keep_idx] = True
        pr = data.x.clone()
        feat_means = data.x.mean(dim=0, keepdim=True)
        pr[:, ~mask] = feat_means[:, ~mask]

        val_metrics = evaluate_metrics(model, pr, data.edge_index, data.y, data.val_mask)
        test_metrics = evaluate_metrics(model, pr, data.edge_index, data.y, data.test_mask)

        rand_acc_mean, rand_acc_std, rand_f1_mean, rand_f1_std = random_baseline(model, data, keep, repeats=100)

        rows.append({
            'prune_percent': p,
            'features_kept': keep,
            'lrp_val_acc': val_metrics['accuracy'],
            'lrp_val_f1': val_metrics['f1'],
            'lrp_test_acc': test_metrics['accuracy'],
            'lrp_test_f1': test_metrics['f1'],
            'rand_test_acc_mean': rand_acc_mean,
            'rand_test_acc_std': rand_acc_std,
            'rand_test_f1_mean': rand_f1_mean,
            'rand_test_f1_std': rand_f1_std
        })

    out = pd.DataFrame(rows)
    out.to_csv('compare_pruning_random_vs_lrp_updated.csv', index=False)
    print('Saved compare_pruning_random_vs_lrp_updated.csv')

if __name__ == '__main__':
    main()
