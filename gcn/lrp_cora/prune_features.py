import os
import torch
import pandas as pd
from torch_geometric.datasets import Planetoid
from lrp_utils import GCN, compute_LRP, prune_low_relevance_features, evaluate_metrics


def load_splits():
    splits_dir = 'splits'
    if os.path.exists(splits_dir):
        train_mask = torch.load(os.path.join(splits_dir, 'train_mask.pt'))
        val_mask = torch.load(os.path.join(splits_dir, 'val_mask.pt'))
        test_mask = torch.load(os.path.join(splits_dir, 'test_mask.pt'))
        return train_mask, val_mask, test_mask
    return None, None, None


def main(ckpt_path='gcn_cora_ckpt.pt', percents=None):
    if percents is None:
        percents = list(range(10, 91, 10))

    dataset = Planetoid(root='Cora', name='Cora')
    data = dataset[0]

    train_mask, val_mask, test_mask = load_splits()
    if train_mask is None:
        from create_splits import create_and_save_splits
        create_and_save_splits()
        train_mask, val_mask, test_mask = load_splits()

    data.train_mask = train_mask
    data.val_mask = val_mask
    data.test_mask = test_mask

    model = GCN(dataset.num_node_features, 16, dataset.num_classes)
    model.load_state_dict(torch.load(ckpt_path))
    model.eval()

    R_input = compute_LRP(model, data)

    records = []
    for p in percents:
        pruned, mask, med_relevance, mean_relevance = prune_low_relevance_features(data.x, R_input, threshold_percentile=p)
        m_train = evaluate_metrics(model, pruned, data.edge_index, data.y, data.train_mask)
        m_val = evaluate_metrics(model, pruned, data.edge_index, data.y, data.val_mask)
        m_test = evaluate_metrics(model, pruned, data.edge_index, data.y, data.test_mask)

        torch.save(pruned, f'pruned_input_{p}.pt')
        pd.DataFrame(R_input.numpy()).to_csv(f'relevance_{p}.csv', index=True)

        rec = {'prune_percent': p, 'features_kept': int(mask.sum().item()), 'features_pruned': int((~mask).sum().item())}
        rec.update({'train_' + k: v for k, v in m_train.items()})
        rec.update({'val_' + k: v for k, v in m_val.items()})
        rec.update({'test_' + k: v for k, v in m_test.items()})
        records.append(rec)

    pd.DataFrame(records).to_csv('pruning_metrics.csv', index=False)
    print('Saved pruning_metrics.csv and pruned inputs/relevance files')


if __name__ == '__main__':
    main()
