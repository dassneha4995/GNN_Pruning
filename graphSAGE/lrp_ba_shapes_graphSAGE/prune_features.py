import os
import json
import numpy as np
import torch
import matplotlib.pyplot as plt
from torch_geometric.datasets import BAShapes
from model_and_utils import GraphSAGE, compute_relevance, compute_metrics


def _ensure_masks(data):
    if not hasattr(data, 'train_mask') or data.train_mask is None:
        torch.manual_seed(42)
        n = data.num_nodes
        perm = torch.randperm(n)
        n_train = int(0.8 * n)
        n_val = int(0.1 * n)
        train_idx = perm[:n_train]
        val_idx = perm[n_train:n_train + n_val]
        test_idx = perm[n_train + n_val:]

        train_mask = torch.zeros(n, dtype=torch.bool)
        val_mask = torch.zeros(n, dtype=torch.bool)
        test_mask = torch.zeros(n, dtype=torch.bool)
        train_mask[train_idx] = True
        val_mask[val_idx] = True
        test_mask[test_idx] = True

        data.train_mask = train_mask
        data.val_mask = val_mask
        data.test_mask = test_mask
    else:
        data.train_mask = data.train_mask.bool()
        if hasattr(data, 'val_mask'):
            data.val_mask = data.val_mask.bool()
        if hasattr(data, 'test_mask'):
            data.test_mask = data.test_mask.bool()


def run_pruning(prune_ratios=None, auto_train_if_missing=True):
    # default: 10%..80% pruning steps as requested
    if prune_ratios is None:
        prune_ratios = [i / 10.0 for i in range(1, 9)]  # 0.1..0.8

    device = torch.device('cpu')
    dataset = BAShapes()
    data = dataset[0]

    ckpt_path = 'graphsage_ckpt.pt'
    model = GraphSAGE(dataset.num_node_features, 64, dataset.num_classes).to(device)

    if os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt['model_state_dict'])
        print(f'Loaded checkpoint from {ckpt_path}')
    else:
        if auto_train_if_missing:
            print(f'Checkpoint {ckpt_path} not found — training model now (this will save the checkpoint).')
            from train_graphsage import train
            model_trained, data_trained, metrics = train()
            model = model_trained.to(device)
            data = data_trained
        else:
            raise FileNotFoundError(f'Checkpoint {ckpt_path} not found. Please run train_graphsage.py first.')

    model.eval()

    # Ensure data has masks
    _ensure_masks(data)
    data = data.to(device)

    # Load original relevance (or compute)
    try:
        import pandas as pd
        R_orig = pd.read_csv('relevance_original.csv', index_col=0).values
        R_orig = torch.tensor(R_orig, dtype=torch.float32)
    except Exception:
        R_orig = compute_relevance(model, data, device=device)

    feat_relevance = R_orig.mean(dim=0).numpy()
    num_feats = feat_relevance.shape[0]

    os.makedirs('pruning_results', exist_ok=True)

    metrics_by_ratio = {}

    for ratio in prune_ratios:
        k = int(np.floor(ratio * num_feats))
        if k == 0:
            mask = np.ones((num_feats,), dtype=float)
        else:
            drop_idx = np.argsort(feat_relevance)[:k]
            mask = np.ones((num_feats,), dtype=float)
            mask[drop_idx] = 0.0

        mask_t = torch.tensor(mask, dtype=torch.float32, device=device)
        x_masked = data.x * mask_t.unsqueeze(0)

        np.save(f'pruning_results/input_masked_ratio_{ratio:.3f}.npy', x_masked.cpu().numpy())

        with torch.no_grad():
            _, _, _, out_masked = model(x_masked, data.edge_index)

        test_mask = data.test_mask
        metrics = compute_metrics(data.y[test_mask], out_masked[test_mask])
        metrics_by_ratio[float(ratio)] = metrics

        class SimpleData: pass
        temp = SimpleData()
        temp.x = x_masked
        temp.edge_index = data.edge_index
        R_masked = compute_relevance(model, temp, device=device)
        import pandas as pd
        pd.DataFrame(R_masked.detach().cpu().numpy()).to_csv(f'pruning_results/relevance_ratio_{ratio:.3f}.csv')

        print(f'Ratio {ratio:.2f} -> metrics: {metrics}')

    with open('pruning_results/metrics_by_ratio.json', 'w') as f:
        json.dump(metrics_by_ratio, f, indent=2)

    ratios = sorted(metrics_by_ratio.keys())
    accs = [metrics_by_ratio[r]['accuracy'] for r in ratios]
    f1s = [metrics_by_ratio[r]['f1'] for r in ratios]

    plt.figure()
    plt.plot(ratios, accs, marker='o', label='accuracy')
    plt.plot(ratios, f1s, marker='o', label='f1')
    plt.xlabel('Prune ratio')
    plt.ylabel('Metric')
    plt.legend()
    plt.grid(True)
    plt.savefig('pruning_results/metrics_vs_ratio.png')
    print('Saved pruning plots to pruning_results/metrics_vs_ratio.png')

    # Write a concise CSV summary: prune percentage and accuracy
    try:
        import pandas as pd
        rows = []
        for r in ratios:
            m = metrics_by_ratio[r]
            rows.append({'prune_pct': int(float(r) * 100), 'ratio': float(r), 'accuracy': m.get('accuracy', None)})
        df = pd.DataFrame(rows)
        df.to_csv('pruning_results/summary.csv', index=False)
        print('Saved pruning summary CSV to pruning_results/summary.csv')
    except Exception as e:
        print('Warning: failed to write summary CSV:', e)


if __name__ == '__main__':
    run_pruning()
