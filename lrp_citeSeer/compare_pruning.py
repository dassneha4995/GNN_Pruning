import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from train_gcn import GCN, lrp_relevance
from utils import load_tensor, save_json, ensure_dir, compute_metrics
from torch_geometric.datasets import Planetoid
from torch_geometric.data import Data

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def generate_feature_mask_by_relevance(relevance_tensor, pct):
    feat_imp = relevance_tensor.sum(dim=0).numpy()
    Fnum = feat_imp.shape[0]
    k = int(np.floor(Fnum * pct))
    if k <= 0:
        mask = np.ones(Fnum, dtype=float)
    else:
        idx = np.argsort(feat_imp)[:k]
        mask = np.ones(Fnum, dtype=float)
        mask[idx] = 0.0
    return torch.from_numpy(mask).float()


def generate_random_mask(num_features, pct):
    k = int(np.floor(num_features * pct))
    mask = np.ones(num_features, dtype=float)
    if k > 0:
        idx = np.random.choice(num_features, size=k, replace=False)
        mask[idx] = 0.0
    return torch.from_numpy(mask).float()


def compare(ckpt_path, pruning_pcts=None, out_dir='results/pruning', random_repeats=10):
    ensure_dir(out_dir)
    if pruning_pcts is None:
        pruning_pcts = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8]

    dataset = Planetoid(root=os.path.join(os.getcwd(), 'Citeseer'), name='Citeseer')
    data = dataset[0].to(DEVICE)
    num_features = dataset.num_node_features

    ckpt = load_tensor(ckpt_path, map_location=DEVICE)
    model = GCN(num_features, 64, dataset.num_classes).to(DEVICE)
    model.load_state_dict(ckpt['model_state'])
    model.eval()

    # Load LRP relevance
    rel_path = os.path.join(os.path.dirname(ckpt_path), 'relevance_scores.pt')
    if os.path.exists(rel_path):
        R_in = load_tensor(rel_path, map_location='cpu')
    else:
        R_in = lrp_relevance(model, data)
        torch.save(R_in, rel_path)

    results = {'lrp': {}, 'random': {}}

    for pct in pruning_pcts:
        print(f"Comparing at pruning {pct*100:.1f}%")
        # LRP mask
        mask_lrp = generate_feature_mask_by_relevance(R_in, pct).to(DEVICE)
        with torch.no_grad():
            _, _, _, out_lrp = model(data.x, data.edge_index, mask=mask_lrp)
        logits_lrp = out_lrp.cpu().numpy()
        y = data.y.cpu().numpy()
        test_metrics_lrp = compute_metrics(logits_lrp, y, mask=data.test_mask.cpu().numpy())
        results['lrp'][str(pct)] = test_metrics_lrp

        # Random masks averaged
        random_accs = []
        random_metrics_accum = []
        for r in range(random_repeats):
            mask_rand = generate_random_mask(num_features, pct).to(DEVICE)
            with torch.no_grad():
                _, _, _, out_rand = model(data.x, data.edge_index, mask=mask_rand)
            logits_rand = out_rand.cpu().numpy()
            metrics_rand = compute_metrics(logits_rand, y, mask=data.test_mask.cpu().numpy())
            random_metrics_accum.append(metrics_rand)

        # Average metrics across repeats
        avg_metrics = {}
        keys = random_metrics_accum[0].keys()
        for k in keys:
            vals = [m[k] for m in random_metrics_accum]
            avg_metrics[k] = float(np.nanmean(vals))
        results['random'][str(pct)] = avg_metrics

    # Prepare plot
    pcts_sorted = sorted(pruning_pcts)
    lrp_acc = [results['lrp'][str(p)]['accuracy'] for p in pcts_sorted]
    rand_acc = [results['random'][str(p)]['accuracy'] for p in pcts_sorted]

    plt.figure(figsize=(8, 5))
    plt.plot(np.array(pcts_sorted) * 100, lrp_acc, label='LRP pruning', marker='o')
    plt.plot(np.array(pcts_sorted) * 100, rand_acc, label=f'Random pruning (avg {random_repeats} runs)', marker='o')
    plt.xlabel('Pruning percentage (%)')
    plt.ylabel('Test accuracy')
    plt.title('LRP-based pruning vs Random pruning')
    plt.grid(True)
    plt.legend()
    out_png = os.path.join(out_dir, 'compare_lrp_vs_random.png')
    plt.savefig(out_png)
    print(f"Saved comparison plot to {out_png}")

    # Save results JSON
    save_json(results, os.path.join(out_dir, 'compare_pruning_results.json'))
    print(f"Saved comparison metrics to {os.path.join(out_dir, 'compare_pruning_results.json')}")

    return results


if __name__ == '__main__':
    ckpt = os.path.join('results', 'gcn_citeseer_ckpt.pth')
    compare(ckpt_path=ckpt, pruning_pcts=[0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8], random_repeats=10, out_dir='.')
