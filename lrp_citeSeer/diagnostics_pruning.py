import os
import torch
import numpy as np
from compare_pruning import compare
from torch_geometric.datasets import Planetoid
from train_gcn import GCN, lrp_relevance
from utils import load_tensor, compute_metrics

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def cumulative_relevance_stats(r_in, fractions=[0.1, 0.3, 0.9]):
    # r_in: [N, F] cpu tensor
    feat_imp = r_in.sum(dim=0).numpy()  # [F]
    F = feat_imp.shape[0]
    order = np.argsort(-feat_imp)
    sorted_imp = feat_imp[order]
    total = sorted_imp.sum()
    results = {}
    for frac in fractions:
        k = max(1, int(np.floor(F * frac)))
        cum = sorted_imp[:k].sum() / (total + 1e-12)
        results[frac] = {'k': k, 'cumulative_fraction': float(cum)}
    return results, order, sorted_imp


def graph_only_accuracy(model, data):
    model.eval()
    mask = torch.zeros(data.x.shape[1], dtype=torch.float32).to(DEVICE)
    with torch.no_grad():
        _, _, _, out = model(data.x, data.edge_index, mask=mask)
    logits = out.cpu().numpy()
    y = data.y.cpu().numpy()
    metrics = compute_metrics(logits, y, mask=data.test_mask.cpu().numpy())
    return metrics


def run():
    ckpt = os.path.join('results', 'gcn_citeseer_ckpt.pth')
    dataset = Planetoid(root=os.path.join(os.getcwd(), 'Citeseer'), name='Citeseer')
    data = dataset[0].to(DEVICE)
    num_features = dataset.num_node_features

    # load model
    ck = load_tensor(ckpt, map_location=DEVICE)
    model = GCN(num_features, 64, dataset.num_classes).to(DEVICE)
    model.load_state_dict(ck['model_state'])

    # load relevance
    rel_path = os.path.join('results', 'relevance_scores.pt')
    if os.path.exists(rel_path):
        R_in = load_tensor(rel_path, map_location='cpu')
    else:
        R_in = lrp_relevance(model, data)
        torch.save(R_in, rel_path)

    # cumulative relevance for top fractions
    fractions = [0.1, 0.3, 0.9]
    stats, order, sorted_imp = cumulative_relevance_stats(R_in, fractions=fractions)
    print('\nCumulative relevance captured by top fractions:')
    for frac in fractions:
        print(f" top {int(frac*100)}% -> keep k={stats[frac]['k']} features, cumulative relevance={stats[frac]['cumulative_fraction']:.4f}")

    # Run compare with more repeats and include 0.3 and 0.9
    pruning_pcts = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 0.9]
    print('\nRunning comparison (LRP vs Random) with repeats=50... this may take a little while')
    res = compare(ckpt_path=ckpt, pruning_pcts=pruning_pcts, out_dir='results/pruning', random_repeats=50)

    # extract and print LRP accuracies specifically for 0.3 and 0.9
    for p in [0.3, 0.9]:
        key = str(p)
        lrp_acc = res['lrp'].get(key, {}).get('accuracy') if 'lrp' in res else None
        rand_acc = res['random'].get(key, {}).get('accuracy') if 'random' in res else None
        print(f"\nPruning {int(p*100)}%: LRP accuracy={lrp_acc}, Random (avg) accuracy={rand_acc}")

    # Compute graph-only baseline
    go_metrics = graph_only_accuracy(model, data)
    print(f"\nGraph-only baseline (zero features) test metrics: {go_metrics}")


if __name__ == '__main__':
    run()
