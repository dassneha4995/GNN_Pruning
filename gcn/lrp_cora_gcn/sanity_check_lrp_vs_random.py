import torch
import numpy as np
from torch_geometric.datasets import Planetoid
from lrp_utils import compute_LRP, prune_low_relevance_features, aggregate_feature_scores, GCN, evaluate_metrics

def main():
    dataset = Planetoid(root='Cora', name='Cora')
    data = dataset[0]
    model = GCN(data.num_node_features, 16, dataset.num_classes)
    model.load_state_dict(torch.load('gcn_cora_ckpt.pt'))
    model.eval()

    R = compute_LRP(model, data)
    scores = aggregate_feature_scores(R, data)
    # build a mask and pruned features using the aggregate scores
    # we'll reuse prune_low_relevance_features by temporarily replacing relevance_scores
    pruned, mask, med_rel, mean_rel = prune_low_relevance_features(data.x, R, threshold_percentile=30)
    kept = mask.sum().item()
    print('Top features kept (count):', kept)
    top_idx = torch.nonzero(mask).squeeze().cpu().numpy()
    print('Top feature indices:', top_idx[:20])

    lrpm = evaluate_metrics(model, pruned, data.edge_index, data.y, data.test_mask)
    print('LRP pruned test acc:', lrpm['accuracy'], 'f1:', lrpm['f1'])

    # random baseline
    trials = 50
    rand_acc = []
    rand_f1 = []
    num_features = data.num_node_features
    for i in range(trials):
        idx = np.random.choice(num_features, size=kept, replace=False)
        maskr = torch.zeros(num_features, dtype=torch.bool)
        maskr[idx] = True
        pr = data.x.clone()
        pr[:, ~maskr] = 0
        m = evaluate_metrics(model, pr, data.edge_index, data.y, data.test_mask)
        rand_acc.append(m['accuracy'])
        rand_f1.append(m['f1'])

    print('Random mean test acc:', np.mean(rand_acc), 'std:', np.std(rand_acc))
    print('Random mean test f1:', np.mean(rand_f1), 'std:', np.std(rand_f1))

if __name__ == '__main__':
    main()
