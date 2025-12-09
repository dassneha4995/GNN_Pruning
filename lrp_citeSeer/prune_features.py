import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from train_gcn import GCN, lrp_relevance
from utils import load_tensor, save_tensor, save_json, ensure_dir, compute_metrics
from torch_geometric.datasets import Planetoid
from torch_geometric.data import Data

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def generate_feature_mask_by_relevance(relevance_tensor, pct):
    # relevance_tensor: [N, F] torch tensor (CPU)
    # We'll compute global importance per feature by summing across nodes
    feat_imp = relevance_tensor.sum(dim=0).numpy()  # [F]
    Fnum = feat_imp.shape[0]
    k = int(np.floor(Fnum * pct))
    if k <= 0:
        mask = np.ones(Fnum, dtype=float)
    else:
        # zero out the lowest-k important features
        

        idx = np.argsort(feat_imp)[:k]
        mask = np.ones(Fnum, dtype=float)
        mask[idx] = 0.0
    return torch.from_numpy(mask).float()


def prune_and_evaluate(ckpt_path, pruning_pcts=None, out_dir='results/pruning'):
    ensure_dir(out_dir)
    if pruning_pcts is None:
        pruning_pcts = [0.0, 0.1, 0.2, 0.5, 0.8]

    # Load dataset and model
    dataset = Planetoid(root=os.path.join(os.getcwd(), 'Citeseer'), name='Citeseer')
    data = dataset[0].to(DEVICE)

    ckpt = load_tensor(ckpt_path, map_location=DEVICE)
    model = GCN(dataset.num_node_features, 64, dataset.num_classes).to(DEVICE)
    model.load_state_dict(ckpt['model_state'])
    model.eval()

    # Load original relevance scores if available
    rel_path = os.path.join(os.path.dirname(ckpt_path), 'relevance_scores.pt')
    if os.path.exists(rel_path):
        R_in = load_tensor(rel_path, map_location='cpu')
    else:
        R_in = lrp_relevance(model, data)
        save_tensor(rel_path, R_in)

    results = {}

    for pct in pruning_pcts:
        print(f"Pruning {pct*100:.1f}% features (by relevance)")
        mask = generate_feature_mask_by_relevance(R_in, pct)
        mask = mask.to(DEVICE)

        # Apply mask to input features and evaluate
        with torch.no_grad():
            _, _, _, out_pruned = model(data.x, data.edge_index, mask=mask)

        logits = out_pruned.cpu().numpy()
        y = data.y.cpu().numpy()
        train_metrics = compute_metrics(logits, y, mask=data.train_mask.cpu().numpy())
        val_metrics = compute_metrics(logits, y, mask=data.val_mask.cpu().numpy())
        test_metrics = compute_metrics(logits, y, mask=data.test_mask.cpu().numpy())

        key = f"pct_{int(pct*100)}"
        results[key] = {
            'prune_pct': pct,
            'train': train_metrics,
            'val': val_metrics,
            'test': test_metrics,
        }

        # Save modified input (masked features)
        x_masked = (data.x * mask).cpu()
        x_path = os.path.join(out_dir, f'x_masked_{int(pct*100)}.pt')
        save_tensor(x_path, x_masked)

        # Compute relevance on masked input using the same model
        data_masked = Data(x=x_masked.to(DEVICE), edge_index=data.edge_index, y=data.y, train_mask=data.train_mask, val_mask=data.val_mask, test_mask=data.test_mask)
        R_masked = lrp_relevance(model, data_masked)
        r_mask_path = os.path.join(out_dir, f'relevance_masked_{int(pct*100)}.pt')
        save_tensor(r_mask_path, R_masked)
        # Also save CSV
        try:
            import pandas as pd

            pd.DataFrame(R_masked.numpy()).to_csv(os.path.join(out_dir, f'citeseer_relevance_scores_vectorized_masked_{int(pct*100)}.csv'))
        except Exception:
            pass

        # Save metrics
        save_json(results[key], os.path.join(out_dir, f'metrics_{int(pct*100)}.json'))

    # Save aggregated results
    save_json(results, os.path.join(out_dir, 'pruning_results.json'))

    # Plot test accuracy vs pruning pct
    # Sort results by prune percentage for plotting
    items = sorted(results.items(), key=lambda kv: kv[1]['prune_pct'])
    pcts = [v['prune_pct'] for _, v in items]
    tests = [v['test']['accuracy'] for _, v in items]
    plt.figure()
    plt.plot(np.array(pcts) * 100, tests, marker='o')
    plt.xlabel('Pruning (%)')
    plt.ylabel('Test Accuracy')
    plt.title('Test Accuracy vs Pruning Percentage')
    plt.grid(True)
    plt.savefig(os.path.join(out_dir, 'test_accuracy_vs_pruning.png'))
    print(f"Saved plot to {os.path.join(out_dir, 'test_accuracy_vs_pruning.png')}")

    return results


if __name__ == '__main__':
    # Example usage: adjust pruning percentages as desired
    ckpt = os.path.join('results', 'gcn_citeseer_ckpt.pth')
    prune_and_evaluate(ckpt_path=ckpt, pruning_pcts=[0.0, 0.1, 0.2, 0.5, 0.8])
