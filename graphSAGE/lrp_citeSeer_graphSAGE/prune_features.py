import os
import torch
import torch.nn.functional as F
from torch_geometric.datasets import Planetoid
from train_and_lrp import GraphSAGE, compute_metrics, compute_lrp
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model(checkpoint_path):
    dataset = Planetoid(root=os.path.join(os.getcwd(), 'Citeseer'), name='CiteSeer')
    model = GraphSAGE(dataset.num_node_features, 64, dataset.num_classes).to(device)
    if os.path.exists(checkpoint_path):
        ckpt = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(ckpt['model_state_dict'])
        print(f"Loaded checkpoint from {checkpoint_path}")
    else:
        raise FileNotFoundError(checkpoint_path)
    return model, dataset[0]


def run_pruning(checkpoint_path='graphsage_citeseer_ckpt.pth', rel_csv='citeseer_relevance_scores_vectorized.csv'):
    model, data = load_model(checkpoint_path)

    # Load or compute original relevance
    if os.path.exists(rel_csv):
        R = pd.read_csv(rel_csv, index_col=0).values
        R = np.nan_to_num(R)
    else:
        R_tensor = compute_lrp(model, data, device)
        R = R_tensor.numpy()
        pd.DataFrame(R).to_csv(rel_csv)

    # Global feature importance: sum absolute relevance across nodes
    feat_importance = np.abs(R).sum(axis=0)
    num_features = R.shape[1]

    ratios = np.concatenate(([0.0], np.linspace(0.05, 0.9, 18)))
    results = []

    for ratio in ratios:
        k = int(np.floor(num_features * ratio))
        if k == 0:
            mask = np.ones(num_features, dtype=float)
        else:
            # drop k least important features
            least_idx = np.argsort(feat_importance)[:k]
            mask = np.ones(num_features, dtype=float)
            mask[least_idx] = 0.0

        mask_t = torch.tensor(mask, dtype=torch.float32).to(device)

        # Evaluate
        model.eval()
        with torch.no_grad():
            _, _, z2_eval, out_eval = model(data.x.to(device) * mask_t.unsqueeze(0), data.edge_index.to(device))
            probs = F.softmax(z2_eval, dim=1).cpu().numpy()
            preds = probs.argmax(axis=1)

            test_idx = data.test_mask.cpu().numpy()
            y_true = data.y.cpu().numpy()[test_idx]
            y_pred = preds[test_idx]
            y_proba = probs[test_idx]

            metrics = compute_metrics(y_true, y_pred, y_proba)
            metrics['ratio'] = ratio
            results.append(metrics)

        # Save modified input and relevance after mask
        masked_x = (data.x.cpu().numpy() * mask.reshape(1, -1)).astype(np.float32)
        np.save(f'masked_input_ratio_{ratio:.2f}.npy', masked_x)

        # compute new relevance on masked input
        # Build a temporary data object with masked x
        data_masked = data.clone()
        data_masked.x = torch.tensor(masked_x, dtype=torch.float32)
        R_masked = compute_lrp(model, data_masked, device)
        pd.DataFrame(R_masked.numpy()).to_csv(f'citeseer_relevance_ratio_{ratio:.2f}.csv')

    df_res = pd.DataFrame(results)
    df_res.to_csv('pruning_metrics.csv', index=False)
    print('Saved pruning metrics to pruning_metrics.csv')

    # Plot accuracy vs ratio
    plt.figure(figsize=(6, 4))
    plt.plot(df_res['ratio'], df_res['accuracy'], marker='o')
    plt.xlabel('Pruning ratio (fraction of features dropped)')
    plt.ylabel('Test Accuracy')
    plt.grid(True)
    plt.tight_layout()
    plt.savefig('accuracy_vs_pruning_ratio.png', dpi=150)
    print('Saved plot accuracy_vs_pruning_ratio.png')


if __name__ == '__main__':
    run_pruning()
