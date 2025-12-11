import os
import json
import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.datasets import Planetoid
from torch_geometric.nn import GATConv
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score
import pandas as pd
import matplotlib.pyplot as plt

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class GAT(torch.nn.Module):
    def __init__(self, in_feats, hidden, out_feats, heads=1):
        super().__init__()
        self.conv1 = GATConv(in_feats, hidden, heads=heads, concat=False)
        self.conv2 = GATConv(hidden, out_feats, heads=heads, concat=False)

    def forward(self, x, edge_index):
        z1 = self.conv1(x, edge_index)
        h1 = F.relu(z1)
        z2 = self.conv2(h1, edge_index)
        return z1, h1, z2


def compute_metrics(logits, labels):
    probs = torch.softmax(logits, dim=1).cpu().numpy()
    preds = probs.argmax(axis=1)
    y = labels.cpu().numpy()
    acc = float(accuracy_score(y, preds))
    prec, recall, f1, _ = precision_recall_fscore_support(y, preds, average='macro', zero_division=0)
    try:
        y_onehot = np.eye(probs.shape[1])[y]
        roc = float(roc_auc_score(y_onehot, probs, average='macro', multi_class='ovr'))
    except Exception:
        roc = None
    return {'accuracy': acc, 'precision': float(prec), 'recall': float(recall), 'f1': float(f1), 'roc_auc': roc}


def load_checkpoint(path):
    ck = torch.load(path, map_location=device)
    return ck


def prune_and_evaluate(ckpt_path, ratios=None):
    if ratios is None:
        ratios = tuple([i/10.0 for i in range(1,9)])  # 0.1 .. 0.8
    dataset = Planetoid(root=os.path.join(os.getcwd(), 'PubMed'), name='PubMed')
    data = dataset[0]

    # instantiate model and load weights
    model = GAT(dataset.num_node_features, 64, dataset.num_classes).to(device)
    ck = load_checkpoint(ckpt_path)
    model.load_state_dict(ck['model_state'])
    model.eval()

    # Load or compute relevance scores
    rel_path = 'pubmed_relevance_scores_gat.csv'
    if os.path.exists(rel_path):
        R = pd.read_csv(rel_path, index_col=0).values
    else:
        # compute relevance using same approach as training script
        from train_gat import compute_relevance
        R = compute_relevance(model, data)
        pd.DataFrame(R).to_csv(rel_path, index=True)

    feature_scores = R.mean(axis=0)
    feat_order = np.argsort(feature_scores)  # ascending

    results = []
    masked_inputs_dir = 'masked_inputs'
    os.makedirs(masked_inputs_dir, exist_ok=True)
    for ratio in ratios:
        k = int(np.floor(ratio * data.num_node_features))
        drop_idx = feat_order[:k]
        mask = np.ones(data.num_node_features, dtype=float)
        mask[drop_idx] = 0.0

        x_mod = data.x.clone()
        x_mod = x_mod * torch.from_numpy(mask).to(x_mod.dtype).to(x_mod.device)

        with torch.no_grad():
            _, _, logits = model(x_mod.to(device), data.edge_index.to(device))

        test_metrics = compute_metrics(logits[data.test_mask], data.y[data.test_mask].to(device))

        # save masked input (numpy)
        fname = os.path.join(masked_inputs_dir, f'masked_input_ratio_{int(ratio*100)}.npy')
        np.save(fname, x_mod.cpu().numpy())

        # compute relevance after masking (create a masked copy of the data)
        try:
            from train_gat import compute_relevance
            try:
                data_masked = data.clone()
                data_masked.x = x_mod
            except Exception:
                # fallback: construct new Data object
                from torch_geometric.data import Data as TGData
                data_masked = TGData(x=x_mod, edge_index=data.edge_index, y=data.y,
                                     train_mask=data.train_mask, val_mask=data.val_mask, test_mask=data.test_mask)
            R_masked = compute_relevance(model, data_masked)
            if R_masked is not None:
                pd.DataFrame(R_masked).to_csv(fname.replace('.npy', '_relevance.csv'), index=True)
        except Exception:
            R_masked = None

        results.append({'ratio': ratio, 'dropped_features': k, 'metrics': test_metrics, 'masked_input': fname, 'relevance_masked_saved': R_masked is not None})

    # Save results
    out_csv = 'pruning_results.csv'
    rows = []
    for r in results:
        row = {'ratio': r['ratio'], 'dropped_features': r['dropped_features']}
        row.update(r['metrics'])
        rows.append(row)
    pd.DataFrame(rows).to_csv(out_csv, index=False)

    # Also write a simplified CSV with pruning percentage and accuracy for easy consumption
    simple = [{'pruning_pct': int(row['ratio']*100), 'accuracy': row['accuracy']} for row in rows]
    pd.DataFrame(simple).to_csv('pruning_accuracy_by_pct.csv', index=False)

    # Plot accuracy vs ratio
    ratios_list = [r['ratio'] for r in results]
    accs = [r['metrics']['accuracy'] for r in results]
    plt.figure()
    plt.plot(np.array(ratios_list) * 100, accs, marker='o')
    plt.xlabel('Pruning ratio (%)')
    plt.ylabel('Test Accuracy')
    plt.grid(True)
    plt.savefig('pruning_accuracy_vs_ratio.png')

    print('Pruning evaluation complete. Results saved to', out_csv)


if __name__ == '__main__':
    ckpt = 'gat_pubmed_ckpt.pth'
    if not os.path.exists(ckpt):
        raise SystemExit('Checkpoint not found. Run train_gat.py first.')
    prune_and_evaluate(ckpt)
