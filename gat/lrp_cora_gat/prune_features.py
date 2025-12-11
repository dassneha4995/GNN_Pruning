import os
import json
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from torch_geometric.datasets import Planetoid
from train_gcn import GCN, device, OUT_DIR
from utils_lrp import compute_lrp_gcn

# Output dir for pruning results
PRUNE_DIR = os.path.join(OUT_DIR, 'pruning')
os.makedirs(PRUNE_DIR, exist_ok=True)

# Load dataset and checkpoint
dataset = Planetoid(root=os.path.join(os.getcwd(), 'Cora'), name='Cora')
data = dataset[0].to(device)
ckpt = torch.load(os.path.join(OUT_DIR, 'gcn_cora_ckpt_final.pth'), map_location=device)
model = GCN(dataset.num_node_features, 64, dataset.num_classes).to(device)
model.load_state_dict(ckpt['model_state'])
model.eval()

# Load original relevance scores (computed on training script)
rel_path = os.path.join(OUT_DIR, 'cora_relevance_scores.csv')
if os.path.exists(rel_path):
    R_orig = pd.read_csv(rel_path, index_col=0).values  # [N, F]
else:
    # compute if missing
    R_orig = compute_lrp_gcn(model, data, device=device).numpy()

# Compute global feature importance by mean relevance across nodes
feat_importance = R_orig.mean(axis=0)
feat_order = np.argsort(feat_importance)  # ascending: least important first

# Pruning ratios to test
ratios = [0.1, 0.2, 0.3, 0.5, 0.7]
results = []

# Metric helper
def eval_metrics(model, data, mask):
    with torch.no_grad():
        z1, h1, z2, out = model(data.x, data.edge_index)
        probs = F.softmax(out, dim=1)
        preds = probs.argmax(dim=1).cpu().numpy()
        y_true = data.y.cpu().numpy()
        mask_np = mask.cpu().numpy()
        y_true_m = y_true[mask_np]
        preds_m = preds[mask_np]
        probs_m = probs.cpu().numpy()[mask_np]
        acc = accuracy_score(y_true_m, preds_m)
        f1 = f1_score(y_true_m, preds_m, average='macro')
        prec = precision_score(y_true_m, preds_m, average='macro', zero_division=0)
        rec = recall_score(y_true_m, preds_m, average='macro', zero_division=0)
        try:
            roc = roc_auc_score(pd.get_dummies(y_true_m), probs_m, average='macro', multi_class='ovr')
        except Exception:
            roc = float('nan')
        return {'acc': acc, 'f1': f1, 'prec': prec, 'rec': rec, 'roc': roc}

# For each ratio, create mask and evaluate
for r in ratios:
    k = int(np.floor(r * dataset.num_node_features))
    # Drop least important 'k' features
    drop_idx = feat_order[:k]
    mask = np.ones(dataset.num_node_features, dtype=np.float32)
    mask[drop_idx] = 0.0

    # Apply mask to data.x copy
    x_mod = data.x.clone()
    x_mod = x_mod * torch.tensor(mask, device=device)

    # Save modified input
    mod_path = os.path.join(PRUNE_DIR, f'modified_input_drop_{int(r*100)}pct.npy')
    np.save(mod_path, x_mod.cpu().numpy())

    # Temporarily swap data.x
    orig_x = data.x
    data.x = x_mod

    # Evaluate
    metrics = eval_metrics(model, data, data.test_mask)

    # Compute relevance on modified input
    R_mod = compute_lrp_gcn(model, data, device=device).numpy()
    rel_mod_path = os.path.join(PRUNE_DIR, f'relevance_drop_{int(r*100)}pct.csv')
    pd.DataFrame(R_mod).to_csv(rel_mod_path, index=True)

    # Save metrics
    results.append({'ratio': r, 'k': k, 'metrics': metrics, 'mod_input': mod_path, 'relevance': rel_mod_path})

    # Plot and save a simple bar of feature importance before/after
    plt.figure(figsize=(8, 3))
    plt.plot(feat_importance, label='orig_mean_relevance')
    plt.scatter(drop_idx, feat_importance[drop_idx], color='red', label='dropped')
    plt.title(f'Feature importance (drop {int(r*100)}%)')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(PRUNE_DIR, f'feat_importance_drop_{int(r*100)}pct.png'))
    plt.close()

    # Restore original x
    data.x = orig_x

# Save results JSON
with open(os.path.join(PRUNE_DIR, 'pruning_results.json'), 'w') as f:
    json.dump(results, f, indent=2)

print('Pruning complete. Results in', PRUNE_DIR)
