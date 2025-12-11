import os
import json
import argparse
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from train_gat import GAT, compute_lrp, device_choice, ensure_masks
from torch_geometric.datasets import Amazon
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score


def evaluate(out, labels, mask):
    preds = out.argmax(dim=1).cpu().numpy()
    y_true = labels.cpu().numpy()
    mask = mask.cpu().numpy().astype(bool)
    y_true_m = y_true[mask]
    y_pred_m = preds[mask]
    metrics = {}
    metrics['accuracy'] = float(accuracy_score(y_true_m, y_pred_m))
    metrics['f1_macro'] = float(f1_score(y_true_m, y_pred_m, average='macro', zero_division=0))
    metrics['precision_macro'] = float(precision_score(y_true_m, y_pred_m, average='macro', zero_division=0))
    metrics['recall_macro'] = float(recall_score(y_true_m, y_pred_m, average='macro', zero_division=0))
    try:
        probs = F.softmax(out, dim=1).cpu().numpy()[mask]
        from sklearn.preprocessing import label_binarize
        classes = np.unique(y_true)
        y_bin = label_binarize(y_true_m, classes=classes)
        if y_bin.shape[1] == probs.shape[1]:
            metrics['roc_auc_ovr'] = float(roc_auc_score(y_bin, probs, average='macro', multi_class='ovr'))
        else:
            metrics['roc_auc_ovr'] = None
    except Exception:
        metrics['roc_auc_ovr'] = None
    return metrics


def main(args):
    device = device_choice()
    dataset = Amazon(root=os.path.join(os.getcwd(), args.dataset_dir), name='Photo')
    data = dataset[0].to(device)
    data = ensure_masks(data)
    # Prepare output directory early so fallback checkpoint paths can be searched there
    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    # Load checkpoint (try provided path, then fall back to common locations)
    ckpt_path = args.checkpoint_path
    if not os.path.exists(ckpt_path):
        candidate_in_output = os.path.join(output_dir, os.path.basename(ckpt_path))
        candidate_final = os.path.join(output_dir, 'final_model.pt')
        found = None
        for p in (candidate_in_output, candidate_final):
            if os.path.exists(p):
                found = p
                break
        if found is None:
            raise FileNotFoundError(
                f"Checkpoint '{ckpt_path}' not found. Please train the model first or pass --checkpoint-path.\n"
                f"Searched paths: '{ckpt_path}', '{candidate_in_output}', '{candidate_final}'"
            )
        ckpt_path = found
    ckpt = torch.load(ckpt_path, map_location=device)
    model = GAT(dataset.num_node_features, ckpt['args'].get('hidden', 8), dataset.num_classes, heads=ckpt['args'].get('heads', 8))
    model.load_state_dict(ckpt['model_state'])
    # Ensure model is on the correct device and in float32 to avoid dtype mismatches
    model = model.to(device).float()
    model.eval()

    # Load original relevance (if saved), else compute
    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)
    rel_path = os.path.join(output_dir, 'relevance_input.npy')
    if os.path.exists(rel_path):
        R_input = np.load(rel_path)
    else:
        lrp_res = compute_lrp(model, data, device)
        R_input = lrp_res['R_input'].numpy()
        np.save(rel_path, R_input)

    # Compute feature importance as mean relevance per feature across nodes
    feat_imp = R_input.mean(axis=0)
    num_features = R_input.shape[1]

    results = {}

    for pct in args.prune_pcts:
        k = int(np.floor(num_features * pct))
        # find indices of least important features to drop
        drop_idx = np.argsort(feat_imp)[:k]
        mask = np.ones(num_features, dtype=float)
        mask[drop_idx] = 0.0

        x_mod = data.x.clone()
        # Create mask tensor with same dtype as the node features to avoid upcasting
        mask_t = torch.tensor(mask, device=x_mod.device, dtype=x_mod.dtype).unsqueeze(0)
        x_mod = x_mod * mask_t

        with torch.no_grad():
            _, _, _, out_mod = model(x_mod, data.edge_index)

        metrics = {
            'train': evaluate(out_mod, data.y, data.train_mask),
            'val': evaluate(out_mod, data.y, data.val_mask),
            'test': evaluate(out_mod, data.y, data.test_mask)
        }

        # Compute new relevance scores for modified input
        # Use compute_lrp but replace data.x temporarily
        saved_x = data.x.clone()
        data.x = x_mod
        lrp_res_mod = compute_lrp(model, data, device)
        data.x = saved_x

        # Save modified input, relevance and metrics
        key = f'prune_{int(pct*100)}'
        os.makedirs(os.path.join(output_dir, key), exist_ok=True)
        np.save(os.path.join(output_dir, key, 'mask.npy'), mask)
        np.save(os.path.join(output_dir, key, 'relevance.npy'), lrp_res_mod['R_input'].numpy())
        pd.DataFrame(lrp_res_mod['R_input'].numpy()).to_csv(os.path.join(output_dir, key, 'relevance.csv'))
        with open(os.path.join(output_dir, key, 'metrics.json'), 'w') as f:
            json.dump(metrics, f, indent=2)

        # Save modified input features for a sample of nodes (first 100) to keep size manageable
        np.save(os.path.join(output_dir, key, 'x_mod_sample.npy'), x_mod.cpu().numpy()[:100])

        results[key] = metrics

    # Save summary
    with open(os.path.join(output_dir, 'prune_summary.json'), 'w') as f:
        json.dump(results, f, indent=2)

    # Plot accuracy vs prune pct (test accuracy)
    pcts = [int(p*100) for p in args.prune_pcts]
    test_accs = [results[f'prune_{pct}']['test']['accuracy'] for pct in pcts]
    plt.figure()
    plt.plot(pcts, test_accs, marker='o')
    plt.xlabel('Prune % features')
    plt.ylabel('Test Accuracy')
    plt.grid(True)
    plt.savefig(os.path.join(output_dir, 'prune_test_accuracy.png'))

    print('Pruning experiments complete. Results saved to', output_dir)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset-dir', type=str, default='Amazon_Photo')
    parser.add_argument('--checkpoint-path', type=str, default='gat_best.ckpt')
    parser.add_argument('--output-dir', type=str, default='gat_outputs')
    parser.add_argument('--prune-pcts', type=float, nargs='+', default=[0.1, 0.2, 0.3])
    args = parser.parse_args()
    # convert prune_pcts to list
    args.prune_pcts = [float(x) for x in args.prune_pcts]
    main(args)
