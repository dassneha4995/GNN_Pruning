import os
import torch
import torch.nn.functional as F
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import argparse
import glob
import sys
from lrp_utils import compute_lrp_for_graphsage


def load_checkpoint(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location=device)
    return ckpt


def apply_feature_mask(data, mask):
    # mask shape [num_features] or [1, num_features]
    m = torch.tensor(mask, dtype=data.x.dtype, device=data.x.device)
    if m.dim() == 1:
        return DataLike(data.x * m.unsqueeze(0), data.edge_index, data.y)
    else:
        return DataLike(data.x * m, data.edge_index, data.y)


class DataLike:
    def __init__(self, x, edge_index, y):
        self.x = x
        self.edge_index = edge_index
        self.y = y
        self.num_nodes = x.shape[0]
        self.num_features = x.shape[1]
    
    def to(self, device):
        # move tensors to device, return self to mimic torch_geometric.data.Data.to
        try:
            self.x = self.x.to(device)
        except Exception:
            pass
        try:
            self.edge_index = self.edge_index.to(device)
        except Exception:
            pass
        try:
            self.y = self.y.to(device)
        except Exception:
            pass
        return self


def evaluate_logits(model, data, mask_idx, device):
    model.eval()
    data = data.to(device)
    with torch.no_grad():
        try:
            _, _, _, out = model(data.x, data.edge_index)
        except Exception:
            out = model(data.x, data.edge_index)
        preds = out.argmax(dim=1).cpu().numpy()
    y = data.y.cpu().numpy()
    mask = mask_idx
    y_true = y[mask]
    y_pred = preds[mask]

    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
    prec = precision_score(y_true, y_pred, average='macro', zero_division=0)
    rec = recall_score(y_true, y_pred, average='macro', zero_division=0)
    try:
        logits = out
        roc = roc_auc_score(y_true, F.one_hot(torch.tensor(logits[mask].cpu().numpy()), num_classes=logits.shape[1]).numpy(), average='macro', multi_class='ovr')
    except Exception:
        roc = float('nan')

    return {'accuracy': acc, 'f1': f1, 'precision': prec, 'recall': rec, 'roc_auc': roc}


def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() and not args.force_cpu else 'cpu')
    os.makedirs(args.out_dir, exist_ok=True)

    ckpt = load_checkpoint(args.ckpt, device)
    num_features = ckpt.get('num_features', None)
    num_classes = ckpt.get('num_classes', None)

    # load original data
    # We reuse the same loading logic as training script's synthetic fallback
    dataset_path = os.path.join(os.getcwd(), 'Twitch_EN')
    use_synthetic = False
    if not os.path.exists(os.path.join(dataset_path, 'EN', 'raw')):
        use_synthetic = True
    else:
        try:
            if len(os.listdir(os.path.join(dataset_path, 'EN', 'raw'))) == 0:
                use_synthetic = True
        except Exception:
            use_synthetic = True

    if use_synthetic:
        print('Using synthetic data')
        N = 500
        Fdim = 16
        x = torch.randn(N, Fdim)
        row = torch.arange(0, N - 1, dtype=torch.long)
        col = torch.arange(1, N, dtype=torch.long)
        edge_index = torch.stack([torch.cat([row, col]), torch.cat([col, row])], dim=0)
        y = torch.randint(0, 3, (N,), dtype=torch.long)
        from torch_geometric.data import Data
        data = Data(x=x, edge_index=edge_index, y=y)
    else:
        from torch_geometric.datasets import Twitch
        dataset = Twitch(root=dataset_path, name='EN')
        data = dataset[0]

    # load model architecture and weights
    from train_lrp import GraphSAGENet
    model = GraphSAGENet(data.num_features, args.hidden, data.y.max().item() + 1)
    model.load_state_dict(ckpt['model_state_dict'])
    model = model.to(device)
    model.eval()

    # Here we compute base relevance (original input) and rank features
    base_r_csv = os.path.join(args.out_dir, 'original_relevance.csv')
    R_input, _ = compute_lrp_for_graphsage(model, data, device=device, save_csv_path=base_r_csv)
    print('Saved base relevance to', base_r_csv)

    # Aggregate relevance per feature across nodes (mean absolute)
    feat_importance = R_input.abs().mean(dim=0).cpu().numpy()
    feature_order = np.argsort(feat_importance)  # ascending: least important first

    # prepare masks for each prune percentage
    results = []
    for pct in args.prune_percents:
        k = int(np.floor((pct / 100.0) * data.num_features))
        if k <= 0:
            mask = np.ones(data.num_features, dtype=float)
        else:
            drop_idx = feature_order[:k]
            mask = np.ones(data.num_features, dtype=float)
            mask[drop_idx] = 0.0

        masked_x = data.x.clone()
        masked_x = masked_x * torch.tensor(mask, dtype=masked_x.dtype, device=masked_x.device).unsqueeze(0)
        masked_data = DataLike(masked_x, data.edge_index, data.y)

        metrics = evaluate_logits(model, masked_data, np.arange(data.num_nodes), device)

        # compute relevance for masked input
        R_masked, _ = compute_lrp_for_graphsage(model, masked_data, device=device,
                                                save_csv_path=os.path.join(args.out_dir, f'relevance_pruned_{pct}.csv'))

        # save masked input
        np.save(os.path.join(args.out_dir, f'masked_x_{pct}.npy'), masked_x.cpu().numpy())

        # store results
        results.append({'prune_pct': pct, 'num_dropped': int(k), **metrics})

        # plot feature importance before/after
        plt.figure(figsize=(8, 4))
        plt.plot(feat_importance, label='base_feat_importance')
        plt.scatter(drop_idx, feat_importance[drop_idx], color='red', label='dropped') if k>0 else None
        plt.title(f'Feature importance (drop {pct}%)')
        plt.xlabel('feature idx')
        plt.ylabel('mean abs relevance')
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(args.out_dir, f'feat_importance_{pct}.png'))
        plt.close()

    # Save results CSV
    df = pd.DataFrame(results)
    df.to_csv(os.path.join(args.out_dir, 'prune_results.csv'), index=False)
    print('Saved prune results to', os.path.join(args.out_dir, 'prune_results.csv'))
    # Save a concise summary CSV with only prune percentage and accuracy
    summary_df = df[['prune_pct', 'accuracy']].copy()
    summary_csv = os.path.join(args.out_dir, 'prune_accuracy_summary.csv')
    summary_df.to_csv(summary_csv, index=False)
    print('Saved prune accuracy summary to', summary_csv)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt', type=str, required=False, default=None, help='path to checkpoint produced by train_lrp (optional)')
    parser.add_argument('--out-dir', type=str, default='prune_outputs')
    parser.add_argument('--hidden', type=int, default=64)
    parser.add_argument('--force-cpu', action='store_true')
    parser.add_argument('--prune-percents', nargs='+', type=float, default=[10.0, 20.0, 50.0])
    args = parser.parse_args()
    args.out_dir = args.out_dir
    os.makedirs(args.out_dir, exist_ok=True)
    # If no checkpoint provided, try to auto-find the newest .pth in common locations
    if args.ckpt is None:
        search_dirs = [args.out_dir, 'outputs', '.']
        candidates = []
        for d in search_dirs:
            if not os.path.isdir(d):
                continue
            candidates += glob.glob(os.path.join(d, '*.pth'))
        if len(candidates) == 0:
            print("Error: no checkpoint provided and none found in 'outputs/', the specified out-dir, or current directory.")
            print("Run 'python train_lrp.py' to create a checkpoint or pass --ckpt <path_to_ckpt>")
            sys.exit(1)
        # pick newest
        candidates = sorted(candidates, key=lambda p: os.path.getmtime(p), reverse=True)
        args.ckpt = candidates[0]
        print(f"Auto-selected checkpoint: {args.ckpt}")

    main(args)
