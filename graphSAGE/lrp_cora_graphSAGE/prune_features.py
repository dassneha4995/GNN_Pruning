#!/usr/bin/env python3
import os
import argparse
import json
import numpy as np
import torch
import matplotlib.pyplot as plt
from torch_geometric.datasets import Planetoid
from models import GraphSAGE
from metrics import compute_metrics
from lrp_utils import compute_lrp, save_relevance_csv


def load_checkpoint(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location=device)
    return ckpt


def apply_mask_and_eval(model, data, mask, device):
    model.eval()
    x_masked = data.x.clone()
    x_masked = x_masked * mask.to(x_masked.device)
    with torch.no_grad():
        z1, h1, z2, out = model(x_masked.to(device), data.edge_index.to(device))
        probs = torch.softmax(out, dim=-1).cpu().numpy()
        preds = probs.argmax(axis=1)
    y = data.y.cpu().numpy()
    test_mask = data.test_mask.cpu().numpy()
    y_true = y[test_mask]
    y_pred = preds[test_mask]
    y_score = probs[test_mask]
    res = compute_metrics(y_true, y_pred, y_score=y_score)
    return res, x_masked


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default="output/graphsage_checkpoint.pth")
    parser.add_argument("--root", default="Cora")
    parser.add_argument("--out", default="prune_output")
    parser.add_argument("--ratios", nargs="*", type=float,
                        default=[0.0, 0.1, 0.2, 0.4, 0.6, 0.8])
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    os.makedirs(args.out, exist_ok=True)

    dataset = Planetoid(root=args.root, name="Cora")
    data = dataset[0]

    ckpt = load_checkpoint(args.ckpt, device)
    model = GraphSAGE(dataset.num_node_features, 64, dataset.num_classes).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    # Load or compute relevance
    rel_csv = os.path.join(os.path.dirname(args.ckpt), "cora_relevance_scores_vectorized.csv")
    if os.path.exists(rel_csv):
        import pandas as pd
        R = pd.read_csv(rel_csv, index_col=0).values
    else:
        R_tensor = compute_lrp(model, data, device=device)
        R = R_tensor.cpu().numpy()
        save_relevance_csv(R_tensor, filename=rel_csv)

    feature_mean_relevance = np.mean(R, axis=0)
    num_features = feature_mean_relevance.shape[0]

    results = {}
    ratios = sorted(list(set(args.ratios)))
    metrics_by_ratio = {"accuracy": [], "precision_macro": [], "recall_macro": [], "f1_macro": [], "roc_auc_macro": []}

    for ratio in ratios:
        k = int(np.floor(ratio * num_features))
        # drop k least relevant features
        drop_idx = np.argsort(feature_mean_relevance)[:k]
        mask = np.ones(num_features, dtype=float)
        mask[drop_idx] = 0.0
        mask_tensor = torch.tensor(mask, dtype=torch.float32)

        res, x_masked = apply_mask_and_eval(model, data, mask_tensor, device)
        results[float(ratio)] = res

        for key in metrics_by_ratio:
            metrics_by_ratio[key].append(res.get(key))

        # Save masked input and relevance for this mask
        masked_x_path = os.path.join(args.out, f"input_masked_{int(ratio*100):02d}.pt")
        torch.save(x_masked.cpu(), masked_x_path)
        rel_masked = compute_lrp(model, data, device=device, mask=mask_tensor)
        rel_masked_path = os.path.join(args.out, f"relevance_masked_{int(ratio*100):02d}.csv")
        save_relevance_csv(rel_masked, filename=rel_masked_path)

    # Save results json
    out_json = os.path.join(args.out, "pruning_metrics.json")
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)

    # Plot metrics vs ratio
    plt.figure(figsize=(8, 5))
    for key, vals in metrics_by_ratio.items():
        plt.plot(ratios, vals, marker="o", label=key)
    plt.xlabel("Pruning ratio (fraction of features dropped)")
    plt.ylabel("Metric value")
    plt.title("Metrics vs Feature Pruning")
    plt.legend()
    plt.grid(True)
    plot_path = os.path.join(args.out, "pruning_metrics.png")
    plt.tight_layout()
    plt.savefig(plot_path)
    print(f"Saved pruning plot to {plot_path}")

    print(f"Saved pruning metrics to {out_json}")


if __name__ == "__main__":
    main()
