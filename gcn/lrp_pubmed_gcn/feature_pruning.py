"""
Feature Pruning Experiment for GCN on PubMed.
- Load trained model checkpoint
- For each pruning percentage, mask features based on relevance scores
- Compute metrics on pruned inputs
- Save metrics, plots, modified inputs, and relevance scores
"""

import torch
import torch.nn.functional as F
import pandas as pd
import numpy as np
from torch_geometric.datasets import Planetoid
from torch_geometric.nn import GCNConv
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
import matplotlib.pyplot as plt
import os
import json


# ==================== Configuration ====================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CHECKPOINT_PATH = "gcn_pubmed_checkpoint.pt"
OUTPUT_DIR = "pruning_results"
PRUNING_RATIOS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

# Create output directory
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ==================== Define GCN Model (same as training) ====================
class GCN(torch.nn.Module):
    def __init__(self, in_feats, hidden, out_feats, n_layers=2):
        super().__init__()
        self.n_layers = n_layers
        self.convs = torch.nn.ModuleList()
        
        # First layer
        self.convs.append(GCNConv(in_feats, hidden))
        
        # Hidden layers (if n_layers > 2)
        for _ in range(n_layers - 2):
            self.convs.append(GCNConv(hidden, hidden))
        
        # Output layer
        self.convs.append(GCNConv(hidden, out_feats))

    def forward(self, x, edge_index, mask=None):
        """Forward pass with optional feature mask"""
        if mask is not None:
            mask = mask.to(x.device)
            x = x * mask
        
        activations = [x]
        pre_activations = []
        
        for i, conv in enumerate(self.convs[:-1]):
            z = conv(x, edge_index)
            pre_activations.append(z)
            x = F.relu(z)
            activations.append(x)
        
        z = self.convs[-1](x, edge_index)
        pre_activations.append(z)
        activations.append(z)
        
        return z, activations, pre_activations


# ==================== Helper Functions ====================
def evaluate(model, data, mask, feature_mask=None):
    """Evaluate model with optional feature masking"""
    model.eval()
    with torch.no_grad():
        if feature_mask is not None:
            x_masked = data.x * feature_mask.to(data.x.device)
        else:
            x_masked = data.x
        
        out, _, _ = model(x_masked, data.edge_index)
        pred = out[mask].argmax(dim=1).cpu().numpy()
        true = data.y[mask].cpu().numpy()
        probs = F.softmax(out[mask], dim=1).cpu().numpy()
    return pred, true, probs


def compute_metrics(pred, true, probs):
    """Compute accuracy, F1, precision, recall, and ROC-AUC"""
    acc = accuracy_score(true, pred)
    f1 = f1_score(true, pred, average='macro')
    precision = precision_score(true, pred, average='macro', zero_division=0)
    recall = recall_score(true, pred, average='macro', zero_division=0)
    
    try:
        roc_auc = roc_auc_score(true, probs, multi_class='ovr', average='macro')
    except ValueError:
        roc_auc = None
    
    return {
        'accuracy': acc,
        'f1_score': f1,
        'precision': precision,
        'recall': recall,
        'roc_auc': roc_auc
    }


def compute_lrp_relevance(model, x, edge_index, eps=1e-6):
    """Compute LRP relevance scores for input features"""
    model.eval()
    with torch.no_grad():
        out, activations, pre_activations = model(x, edge_index)
    
    R = out.clone().detach()
    
    for i in range(len(model.convs) - 1, -1, -1):
        layer = model.convs[i]
        W = layer.lin.weight.detach()
        h_in = activations[i]
        z = pre_activations[i]
        
        if i < len(model.convs) - 1:
            delta = (z > 0).float()
            z_activated = z * delta
        else:
            delta = torch.ones_like(z)
            z_activated = z
        
        Z = z_activated + eps * torch.sign(z_activated + 1e-9)
        C = h_in.unsqueeze(1) * W.unsqueeze(0)
        
        R_new = ((C / Z.unsqueeze(-1)) * R.unsqueeze(-1) * delta.unsqueeze(-1)).sum(dim=1)
        scale = R.sum() / (R_new.sum() + eps)
        R = R_new * scale
    
    node_sums = R.sum(dim=1, keepdim=True)
    total_relevance = R.sum()
    R = R / (node_sums + eps)
    R = R * (total_relevance / (R.sum() + eps))
    
    return R


def create_feature_mask(relevance_scores, prune_ratio, prune_least_relevant=True):
    """
    Create a binary mask for features based on relevance scores.
    
    Args:
        relevance_scores: Relevance scores for each feature [num_nodes, num_features]
        prune_ratio: Fraction of features to prune (0.0 to 1.0)
        prune_least_relevant: If True, prune least relevant features; if False, prune most relevant
    
    Returns:
        Binary mask [1, num_features] where 0 = pruned, 1 = kept
    """
    # Aggregate relevance scores across all nodes (mean absolute relevance)
    feature_importance = relevance_scores.abs().mean(dim=0)  # [num_features]
    
    num_features = feature_importance.shape[0]
    num_to_prune = int(num_features * prune_ratio)
    
    # Create mask (1 = keep, 0 = prune)
    mask = torch.ones(num_features, device=relevance_scores.device)
    
    if num_to_prune > 0:
        # Get indices to prune
        if prune_least_relevant:
            # Prune features with lowest relevance
            _, indices = torch.sort(feature_importance)
            prune_indices = indices[:num_to_prune]
        else:
            # Prune features with highest relevance
            _, indices = torch.sort(feature_importance, descending=True)
            prune_indices = indices[:num_to_prune]
        
        mask[prune_indices] = 0
    
    return mask.unsqueeze(0)  # [1, num_features] for broadcasting


def plot_metrics(results, output_path):
    """Create plots for pruning experiment results"""
    ratios = [r['prune_ratio'] for r in results]
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    metrics_to_plot = ['accuracy', 'f1_score', 'precision', 'recall', 'roc_auc']
    titles = ['Accuracy', 'F1 Score', 'Precision', 'Recall', 'ROC-AUC']
    
    for ax, metric, title in zip(axes.flat[:-1], metrics_to_plot, titles):
        values = [r['metrics'].get(metric) for r in results]
        if None not in values:
            ax.plot(ratios, values, 'bo-', linewidth=2, markersize=8)
            ax.set_xlabel('Pruning Ratio', fontsize=12)
            ax.set_ylabel(title, fontsize=12)
            ax.set_title(f'{title} vs Pruning Ratio', fontsize=14)
            ax.grid(True, alpha=0.3)
            ax.set_xlim(-0.05, 1.0)
    
    # Plot all metrics together
    ax = axes.flat[-1]
    for metric, title in zip(metrics_to_plot, titles):
        values = [r['metrics'].get(metric) for r in results]
        if None not in values:
            ax.plot(ratios, values, 'o-', linewidth=2, markersize=6, label=title)
    ax.set_xlabel('Pruning Ratio', fontsize=12)
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title('All Metrics vs Pruning Ratio', fontsize=14)
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_xlim(-0.05, 1.0)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Plot saved to: {output_path}")


def plot_feature_importance(relevance_scores, output_path):
    """Plot feature importance distribution"""
    feature_importance = relevance_scores.abs().mean(dim=0).cpu().numpy()
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Histogram
    axes[0].hist(feature_importance, bins=50, edgecolor='black', alpha=0.7)
    axes[0].set_xlabel('Mean Absolute Relevance', fontsize=12)
    axes[0].set_ylabel('Number of Features', fontsize=12)
    axes[0].set_title('Distribution of Feature Importance', fontsize=14)
    axes[0].grid(True, alpha=0.3)
    
    # Sorted importance
    sorted_importance = np.sort(feature_importance)[::-1]
    axes[1].plot(sorted_importance, linewidth=1)
    axes[1].set_xlabel('Feature Rank', fontsize=12)
    axes[1].set_ylabel('Mean Absolute Relevance', fontsize=12)
    axes[1].set_title('Sorted Feature Importance', fontsize=14)
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Feature importance plot saved to: {output_path}")


# ==================== Main Experiment ====================
print("="*60)
print("Feature Pruning Experiment for GCN on PubMed")
print("="*60)

# Load dataset
print("\nLoading PubMed dataset...")
dataset_path = os.path.join(os.getcwd(), "PubMed")
dataset = Planetoid(root=dataset_path, name="PubMed")
data = dataset[0].to(DEVICE)
print(f"Dataset loaded: {data.num_nodes} nodes, {data.num_node_features} features")

# Load checkpoint
print(f"\nLoading checkpoint from: {CHECKPOINT_PATH}")
checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
config = checkpoint['model_config']

model = GCN(
    in_feats=config['in_feats'],
    hidden=config['hidden'],
    out_feats=config['out_feats'],
    n_layers=config['n_layers']
)
model.load_state_dict(checkpoint['model_state_dict'])
model = model.to(DEVICE)
model.eval()
print(f"Model loaded (Best val acc: {checkpoint['best_val_acc']:.4f})")

# Compute initial relevance scores
print("\nComputing initial relevance scores...")
relevance_scores = compute_lrp_relevance(model, data.x, data.edge_index)
print(f"Relevance shape: {relevance_scores.shape}")

# Plot feature importance
plot_feature_importance(relevance_scores, os.path.join(OUTPUT_DIR, "feature_importance.png"))

# Run pruning experiments
print("\n" + "="*60)
print("Running Pruning Experiments")
print("="*60)

results = []

for prune_ratio in PRUNING_RATIOS:
    print(f"\n--- Pruning Ratio: {prune_ratio:.0%} ---")
    
    # Create feature mask
    feature_mask = create_feature_mask(relevance_scores, prune_ratio, prune_least_relevant=True)
    num_active = feature_mask.sum().item()
    print(f"Active features: {int(num_active)}/{data.num_node_features}")
    
    # Apply mask and compute modified input
    x_modified = data.x * feature_mask.to(data.x.device)
    
    # Evaluate on test set
    pred, true, probs = evaluate(model, data, data.test_mask, feature_mask)
    metrics = compute_metrics(pred, true, probs)
    
    print(f"Accuracy: {metrics['accuracy']:.4f}, F1: {metrics['f1_score']:.4f}")
    
    # Compute relevance scores for modified input
    relevance_modified = compute_lrp_relevance(model, x_modified, data.edge_index)
    
    # Store results
    result = {
        'prune_ratio': prune_ratio,
        'num_active_features': int(num_active),
        'metrics': metrics
    }
    results.append(result)
    
    # Save modified input
    modified_input_path = os.path.join(OUTPUT_DIR, f"modified_input_prune_{int(prune_ratio*100):02d}.csv")
    pd.DataFrame(x_modified.cpu().numpy()).to_csv(modified_input_path, index=True)
    
    # Save feature mask
    mask_path = os.path.join(OUTPUT_DIR, f"feature_mask_prune_{int(prune_ratio*100):02d}.csv")
    pd.DataFrame(feature_mask.cpu().numpy()).to_csv(mask_path, index=False)
    
    # Save relevance scores for modified input
    relevance_path = os.path.join(OUTPUT_DIR, f"relevance_scores_prune_{int(prune_ratio*100):02d}.csv")
    pd.DataFrame(relevance_modified.cpu().numpy()).to_csv(relevance_path, index=True)

# Save all metrics to JSON
metrics_summary_path = os.path.join(OUTPUT_DIR, "pruning_metrics_summary.json")
with open(metrics_summary_path, 'w') as f:
    json.dump(results, f, indent=2)
print(f"\nMetrics summary saved to: {metrics_summary_path}")

# Create comprehensive metrics plot
plot_metrics(results, os.path.join(OUTPUT_DIR, "pruning_metrics_plot.png"))

# Create summary table
print("\n" + "="*60)
print("Pruning Experiment Summary")
print("="*60)
print(f"{'Prune %':<10} {'Features':<10} {'Accuracy':<10} {'F1':<10} {'Precision':<10} {'Recall':<10} {'ROC-AUC':<10}")
print("-"*70)
for r in results:
    m = r['metrics']
    roc_str = f"{m['roc_auc']:.4f}" if m['roc_auc'] else "N/A"
    print(f"{r['prune_ratio']*100:>6.0f}%   {r['num_active_features']:<10} {m['accuracy']:<10.4f} {m['f1_score']:<10.4f} {m['precision']:<10.4f} {m['recall']:<10.4f} {roc_str:<10}")

print("\n" + "="*60)
print("Experiment Complete!")
print("="*60)
print(f"\nAll outputs saved to: {OUTPUT_DIR}/")
print("Files generated:")
print(f"  - feature_importance.png")
print(f"  - pruning_metrics_plot.png")
print(f"  - pruning_metrics_summary.json")
print(f"  - modified_input_prune_XX.csv (for each prune ratio)")
print(f"  - feature_mask_prune_XX.csv (for each prune ratio)")
print(f"  - relevance_scores_prune_XX.csv (for each prune ratio)")
